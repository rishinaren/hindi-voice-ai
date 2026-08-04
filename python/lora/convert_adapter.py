#!/usr/bin/env python
"""Convert an MLX LoRA adapter to PEFT format so vLLM can serve it.

This is the gap between "I trained a LoRA" and "vLLM is serving *my* LoRA",
i.e. between G2 and G6. MLX writes its own layout; vLLM loads PEFT. Nothing
converts between them out of the box.

# The two things that actually differ

**1. Key naming.** MLX flattens to
`model.layers.{i}.self_attn.q_proj.lora_a`; PEFT expects
`base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight`. Note both
the `base_model.model.` prefix and the capital `A`/`B`.

**2. Orientation.** This is the part that fails silently if you get it wrong,
because the shapes happen to be conformable either way for square-ish layers.

    MLX      lora_a : [in_features, r]      lora_b : [r, out_features]
    PEFT     lora_A : [r, in_features]      lora_B : [out_features, r]

Both compute `x @ A @ B * scale`, but PEFT stores its matrices transposed
relative to MLX because `nn.Linear.weight` is `[out, in]`. So both tensors need
transposing. Get this wrong and the adapter loads cleanly, serves without
error, and produces subtly wrong logits — which is the worst failure mode
available, so `--verify` below checks the round trip numerically rather than
trusting the shapes.

**Scaling.** The conventions differ: mlx_lm multiplies the delta by
`lora_parameters.scale` DIRECTLY (no rank division), while PEFT applies
`lora_alpha / r`. Conversion therefore writes `lora_alpha = scale * r`. The
scale is read from
the MLX config rather than assumed, because a mismatch silently rescales every
adapted layer.

Usage:
  python python/lora/convert_adapter.py \
      --mlx models/adapters/hindi-voice-lora \
      --out models/adapters/hindi-voice-lora-peft \
      --base Qwen/Qwen3.5-2B --verify
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# MLX flat key -> (peft suffix, needs_transpose)
LORA_A = re.compile(r"^(.*)\.lora_a$")
LORA_B = re.compile(r"^(.*)\.lora_b$")


def load_mlx(adapter_dir: Path):
    import numpy as np
    from safetensors.numpy import load_file

    f = adapter_dir / "adapters.safetensors"
    if not f.exists():
        cands = sorted(adapter_dir.glob("*adapters.safetensors"))
        if not cands:
            raise SystemExit(
                f"no adapters.safetensors in {adapter_dir}. "
                f"Training may not have reached a checkpoint — check "
                f"logs/lora_train.log for a non-zero 'Train loss'.")
        f = cands[-1]
        print(f"  using checkpoint {f.name}")
    tensors = load_file(str(f))
    cfg_p = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    return tensors, cfg, f


def convert(tensors: dict, base_model: str, cfg: dict):
    import numpy as np

    out = {}
    targets: set[str] = set()
    rank = None
    n_pairs = 0

    for k, v in tensors.items():
        m_a, m_b = LORA_A.match(k), LORA_B.match(k)
        if not (m_a or m_b):
            continue
        stem = (m_a or m_b).group(1)
        # mlx-lm builds Qwen3.5 with its text weights nested under
        # `language_model.` (the ForConditionalGeneration layout). The HF
        # transformers build of the same text-only checkpoint has no such
        # nesting — its tree is `model.layers...` — and PEFT matches adapter
        # keys against *that* tree, silently applying nothing on a miss.
        # This exact mismatch shipped an adapter that base==+lora'd on the
        # GPU rental until the merge probe flagged it.
        if stem.startswith("language_model."):
            stem = stem[len("language_model."):]
        # `model.layers.0.self_attn.q_proj` -> target module `q_proj`
        targets.add(stem.rsplit(".", 1)[-1])

        # PEFT wraps the base model twice: base_model.model.<original path>
        peft_stem = f"base_model.model.{stem}"
        if m_a:
            # MLX [in, r] -> PEFT [r, in]
            arr = np.ascontiguousarray(v.T)
            out[f"{peft_stem}.lora_A.weight"] = arr
            rank = rank or arr.shape[0]
            n_pairs += 1
        else:
            # MLX [r, out] -> PEFT [out, r]
            out[f"{peft_stem}.lora_B.weight"] = np.ascontiguousarray(v.T)

    if not out:
        raise SystemExit(
            "no lora_a/lora_b tensors found — is this actually an MLX adapter?")

    # SCALING — the conventions genuinely differ, and getting this wrong is an
    # 8× silent rescale of the whole adapter, which is exactly what happened:
    #   mlx_lm : delta = scale * (B @ A)          — `scale` applied DIRECTLY
    #            (tuner/lora.py: `(self.scale * self.lora_b.T) @ self.lora_a.T`;
    #             config key is `lora_parameters.scale`, default 20.0)
    #   PEFT   : delta = (lora_alpha / r) * (B @ A)
    # So lora_alpha must be scale * r. The first version of this file claimed
    # "MLX applies scale = alpha / r" (false, and the key is `scale`, not
    # `alpha`), so a scale-20 adapter shipped as alpha-20/r-8 = 2.5 — the
    # served model got 1/8th of the trained delta and the style wins vanished.
    lora_params = cfg.get("lora_parameters", {}) or {}
    mlx_scale = float(lora_params.get("scale", 20.0))
    alpha = mlx_scale * float(rank)
    dropout = lora_params.get("dropout", 0.0)

    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": int(rank),
        "lora_alpha": float(alpha),
        "lora_dropout": float(dropout),
        "bias": "none",
        "target_modules": sorted(targets),
        "fan_in_fan_out": False,
        "inference_mode": True,
        "modules_to_save": None,
        "init_lora_weights": True,
    }
    return out, peft_cfg, n_pairs


def verify(mlx_tensors: dict, peft_tensors: dict) -> None:
    """Check the round trip numerically, not just by shape.

    A transpose error produces conformable shapes on square layers and wrong
    logits at runtime, so shape checks alone are not enough. This asserts that
    the *product* A@B is preserved, which is the only thing that affects output.
    """
    import numpy as np

    checked = 0
    for k, a in mlx_tensors.items():
        m = LORA_A.match(k)
        if not m:
            continue
        stem = m.group(1)
        b = mlx_tensors.get(f"{stem}.lora_b")
        if b is None:
            continue
        if stem.startswith("language_model."):
            stem = stem[len("language_model."):]
        pa = peft_tensors[f"base_model.model.{stem}.lora_A.weight"]
        pb = peft_tensors[f"base_model.model.{stem}.lora_B.weight"]

        mlx_delta = a.astype(np.float32) @ b.astype(np.float32)      # [in, out]
        peft_delta = (pb.astype(np.float32) @ pa.astype(np.float32)).T  # [in, out]
        err = float(np.abs(mlx_delta - peft_delta).max())
        assert err < 1e-4, f"{stem}: A@B differs by {err:.3e} after conversion"
        checked += 1
    print(f"  verified {checked} layer pairs: A@B preserved to <1e-4")


def verify_keys_against_hf_tree(peft_tensors: dict, base_model: str) -> None:
    """Check the *interface*, not just the math.

    `verify()` proves A@B survives the transform — it passed while every key
    still carried mlx-lm's `language_model.` nesting, and PEFT silently
    matched nothing at load time. The only check that catches that class of
    bug is resolving the emitted module paths against the actual HF module
    tree the adapter will be loaded into. Meta-device init: no weights are
    downloaded, only the config.
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        from accelerate import init_empty_weights
    except ImportError:
        print("  (skipping HF-tree key check: transformers/accelerate unavailable)")
        return
    try:
        cfg = AutoConfig.from_pretrained(base_model)
        with init_empty_weights():
            m = AutoModelForCausalLM.from_config(cfg)
    except Exception as e:  # offline, gated repo, …
        print(f"  (skipping HF-tree key check: {e})")
        return
    modules = {n for n, _ in m.named_modules()}
    stems = {k[len("base_model.model."):].rsplit(".lora_", 1)[0]
             for k in peft_tensors}
    missing = sorted(s for s in stems if s not in modules)
    assert not missing, (
        f"{len(missing)}/{len(stems)} adapter stems do not exist in "
        f"{base_model}'s module tree (PEFT would silently ignore them); "
        f"first: {missing[0]}")
    print(f"  verified {len(stems)} stems resolve in {base_model}'s module tree")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx", default=str(REPO / "models" / "adapters" / "hindi-voice-lora"))
    ap.add_argument("--out", default=str(REPO / "models" / "adapters" / "hindi-voice-lora-peft"))
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    from safetensors.numpy import save_file

    src = Path(args.mlx)
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)

    print(f"── MLX -> PEFT adapter conversion ──────────────────────────")
    print(f"  from : {src}")
    tensors, cfg, used = load_mlx(src)
    print(f"  file : {used.name}  ({len(tensors)} tensors)")

    peft_tensors, peft_cfg, n_pairs = convert(tensors, args.base, cfg)
    if args.verify:
        verify(tensors, peft_tensors)
        verify_keys_against_hf_tree(peft_tensors, args.base)

    save_file(peft_tensors, str(dst / "adapter_model.safetensors"))
    (dst / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2))

    print(f"\n  rank           : {peft_cfg['r']}")
    print(f"  lora_alpha     : {peft_cfg['lora_alpha']}")
    print(f"  target_modules : {peft_cfg['target_modules']}")
    print(f"  adapted layers : {n_pairs}")
    print(f"  wrote          : {dst}/adapter_model.safetensors")
    print(f"                   {dst}/adapter_config.json")
    print(f"\n  serve with:")
    print(f"    vllm serve {args.base} --enable-lora \\")
    print(f"      --lora-modules hindi={dst} --max-lora-rank {peft_cfg['r']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
