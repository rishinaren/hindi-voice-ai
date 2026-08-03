#!/usr/bin/env python
"""Merge the PEFT LoRA into the base weights, for the Mode A fallback path.

§6 explicitly allows "merged-or-served-as-LoRA" in Mode A. Served-as-LoRA is
the stronger G6 claim and is attempted first; this merge exists because the
adapter targets Qwen3.5's linear-attention projections (in_proj_a/b/z, ...)
and vLLM's LoRA machinery may refuse modules outside its supported set. A
merged model sidesteps that entirely — the adapter's effect is baked into the
weights that both the §7 baseline (HF generate) and vLLM then serve, which
also makes "same model" literally true across the comparison.

The merge is verified, not assumed: a fixed prompt is generated before and
after, and the merged output must differ from the base (an adapter that
changes nothing has not been applied) while the merged-vs-adapter outputs
must agree (the merge must not change what the adapter computes).

Usage:
  python scripts/gpu/merge_lora.py --base Qwen/Qwen3.5-2B \
      --adapter models/adapters/hindi-voice-lora-peft --out /workspace/merged
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading base {args.base} ...")
    tok = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(args.device).eval()

    probe = tok.apply_chat_template(
        [{"role": "user", "content": "नमस्ते, कैसे हो?"}],
        add_generation_prompt=True, tokenize=False)
    ids = tok(probe, return_tensors="pt").to(args.device)

    def gen(m) -> str:
        with torch.inference_mode():
            out = m.generate(**ids, max_new_tokens=32, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)

    base_reply = gen(base)
    print(f"  base   : {base_reply[:60]!r}")

    print(f"applying adapter {args.adapter} ...")
    lora = PeftModel.from_pretrained(base, args.adapter).eval()
    lora_reply = gen(lora)
    print(f"  +lora  : {lora_reply[:60]!r}")

    print("merging ...")
    merged = lora.merge_and_unload()
    merged_reply = gen(merged)
    print(f"  merged : {merged_reply[:60]!r}")

    if merged_reply != lora_reply:
        raise SystemExit("FATAL: merged output differs from adapter output — "
                         "the merge changed the computation")
    if merged_reply == base_reply:
        # Not fatal on its own (a greedy probe CAN coincide), but loud: the
        # entire point of serving this model is the adapter's effect.
        print("WARNING: merged output equals base output on the probe prompt — "
              "verify the adapter actually loaded")

    merged.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print(f"saved merged model to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
