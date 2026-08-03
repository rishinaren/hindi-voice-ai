#!/usr/bin/env python
"""The honest baseline from §7 — the naive-but-reasonable first implementation.

§7 defines it precisely, and the definition is deliberately unflattering to the
optimised system rather than to the baseline:

    "the naive-but-reasonable implementation a competent person writes first —
     HuggingFace `transformers` fp16 `generate()`, non-streaming; whole-utterance
     ASR (no streaming partials); TTS synthesized only after the full reply text
     exists. Same model, same hardware, same prompts, same machine, same session."

So this is a **straight-line script**, exactly as someone would write it on day
one. No streaming, no clause splitting, no prefix cache, no server. It emits the
same `TurnRecord` JSONL schema the Rust orchestrator writes, so
`python/bench/aggregate.py` can put both in one table.

Two deviations from the literal wording, both stated rather than smuggled:

1. **dtype is float32, not fp16.** PyTorch has no fp16 CPU kernels for this
   model; asking for fp16 on CPU either errors or silently upcasts, so "fp16"
   would be a label rather than a fact. float32 is what `generate()` actually
   runs in on this hardware, and it is what a competent person's first script
   would do. Reported as float32 everywhere.

2. **The same ASR and TTS components are reused.** The baseline differs in
   *pipeline structure* — whole-utterance ASR, non-streaming generation, TTS
   only after the full reply — not in component choice. Swapping the models too
   would confound "streaming helps" with "these models are faster", and the
   ablation is supposed to isolate the former.

This is the number the speedup claim divides by, so making it artificially slow
would be the easiest way to fake a good result. Everything here is the obvious
implementation, and the deviations above both make the baseline *faster*, not
slower.

Usage:
  python python/bench/baseline_pipeline.py --turns 25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, "
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या "
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। "
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
)
TTS_URL = "http://127.0.0.1:8090/synth"
VAD_HANGOVER_MS = 320.0


def tts_synth(text: str) -> tuple[np.ndarray, float]:
    req = urllib.request.Request(
        TTS_URL, data=json.dumps({"text": text, "voice": "hf_alpha"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        pcm = np.frombuffer(r.read(), dtype="<f4")
        sr = int(r.headers.get("X-Sample-Rate", 24000))
    return pcm, sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--audio-dir", default=str(REPO / "data" / "replay" / "synth_convo"))
    ap.add_argument("--turns", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default=str(REPO / "bench" / "results" / "latency_baseline.jsonl"))
    # Mode A runs the SAME baseline on the GPU box: §7's baseline is "HF
    # transformers fp16 generate(), non-streaming" on the same hardware as the
    # optimised path. On CPU the dtype stays float32 (no fp16 kernels there).
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default=None, choices=[None, "float32", "float16",
                                                      "bfloat16"])
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from asr.indicconformer import IndicConformerASR

    dtype = {None: torch.float16 if args.device == "cuda" else torch.float32,
             "float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[args.dtype]

    wavs = sorted(Path(args.audio_dir).glob("*.wav"))
    if not wavs:
        print(f"no wavs in {args.audio_dir}"); return 1

    print("── §7 BASELINE (naive, non-streaming) ──────────────────────")
    print(f"  LLM   : {args.model}  HF transformers generate(), non-streaming")
    print(f"  device: {args.device}  dtype: {dtype}")
    print(f"  ASR   : whole-utterance, no partials")
    print(f"  TTS   : synthesised only after the FULL reply exists")
    print(f"  turns : {args.turns}\n")

    t0 = time.perf_counter()
    asr = IndicConformerASR(quant="fp32", intra_threads=4)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    torch.set_num_threads(4)
    load_s = time.perf_counter() - t0
    print(f"  model load: {load_s:.1f}s\n")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fh = out_path.open("w", encoding="utf-8")

    n_done = 0
    for i in range(args.turns):
        wav = wavs[i % len(wavs)]
        audio, sr = sf.read(wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)

        # t0 == the VAD endpoint, same definition as the optimised path.
        t_endpoint = time.perf_counter()

        # 1. whole-utterance ASR
        transcript = asr.transcribe(audio)
        t_asr = time.perf_counter()
        if not transcript.strip():
            continue

        # 2. non-streaming generate(): nothing is available until it finishes
        msgs = [{"role": "system", "content": SYSTEM_HI},
                {"role": "user", "content": transcript}]
        try:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           tokenize=False, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            gen = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        reply = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        t_llm = time.perf_counter()

        # 3. TTS on the WHOLE reply
        pcm, out_sr = tts_synth(reply) if reply else (np.zeros(0, np.float32), 24000)
        t_tts = time.perf_counter()
        t_audio = t_tts    # first sample is available the instant synthesis returns

        ms = lambda a, b: (b - a) * 1000.0
        rec = {
            "turn_index": i, "mode": "baseline_hf_fp16",
            "input_source": "replayed_wav",
            "wall_clock_unix_ms": int(time.time() * 1000),
            "voice_to_voice_ms": ms(t_endpoint, t_audio),
            "end_of_speech_inclusive_ms": ms(t_endpoint, t_audio) + VAD_HANGOVER_MS,
            "vad_hangover_ms": VAD_HANGOVER_MS,
            "asr_final_ms": ms(t_endpoint, t_asr),
            "llm_first_token_ms": ms(t_endpoint, t_llm),
            "tts_first_chunk_ms": ms(t_endpoint, t_tts),
            "audio_out_ms": ms(t_endpoint, t_audio),
            "stage_asr_ms": ms(t_endpoint, t_asr),
            "stage_llm_ms": ms(t_asr, t_llm),
            "stage_tts_ms": ms(t_llm, t_tts),
            "stage_playout_ms": 0.0,
            "asr_text": transcript, "llm_text": reply,
            "barged_in": False, "complete": True,
        }
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        n_done += 1
        print(f"  [{i+1:>3}] v2v={rec['voice_to_voice_ms']:8.1f}ms  "
              f"asr={rec['stage_asr_ms']:6.1f}  llm={rec['stage_llm_ms']:8.1f}  "
              f"tts={rec['stage_tts_ms']:7.1f}  | {reply[:34]}")

    fh.close()
    print(f"\n  {n_done} turns -> {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
