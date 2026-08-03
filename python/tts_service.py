#!/usr/bin/env python
"""Kokoro Hindi TTS as a local HTTP service.

# Why this is a sidecar and ASR is not

ASR runs in-process in the Rust orchestrator because it sits between the VAD
endpoint and the LLM request, so every millisecond lands in
`voice_to_voice_ms`. TTS is a sidecar for one specific reason: Kokoro's ONNX
graph consumes **phoneme ids**, not text, and its grapheme-to-phoneme front end
is espeak-ng driven through `misaki`. Reimplementing Hindi G2P in Rust would be
a large, high-risk piece of work whose output must match `misaki` exactly or the
audio changes — and the RTF numbers would then describe a system nobody ships.

The cost is one loopback HTTP hop, measured and reported rather than waved away:
it is a localhost POST of a few hundred bytes with a raw-PCM response, and the
orchestrator times it as part of `stage_tts_ms` like any other work. Nothing is
hidden by the split.

# Endpoints

  GET  /health          -> {"status":"ok", ...}
  POST /synth           -> raw little-endian float32 PCM @ 24 kHz
        {"text": "...", "voice": "hf_alpha", "speed": 1.0}
  POST /phonemize       -> {"phonemes": "..."} (debugging)

Run:  python python/tts_service.py --port 8090
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 24_000
REPO_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
VOICES_REPO = "hexgrad/Kokoro-82M"
# Chosen in P1: smallest AND fastest of the usable variants (114 MB, RTF 0.341).
# See docs/BAKEOFF.md — q8f16 is 47% smaller and 1.8x slower.
DEFAULT_VARIANT = "model_uint8f16"
HINDI_VOICES = ("hf_alpha", "hf_beta", "hm_omega", "hm_psi")


class KokoroTTS:
    def __init__(self, variant: str = DEFAULT_VARIANT, threads: int = 2,
                 providers: str = "cpu"):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from misaki import espeak

        dest = REPO / "models" / "onnx" / "kokoro"
        mp = hf_hub_download(REPO_ID, f"onnx/{variant}.onnx", local_dir=str(dest))
        tok_cfg = json.loads(Path(
            hf_hub_download(REPO_ID, "tokenizer.json", local_dir=str(dest))).read_text())
        self.vocab = tok_cfg["model"]["vocab"]

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads
        # Mode A runs this sidecar on the GPU box, where CUDA cuts synth time
        # by an order of magnitude. CPU stays the default: Mode B's whole point
        # is no GPU, and the quantised variant is tuned for CPU inference.
        # CUDA falls back to CPU per-op if a quantised op is unsupported; use
        # the fp32 variant ("model") with --providers cuda to avoid that.
        want = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                if providers == "cuda" else ["CPUExecutionProvider"])
        avail = ort.get_available_providers()
        use = [p for p in want if p in avail]
        self.sess = ort.InferenceSession(mp, so, providers=use)
        self.providers = self.sess.get_providers()
        self.variant = variant
        self.model_path = mp

        self.g2p = espeak.EspeakG2P(language="hi")
        self.voices = {v: self._load_voice(v) for v in HINDI_VOICES}
        # ORT's first run pays graph-setup costs. Pay them at startup, not on
        # the user's first turn.
        self._warm()

    def _load_voice(self, name: str) -> np.ndarray:
        import torch
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(VOICES_REPO, f"voices/{name}.pt",
                            local_dir=str(REPO / "models" / "onnx" / "kokoro_voices"))
        return torch.load(p, map_location="cpu", weights_only=True).numpy()

    def _warm(self):
        for _ in range(2):
            self.synth("ठीक है।", "hf_alpha")

    def phonemize(self, text: str) -> str:
        ps, _ = self.g2p(text)
        return ps

    def synth(self, text: str, voice: str = "hf_alpha", speed: float = 1.0) -> np.ndarray:
        text = (text or "").strip()
        if not text:
            return np.zeros(0, dtype=np.float32)

        ps = self.phonemize(text)
        ids = [0] + [self.vocab[c] for c in ps if c in self.vocab] + [0]
        # Kokoro's style vector is indexed by token count: the voice pack holds
        # one 256-d style per possible length. Clamp rather than crash on a
        # clause longer than the pack covers.
        pack = self.voices[voice]
        idx = min(max(len(ids) - 2, 0), pack.shape[0] - 1)
        style = np.asarray(pack[idx], dtype=np.float32).reshape(1, -1)

        audio = self.sess.run(None, {
            "input_ids": np.array([ids], dtype=np.int64),
            "style": style,
            "speed": np.array([float(speed)], dtype=np.float32),
        })[0]
        audio = np.asarray(audio, dtype=np.float32).squeeze()

        # P1 measured a Hinglish sample peaking at 1.258 — i.e. it clips. A DAC
        # hard-clips that into audible distortion, so apply a soft limiter.
        # tanh above the knee keeps quiet audio untouched and compresses only
        # the overshoot, which is inaudible compared to clipping.
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.99:
            knee = 0.85
            over = np.abs(audio) > knee
            audio[over] = np.sign(audio[over]) * (
                knee + (1.0 - knee) * np.tanh((np.abs(audio[over]) - knee) / (1.0 - knee)))

        return trim_silence(audio)


def trim_silence(audio: np.ndarray,
                 rel_threshold: float = 0.02,
                 pre_roll_ms: float = 12.0,
                 post_roll_ms: float = 45.0) -> np.ndarray:
    """Strip leading and trailing silence Kokoro pads onto every utterance.

    **This is a latency fix, not a cosmetic one.** Measured on this build:
    synthesising "नमस्ते!" produced 1675 ms of audio containing only 836 ms of
    speech — with **440 ms of leading silence** and 399 ms of trailing silence.

    That leading silence is the worst kind of latency bug, because it is
    invisible to the metric. §7 defines the stop timestamp as "the first audio
    sample of the reply is handed to the output device", and a silent sample
    satisfies that definition perfectly. `voice_to_voice_ms` would look 440 ms
    better than the user's actual experience of when the assistant started
    talking. Trimming makes the number and the experience agree.

    It also fixes prosody: without trimming, every clause boundary in a
    multi-clause reply inserts ~840 ms of dead air.

    Pre/post-roll are kept deliberately: cutting exactly at the threshold
    clips the attack transient of the first phoneme and the natural decay of
    the last, both of which are audible as a click.
    """
    if audio.size == 0:
        return audio.astype(np.float32)
    env = np.abs(audio)
    peak = float(env.max())
    if peak <= 0.0:
        return np.zeros(0, dtype=np.float32)

    idx = np.nonzero(env > rel_threshold * peak)[0]
    if idx.size == 0:
        return np.zeros(0, dtype=np.float32)

    pre = int(pre_roll_ms * SAMPLE_RATE / 1000.0)
    post = int(post_roll_ms * SAMPLE_RATE / 1000.0)
    start = max(int(idx[0]) - pre, 0)
    end = min(int(idx[-1]) + post, audio.size)
    return np.ascontiguousarray(audio[start:end], dtype=np.float32)


class Handler(BaseHTTPRequestHandler):
    tts: KokoroTTS = None            # set by main()
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):       # keep the console usable
        pass

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._json(200, {
                "status": "ok",
                "variant": self.tts.variant,
                "sample_rate": SAMPLE_RATE,
                "voices": list(HINDI_VOICES),
            })
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._json(400, {"error": f"bad request: {e}"})
            return

        if self.path.startswith("/phonemize"):
            self._json(200, {"phonemes": self.tts.phonemize(req.get("text", ""))})
            return

        if not self.path.startswith("/synth"):
            self._json(404, {"error": "not found"})
            return

        t0 = time.perf_counter()
        try:
            audio = self.tts.synth(
                req.get("text", ""),
                req.get("voice", "hf_alpha"),
                float(req.get("speed", 1.0)),
            )
        except Exception as e:
            self._json(500, {"error": f"{type(e).__name__}: {e}"})
            return
        synth_ms = (time.perf_counter() - t0) * 1000.0

        body = audio.astype("<f4").tobytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Sample-Rate", str(SAMPLE_RATE))
        self.send_header("X-Num-Samples", str(audio.size))
        # Reported so the orchestrator can separate model time from transport
        # time in its stage breakdown instead of attributing all of it to TTS.
        self.send_header("X-Synth-Ms", f"{synth_ms:.3f}")
        self.send_header("X-Audio-Ms", f"{1000.0 * audio.size / SAMPLE_RATE:.3f}")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--providers", default="cpu", choices=["cpu", "cuda"],
                    help="cuda = Mode A on the GPU box (falls back to CPU if "
                         "onnxruntime-gpu is absent)")
    args = ap.parse_args()

    print(f"loading Kokoro ({args.variant}, providers={args.providers}) ...", flush=True)
    t0 = time.perf_counter()
    Handler.tts = KokoroTTS(args.variant, args.threads, args.providers)
    print(f"  ready in {time.perf_counter()-t0:.2f}s  "
          f"({Path(Handler.tts.model_path).stat().st_size/1e6:.1f} MB, "
          f"{len(HINDI_VOICES)} Hindi voices, "
          f"providers={Handler.tts.providers})", flush=True)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"TTS service on http://127.0.0.1:{args.port}  "
          f"(POST /synth -> float32 PCM @ {SAMPLE_RATE} Hz)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
