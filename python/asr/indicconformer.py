#!/usr/bin/env python
"""IndicConformer Hindi CTC ASR: features -> ONNX -> greedy CTC decode.

Model: `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx` (MIT, non-gated).
This is the ONNX export of AI4Bharat's IndicConformer Hindi. The AI4Bharat
originals are **gated** on the Hub and would need `HF_TOKEN`; this mirror is not,
which is what keeps the whole build credential-free.

Why a CTC head matters here beyond accuracy: CTC emits a per-frame distribution
with no autoregressive dependency, so partial transcripts are available *during*
speech at essentially zero extra cost — you re-decode the frames you already
have. An RNN-T or attention decoder would make streaming partials much more
expensive. That property is what makes the streaming-ASR ablation row possible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr.mel import log_mel  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "onnx" / "indicconformer_hi"


def load_vocab(path: Path) -> tuple[list[str], int]:
    """Parse `vocab.txt` ("<token> <id>" per line) into an id-indexed list.

    Returns (tokens, blank_id). NeMo CTC exports use `blank = num_tokens`, i.e.
    the final logit column, which is not present in vocab.txt.
    """
    tokens: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # rsplit: the token itself may contain spaces in principle.
        tok, _, idx = line.rpartition(" ")
        try:
            tokens[int(idx)] = tok
        except ValueError:
            continue
    n = max(tokens) + 1
    return [tokens.get(i, "") for i in range(n)], n


class IndicConformerASR:
    def __init__(self, quant: str = "int8", providers=None, intra_threads: int | None = None):
        import onnxruntime as ort

        name = "model.int8.onnx" if quant == "int8" else "model.onnx"
        self.model_path = MODEL_DIR / name
        if not self.model_path.exists():
            raise FileNotFoundError(f"{self.model_path} — run scripts/fetch_models.py")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads:
            so.intra_op_num_threads = intra_threads
        self.sess = ort.InferenceSession(
            str(self.model_path), so,
            providers=providers or ["CPUExecutionProvider"])

        self.tokens, self.blank_id = load_vocab(MODEL_DIR / "vocab.txt")
        out_dim = self.sess.get_outputs()[0].shape[-1]
        if isinstance(out_dim, int) and out_dim != len(self.tokens) + 1:
            # Some exports fold blank into the vocab instead of appending it.
            # Detect rather than assume: a wrong blank id turns every transcript
            # into noise, and it is a silent failure.
            if out_dim == len(self.tokens):
                self.blank_id = len(self.tokens) - 1
        self.quant = quant

    def features(self, audio: np.ndarray) -> np.ndarray:
        return log_mel(audio)

    def logprobs(self, feats: np.ndarray) -> np.ndarray:
        x = feats[None, :, :].astype(np.float32)          # [1, 80, T]
        length = np.array([feats.shape[1]], dtype=np.int64)
        return self.sess.run(None, {"audio_signal": x, "length": length})[0][0]

    def greedy_decode(self, logprobs: np.ndarray) -> str:
        """Standard CTC collapse: argmax, drop repeats, drop blanks."""
        ids = logprobs.argmax(axis=-1)
        out, prev = [], -1
        for i in ids:
            i = int(i)
            if i != prev and i != self.blank_id:
                out.append(i)
            prev = i
        return self.detokenize(out)

    def detokenize(self, ids: list[int]) -> str:
        # SentencePiece convention: U+2581 marks a word start.
        s = "".join(self.tokens[i] if 0 <= i < len(self.tokens) else "" for i in ids)
        return s.replace("▁", " ").strip()

    def transcribe(self, audio: np.ndarray) -> str:
        return self.greedy_decode(self.logprobs(self.features(audio)))


if __name__ == "__main__":
    import csv
    import soundfile as sf

    asr = IndicConformerASR(quant=sys.argv[1] if len(sys.argv) > 1 else "int8")
    print(f"model={asr.model_path.name} vocab={len(asr.tokens)} blank_id={asr.blank_id}")
    print(f"last vocab entries: {asr.tokens[-5:]}")

    man = REPO / "data" / "fleurs_hi" / "dev_manifest.tsv"
    with open(man, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))[:3]
    for r in rows:
        audio, sr = sf.read(REPO / r["path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        hyp = asr.transcribe(audio)
        print(f"\n  REF: {r['transcription'][:90]}")
        print(f"  HYP: {hyp[:90]}")
