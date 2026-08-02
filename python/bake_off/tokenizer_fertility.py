#!/usr/bin/env python
"""Measure how efficiently each candidate LLM tokenizer encodes Hindi.

This is stage 1 of the LLM bake-off and it runs before any weights are
downloaded, because tokenizers are ~10 MB and weights are ~2.5 GB. On a disk
with 8 GB of headroom that ordering matters.

It also measures something that directly drives the latency number and is
usually overlooked: **tokenizer fertility**. Devanagari is badly served by
English-centric BPE vocabularies. If model A emits 2.0 tokens per Hindi word and
model B emits 3.8, then for the *same spoken reply* B must run ~90% more decode
steps. At a fixed tokens/sec that is nearly a 2x latency difference attributable
to nothing but the vocabulary.

Metrics reported per tokenizer:
  tokens_per_word  — mean tokens per whitespace-delimited Hindi word (fertility)
  tokens_per_char  — mean tokens per Unicode character
  bytes_per_token  — UTF-8 compression ratio (higher is better)
  unk_rate         — fraction of Hindi chars that round-trip incorrectly
  latin_ratio      — same fertility measured on the Hinglish subset

Usage:  python python/bake_off/tokenizer_fertility.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

# Licenses verified against each repo's LICENSE file / card, not assumed from the
# HF tag. sarvam-1's card tag is blank but its LICENSE.md is a *non-commercial*
# license, so it is measured for reference and then excluded from selection — see
# DECISIONS.md D-007.
CANDIDATES = [
    ("Qwen/Qwen3.5-4B",                  "apache-2.0",      "4.0B", True),
    ("Qwen/Qwen3-4B-Instruct-2507",      "apache-2.0",      "4.0B", True),
    ("HuggingFaceTB/SmolLM3-3B",         "apache-2.0",      "3.1B", True),
    ("ibm-granite/granite-4.0-micro",    "apache-2.0",      "3.4B", True),
    ("bharatgenai/Param-1-2.9B-Instruct", "apache-2.0",     "2.9B", True),
    ("bharatgenai/Param-1",              "apache-2.0",      "2.9B", True),
    ("soketlabs/pragna-1b",              "apache-2.0",      "1.0B", True),
    ("sarvamai/sarvam-1",                "NON-COMMERCIAL",  "2.0B", False),
    ("google/gemma-3-4b-it",             "gated",           "4.3B", False),
]


def load_corpus() -> tuple[list[str], list[str]]:
    """Real Hindi sentences from FLEURS, plus a Hinglish code-switch set."""
    hindi: list[str] = []
    man = REPO / "data" / "fleurs_hi" / "dev_manifest.tsv"
    if man.exists():
        import csv
        with open(man, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                t = (row.get("transcription") or "").strip()
                if len(t) > 20:
                    hindi.append(t)
    if not hindi:
        hindi = list(FALLBACK_HINDI)
    hinglish = list(HINGLISH)
    return hindi[:400], hinglish


# Used only if FLEURS has not been fetched yet, so this script is never blocked.
FALLBACK_HINDI = [
    "नमस्ते, आज मौसम कैसा है?",
    "मुझे थोड़ी मदद चाहिए इस काम में।",
    "क्या आप मुझे रास्ता बता सकते हैं?",
    "मैंने कल रात बहुत देर तक काम किया।",
    "यह किताब बहुत दिलचस्प है, मुझे पसंद आई।",
]

# Code-switched Hindi/English as actually spoken. §6 calls this out explicitly:
# "Hinglish is normal in real Hindi speech — handle it."
HINGLISH = [
    "यार मैं थोड़ा busy हूँ, बाद में call करूँ?",
    "उसका presentation कल है और वो बहुत nervous है।",
    "मुझे एक coffee चाहिए, please एक order कर दो।",
    "यह feature अभी beta में है, थोड़ा wait करो।",
    "मैंने meeting reschedule कर दी है next week के लिए।",
    "Battery low है, charger कहाँ रखा है?",
    "उसने बोला कि project deadline extend हो गई।",
    "क्या तुम मुझे WhatsApp पर details भेज सकते हो?",
    "आज traffic बहुत ज़्यादा था, इसलिए late हो गया।",
    "यह app बहुत slow चल रही है मेरे phone पर।",
]


def measure(tok, sents: list[str]) -> dict:
    n_tok = n_word = n_char = 0
    n_bytes = 0
    mismatched = 0
    per_sent = []
    for s in sents:
        ids = tok.encode(s, add_special_tokens=False)
        w = len(s.split())
        n_tok += len(ids)
        n_word += w
        n_char += len(s)
        n_bytes += len(s.encode("utf-8"))
        if w:
            per_sent.append(len(ids) / w)
        # Round-trip check: does the vocabulary actually represent this script?
        if tok.decode(ids).replace(" ", "") != s.replace(" ", ""):
            mismatched += 1
    return {
        "n_sentences": len(sents),
        "tokens_per_word": round(n_tok / max(n_word, 1), 4),
        "tokens_per_word_median": round(statistics.median(per_sent), 4) if per_sent else None,
        "tokens_per_char": round(n_tok / max(n_char, 1), 4),
        "bytes_per_token": round(n_bytes / max(n_tok, 1), 4),
        "roundtrip_mismatch_rate": round(mismatched / max(len(sents), 1), 4),
        "total_tokens": n_tok,
    }


def main() -> int:
    from transformers import AutoTokenizer

    hindi, hinglish = load_corpus()
    src = "FLEURS hi_in dev" if len(hindi) > 50 else "built-in fallback"
    print(f"corpus: {len(hindi)} Hindi sentences ({src}), "
          f"{len(hinglish)} Hinglish sentences\n")

    results = []
    for rid, lic, params, usable in CANDIDATES:
        try:
            tok = AutoTokenizer.from_pretrained(rid, trust_remote_code=False)
        except Exception as e:
            msg = str(e).split("\n")[0][:90]
            print(f"  SKIP {rid:32s} {type(e).__name__}: {msg}")
            results.append({"id": rid, "license": lic, "params": params,
                            "usable": usable,
                            "error": f"{type(e).__name__}: {msg}"})
            continue

        rec = {
            "id": rid, "license": lic, "params": params, "usable": usable,
            "vocab_size": len(tok),
            "hindi": measure(tok, hindi),
            "hinglish": measure(tok, hinglish),
        }
        results.append(rec)
        h = rec["hindi"]
        print(f"  OK   {rid:32s} vocab={rec['vocab_size']:>7,}  "
              f"tok/word={h['tokens_per_word']:.2f}  "
              f"bytes/tok={h['bytes_per_token']:.2f}  "
              f"hinglish tok/word={rec['hinglish']['tokens_per_word']:.2f}")

    (OUT / "tokenizer_fertility.json").write_text(json.dumps(
        {"corpus_source": src, "n_hindi": len(hindi), "results": results}, indent=2))

    measured = [r for r in results if "error" not in r]
    ok = sorted([r for r in measured if r["usable"]],
                key=lambda r: r["hindi"]["tokens_per_word"])
    excluded = sorted([r for r in measured if not r["usable"]],
                      key=lambda r: r["hindi"]["tokens_per_word"])
    print("\n" + "=" * 88)
    print("HINDI TOKENIZER FERTILITY — lower tokens/word means fewer decode steps "
          "for the same reply")
    print("=" * 88)
    print(f"{'model':<34}{'vocab':>9}{'tok/word':>10}{'tok/char':>10}"
          f"{'B/tok':>8}{'hinglish':>10}{'vs best':>9}")
    print("-" * 88)
    if ok:
        best = ok[0]["hindi"]["tokens_per_word"]
        for r in ok:
            h = r["hindi"]
            print(f"{r['id']:<34}{r['vocab_size']:>9,}{h['tokens_per_word']:>10.3f}"
                  f"{h['tokens_per_char']:>10.3f}{h['bytes_per_token']:>8.2f}"
                  f"{r['hinglish']['tokens_per_word']:>10.3f}"
                  f"{h['tokens_per_word']/best:>8.2f}x")
    if excluded:
        print("-" * 88)
        print("measured but NOT selectable (license):")
        for r in excluded:
            h = r["hindi"]
            print(f"{r['id']:<34}{r['vocab_size']:>9,}{h['tokens_per_word']:>10.3f}"
                  f"{h['tokens_per_char']:>10.3f}{h['bytes_per_token']:>8.2f}"
                  f"{r['hinglish']['tokens_per_word']:>10.3f}   {r['license']}")
    print(f"\nwrote {(OUT/'tokenizer_fertility.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
