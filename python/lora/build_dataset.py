#!/usr/bin/env python
"""Build the Hindi conversational SFT set for the LoRA.

# What this adapter is for

The P1 bake-off measured, on 30 held-out prompts with an explicit system-prompt
instruction forbidding all three:

    57 % of replies contained emoji
    33 % of replies contained markdown
    median reply length 29 words / 62 tokens  (target: 1-2 spoken sentences)

Prompting did not fix these. They are not cosmetic: emoji and markdown are
unpronounceable, and every extra sentence is 20-40 additional decode steps at
~12 tok/s on CPU. The adapter's job is to move all three at the source.

# Where the data comes from

Self-distillation with deterministic cleanup, which §6 explicitly permits
("synthetic self-chat you generate and filter"):

  1. A hand-authored bank of Hindi and Hinglish user turns spanning intents and
     topics, disjoint from the held-out eval set.
  2. The **base model** answers each one.
  3. Each answer is passed through a deterministic cleaner: strip emoji and
     markdown, truncate to at most two sentences, drop trailing fragments.
  4. Filters reject anything that is off-script (answered Hindi in English),
     degenerate (repetition), empty, or still too long.

Training on (prompt -> cleaned own output) teaches the model to *emit* what the
cleaner would have produced, so the behaviour moves into the weights instead of
being patched downstream every turn. Keeping the cleaner in the hot path anyway
is belt-and-braces: a generative fix is a probability, a regex is a guarantee.

The eval set (`data/eval/hindi_convo_eval.jsonl`) is **never** used for
generation here — that would make the P4 before/after comparison meaningless.

Usage:
  python python/lora/build_dataset.py --model models/mlx/qwen3.5-2b-4bit --n 900
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
OUT_DIR = REPO / "data" / "sft"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, "
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या "
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। "
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
)

# --------------------------------------------------------------------------
# Prompt bank. Hand-authored, spoken register, disjoint from the eval set.
# --------------------------------------------------------------------------

HINDI_TURNS = [
    "आज बहुत गर्मी है, कुछ ठंडा पीने का मन है।",
    "मुझे अपनी माँ के लिए कुछ खरीदना है, क्या लूँ?",
    "ट्रेन लेट हो गई है, अब क्या करूँ?",
    "मेरे पास सिर्फ़ बीस मिनट हैं, जल्दी नाश्ता क्या बनाऊँ?",
    "कल छुट्टी है, कहीं घूमने जाने का सोच रहा हूँ।",
    "मुझे नई भाषा सीखनी है, कहाँ से शुरू करूँ?",
    "पड़ोसी बहुत शोर करते हैं, बहुत परेशान हूँ।",
    "मेरा बेटा पढ़ाई में मन नहीं लगाता।",
    "बारिश हो रही है और छाता घर पर छूट गया।",
    "थोड़ा पैसा बचाना है, कोई आसान तरीका बताओ।",
    "मुझे सुबह जल्दी उठने की आदत डालनी है।",
    "दोस्त से झगड़ा हो गया, माफ़ी कैसे माँगू?",
    "खाना बनाते समय नमक ज़्यादा हो गया।",
    "मेरी तबीयत ठीक नहीं लग रही आज।",
    "कौन सा रंग मुझ पर अच्छा लगेगा?",
    "मैं बहुत थक गया हूँ आज काम करके।",
    "घर में चींटियाँ बहुत आ गई हैं।",
    "मुझे साइकिल चलाना सीखना है।",
    "क्या तुम मुझे एक चुटकुला सुना सकते हो?",
    "आज कुछ नया सीखने का मन है।",
    "मेरी घड़ी बंद हो गई है।",
    "पौधों में पानी कितनी बार देना चाहिए?",
    "मुझे किसी को धन्यवाद कहना है, कैसे कहूँ?",
    "छोटे बच्चे को कैसे संभालूँ?",
    "मैंने आज बहुत अच्छा काम किया।",
    "मुझे किताब पढ़ने की आदत डालनी है।",
    "गर्मी में कौन से फल खाने चाहिए?",
    "मेरा कमरा बहुत गंदा है, कहाँ से शुरू करूँ?",
    "मुझे तैरना नहीं आता, सीख सकता हूँ?",
    "आज मेरा जन्मदिन है।",
    "मेरे दाँत में दर्द है।",
    "किसी को कैसे समझाऊँ कि मैं व्यस्त हूँ?",
    "सर्दियों में त्वचा रूखी हो जाती है।",
    "मुझे गाना सीखना है।",
    "क्या तुम मुझे कोई कहावत बता सकते हो?",
    "बस में बहुत भीड़ थी आज।",
    "मुझे अपनी नौकरी पसंद नहीं आ रही।",
    "मैं अकेला महसूस कर रहा हूँ।",
    "खाने के बाद नींद आती है, क्यों?",
    "मुझे एक अच्छी आदत डालनी है।",
    "मेरा दोस्त विदेश जा रहा है।",
    "बिजली चली गई है, कुछ करने को नहीं है।",
    "मैंने पहली बार खाना बनाया।",
    "मुझे भाषण देना है, बहुत डर लग रहा है।",
    "क्या सुबह की सैर फ़ायदेमंद है?",
    "मेरी आँखें थकी हुई लगती हैं।",
    "मुझे किसी को उपहार देना है पर बजट कम है।",
    "आजकल समय कैसे बीत जाता है पता ही नहीं चलता।",
    "मैं ज़्यादा पानी पीना भूल जाता हूँ।",
    "क्या तुम मुझे शुभकामनाएँ दे सकते हो?",
    "मुझे नया फ़ोन लेना है।",
    "घर का किराया बहुत ज़्यादा हो गया है।",
    "मुझे खाना बनाना सीखना है।",
    "मेरे जूते फट गए हैं।",
    "मुझे रोज़ कसरत करनी चाहिए क्या?",
    "आज सड़क पर बहुत जाम था।",
    "मुझे नींद से जल्दी उठना अच्छा नहीं लगता।",
    "क्या तुम्हें भी कभी थकान होती है?",
    "मैंने एक नई जगह देखी आज।",
    "बच्चों को क्या पढ़ाना चाहिए?",
]

HINGLISH_TURNS = [
    "मेरा laptop बहुत heat हो रहा है।",
    "आज office में बहुत meetings थीं।",
    "क्या तुम मुझे एक good restaurant बता सकते हो?",
    "मेरी internet speed बहुत slow है।",
    "Weekend पर क्या plan करूँ?",
    "मुझे एक new hobby start करनी है।",
    "मेरा password भूल गया हूँ।",
    "आज gym में बहुत crowd था।",
    "मुझे कोई अच्छा podcast suggest करो।",
    "Exam की tension हो रही है।",
    "मेरा project deadline कल है।",
    "क्या online shopping safe है?",
    "मुझे एक budget phone चाहिए।",
    "आज बहुत boring day था।",
    "मेरी team बहुत supportive है।",
    "Traffic में एक घंटा waste हो गया।",
    "मुझे कुछ healthy snacks बताओ।",
    "मेरा screen time बहुत ज़्यादा है।",
    "Interview में क्या पहनूँ?",
    "मुझे travel करना बहुत पसंद है।",
    "यह app बार बार crash हो रही है।",
    "मेरी battery जल्दी खत्म हो जाती है।",
    "क्या तुम मुझे motivate कर सकते हो?",
    "आज मैंने एक new recipe try की।",
    "मेरा WiFi router restart करना पड़ा।",
    "मुझे एक gift idea चाहिए for my sister.",
    "Weather app गलत बता रहा है।",
    "मुझे work-life balance नहीं मिल रहा।",
    "आज बहुत productive day था।",
    "मेरा alarm नहीं बजा सुबह।",
]

# Topic slots let a modest hand-written bank cover far more surface area than
# its literal size, without the drift that comes from model-generated prompts.
TEMPLATES = [
    "मुझे {topic} के बारे में बताओ।",
    "{topic} के लिए कोई सलाह दोगे?",
    "क्या {topic} अच्छा रहेगा?",
    "{topic} कैसे शुरू करूँ?",
    "मुझे {topic} में दिक्कत हो रही है।",
    "{topic} के बारे में तुम्हारा क्या ख़याल है?",
]
TOPICS = [
    "योग", "सुबह की चाय", "पुरानी फ़िल्में", "क्रिकेट", "बागवानी", "किताबें पढ़ने",
    "जल्दी सोने", "पैसे बचाने", "नई नौकरी", "घर की सफ़ाई", "दोस्तों से मिलने",
    "पहाड़ों की यात्रा", "संगीत सुनने", "खाना पकाने", "साइकिल चलाने", "ध्यान लगाने",
    "बारिश के मौसम", "त्योहारों", "परिवार के साथ समय बिताने", "नई भाषा सीखने",
    "online course करने", "healthy diet", "morning walk", "time management",
    "बच्चों की पढ़ाई", "घर के पौधों", "शाम की सैर", "पुराने दोस्तों",
]


def build_prompts(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = [{"turn": t, "register": "hindi"} for t in HINDI_TURNS]
    pool += [{"turn": t, "register": "hinglish"} for t in HINGLISH_TURNS]
    for tmpl in TEMPLATES:
        for topic in TOPICS:
            reg = "hinglish" if re.search(r"[A-Za-z]", topic) else "hindi"
            pool.append({"turn": tmpl.format(topic=topic), "register": reg})

    # Guarantee disjointness from the held-out eval set.
    eval_path = REPO / "data" / "eval" / "hindi_convo_eval.jsonl"
    held_out = {
        json.loads(l)["turn"].strip()
        for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()
    }
    before = len(pool)
    pool = [p for p in pool if p["turn"].strip() not in held_out]
    if before != len(pool):
        print(f"  removed {before - len(pool)} prompt(s) overlapping the eval set")

    rng.shuffle(pool)
    if n <= len(pool):
        return pool[:n]
    out = list(pool)
    while len(out) < n:                      # sample with replacement, varied decoding
        out.append(dict(rng.choice(pool)))
    return out[:n]


# --------------------------------------------------------------------------
# Cleaning and filtering
# --------------------------------------------------------------------------

DEVA = re.compile(r"[ऀ-ॿ]")
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U0000FE00-\U0000FE0F\U0001F900-\U0001F9FF‍]")
MD = re.compile(r"(\*\*|\*|__|`{1,3}|^#{1,6}\s|^\s*[-•]\s|^\s*\d+[.)]\s|\[.*?\]\(.*?\))", re.M)
SENT_SPLIT = re.compile(r"(?<=[।?!])\s+")


def clean(text: str, max_sentences: int = 2) -> str:
    t = unicodedata.normalize("NFC", text).strip()
    t = EMOJI.sub("", t)
    t = MD.sub(" ", t)
    t = t.replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()

    sents = [s.strip() for s in SENT_SPLIT.split(t) if s.strip()]
    if not sents:
        return ""
    kept = sents[:max_sentences]
    # A truncated final sentence with no terminator is a fragment; drop it
    # rather than teaching the model to trail off.
    if len(sents) > max_sentences and not kept[-1].endswith(("।", "?", "!", ".")):
        kept = kept[:-1] or kept[:1]
    out = " ".join(kept).strip()
    if out and not out.endswith(("।", "?", "!", ".")):
        out += "।"
    return out


def script_ratio(s: str) -> float:
    chars = [c for c in s if unicodedata.category(c)[0] in ("L", "M")]
    if not chars:
        return 0.0
    return sum(1 for c in chars if DEVA.match(c)) / len(chars)


def acceptable(prompt: str, reply: str, register: str) -> tuple[bool, str]:
    if len(reply) < 8:
        return False, "too_short"
    words = reply.split()
    if len(words) > 40:
        return False, "too_long"
    if EMOJI.search(reply) or MD.search(reply):
        return False, "unclean"      # cleaner should have caught it; belt-and-braces
    ratio = script_ratio(reply)
    # Hindi prompts demand a Hindi answer. Hinglish tolerates more Latin, but a
    # reply that is *mostly* Latin has switched language, not code-switched.
    floor = 0.75 if register == "hindi" else 0.45
    if ratio < floor:
        return False, f"low_devanagari({ratio:.2f})"
    grams = [" ".join(words[i:i + 4]) for i in range(max(len(words) - 3, 0))]
    if grams and 1 - len(set(grams)) / len(grams) > 0.25:
        return False, "repetitive"
    if reply.strip() == prompt.strip():
        return False, "echo"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mlx/qwen3.5-2b-4bit")
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=110)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    args = ap.parse_args()

    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    prompts = build_prompts(args.n, args.seed)
    print(f"generating {len(prompts)} examples with {args.model}\n")

    model, tokenizer = load(args.model)
    rng = random.Random(args.seed)

    kept, rejected = [], {}
    for i, item in enumerate(prompts, 1):
        msgs = [{"role": "system", "content": SYSTEM_HI},
                {"role": "user", "content": item["turn"]}]
        try:
            text = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False)

        # Vary temperature so repeated prompts do not yield identical targets.
        sampler = make_sampler(temp=rng.uniform(0.6, 0.95), top_p=0.92)
        raw = "".join(r.text for r in stream_generate(
            model, tokenizer, text, max_tokens=args.max_tokens, sampler=sampler))

        reply = clean(raw)
        ok, why = acceptable(item["turn"], reply, item["register"])
        if ok:
            kept.append({"messages": [
                {"role": "system", "content": SYSTEM_HI},
                {"role": "user", "content": item["turn"]},
                {"role": "assistant", "content": reply},
            ], "register": item["register"]})
        else:
            rejected[why] = rejected.get(why, 0) + 1

        if i % 50 == 0 or i == len(prompts):
            print(f"  {i:4d}/{len(prompts)}  kept={len(kept)}  "
                  f"rejected={sum(rejected.values())}")

    rng.shuffle(kept)
    n_valid = max(int(len(kept) * args.valid_frac), 1)
    valid, train = kept[:n_valid], kept[n_valid:]

    for name, rows in (("train", train), ("valid", valid)):
        p = OUT_DIR / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
        print(f"  wrote {p.relative_to(REPO)}: {len(rows)} examples")

    stats = {
        "n_prompts": len(prompts),
        "n_kept": len(kept),
        "n_train": len(train),
        "n_valid": len(valid),
        "keep_rate": round(len(kept) / max(len(prompts), 1), 4),
        "rejected_by_reason": rejected,
        "mean_reply_words": round(
            sum(len(r["messages"][-1]["content"].split()) for r in kept) / max(len(kept), 1), 2),
        "register_mix": {
            reg: sum(1 for r in kept if r["register"] == reg)
            for reg in ("hindi", "hinglish")
        },
        "base_model": args.model,
        "system_prompt": SYSTEM_HI,
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n" + json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
