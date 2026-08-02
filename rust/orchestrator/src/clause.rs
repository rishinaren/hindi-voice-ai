//! Incremental clause splitter: decides when enough LLM text has arrived to
//! start synthesising speech.
//!
//! This is one of the largest single latency wins in the pipeline and it costs
//! no model quality at all. Naively you wait for the LLM to finish, then
//! synthesise, then play — so the user waits `llm_total + tts_total`. Instead we
//! cut the token stream at the first clause boundary and hand that to TTS while
//! the LLM is still decoding the rest. The user then waits
//! `llm_time_to_first_clause + tts_time_for_that_clause`, and every later clause
//! is synthesised inside the audio playback time of the one before it.
//!
//! Getting the boundary rule right matters in both directions:
//!
//! * Cut too late (wait for the full reply) and you have thrown the win away.
//! * Cut too early — after two words — and prosody collapses: Kokoro renders
//!   each fragment with its own sentence-final intonation, so the reply sounds
//!   chopped and robotic, and the per-chunk fixed overhead is paid many times.
//!
//! So the rule is: split at a terminal punctuation mark, but only once the
//! pending text is long enough to be worth synthesising, with a soft fallback
//! at a comma/conjunction for long run-on clauses.
//!
//! # Hindi specifics
//!
//! Hindi terminates sentences with **danda** `।` (U+0964) and double danda `॥`
//! (U+0965), not a full stop. A splitter written for English silently never
//! fires on Devanagari text and degrades to "wait for the whole reply" — the
//! exact bug this module exists to avoid. Latin `.`/`?`/`!` are also accepted
//! because real Hindi output is code-switched and models mix punctuation.

/// Sentence-terminal marks: Hindi danda plus Latin terminators.
const TERMINATORS: [char; 5] = ['।', '॥', '.', '?', '!'];
/// Softer breaks used only when a clause has run long without terminating.
const SOFT_BREAKS: [char; 3] = [',', ';', ':'];

/// Tuning for the splitter. Defaults are the values used in the shipped
/// pipeline; the benchmark harness varies them to produce the ablation row.
#[derive(Debug, Clone, Copy)]
pub struct ClauseConfig {
    /// Don't emit a clause shorter than this many characters, even at a
    /// terminator. Prevents "हाँ।" becoming its own synthesis call.
    pub min_chars: usize,
    /// Same, but for the **first** clause of a reply only. Deliberately much
    /// smaller — see the note below.
    pub first_clause_min_chars: usize,
    /// Hard cap on the first clause, forcing an early break even mid-sentence.
    pub first_clause_max_chars: usize,
    /// Above this length, accept a soft break (comma) as a boundary.
    pub soft_break_after: usize,
    /// Above this length, emit at the next whitespace regardless. Guards
    /// against a model that emits no punctuation at all.
    pub hard_max_chars: usize,
}

impl Default for ClauseConfig {
    fn default() -> Self {
        // The first clause is treated completely differently from the rest, and
        // this is the single highest-leverage constant in the pipeline.
        //
        // Kokoro is not a streaming vocoder: it synthesises a whole clause in
        // one forward pass, so `tts_first_chunk` is the *full* synthesis time of
        // clause #1. Measured on this machine (P1, CPU, fp16 ONNX) Kokoro runs
        // at RTF ~0.38, i.e. synthesising S seconds of speech costs ~0.38*S
        // seconds of wall clock. So:
        //
        //     first clause of 4.0 s audio  ->  ~1520 ms before any sound
        //     first clause of 0.8 s audio  ->  ~ 300 ms before any sound
        //
        // The whole 480 ms voice-to-voice budget lives or dies on that choice.
        // Every clause after the first is synthesised *while the previous one is
        // playing*, so they are free as long as RTF < 1 — which is why they get
        // the larger, prosody-friendly limits.
        //
        // Net: cut clause #1 as short as is still natural, then relax.
        Self {
            min_chars: 12,
            first_clause_min_chars: 4,
            first_clause_max_chars: 32,
            soft_break_after: 60,
            hard_max_chars: 140,
        }
    }
}

impl ClauseConfig {
    /// Config with the first-clause optimisation disabled, for the ablation
    /// row that isolates how much it is actually worth.
    pub fn without_short_first_clause() -> Self {
        let d = Self::default();
        Self {
            first_clause_min_chars: d.min_chars,
            first_clause_max_chars: d.hard_max_chars,
            ..d
        }
    }

    /// Config that waits for the entire reply before synthesising: the
    /// non-streaming baseline from §7.
    pub fn whole_reply_baseline() -> Self {
        Self {
            min_chars: usize::MAX,
            first_clause_min_chars: usize::MAX,
            first_clause_max_chars: usize::MAX,
            soft_break_after: usize::MAX,
            hard_max_chars: usize::MAX,
        }
    }
}

/// Accumulates streamed token text and yields clauses as they complete.
#[derive(Debug)]
pub struct ClauseSplitter {
    cfg: ClauseConfig,
    pending: String,
    emitted: usize,
}

impl ClauseSplitter {
    pub fn new(cfg: ClauseConfig) -> Self {
        Self { cfg, pending: String::new(), emitted: 0 }
    }

    /// Feed a token's text. Returns every clause that became complete.
    ///
    /// Returns a `Vec` because a single token can complete more than one clause
    /// when a model emits e.g. `"। हाँ।"` in one piece.
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        self.pending.push_str(chunk);
        let mut out = Vec::new();
        while let Some(clause) = self.try_split() {
            out.push(clause);
        }
        out
    }

    /// Flush whatever is left when the stream ends. The tail of a reply is a
    /// clause even if the model never emitted final punctuation.
    pub fn finish(&mut self) -> Option<String> {
        let rest = self.pending.trim().to_string();
        self.pending.clear();
        if rest.is_empty() {
            None
        } else {
            self.emitted += 1;
            Some(rest)
        }
    }

    pub fn clauses_emitted(&self) -> usize { self.emitted }

    fn try_split(&mut self) -> Option<String> {
        let s = &self.pending;
        if s.trim().is_empty() {
            return None;
        }

        // The first clause of a reply gets aggressive limits; everything after
        // it is synthesised under the cover of the previous clause's playback.
        let is_first = self.emitted == 0;
        let (min_chars, max_chars) = if is_first {
            (self.cfg.first_clause_min_chars, self.cfg.first_clause_max_chars)
        } else {
            (self.cfg.min_chars, self.cfg.hard_max_chars)
        };

        // Work in char indices, then convert once to a byte index. Slicing a
        // Rust String by a byte offset that lands mid-codepoint panics, and
        // Devanagari is 3 bytes per char — so char/byte confusion here is a
        // crash, not a cosmetic bug.
        let chars: Vec<(usize, char)> = s.char_indices().collect();
        let n = chars.len();

        let mut cut: Option<usize> = None; // index into `chars`, inclusive

        for (i, (_, c)) in chars.iter().enumerate() {
            let len_so_far = i + 1;
            if TERMINATORS.contains(c) {
                // '.' is ambiguous: it ends a sentence, but it also sits inside
                // "36.6" and "Dr.". Deciding needs the *next* character.
                //
                // In a streaming splitter that lookahead may not have arrived
                // yet — when '.' is the final character in the buffer we simply
                // do not know which case we are in. Guessing "sentence end"
                // splits "36.6" into "36." + "6" (this is exactly what the
                // decimal test caught); guessing "not a sentence end" would
                // stall a reply that genuinely ends in '.'.
                //
                // So: defer. Leave the '.' pending and re-decide when the next
                // token arrives; `finish()` flushes it if the stream ends there.
                //
                // Danda/?/! need none of this — they are unambiguous terminators
                // in Hindi, so they still split instantly and the common case
                // pays no extra latency at all.
                if *c == '.' {
                    match chars.get(i + 1) {
                        None => continue,                       // undecidable yet
                        Some((_, nc)) if !nc.is_whitespace() => continue, // decimal
                        Some(_) => {}                            // real sentence end
                    }
                }
                if len_so_far >= min_chars {
                    cut = Some(i);
                    break;
                }
            } else if SOFT_BREAKS.contains(c)
                && len_so_far >= self.cfg.soft_break_after.min(max_chars)
            {
                cut = Some(i);
                break;
            }
        }

        // No punctuation and the buffer has run long: break at the last
        // whitespace so we never split inside a word.
        if cut.is_none() && n >= max_chars {
            cut = chars
                .iter()
                .enumerate()
                .rev()
                .find(|(_, (_, c))| c.is_whitespace())
                .map(|(i, _)| i);
        }

        let cut = cut?;
        // Byte offset just past the cut char.
        let end_byte = chars
            .get(cut + 1)
            .map(|(b, _)| *b)
            .unwrap_or_else(|| self.pending.len());

        let clause = self.pending[..end_byte].trim().to_string();
        self.pending.replace_range(..end_byte, "");
        if clause.is_empty() {
            return None;
        }
        self.emitted += 1;
        Some(clause)
    }
}

/// Strip text a TTS engine cannot speak.
///
/// Measured in the P1 bake-off: Qwen3.5-2B emitted emoji in a large share of
/// Hindi replies and markdown in some, despite an explicit system-prompt
/// instruction not to. Feeding `**` to Kokoro produces either silence or a
/// spoken "asterisk"; feeding an emoji produces an unpronounceable-token stall.
/// The LoRA in P4 reduces the rate at the source, but a deterministic guard
/// still belongs in the hot path — a generative fix is a probability, not a
/// guarantee.
pub fn sanitize_for_tts(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for c in s.chars() {
        let drop = matches!(c,
            '*' | '#' | '`' | '_' | '~' | '|' | '<' | '>' | '[' | ']' | '{' | '}')
            || is_emoji(c);
        let c = if drop { ' ' } else { c };
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn is_emoji(c: char) -> bool {
    let u = c as u32;
    (0x1F300..=0x1FAFF).contains(&u)   // pictographs, emoticons, symbols
        || (0x2600..=0x27BF).contains(&u) // misc symbols + dingbats
        || (0x1F1E6..=0x1F1FF).contains(&u) // regional indicators (flags)
        || (0xFE00..=0xFE0F).contains(&u)   // variation selectors
        || u == 0x200D                       // zero-width joiner
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_all(text: &str, cfg: ClauseConfig) -> Vec<String> {
        // Feed one character at a time to prove the splitter is genuinely
        // incremental and does not depend on chunk boundaries.
        let mut sp = ClauseSplitter::new(cfg);
        let mut out = Vec::new();
        for c in text.chars() {
            out.extend(sp.push(&c.to_string()));
        }
        out.extend(sp.finish());
        out
    }

    #[test]
    fn splits_hindi_on_danda() {
        let out = split_all("मैं ठीक हूँ। आप कैसे हैं। धन्यवाद।", ClauseConfig::default());
        assert_eq!(out, vec!["मैं ठीक हूँ।", "आप कैसे हैं।", "धन्यवाद।"]);
    }

    #[test]
    fn danda_is_required_english_splitter_would_never_fire() {
        // The regression this module exists to prevent: Hindi text containing
        // no Latin '.' at all must still split.
        let text = "आज मौसम अच्छा है। बाहर जाना ठीक रहेगा।";
        assert!(!text.contains('.'), "test premise: no Latin full stop present");
        let out = split_all(text, ClauseConfig::default());
        assert_eq!(out.len(), 2, "must split on danda, got {out:?}");
    }

    #[test]
    fn first_clause_is_available_long_before_the_reply_ends() {
        // The entire point: the first clause must be emitted from a prefix.
        let mut sp = ClauseSplitter::new(ClauseConfig::default());
        let first = sp.push("दिल्ली भारत की राजधानी है। ");
        assert_eq!(first.len(), 1, "first clause should be ready immediately");
        assert_eq!(first[0], "दिल्ली भारत की राजधानी है।");
        assert_eq!(sp.push("यह एक बड़ा शहर है।").len(), 1);
    }

    #[test]
    fn first_clause_is_allowed_to_be_very_short() {
        // This is the latency optimisation, asserted directly: a 4-char opener
        // becomes its own synthesis call so audio starts ~300 ms sooner. It
        // would be wrong for a *later* clause (see the next test) but is exactly
        // right for the first.
        let out = split_all("हाँ। बिल्कुल सही कहा आपने।", ClauseConfig::default());
        assert!(out.len() >= 2, "first clause should split early: {out:?}");
        assert_eq!(out[0], "हाँ।");
        assert!(out[0].chars().count() <= ClauseConfig::default().first_clause_max_chars);
    }

    #[test]
    fn later_clauses_hold_back_short_fragments_for_prosody() {
        // Once audio is already playing, latency no longer binds, so short
        // fragments merge instead of producing choppy one-word utterances.
        let mut sp = ClauseSplitter::new(ClauseConfig::default());
        let _ = sp.push("शुरुआत यहाँ से। ");           // consumes the first-clause allowance
        assert_eq!(sp.clauses_emitted(), 1);
        let out = sp.push("हाँ। ");                      // 4 chars, now below min_chars
        assert!(out.is_empty(), "short later fragment must be held: {out:?}");
        let out = sp.push("बिल्कुल सही कहा आपने।");
        assert_eq!(out.len(), 1, "it should merge with the next text");
        assert!(out[0].starts_with("हाँ।"));
    }

    #[test]
    fn disabling_the_first_clause_optimisation_delays_the_first_emit() {
        // The ablation row's premise, asserted: with the optimisation off, the
        // same prefix yields a longer first clause (=> more TTS work => later
        // audio). This is what makes the ablation delta meaningful.
        let text = "हाँ। बिल्कुल सही कहा आपने।";
        let on = split_all(text, ClauseConfig::default());
        let off = split_all(text, ClauseConfig::without_short_first_clause());
        assert!(
            on[0].chars().count() < off[0].chars().count(),
            "optimisation must shorten the first clause: on={:?} off={:?}", on[0], off[0]
        );
    }

    #[test]
    fn whole_reply_baseline_emits_nothing_until_finish() {
        // The §7 non-streaming baseline: TTS may not start until the LLM is done.
        let mut sp = ClauseSplitter::new(ClauseConfig::whole_reply_baseline());
        assert!(sp.push("पहला वाक्य। दूसरा वाक्य। तीसरा वाक्य।").is_empty(),
                "baseline must not emit mid-stream");
        let tail = sp.finish().unwrap();
        assert!(tail.contains("तीसरा"), "everything arrives at once: {tail}");
    }

    #[test]
    fn decimal_points_do_not_split() {
        let cfg = ClauseConfig::default();
        let out = split_all("तापमान 36.6 डिग्री है। ठीक है।", cfg);
        assert_eq!(out.len(), 2, "3.5-style decimals must not break a clause: {out:?}");
        assert!(out[0].contains("36.6"), "the decimal must stay intact: {out:?}");
    }

    #[test]
    fn trailing_dot_is_deferred_not_guessed() {
        // Streaming-specific: with '.' as the last character we cannot yet tell
        // a decimal from a sentence end, so nothing may be emitted.
        let mut sp = ClauseSplitter::new(ClauseConfig::default());
        assert!(sp.push("कीमत है 36.").is_empty(), "must not split on an undecided '.'");
        assert!(sp.push("6 रुपये").is_empty(), "it was a decimal after all");
        assert_eq!(sp.finish().unwrap(), "कीमत है 36.6 रुपये");
    }

    #[test]
    fn danda_splits_immediately_without_waiting_for_lookahead() {
        // The latency-sensitive path: Hindi's own terminator must not pay the
        // deferral cost that '.' does.
        let mut sp = ClauseSplitter::new(ClauseConfig::default());
        let out = sp.push("ठीक है।");
        assert_eq!(out, vec!["ठीक है।"], "danda must fire on arrival, not one token later");
    }

    #[test]
    fn reply_ending_in_a_dot_still_flushes() {
        let mut sp = ClauseSplitter::new(ClauseConfig::default());
        let _ = sp.push("यह ठीक है.");
        assert_eq!(sp.finish().unwrap(), "यह ठीक है.", "deferral must not swallow the tail");
    }

    #[test]
    fn hinglish_latin_punctuation_splits_too() {
        let out = split_all("Traffic बहुत था, इसलिए late हो गया. अब ठीक है!",
                            ClauseConfig::default());
        assert_eq!(out.len(), 2, "{out:?}");
    }

    #[test]
    fn unpunctuated_run_on_is_broken_at_hard_max() {
        let cfg = ClauseConfig { hard_max_chars: 40, ..Default::default() };
        let text = "यह एक बहुत लंबा वाक्य है जिसमें कोई विराम चिह्न नहीं है और यह चलता रहता है";
        let out = split_all(text, cfg);
        assert!(out.len() >= 2, "must not buffer forever without punctuation: {out:?}");
        // Never split inside a word.
        for c in &out {
            assert!(!c.is_empty());
        }
        assert_eq!(out.join(" ").split_whitespace().collect::<Vec<_>>(),
                   text.split_whitespace().collect::<Vec<_>>(),
                   "no characters may be lost or duplicated");
    }

    #[test]
    fn no_text_is_lost_across_arbitrary_chunk_boundaries() {
        let text = "पहला वाक्य यहाँ है। दूसरा वाक्य थोड़ा लंबा है, और यह भी। तीसरा";
        for chunk in [1usize, 2, 3, 5, 7, 11] {
            let chars: Vec<char> = text.chars().collect();
            let mut sp = ClauseSplitter::new(ClauseConfig::default());
            let mut out = Vec::new();
            for piece in chars.chunks(chunk) {
                out.extend(sp.push(&piece.iter().collect::<String>()));
            }
            out.extend(sp.finish());
            let joined: String = out.join(" ");
            assert_eq!(
                joined.split_whitespace().collect::<Vec<_>>(),
                text.split_whitespace().collect::<Vec<_>>(),
                "chunk size {chunk} lost or duplicated text"
            );
        }
    }

    #[test]
    fn sanitize_removes_emoji_and_markdown_but_keeps_devanagari() {
        let s = sanitize_for_tts("**नमस्ते** 😊 आप कैसे हैं? 🇮🇳");
        assert_eq!(s, "नमस्ते आप कैसे हैं?");
        assert!(!s.contains('*'));
        assert!(s.contains("नमस्ते"), "Devanagari must survive sanitisation");
    }

    #[test]
    fn sanitize_preserves_hinglish_latin_words() {
        let s = sanitize_for_tts("मेरा phone slow है 😅");
        assert_eq!(s, "मेरा phone slow है");
    }

    #[test]
    fn splitter_never_panics_on_multibyte_boundaries() {
        // Devanagari is 3 bytes/char; a byte-index slip panics. Fuzz a bit.
        let samples = ["।", "क।", "अआइईउऊ।", "😊।", "क, ख; ग: घ।", "...", "।।।"];
        for s in samples {
            for chunk in 1..=4 {
                let chars: Vec<char> = s.chars().collect();
                let mut sp = ClauseSplitter::new(ClauseConfig::default());
                for piece in chars.chunks(chunk) {
                    let _ = sp.push(&piece.iter().collect::<String>());
                }
                let _ = sp.finish();
            }
        }
    }
}
