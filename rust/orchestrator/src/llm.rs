//! Streaming LLM client, and the cancellation that makes barge-in real.
//!
//! Speaks the OpenAI streaming chat protocol, which both llama.cpp's
//! `llama-server` (Mode B, CPU) and vLLM (Mode A, GPU) implement. One client
//! therefore covers both modes and the ablation rows only change the URL and
//! the flags, never the orchestrator.
//!
//! # Cancellation is the point, not a nicety
//!
//! G4 requires that on barge-in the generation is **actually cancelled**, not
//! merely muted client-side. Muting is easy and worthless: the server keeps
//! decoding, keeps the KV slot busy, and the next turn queues behind work
//! nobody will ever hear. Here, barge-in drops the response body, which closes
//! the HTTP connection, which is the signal both llama.cpp and vLLM use to abort
//! the in-flight sequence. `bench/` then verifies server-side that the slot was
//! released rather than trusting the client's word for it.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// The assistant persona.
///
/// Kept short *because of* the P1 measurement: prefill runs at ~40 tok/s on CPU
/// and this text is re-encoded on every turn unless the server's prefix cache
/// holds it. Every token here is paid for repeatedly, so it earns its place.
pub const SYSTEM_HI: &str = concat!(
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, ",
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या ",
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। ",
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(c: impl Into<String>) -> Self { Self { role: "system".into(), content: c.into() } }
    pub fn user(c: impl Into<String>) -> Self { Self { role: "user".into(), content: c.into() } }
    pub fn assistant(c: impl Into<String>) -> Self { Self { role: "assistant".into(), content: c.into() } }
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub url: String,
    /// The served model name sent in every request. llama.cpp ignores this
    /// field entirely; vLLM **validates** it and returns a bare 404 when it
    /// does not name a served model or LoRA module. A hardcoded "local" here
    /// cost a GPU rental: vLLM came up healthy with the adapter loaded and
    /// every request 404'd. Mode A passes the LoRA module name (e.g. "hindi").
    pub model: String,
    pub max_tokens: u32,
    pub temperature: f32,
    /// Reuse the server's KV cache for the shared prompt prefix.
    ///
    /// Measured on this project's own CPU server: **4.34× lower TTFT**
    /// (3702.7 ms -> 852.6 ms p50, 2850 ms saved per turn). The system prompt is
    /// byte-identical every turn, so without this the server re-encodes ~120
    /// tokens of Hindi on each one.
    pub cache_prompt: bool,
    /// `cache_prompt` is a llama.cpp-ism. vLLM does prefix caching server-side
    /// (a launch flag, on by default in v1) and per-request fields it does not
    /// know are a liability, so Mode A omits the field from the wire entirely
    /// rather than sending a foreign knob and hoping it is ignored.
    pub omit_cache_prompt_field: bool,
    /// Qwen3.5 defaults to a reasoning mode that emits a `reasoning_content`
    /// block *before* any speakable token. In a voice loop that is fatal: the
    /// user hears silence for hundreds of tokens. Always false here.
    pub enable_thinking: bool,
    pub request_timeout: Duration,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8080/v1/chat/completions".into(),
            model: "local".into(),
            max_tokens: 96,
            temperature: 0.7,
            cache_prompt: true,
            omit_cache_prompt_field: false,
            enable_thinking: false,
            request_timeout: Duration::from_secs(60),
        }
    }
}

/// Events emitted while a reply streams.
#[derive(Debug, Clone, PartialEq)]
pub enum LlmEvent {
    /// A chunk of speakable text.
    Token(String),
    /// The stream ended normally.
    Done { text: String, n_tokens: usize },
    /// Cancelled by barge-in.
    Cancelled { partial: String, n_tokens: usize },
    Error(String),
}

// --- wire types ------------------------------------------------------------

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    max_tokens: u32,
    temperature: f32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<TemplateKwargs>,
}

#[derive(Serialize)]
struct TemplateKwargs { enable_thinking: bool }

#[derive(Deserialize)]
struct StreamChunk { choices: Vec<StreamChoice> }

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Delta,
}

#[derive(Deserialize, Default)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    /// Present when the model is in reasoning mode. Deliberately captured and
    /// then **discarded**: it is not speakable, and crediting it as a token
    /// would make time-to-first-token measure something the user never hears.
    #[serde(default, rename = "reasoning_content")]
    _reasoning: Option<String>,
}

pub struct LlmClient {
    http: reqwest::Client,
    cfg: LlmConfig,
}

impl LlmClient {
    pub fn new(cfg: LlmConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(cfg.request_timeout)
            // Keep the connection warm between turns; a fresh TCP+TLS handshake
            // on every turn would be pure added latency against a local server.
            .pool_idle_timeout(Duration::from_secs(120))
            .build()
            .context("building HTTP client")?;
        Ok(Self { http, cfg })
    }

    pub fn config(&self) -> &LlmConfig { &self.cfg }

    /// Stream a completion, forwarding tokens to `tx` until done or cancelled.
    ///
    /// Returns the time to first *speakable* token. Reasoning deltas and
    /// role-only frames are explicitly not counted: TTFT has to mean "when the
    /// user could first have heard something".
    pub async fn stream(
        &self,
        messages: &[ChatMessage],
        tx: mpsc::Sender<LlmEvent>,
        cancel: CancellationToken,
    ) -> Result<Option<Duration>> {
        let body = ChatRequest {
            model: &self.cfg.model,
            messages,
            max_tokens: self.cfg.max_tokens,
            temperature: self.cfg.temperature,
            stream: true,
            cache_prompt: (!self.cfg.omit_cache_prompt_field)
                .then_some(self.cfg.cache_prompt),
            chat_template_kwargs: (!self.cfg.enable_thinking)
                .then_some(TemplateKwargs { enable_thinking: false }),
        };

        let t0 = Instant::now();
        let resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                let _ = tx.send(LlmEvent::Cancelled { partial: String::new(), n_tokens: 0 }).await;
                return Ok(None);
            }
            r = self.http.post(&self.cfg.url).json(&body).send() => {
                r.context("POSTing to the LLM server")?
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let msg = resp.text().await.unwrap_or_default();
            let e = format!("LLM server returned {status}: {}", msg.chars().take(200).collect::<String>());
            let _ = tx.send(LlmEvent::Error(e.clone())).await;
            anyhow::bail!(e);
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut text = String::new();
        let mut n_tokens = 0usize;
        let mut ttft: Option<Duration> = None;

        loop {
            let chunk = tokio::select! {
                biased;
                // `biased` matters: on barge-in we must take the cancel branch
                // even when bytes are already available, otherwise a fast
                // server can keep the select busy and delay the abort.
                _ = cancel.cancelled() => {
                    // Dropping `stream` (and with it the response body) closes
                    // the connection, which is what actually aborts generation
                    // server-side. This is the difference between G4 passing
                    // and merely muting the speaker.
                    drop(stream);
                    let _ = tx.send(LlmEvent::Cancelled { partial: text.clone(), n_tokens }).await;
                    return Ok(ttft);
                }
                c = stream.next() => match c {
                    Some(Ok(c)) => c,
                    Some(Err(e)) => {
                        let _ = tx.send(LlmEvent::Error(e.to_string())).await;
                        anyhow::bail!("stream error: {e}");
                    }
                    None => break,
                }
            };

            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line: String = buf.drain(..=nl).collect();
                let line = line.trim();
                let Some(payload) = line.strip_prefix("data: ") else { continue };
                if payload == "[DONE]" {
                    let _ = tx.send(LlmEvent::Done { text: text.clone(), n_tokens }).await;
                    return Ok(ttft);
                }
                let Ok(parsed) = serde_json::from_str::<StreamChunk>(payload) else { continue };
                let Some(content) = parsed.choices.first().and_then(|c| c.delta.content.clone())
                else { continue };
                if content.is_empty() { continue; }

                if ttft.is_none() {
                    ttft = Some(t0.elapsed());
                }
                n_tokens += 1;
                text.push_str(&content);
                if tx.send(LlmEvent::Token(content)).await.is_err() {
                    // Receiver gone: nobody is listening, so stop decoding.
                    return Ok(ttft);
                }
            }
        }

        let _ = tx.send(LlmEvent::Done { text: text.clone(), n_tokens }).await;
        Ok(ttft)
    }
}

/// Bounded conversation memory.
///
/// G1 requires multi-turn context to be retained across >= 10 turns, but an
/// unbounded history is a latency bug: prompt tokens grow every turn and prefill
/// is linear in them, so turn 20 would be measurably slower than turn 2 and the
/// latency distribution would drift over a session. Keeping the last `max_turns`
/// exchanges bounds prefill cost, and keeping the system prompt pinned at the
/// front keeps the cacheable prefix stable.
#[derive(Debug, Clone)]
pub struct Conversation {
    system: String,
    turns: Vec<(String, String)>,
    max_turns: usize,
}

impl Conversation {
    pub fn new(system: impl Into<String>, max_turns: usize) -> Self {
        Self { system: system.into(), turns: Vec::new(), max_turns }
    }

    pub fn push_turn(&mut self, user: impl Into<String>, assistant: impl Into<String>) {
        self.turns.push((user.into(), assistant.into()));
        if self.turns.len() > self.max_turns {
            let excess = self.turns.len() - self.max_turns;
            self.turns.drain(..excess);
        }
    }

    /// Build the message list for a new user turn.
    pub fn messages_for(&self, user: &str) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(self.turns.len() * 2 + 2);
        out.push(ChatMessage::system(&self.system));
        for (u, a) in &self.turns {
            out.push(ChatMessage::user(u));
            out.push(ChatMessage::assistant(a));
        }
        out.push(ChatMessage::user(user));
        out
    }

    pub fn len(&self) -> usize { self.turns.len() }
    pub fn is_empty(&self) -> bool { self.turns.is_empty() }
    pub fn clear(&mut self) { self.turns.clear(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_keeps_system_first_so_the_prefix_stays_cacheable() {
        let mut c = Conversation::new("SYS", 3);
        c.push_turn("u1", "a1");
        let m = c.messages_for("u2");
        assert_eq!(m[0].role, "system");
        assert_eq!(m[0].content, "SYS");
        // The server's prefix cache only helps if the first tokens never move.
        let m2 = c.messages_for("different");
        assert_eq!(m[0], m2[0]);
    }

    #[test]
    fn conversation_is_bounded_so_prefill_cost_does_not_drift() {
        let mut c = Conversation::new("SYS", 3);
        for i in 0..10 {
            c.push_turn(format!("u{i}"), format!("a{i}"));
        }
        assert_eq!(c.len(), 3, "history must be capped");
        let m = c.messages_for("now");
        // system + 3 exchanges (6) + current user = 8
        assert_eq!(m.len(), 8);
        assert_eq!(m[1].content, "u7", "must keep the most recent turns");
    }

    #[test]
    fn multi_turn_context_is_actually_present() {
        // G1 requires retained context; assert it reaches the wire.
        let mut c = Conversation::new(SYSTEM_HI, 8);
        c.push_turn("मेरा नाम राहुल है।", "नमस्ते राहुल!");
        let m = c.messages_for("मेरा नाम क्या है?");
        assert!(m.iter().any(|x| x.content.contains("राहुल")),
                "earlier turn must be visible to the model");
        assert_eq!(m.last().unwrap().role, "user");
    }

    #[test]
    fn request_serialises_with_thinking_disabled() {
        let msgs = vec![ChatMessage::user("नमस्ते")];
        let body = ChatRequest {
            model: "local", messages: &msgs, max_tokens: 96, temperature: 0.7,
            stream: true, cache_prompt: Some(true),
            chat_template_kwargs: Some(TemplateKwargs { enable_thinking: false }),
        };
        let j = serde_json::to_value(&body).unwrap();
        assert_eq!(j["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(j["cache_prompt"], true);
        assert_eq!(j["stream"], true);
    }

    #[test]
    fn vllm_dialect_omits_the_llamacpp_only_field_entirely() {
        // vLLM must not receive `cache_prompt` at all — prefix caching is a
        // server launch flag there, and sending a foreign field relies on the
        // server ignoring it.
        let msgs = vec![ChatMessage::user("नमस्ते")];
        let body = ChatRequest {
            model: "hindi", messages: &msgs, max_tokens: 96, temperature: 0.7,
            stream: true, cache_prompt: None, chat_template_kwargs: None,
        };
        let j = serde_json::to_value(&body).unwrap();
        assert!(j.get("cache_prompt").is_none(),
                "the field must be absent from the wire, not null");
    }

    #[test]
    fn model_name_reaches_the_wire_because_vllm_validates_it() {
        // Regression guard for the bug that killed rental #9: llama.cpp
        // ignores `model`, vLLM 404s on it. The configured name — not a
        // hardcoded literal — must be what serialises.
        let msgs = vec![ChatMessage::user("नमस्ते")];
        let cfg = LlmConfig { model: "hindi".into(), ..Default::default() };
        let body = ChatRequest {
            model: &cfg.model, messages: &msgs, max_tokens: 96, temperature: 0.7,
            stream: true, cache_prompt: Some(true), chat_template_kwargs: None,
        };
        let j = serde_json::to_value(&body).unwrap();
        assert_eq!(j["model"], "hindi");
        assert_eq!(LlmConfig::default().model, "local",
                   "default must stay 'local' for llama.cpp compatibility");
    }

    #[test]
    fn reasoning_deltas_are_parsed_but_never_counted_as_content() {
        // A reasoning frame must not start the TTFT clock.
        let payload = r#"{"choices":[{"delta":{"reasoning_content":"thinking..."}}]}"#;
        let parsed: StreamChunk = serde_json::from_str(payload).unwrap();
        assert!(parsed.choices[0].delta.content.is_none(),
                "reasoning must not surface as speakable content");

        let payload2 = r#"{"choices":[{"delta":{"content":"नमस्ते"}}]}"#;
        let parsed2: StreamChunk = serde_json::from_str(payload2).unwrap();
        assert_eq!(parsed2.choices[0].delta.content.as_deref(), Some("नमस्ते"));
    }

    #[test]
    fn role_only_and_empty_frames_are_ignored() {
        for payload in [r#"{"choices":[{"delta":{"role":"assistant"}}]}"#,
                        r#"{"choices":[{"delta":{"content":""}}]}"#,
                        r#"{"choices":[]}"#] {
            let parsed: StreamChunk = serde_json::from_str(payload).unwrap();
            let content = parsed.choices.first().and_then(|c| c.delta.content.clone());
            assert!(content.is_none() || content.as_deref() == Some(""),
                    "frame {payload} must not count as a token");
        }
    }
}
