//! Realtime audio orchestrator for a conversational Hindi voice assistant.
//!
//! This crate owns everything on the realtime path: microphone capture, voice
//! activity detection and endpointing, barge-in, the streaming glue to ASR /
//! LLM / TTS, and playback. It is the process that G1, G3, G4 and G10 are
//! measured on.
//!
//! # Why Rust for this specific job
//!
//! The audio callbacks are hard-realtime: `cpal` invokes them from a
//! high-priority thread with a deadline of a few milliseconds, and any
//! allocation, lock, or GC pause inside them is an audible dropout. Rust gives
//! us a callback that provably does not allocate (data crosses into async land
//! through preallocated lock-free ring buffers) while still letting the rest of
//! the pipeline be ordinary async code.
//!
//! It also matters for [`crate::metrics`]: the stop timestamp for
//! `voice_to_voice_ms` has to be taken *inside* the output callback, at the
//! last instant this process controls the samples. Taking it anywhere else
//! would be measuring something easier than what the brief defines.
//!
//! # Module map
//!
//! * [`metrics`] — the §7 measurement contract: what is timed, from where to
//!   where, and which turns are allowed into a percentile.
//! * [`clause`] — incremental clause splitting, so TTS can start on the first
//!   few words instead of the finished reply.

pub mod asr;
pub mod audio;
pub mod bargein;
pub mod clause;
pub mod live;
pub mod llm;
pub mod metrics;
pub mod pipeline;
pub mod tts;
pub mod vad;

/// Sample rate every model in this pipeline expects on its input.
///
/// Silero VAD and the ASR frontend are both trained at 16 kHz. Audio devices
/// rarely offer exactly this (the built-in mic on the build machine runs at
/// 48 kHz, the AirPods at 24 kHz), so capture always resamples to this rate
/// before anything else touches the samples.
pub const MODEL_SAMPLE_RATE: u32 = 16_000;

/// Sample rate Kokoro emits.
pub const TTS_SAMPLE_RATE: u32 = 24_000;

/// Frame size Silero VAD v5 requires at 16 kHz: exactly 512 samples (32 ms).
/// The model has a fixed-size input and silently misbehaves on other lengths.
pub const VAD_FRAME_SAMPLES: usize = 512;
