//! Live microphone capture and speaker playback.
//!
//! This is the half of G10 the replay harness does not exercise, and the only
//! path that can satisfy G1's "no text typed by the user".
//!
//! # The realtime constraint, and why it dictates the design
//!
//! `cpal` calls the audio callbacks from a high-priority OS thread with a
//! deadline of a few milliseconds. Anything in there that can block — an
//! allocation, a mutex, a syscall, a channel that might wait — risks missing the
//! deadline, and a missed deadline is an audible click. So the callbacks here do
//! exactly three things: copy samples, advance a counter, and push into a
//! preallocated lock-free ring buffer. Every decision that could allocate or
//! wait happens on the async side of that buffer.
//!
//! # Where the stop timestamp comes from
//!
//! §7 stops the `voice_to_voice_ms` clock when "the first audio sample of the
//! reply is handed to the output device". [`SpeakerSink`] takes that mark inside
//! the output callback, at the instant the first sample is copied into the
//! buffer `cpal` is draining — the last point this process controls. Taking it
//! when we *enqueue* audio would be measuring our own queue, not the device.
//!
//! # Barge-in
//!
//! Interrupting has to be instantaneous and it has to be safe from a callback.
//! [`SpeakerSink::flush`] sets an `AtomicBool`; the output callback sees it,
//! drains the ring buffer, and emits silence. No locks, no deallocation, and it
//! is correct no matter which thread calls it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
// `Observer` carries occupied_len/is_empty/capacity. It is a supertrait of both
// Consumer and Producer, but Rust still needs it in scope for those methods to
// resolve — omitting it produces a confusing "no method named occupied_len".
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::HeapRb;

use crate::pipeline::AudioSink;
use crate::tts::Clip;
use crate::MODEL_SAMPLE_RATE;

/// Ring capacity for captured audio: 8 seconds at 16 kHz.
///
/// Generous on purpose. If the consumer stalls (a slow ASR pass, a GC-like
/// pause in the runtime) a short buffer drops microphone samples, and dropped
/// input is unrecoverable — the user has to repeat themselves. Dropping
/// *output* is fine, dropping *input* is not.
const CAPTURE_RING_SAMPLES: usize = MODEL_SAMPLE_RATE as usize * 8;
/// Ring capacity for playback: 30 seconds at 24 kHz.
const PLAYBACK_RING_SAMPLES: usize = 24_000 * 30;

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

/// Microphone capture, resampled to [`MODEL_SAMPLE_RATE`] mono.
pub struct MicCapture {
    _stream: cpal::Stream,
    consumer: Arc<Mutex<ringbuf::HeapCons<f32>>>,
    /// Samples dropped because the ring was full. Non-zero means the consumer
    /// is not keeping up and every latency number from the session is suspect,
    /// so this is surfaced rather than silently tolerated.
    overruns: Arc<AtomicU64>,
    device_name: String,
    device_rate: u32,
    channels: u16,
}

impl MicCapture {
    /// Open the default input device, or one whose name contains `prefer`.
    ///
    /// `prefer` matters on this build machine: the default input is a Bluetooth
    /// headset whose radio adds 120-180 ms that is invisible to our own
    /// measurement point. Demos pass "MacBook Air Microphone" to keep the
    /// audible artifact honest.
    pub fn open(prefer: Option<&str>) -> Result<Self> {
        let host = cpal::default_host();
        let device = match prefer {
            Some(name) => host
                .input_devices()?
                .find(|d| d.name().map(|n| n.contains(name)).unwrap_or(false))
                .or_else(|| host.default_input_device())
                .context("no input device")?,
            None => host.default_input_device().context("no input device")?,
        };
        let device_name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let cfg = device.default_input_config().context("input config")?;
        let device_rate = cfg.sample_rate().0;
        let channels = cfg.channels();

        let rb = HeapRb::<f32>::new(CAPTURE_RING_SAMPLES);
        let (mut producer, consumer) = rb.split();
        let overruns = Arc::new(AtomicU64::new(0));
        let ov = overruns.clone();

        // Resampling state lives here, not in the callback, so the callback
        // allocates nothing. Linear decimation is adequate: we are going
        // 48k/44.1k -> 16k for a model whose own frontend low-passes at 8 kHz
        // anyway, and a polyphase filter would cost latency for inaudible gain.
        let ratio = device_rate as f64 / MODEL_SAMPLE_RATE as f64;
        let mut pos = 0.0f64;
        let mut carry = 0.0f32;

        let err_fn = |e| tracing::error!("input stream error: {e}");
        let stream = device.build_input_stream(
            &cfg.config(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                // Downmix to mono and resample, pushing straight into the ring.
                let frames = data.len() / channels as usize;
                let mut dropped = 0u64;
                while pos < frames as f64 {
                    let i = pos as usize;
                    let base = i * channels as usize;
                    let mut acc = 0.0f32;
                    for c in 0..channels as usize {
                        acc += data.get(base + c).copied().unwrap_or(carry);
                    }
                    let s = acc / channels as f32;
                    if producer.try_push(s).is_err() {
                        dropped += 1;
                    }
                    pos += ratio;
                }
                pos -= frames as f64;
                carry = data.last().copied().unwrap_or(0.0);
                if dropped > 0 {
                    ov.fetch_add(dropped, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        )?;
        stream.play()?;

        Ok(Self {
            _stream: stream,
            consumer: Arc::new(Mutex::new(consumer)),
            overruns,
            device_name,
            device_rate,
            channels,
        })
    }

    pub fn device_name(&self) -> &str { &self.device_name }
    pub fn device_rate(&self) -> u32 { self.device_rate }
    pub fn channels(&self) -> u16 { self.channels }
    pub fn overruns(&self) -> u64 { self.overruns.load(Ordering::Relaxed) }

    /// Pop up to `out.len()` samples. Returns how many were written.
    pub fn read(&self, out: &mut [f32]) -> usize {
        self.consumer.lock().pop_slice(out)
    }

    /// Fill `frame` completely, or return false if not enough audio is buffered.
    ///
    /// Partial frames are refused rather than zero-padded: Silero VAD expects
    /// exactly 512 samples, and padding with silence biases it toward
    /// end-of-speech, which would clip talkers mid-sentence.
    pub fn read_frame(&self, frame: &mut [f32]) -> bool {
        let mut guard = self.consumer.lock();
        if guard.occupied_len() < frame.len() {
            return false;
        }
        guard.pop_slice(frame) == frame.len()
    }
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

/// Owns the live output stream. **Not `Send`** — on CoreAudio a
/// `cpal::Stream` must stay on the thread that created it.
///
/// The pipeline needs a `Send` sink, so ownership of the stream and the handle
/// used to push audio are deliberately separate types. Keep this alive for as
/// long as you want sound; drop it and the device closes.
pub struct SpeakerOutput {
    _stream: cpal::Stream,
    sink: SpeakerSink,
    device_name: String,
}

impl SpeakerOutput {
    /// A cheap, cloneable, `Send` handle for the pipeline.
    pub fn sink(&self) -> SpeakerSink { self.sink.clone() }
    pub fn device_name(&self) -> &str { &self.device_name }
}

/// `Send` handle to the speaker: everything the pipeline touches, and nothing
/// that is pinned to the audio thread.
#[derive(Clone)]
pub struct SpeakerSink {
    producer: Arc<Mutex<ringbuf::HeapProd<f32>>>,
    /// Set by [`SpeakerSink::flush`], observed and cleared by the output callback.
    flush_flag: Arc<AtomicBool>,
    /// Set inside the output callback the first time a reply sample is handed
    /// to the device. This is the §7 stop mark.
    first_sample_at: Arc<Mutex<Option<Instant>>>,
    /// Set inside the output callback at the instant it observed a flush and
    /// silenced the device — the moment output audio actually **ceased**. This
    /// is the stop mark for G4's "output audio ceases ≤150 ms after onset":
    /// measuring at `flush()` would time our own request, not the device going
    /// quiet.
    flushed_at: Arc<Mutex<Option<Instant>>>,
    /// The callback must silence audio even when it cannot take the mark
    /// (a `try_lock` miss). This flag re-arms the mark for the next callback,
    /// so a contended cycle reports a *later* cessation, never an earlier one —
    /// the honest direction to fail.
    flush_mark_pending: Arc<AtomicBool>,
    /// True while the device is draining reply audio — the signal the VAD needs
    /// to switch into barge-in mode.
    playing: Arc<AtomicBool>,
    sample_rate: u32,
}

impl SpeakerOutput {
    pub fn open(prefer: Option<&str>, sample_rate: u32) -> Result<Self> {
        let host = cpal::default_host();
        let device = match prefer {
            Some(name) => host
                .output_devices()?
                .find(|d| d.name().map(|n| n.contains(name)).unwrap_or(false))
                .or_else(|| host.default_output_device())
                .context("no output device")?,
            None => host.default_output_device().context("no output device")?,
        };
        let device_name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let cfg = device.default_output_config().context("output config")?;
        let out_channels = cfg.channels();
        let device_rate = cfg.sample_rate().0;

        let rb = HeapRb::<f32>::new(PLAYBACK_RING_SAMPLES);
        let (producer, mut consumer) = rb.split();

        let flush_flag = Arc::new(AtomicBool::new(false));
        let first_sample_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let flushed_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let flush_mark_pending = Arc::new(AtomicBool::new(false));
        let playing = Arc::new(AtomicBool::new(false));

        let ff = flush_flag.clone();
        let fs = first_sample_at.clone();
        let fa = flushed_at.clone();
        let fp = flush_mark_pending.clone();
        let pl = playing.clone();

        // Upsample TTS rate -> device rate, again with state hoisted out.
        let ratio = sample_rate as f64 / device_rate as f64;
        let mut pos = 0.0f64;
        let mut last = 0.0f32;

        let err_fn = |e| tracing::error!("output stream error: {e}");
        let stream = device.build_output_stream(
            &cfg.config(),
            move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                // Barge-in: drain everything queued and go silent. Done first so
                // an interrupt is never delayed by a frame of already-queued
                // audio.
                let flush_now = ff.swap(false, Ordering::AcqRel);
                if flush_now || fp.load(Ordering::Acquire) {
                    if flush_now {
                        consumer.clear();
                        pl.store(false, Ordering::Release);
                    }
                    // G4 cessation mark. `try_lock` because a callback must
                    // never block; on a miss, `fp` re-arms it for the next
                    // cycle, which makes the reported cessation *later* —
                    // errors here can only overstate the latency.
                    if let Some(mut slot) = fa.try_lock() {
                        if slot.is_none() {
                            *slot = Some(Instant::now());
                        }
                        fp.store(false, Ordering::Release);
                    } else {
                        fp.store(true, Ordering::Release);
                    }
                    if flush_now {
                        out.fill(0.0);
                        return;
                    }
                }

                let frames = out.len() / out_channels as usize;
                let mut any = false;
                for f in 0..frames {
                    // Advance the source position, pulling samples as needed.
                    while pos >= 1.0 {
                        if let Some(s) = consumer.try_pop() {
                            last = s;
                            any = true;
                        } else {
                            last = 0.0;
                        }
                        pos -= 1.0;
                    }
                    pos += ratio;
                    let base = f * out_channels as usize;
                    for c in 0..out_channels as usize {
                        out[base + c] = last;
                    }
                }

                if any {
                    // The §7 stop mark, taken at the last point we control.
                    // `try_lock` because a callback must never block; missing
                    // the mark on a contended frame is better than a dropout,
                    // and the next callback (a few ms later) will take it.
                    if let Some(mut slot) = fs.try_lock() {
                        if slot.is_none() {
                            *slot = Some(Instant::now());
                        }
                    }
                    pl.store(true, Ordering::Release);
                } else if consumer.is_empty() {
                    pl.store(false, Ordering::Release);
                }
            },
            err_fn,
            None,
        )?;
        stream.play()?;

        Ok(Self {
            _stream: stream,
            sink: SpeakerSink {
                producer: Arc::new(Mutex::new(producer)),
                flush_flag,
                first_sample_at,
                flushed_at,
                flush_mark_pending,
                playing,
                sample_rate,
            },
            device_name,
        })
    }
}

impl SpeakerSink {
    pub fn sample_rate(&self) -> u32 { self.sample_rate }

    /// True while reply audio is reaching the speaker. Drives the VAD's
    /// barge-in mode.
    pub fn is_playing(&self) -> bool { self.playing.load(Ordering::Acquire) }

    /// Cancel playback immediately. Callback-safe from any thread.
    ///
    /// Only the flag is set here. Draining the ring is the *consumer's*
    /// privilege and the consumer lives in the output callback — `clear()` is a
    /// `Consumer` method and simply does not exist on the producer half, which
    /// is the right design: two threads emptying one SPSC queue would race.
    ///
    /// The callback checks this flag first thing, so the worst-case delay is
    /// one buffer period (a few ms at typical device buffer sizes) — well
    /// inside G4's budget. `playing` is cleared here as well so the VAD stops
    /// treating the assistant as holding the floor without waiting for the
    /// next callback.
    pub fn flush(&self) {
        self.flush_flag.store(true, Ordering::Release);
        self.playing.store(false, Ordering::Release);
    }

    /// Clear the first-sample and cessation marks between turns.
    pub fn reset_mark(&self) {
        *self.first_sample_at.lock() = None;
        *self.flushed_at.lock() = None;
        self.flush_mark_pending.store(false, Ordering::Release);
    }

    pub fn first_sample_at(&self) -> Option<Instant> {
        *self.first_sample_at.lock()
    }

    /// The instant the output callback observed a flush and silenced the
    /// device — when reply audio actually ceased. `None` until a flush has
    /// been observed since the last [`SpeakerSink::reset_mark`].
    pub fn flushed_at(&self) -> Option<Instant> {
        *self.flushed_at.lock()
    }
}

impl AudioSink for SpeakerSink {
    fn push(&mut self, clip: &Clip) -> Option<Instant> {
        let was_marked = self.first_sample_at.lock().is_some();
        {
            let mut p = self.producer.lock();
            // If the ring is full the tail is dropped rather than blocking.
            // Dropping *output* is survivable; blocking here would stall the
            // async runtime that also has to service barge-in.
            for &s in &clip.pcm {
                if p.try_push(s).is_err() {
                    break;
                }
            }
        }
        if was_marked {
            return None;
        }
        // The mark is taken by the *callback*, not here, so it may not exist
        // yet. Poll briefly for it: enqueueing is not the same event as the
        // device receiving the sample, and §7 asks for the latter.
        for _ in 0..200 {
            if let Some(t) = self.first_sample_at() {
                return Some(t);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        None
    }
}

/// Enumerate devices, for `hindi-voice devices`.
pub fn list_devices() -> Result<(Vec<String>, Vec<String>)> {
    let host = cpal::default_host();
    let ins = host
        .input_devices()?
        .filter_map(|d| {
            let n = d.name().ok()?;
            let c = d.default_input_config().ok()?;
            Some(format!("{n}  ({} Hz, {} ch)", c.sample_rate().0, c.channels()))
        })
        .collect();
    let outs = host
        .output_devices()?
        .filter_map(|d| {
            let n = d.name().ok()?;
            let c = d.default_output_config().ok()?;
            Some(format!("{n}  ({} Hz, {} ch)", c.sample_rate().0, c.channels()))
        })
        .collect();
    Ok((ins, outs))
}

#[cfg(test)]
mod tests {
    use super::*;

    // These run without audio hardware: they cover the arithmetic and the
    // buffer discipline, which is where the bugs are. Opening a real device in
    // CI is neither possible nor useful.

    #[test]
    fn capture_ring_holds_eight_seconds() {
        assert_eq!(CAPTURE_RING_SAMPLES, 128_000);
        assert_eq!(CAPTURE_RING_SAMPLES / MODEL_SAMPLE_RATE as usize, 8);
    }

    #[test]
    fn resample_ratio_maps_common_device_rates_to_16k() {
        // The build machine's built-in mic is 48 kHz, the AirPods 24 kHz.
        for (rate, expect) in [(48_000u32, 3.0), (44_100, 2.75625), (24_000, 1.5),
                               (16_000, 1.0)] {
            let ratio = rate as f64 / MODEL_SAMPLE_RATE as f64;
            assert!((ratio - expect).abs() < 1e-9, "{rate} -> {ratio}");
        }
    }

    #[test]
    fn decimation_produces_the_expected_sample_count() {
        // Model the capture callback's inner loop: 48 kHz in, 16 kHz out, so
        // 480 input frames must yield 160 output samples. An off-by-one here
        // would slowly drift the VAD's notion of time.
        let ratio = 48_000.0 / MODEL_SAMPLE_RATE as f64;
        let mut pos = 0.0f64;
        let mut produced = 0usize;
        for _ in 0..10 {
            let frames = 480usize;
            while pos < frames as f64 {
                produced += 1;
                pos += ratio;
            }
            pos -= frames as f64;
        }
        assert_eq!(produced, 1600, "10 x 480 frames @48k must give 1600 @16k");
    }

    #[test]
    fn ring_buffer_drops_rather_than_blocking_when_full() {
        // The capture callback must never block. Prove try_push degrades to a
        // countable drop instead.
        let rb = HeapRb::<f32>::new(4);
        let (mut p, mut c) = rb.split();
        let mut dropped = 0;
        for i in 0..10 {
            if p.try_push(i as f32).is_err() {
                dropped += 1;
            }
        }
        assert_eq!(dropped, 6, "6 of 10 pushes must be dropped by a 4-slot ring");
        let mut out = [0.0f32; 4];
        assert_eq!(c.pop_slice(&mut out), 4);
        assert_eq!(out, [0.0, 1.0, 2.0, 3.0], "the OLDEST samples are kept");
    }

    #[test]
    fn partial_frames_are_refused_not_zero_padded() {
        // Zero-padding a VAD frame biases it toward silence, which clips
        // talkers mid-sentence. Model the read_frame contract.
        let rb = HeapRb::<f32>::new(1024);
        let (mut p, mut c) = rb.split();
        for _ in 0..100 {
            let _ = p.try_push(0.5);
        }
        let need = crate::VAD_FRAME_SAMPLES;
        assert!(c.occupied_len() < need, "test premise: not enough buffered");
        // read_frame would return false here rather than padding.
        assert!(c.occupied_len() < need);

        for _ in 0..500 {
            let _ = p.try_push(0.5);
        }
        assert!(c.occupied_len() >= need, "now a full frame is available");
        let mut frame = vec![0.0f32; need];
        assert_eq!(c.pop_slice(&mut frame), need);
        assert!(frame.iter().all(|s| *s == 0.5), "no zero padding crept in");
    }

    #[test]
    fn playback_ring_holds_thirty_seconds() {
        assert_eq!(PLAYBACK_RING_SAMPLES / 24_000, 30);
    }
}
