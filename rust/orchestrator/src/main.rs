//! CLI for the Hindi voice orchestrator.
//!
//! Subcommands:
//!   `devices`  — enumerate audio devices
//!   `check`    — verify the LLM and TTS services are reachable
//!   `replay`   — run turns from recorded WAVs and emit the §7 metrics JSONL
//!
//! `replay` exists because §7 requires a **repeatable** measurement: "record a
//! fixed set of ~25 utterances, replay through a virtual mic for repeatability,
//! plus ≥20 genuinely live turns". Replay removes the human from the loop so a
//! configuration change is the only thing that differs between two runs of the
//! ablation table.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use tokio_util::sync::CancellationToken;

use hindi_voice_orchestrator::{
    asr::AsrWorker,
    clause::ClauseConfig,
    llm::{LlmClient, LlmConfig, SYSTEM_HI},
    metrics::{summarize, InputSource, Mode, MetricsWriter},
    pipeline::{BufferSink, Pipeline, PipelineConfig},
    tts::{read_wav_mono, write_wav, TtsClient, TtsConfig},
    MODEL_SAMPLE_RATE,
};

#[derive(Parser, Debug)]
#[command(name = "hindi-voice", about = "Conversational Hindi voice assistant orchestrator")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

/// CLI face of [`Mode`], for the `--mode-label` override.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ModeLabel {
    GpuVllm,
    CpuLlamacpp,
    BaselineHfFp16,
}

impl From<ModeLabel> for Mode {
    fn from(m: ModeLabel) -> Self {
        match m {
            ModeLabel::GpuVllm => Mode::GpuVllm,
            ModeLabel::CpuLlamacpp => Mode::CpuLlamaCpp,
            ModeLabel::BaselineHfFp16 => Mode::BaselineHfFp16,
        }
    }
}

/// Ablation rows from §7. Each is a configuration, never a separate code path.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Ablation {
    /// Whole-utterance ASR, no clause streaming, no prompt cache.
    Baseline,
    /// + server-side prompt prefix cache.
    PromptCache,
    /// + speculative ASR: the encode starts at the first silent frame and runs
    /// during the VAD hangover (which §7's clock does not count), so the
    /// transcript is usually ready when the endpoint fires. The replay harness
    /// reproduces the live timeline exactly — submit at silence onset + one
    /// frame, endpoint one hangover after silence onset.
    StreamAsr,
    /// + clause-level TTS streaming (full optimised pipeline).
    ClauseTts,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List audio input/output devices.
    Devices,
    /// Verify the LLM and TTS services respond.
    Check {
        #[arg(long, default_value = "http://127.0.0.1:8080/v1/chat/completions")]
        llm_url: String,
        /// Served model name. llama.cpp ignores it; vLLM 404s unless it names a
        /// served model or LoRA module (Mode A passes "hindi").
        #[arg(long, default_value = "local")]
        llm_model: String,
        #[arg(long, default_value = "http://127.0.0.1:8090/synth")]
        tts_url: String,
    },
    /// Live spoken conversation: microphone in, speaker out, nothing typed.
    ///
    /// This is the G1 path. Barge-in is live: talk over the assistant and it
    /// stops and cancels generation.
    Converse {
        #[arg(long, default_value = "0", help = "stop after N turns; 0 = until Ctrl-C")]
        turns: usize,
        /// Substring of the input device name. On the build machine the default
        /// input is a Bluetooth headset whose radio adds 120–180 ms that our
        /// measurement point cannot see, so demos pass the built-in mic.
        #[arg(long)]
        input_device: Option<String>,
        #[arg(long)]
        output_device: Option<String>,
        #[arg(long, default_value = "bench/results/latency_live.jsonl")]
        out: PathBuf,
        #[arg(long, default_value = "models/onnx/silero/silero_vad.onnx")]
        vad_model: PathBuf,
        #[arg(long, default_value = "models/onnx/indicconformer_hi/model.onnx")]
        asr_model: PathBuf,
        #[arg(long, default_value = "models/onnx/indicconformer_hi/vocab.txt")]
        asr_vocab: PathBuf,
        #[arg(long, default_value = "http://127.0.0.1:8080/v1/chat/completions")]
        llm_url: String,
        /// Served model name ("hindi" for the vLLM LoRA module in Mode A).
        #[arg(long, default_value = "local")]
        llm_model: String,
        #[arg(long, default_value = "http://127.0.0.1:8090/synth")]
        tts_url: String,
        #[arg(long, default_value = "4")]
        asr_threads: usize,
        /// VAD silence before end-of-speech. Charged honestly to
        /// `end_of_speech_inclusive_ms`.
        #[arg(long, default_value = "320")]
        hangover_ms: u32,
    },
    /// G4 client-side: measure speech-onset → output-audio-ceases on the real
    /// output device, through the real VAD/endpointer/flush path.
    BargeinCessation {
        #[arg(long, default_value = "30")]
        trials: usize,
        /// Reply audio the device plays while being interrupted.
        #[arg(long, default_value = "demo/conversation_cpu_optimised.wav")]
        assistant_wav: PathBuf,
        /// Directory of recorded 16 kHz Hindi utterances used as interruptions.
        #[arg(long, default_value = "data/replay/real_short")]
        speech_dir: PathBuf,
        #[arg(long, default_value = "bench/results/bargein/cessation.json")]
        out: PathBuf,
        #[arg(long, default_value = "models/onnx/silero/silero_vad.onnx")]
        vad_model: PathBuf,
        #[arg(long)]
        output_device: Option<String>,
        /// Playback runs this long before the interruption begins.
        #[arg(long, default_value = "300")]
        settle_ms: u64,
    },
    /// Run turns from recorded WAVs and write the metrics JSONL.
    Replay {
        /// Directory of 16 kHz mono WAVs, or a manifest TSV with a `path` column.
        #[arg(long)]
        audio_dir: PathBuf,
        #[arg(long, default_value = "bench/results/latency.jsonl")]
        out: PathBuf,
        /// Write the concatenated reply audio here (demo artifact).
        #[arg(long)]
        wav_out: Option<PathBuf>,
        #[arg(long, default_value = "30")]
        turns: usize,
        #[arg(long, value_enum, default_value = "clause-tts")]
        ablation: Ablation,
        #[arg(long, default_value = "models/onnx/indicconformer_hi/model.onnx")]
        asr_model: PathBuf,
        #[arg(long, default_value = "models/onnx/indicconformer_hi/vocab.txt")]
        asr_vocab: PathBuf,
        #[arg(long, default_value = "http://127.0.0.1:8080/v1/chat/completions")]
        llm_url: String,
        /// Served model name ("hindi" for the vLLM LoRA module in Mode A).
        #[arg(long, default_value = "local")]
        llm_model: String,
        /// Speak vLLM's dialect: omit the llama.cpp-only `cache_prompt` field.
        /// Prefix caching on vLLM is a server launch flag, not a request knob.
        #[arg(long)]
        vllm: bool,
        /// Override the mode label written into every record. The ablation
        /// presets label rows for the CPU story; Mode A rows against vLLM must
        /// say so or the JSONL lies about what was measured.
        #[arg(long, value_enum)]
        mode_label: Option<ModeLabel>,
        #[arg(long, default_value = "http://127.0.0.1:8090/synth")]
        tts_url: String,
        #[arg(long, default_value = "4")]
        asr_threads: usize,
        /// Reset conversation history every N turns, so a long replay does not
        /// drift into an unrepresentative context length.
        #[arg(long, default_value = "10")]
        reset_every: usize,
    },
}

fn build_config(a: Ablation) -> (PipelineConfig, bool) {
    // Returns (pipeline config, prompt_cache). Only flags differ between rows.
    match a {
        Ablation::Baseline => (
            PipelineConfig { mode: Mode::BaselineHfFp16, streaming_asr: false,
                             clause: ClauseConfig::whole_reply_baseline(),
                             ..Default::default() },
            false,
        ),
        Ablation::PromptCache => (
            PipelineConfig { mode: Mode::CpuLlamaCpp, streaming_asr: false,
                             clause: ClauseConfig::whole_reply_baseline(),
                             ..Default::default() },
            true,
        ),
        Ablation::StreamAsr => (
            PipelineConfig { mode: Mode::CpuLlamaCpp, streaming_asr: true,
                             clause: ClauseConfig::whole_reply_baseline(),
                             ..Default::default() },
            true,
        ),
        Ablation::ClauseTts => (
            PipelineConfig { mode: Mode::CpuLlamaCpp, streaming_asr: true,
                             clause: ClauseConfig::default(), ..Default::default() },
            true,
        ),
    }
}

fn collect_wavs(dir: &PathBuf, limit: usize) -> Result<Vec<PathBuf>> {
    let mut wavs: Vec<PathBuf> = walk(dir)?;
    wavs.sort();
    anyhow::ensure!(!wavs.is_empty(), "no .wav files under {}", dir.display());
    // Cycle the corpus if fewer files than requested turns: §7 asks for n>=100
    // and the fixed utterance set is ~25.
    let mut out = Vec::with_capacity(limit);
    for i in 0..limit {
        out.push(wavs[i % wavs.len()].clone());
    }
    Ok(out)
}

fn walk(dir: &PathBuf) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
    {
        let p = entry?.path();
        if p.is_dir() {
            out.extend(walk(&p)?);
        } else if p.extension().and_then(|e| e.to_str()) == Some("wav") {
            out.push(p);
        }
    }
    Ok(out)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()))
        .with_target(false)
        .init();

    match Cli::parse().cmd {
        Command::Devices => devices(),
        Command::Check { llm_url, llm_model, tts_url } => {
            check(llm_url, llm_model, tts_url).await
        }
        Command::Converse {
            turns, input_device, output_device, out, vad_model, asr_model,
            asr_vocab, llm_url, llm_model, tts_url, asr_threads, hangover_ms,
        } => {
            converse_cmd(turns, input_device, output_device, out, vad_model,
                         asr_model, asr_vocab, llm_url, llm_model, tts_url,
                         asr_threads, hangover_ms).await
        }
        Command::BargeinCessation {
            trials, assistant_wav, speech_dir, out, vad_model, output_device,
            settle_ms,
        } => {
            bargein_cessation(trials, assistant_wav, speech_dir, out, vad_model,
                              output_device, settle_ms)
        }
        Command::Replay {
            audio_dir, out, wav_out, turns, ablation, asr_model, asr_vocab,
            llm_url, llm_model, vllm, mode_label, tts_url, asr_threads,
            reset_every,
        } => {
            replay(audio_dir, out, wav_out, turns, ablation, asr_model, asr_vocab,
                   llm_url, llm_model, vllm, mode_label, tts_url, asr_threads,
                   reset_every).await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn converse_cmd(
    turns: usize, input_device: Option<String>, output_device: Option<String>,
    out: PathBuf, vad_model: PathBuf, asr_model: PathBuf, asr_vocab: PathBuf,
    llm_url: String, llm_model: String, tts_url: String, asr_threads: usize,
    hangover_ms: u32,
) -> Result<()> {
    use hindi_voice_orchestrator::{
        live::{converse, ensure_models, start_audio},
        vad::VadConfig,
        TTS_SAMPLE_RATE,
    };

    ensure_models(&vad_model, &asr_model)?;
    println!("── live Hindi conversation ─────────────────────────────────");

    let t0 = Instant::now();
    let asr = AsrWorker::spawn(&asr_model, &asr_vocab, asr_threads)
        .context("loading ASR")?;
    let llm = LlmClient::new(LlmConfig { url: llm_url, model: llm_model,
                                         cache_prompt: true,
                                         ..Default::default() })?;
    let tts = TtsClient::new(TtsConfig { url: tts_url, ..Default::default() })?;
    println!("  models loaded  : {:.2}s", t0.elapsed().as_secs_f64());

    let vad_cfg = VadConfig { hangover_ms, ..Default::default() };
    let cfg = PipelineConfig {
        vad_hangover: Duration::from_millis(hangover_ms as u64),
        ..Default::default()
    };
    let speculative = cfg.streaming_asr.then(|| asr.handle());
    let pipe = Pipeline::new(asr.handle(), llm, tts, SYSTEM_HI, cfg);

    // The speaker must be created here and stay on this thread: a cpal Stream
    // is not Send on CoreAudio. The VAD thread receives only the Send handle.
    let h = start_audio(vad_model, input_device, output_device, vad_cfg,
                        TTS_SAMPLE_RATE, speculative)?;
    let writer = MetricsWriter::create(&out)?;
    converse(pipe, h.speaker, h.events, writer, turns).await
}

fn devices() -> Result<()> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let host = cpal::default_host();
    println!("host: {:?}\n", host.id());

    println!("input devices:");
    for d in host.input_devices()? {
        let name = d.name().unwrap_or_else(|_| "<unnamed>".into());
        let cfg = d.default_input_config().ok();
        println!("  {name}{}", cfg.map(|c| format!("  ({} Hz, {} ch)",
                 c.sample_rate().0, c.channels())).unwrap_or_default());
    }
    if let Some(d) = host.default_input_device() {
        println!("  default -> {}", d.name().unwrap_or_default());
    }

    println!("\noutput devices:");
    for d in host.output_devices()? {
        let name = d.name().unwrap_or_else(|_| "<unnamed>".into());
        let cfg = d.default_output_config().ok();
        println!("  {name}{}", cfg.map(|c| format!("  ({} Hz, {} ch)",
                 c.sample_rate().0, c.channels())).unwrap_or_default());
    }
    if let Some(d) = host.default_output_device() {
        println!("  default -> {}", d.name().unwrap_or_default());
    }
    Ok(())
}

async fn check(llm_url: String, llm_model: String, tts_url: String) -> Result<()> {
    let http = reqwest::Client::builder().timeout(Duration::from_secs(10)).build()?;

    let tts_health = tts_url.replace("/synth", "/health");
    match http.get(&tts_health).send().await {
        Ok(r) => println!("TTS  {}  {}", r.status(), r.text().await.unwrap_or_default().trim()),
        Err(e) => println!("TTS  UNREACHABLE at {tts_health}: {e}"),
    }

    let body = serde_json::json!({
        "model": llm_model,
        "messages": [{"role": "user", "content": "नमस्ते"}],
        "max_tokens": 4, "stream": false,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    match http.post(&llm_url).json(&body).send().await {
        Ok(r) => println!("LLM  {}  ({llm_url})", r.status()),
        Err(e) => println!("LLM  UNREACHABLE at {llm_url}: {e}"),
    }
    Ok(())
}

fn bargein_cessation(
    trials: usize, assistant_wav: PathBuf, speech_dir: PathBuf, out: PathBuf,
    vad_model: PathBuf, output_device: Option<String>, settle_ms: u64,
) -> Result<()> {
    use hindi_voice_orchestrator::{
        audio::SpeakerOutput,
        bargein::{run_cessation, CessationConfig},
        TTS_SAMPLE_RATE,
    };

    println!("── barge-in cessation (G4 client side) ─────────────────────");
    println!("  NOTE: this plays audio out loud on the selected output device.");

    // Assistant audio at the sink rate; tile to ≥15 s so it is always still
    // playing when the interruption lands.
    let mut assistant = read_wav_mono(&assistant_wav, TTS_SAMPLE_RATE)?;
    anyhow::ensure!(!assistant.is_empty(), "empty assistant wav");
    while assistant.len() < TTS_SAMPLE_RATE as usize * 15 {
        let again = assistant.clone();
        assistant.extend_from_slice(&again);
    }
    assistant.truncate(TTS_SAMPLE_RATE as usize * 20);

    let wavs = collect_wavs(&speech_dir, trials)?;
    let mut utterances = Vec::with_capacity(wavs.len());
    for w in &wavs {
        let pcm = read_wav_mono(w, MODEL_SAMPLE_RATE)?;
        let name = w.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        utterances.push((name, pcm));
    }

    let speaker = SpeakerOutput::open(output_device.as_deref(), TTS_SAMPLE_RATE)?;
    println!("  speaker        : {}", speaker.device_name());
    println!("  trials         : {trials}\n");

    let cfg = CessationConfig {
        trials,
        settle: Duration::from_millis(settle_ms),
        ..Default::default()
    };
    let (summary, results) = run_cessation(
        &vad_model, &assistant, &utterances, speaker.sink(), &cfg)?;

    for t in &results {
        if t.ok {
            println!("  [{:>3}] cease={:7.1}ms  (vad {:6.1} + flush {:5.2})  {}",
                     t.trial, t.cessation_ms.unwrap(), t.vad_detect_ms.unwrap(),
                     t.flush_propagate_ms.unwrap(), t.utterance);
        } else {
            println!("  [{:>3}] FAILED: {} ({})", t.trial, t.note, t.utterance);
        }
    }

    println!("\n── cessation ───────────────────────────────────────────────");
    println!("  success                      : {}/{} ({:.1} %)",
             summary.successful, summary.trials, summary.success_rate_pct);
    println!("  acoustic onset→silence (all) : p50 {:.1} ms   p95 {:.1} ms   max {:.1} ms",
             summary.cessation_p50_ms.unwrap_or(f64::NAN),
             summary.cessation_p95_ms.unwrap_or(f64::NAN),
             summary.cessation_max_ms.unwrap_or(f64::NAN));
    println!("  abrupt-onset subset (n={:>2})   : p50 {:.1} ms   p95 {:.1} ms   max {:.1} ms",
             summary.abrupt_n,
             summary.abrupt_cessation_p50_ms.unwrap_or(f64::NAN),
             summary.abrupt_cessation_p95_ms.unwrap_or(f64::NAN),
             summary.abrupt_cessation_max_ms.unwrap_or(f64::NAN));
    println!("    of which VAD detection     : p50 {:.1} ms   p95 {:.1} ms",
             summary.vad_detect_p50_ms.unwrap_or(f64::NAN),
             summary.vad_detect_p95_ms.unwrap_or(f64::NAN));
    println!("  detected onset→silence       : p50 {:.2} ms   p95 {:.2} ms   max {:.2} ms",
             summary.flush_propagate_p50_ms.unwrap_or(f64::NAN),
             summary.flush_propagate_p95_ms.unwrap_or(f64::NAN),
             summary.flush_propagate_max_ms.unwrap_or(f64::NAN));
    println!("  pacing jitter                : max {:.2} ms", summary.max_pacing_jitter_ms);

    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&serde_json::json!({
        "summary": summary,
        "trials": results,
    }))?)?;
    println!("\n  wrote {}", out.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn replay(
    audio_dir: PathBuf, out: PathBuf, wav_out: Option<PathBuf>, turns: usize,
    ablation: Ablation, asr_model: PathBuf, asr_vocab: PathBuf,
    llm_url: String, llm_model: String, vllm: bool,
    mode_label: Option<ModeLabel>, tts_url: String, asr_threads: usize,
    reset_every: usize,
) -> Result<()> {
    let (mut cfg, prompt_cache) = build_config(ablation);
    if let Some(m) = mode_label {
        cfg.mode = m.into();
    }
    println!("── replay ──────────────────────────────────────────────────");
    println!("  ablation      : {ablation:?}");
    println!("  streaming ASR : {} (speculative encode during the VAD hangover)",
             cfg.streaming_asr);
    println!("  clause TTS    : {}",
             cfg.clause.first_clause_max_chars != usize::MAX);
    println!("  prompt cache  : {prompt_cache}");
    println!("  turns         : {turns}");

    let t_load = Instant::now();
    let asr = AsrWorker::spawn(&asr_model, &asr_vocab, asr_threads)
        .context("loading ASR — did you run scripts/fetch_models.py?")?;
    let llm = LlmClient::new(LlmConfig { url: llm_url, model: llm_model,
                                         cache_prompt: prompt_cache,
                                         omit_cache_prompt_field: vllm,
                                         ..Default::default() })?;
    let tts = TtsClient::new(TtsConfig { url: tts_url, ..Default::default() })?;
    println!("  models loaded : {:.2}s\n", t_load.elapsed().as_secs_f64());

    let streaming_asr = cfg.streaming_asr;
    let hangover = cfg.vad_hangover;
    let asr_handle = asr.handle();
    let mut pipe = Pipeline::new(asr.handle(), llm, tts, SYSTEM_HI, cfg);
    let mut writer = MetricsWriter::create(&out)?;
    let wavs = collect_wavs(&audio_dir, turns)?;

    let mut all_audio: Vec<f32> = Vec::new();
    let mut out_rate = 24_000u32;
    let mut records = Vec::with_capacity(turns);

    for (i, wav) in wavs.iter().enumerate() {
        if reset_every > 0 && i > 0 && i % reset_every == 0 {
            pipe.reset_conversation();
        }
        let audio = read_wav_mono(wav, MODEL_SAMPLE_RATE)?;
        let mut sink = BufferSink::default();
        let cancel = CancellationToken::new();

        // Streaming rows reproduce the live timeline honestly. Live: the last
        // speech sample arrives; one frame (32 ms) later the endpointer sees
        // silence and the speculative encode starts; one hangover after the
        // silence began, the endpoint fires and §7's clock starts. The replay
        // corpus is endpointed speech, so "now" plays the role of the last
        // speech sample and both delays are actually slept — the encode gets
        // exactly the overlap window it gets live, no more.
        let outcome = if streaming_asr {
            let silence_onset = Instant::now();
            tokio::time::sleep(Duration::from_millis(
                hindi_voice_orchestrator::vad::FRAME_MS as u64)).await;
            let job = asr_handle.submit(audio.clone(), false);
            let endpoint_at = silence_onset + hangover;
            tokio::time::sleep(endpoint_at.saturating_duration_since(Instant::now())).await;
            pipe.run_turn_speculative(&audio, InputSource::ReplayedWav, &mut sink,
                                      cancel, endpoint_at, hangover, Some(job)).await
        } else {
            pipe.run_turn(&audio, InputSource::ReplayedWav, &mut sink, cancel).await
        };

        match outcome {
            Ok(o) => {
                let v2v = o.record.voice_to_voice_ms.unwrap_or(f64::NAN);
                println!("  [{:>3}] v2v={:7.1}ms  asr={:6.1}  llm={:6.1}  tts={:6.1}  \
                          clauses={}  | {}",
                    i + 1, v2v,
                    o.record.stage_asr_ms.unwrap_or(f64::NAN),
                    o.record.stage_llm_ms.unwrap_or(f64::NAN),
                    o.record.stage_tts_ms.unwrap_or(f64::NAN),
                    o.n_clauses,
                    o.reply_text.chars().take(40).collect::<String>().replace('\n', " "));
                writer.write(&o.record)?;
                records.push(o.record);
                if !sink.pcm.is_empty() {
                    out_rate = sink.sample_rate;
                    all_audio.extend_from_slice(&sink.pcm);
                    // A short gap between turns so the demo WAV is listenable.
                    all_audio.extend(std::iter::repeat(0.0).take(out_rate as usize / 3));
                }
            }
            Err(e) => println!("  [{:>3}] FAILED: {e}", i + 1),
        }
    }

    if let Some(p) = wav_out {
        if !all_audio.is_empty() {
            write_wav(&p, &all_audio, out_rate)?;
            println!("\n  wrote {} ({:.1}s of audio)",
                     p.display(), all_audio.len() as f64 / out_rate as f64);
        }
    }

    let s = summarize(&records);
    println!("\n── voice_to_voice_ms ───────────────────────────────────────");
    println!("  n              : {} (excluded: {} incomplete, {} barge-in)",
             s.n, s.n_excluded_incomplete, s.n_excluded_bargein);
    for (label, v) in [("p50", s.p50), ("p90", s.p90), ("p95", s.p95), ("p99", s.p99)] {
        println!("  {label:<15}: {:.1} ms", v.unwrap_or(f64::NAN));
    }
    println!("  mean           : {:.1} ms", s.mean.unwrap_or(f64::NAN));
    println!("  min / max      : {:.1} / {:.1} ms",
             s.min.unwrap_or(f64::NAN), s.max.unwrap_or(f64::NAN));
    println!("\n  stage means (ms):");
    println!("    ASR          : {:.1}", s.mean_stage_asr_ms.unwrap_or(f64::NAN));
    println!("    LLM to 1st tok: {:.1}", s.mean_stage_llm_ms.unwrap_or(f64::NAN));
    println!("    TTS 1st chunk: {:.1}", s.mean_stage_tts_ms.unwrap_or(f64::NAN));
    println!("    playout      : {:.1}", s.mean_stage_playout_ms.unwrap_or(f64::NAN));
    println!("\n  end_of_speech_inclusive p50: {:.1} ms  \
              (adds the {:.0} ms VAD hangover the user actually sat through)",
             s.p50_end_of_speech_inclusive.unwrap_or(f64::NAN),
             records.first().map(|r| r.vad_hangover_ms).unwrap_or(0.0));
    println!("\n  raw: {}", writer.path().display());
    Ok(())
}
