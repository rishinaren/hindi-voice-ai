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
    asr::IndicConformer,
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

/// Ablation rows from §7. Each is a configuration, never a separate code path.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Ablation {
    /// Whole-utterance ASR, no clause streaming, no prompt cache.
    Baseline,
    /// + server-side prompt prefix cache.
    PromptCache,
    /// + streaming ASR partials.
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
        #[arg(long, default_value = "http://127.0.0.1:8090/synth")]
        tts_url: String,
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
        Command::Check { llm_url, tts_url } => check(llm_url, tts_url).await,
        Command::Replay {
            audio_dir, out, wav_out, turns, ablation, asr_model, asr_vocab,
            llm_url, tts_url, asr_threads, reset_every,
        } => {
            replay(audio_dir, out, wav_out, turns, ablation, asr_model, asr_vocab,
                   llm_url, tts_url, asr_threads, reset_every).await
        }
    }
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

async fn check(llm_url: String, tts_url: String) -> Result<()> {
    let http = reqwest::Client::builder().timeout(Duration::from_secs(10)).build()?;

    let tts_health = tts_url.replace("/synth", "/health");
    match http.get(&tts_health).send().await {
        Ok(r) => println!("TTS  {}  {}", r.status(), r.text().await.unwrap_or_default().trim()),
        Err(e) => println!("TTS  UNREACHABLE at {tts_health}: {e}"),
    }

    let body = serde_json::json!({
        "model": "local",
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

#[allow(clippy::too_many_arguments)]
async fn replay(
    audio_dir: PathBuf, out: PathBuf, wav_out: Option<PathBuf>, turns: usize,
    ablation: Ablation, asr_model: PathBuf, asr_vocab: PathBuf,
    llm_url: String, tts_url: String, asr_threads: usize, reset_every: usize,
) -> Result<()> {
    let (cfg, prompt_cache) = build_config(ablation);
    println!("── replay ──────────────────────────────────────────────────");
    println!("  ablation      : {ablation:?}");
    println!("  streaming ASR : {}", cfg.streaming_asr);
    println!("  clause TTS    : {}",
             cfg.clause.first_clause_max_chars != usize::MAX);
    println!("  prompt cache  : {prompt_cache}");
    println!("  turns         : {turns}");

    let t_load = Instant::now();
    let asr = IndicConformer::new(&asr_model, &asr_vocab, asr_threads)
        .context("loading ASR — did you run scripts/fetch_models.py?")?;
    let llm = LlmClient::new(LlmConfig { url: llm_url, cache_prompt: prompt_cache,
                                         ..Default::default() })?;
    let tts = TtsClient::new(TtsConfig { url: tts_url, ..Default::default() })?;
    println!("  models loaded : {:.2}s\n", t_load.elapsed().as_secs_f64());

    let mut pipe = Pipeline::new(asr, llm, tts, SYSTEM_HI, cfg);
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

        match pipe.run_turn(&audio, InputSource::ReplayedWav, &mut sink, cancel).await {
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
