//! CLI entry point for the orchestrator.

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(name = "hindi-voice", about = "Conversational Hindi voice assistant orchestrator")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List the audio input/output devices this host exposes.
    Devices,
    /// Print the resolved measurement configuration and exit.
    Config,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Command::Devices => {
            println!("(device enumeration lands with the audio module)");
        }
        Command::Config => {
            println!("model sample rate : {} Hz", hindi_voice_orchestrator::MODEL_SAMPLE_RATE);
            println!("tts sample rate   : {} Hz", hindi_voice_orchestrator::TTS_SAMPLE_RATE);
            println!("vad frame         : {} samples",
                     hindi_voice_orchestrator::VAD_FRAME_SAMPLES);
        }
    }
    Ok(())
}
