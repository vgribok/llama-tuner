//! CLI entry point.
//!
//! Only `detect` is wired up so far. The full interactive flow (pick a model,
//! download llama.cpp, benchmark, solve, write the launcher) arrives as the
//! remaining modules are implemented.

use anyhow::Result;
use clap::{Parser, Subcommand};
use llama_tuner::hardware;

#[derive(Parser)]
#[command(
    version,
    about = "Auto-configure and launch llama.cpp for this machine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Detect CPU, RAM and GPUs and print the hardware profile.
    Detect {
        /// Print machine-readable JSON instead of a human summary.
        #[arg(long)]
        json: bool,
    },
}

// Returning `Result` from `main` means any error propagated with `?` is
// printed (with its `anyhow` context chain) and the process exits non-zero.
fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Detect { json } => {
            let profile = hardware::detect()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&profile)?);
            } else {
                print!("{profile}");
            }
        }
    }
    Ok(())
}
