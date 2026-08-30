use std::process::ExitCode;

use clap::{Parser, Subcommand};
use poc_ultraiso_keygen::{KeygenError, generate, hyphenate_key, validate};

#[derive(Debug, Parser)]
#[command(
    name = "ultraiso-keygen",
    version,
    about = "UltraISO registration validator and proof-of-concept generator"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate a registration name and key with the official-compatible logic.
    Validate {
        /// Registration name. Quote it when it contains spaces.
        name: String,
        /// Registration key, with or without hyphens.
        key: String,
    },
    /// Generate a key through the accelerated official-compatible search.
    Generate {
        /// Registration name. Quote it when it contains spaces.
        name: String,
        /// Optional seat count from 1 to 14335.
        seats: Option<u16>,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, KeygenError> {
    match cli.command {
        Command::Validate { name, key } => {
            let is_valid = validate(&name, &key)?;
            println!(
                "{} registration.",
                if is_valid { "Valid" } else { "Invalid" }
            );

            Ok(if is_valid {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            })
        }
        Command::Generate { name, seats } => {
            let key = hyphenate_key(&generate(&name, seats)?);
            println!("Name: {name}");
            println!("Key: {key}");
            Ok(ExitCode::SUCCESS)
        }
    }
}
