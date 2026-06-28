//! Crucible server binary: parses the CLI, loads the TOML config, and runs the daemon.
//!
//! Argument/config/model-load failures exit with a clear message — CLAUDE.md §2.6 permits
//! panic/exit in `main` (the no-`unwrap`/`panic` rule applies to library code). See the
//! `crucible_server` library crate for the wiring.

use std::process::ExitCode;

const USAGE: &str = "usage: crucible-server --config <path>\n\
                     \n  -c, --config <path>   TOML config file (required)\
                     \n  -h, --help            show this help\
                     \n  -V, --version         show version";

fn main() -> ExitCode {
    match parse_args(std::env::args().skip(1)) {
        Ok(Cli::Run { config_path }) => {
            match crucible_server::Config::load(&config_path).and_then(crucible_server::run) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("crucible-server: error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Ok(Cli::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Cli::Version) => {
            println!("crucible-server {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("crucible-server: {message}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

/// The parsed command line.
#[derive(Debug, PartialEq, Eq)]
enum Cli {
    /// Run the daemon with the given config file.
    Run { config_path: String },
    /// Show usage.
    Help,
    /// Show the version.
    Version,
}

/// Hand-rolled argument parsing — keeps `clap` (and its dependency tree) out of the air-gapped
/// binary (§2.1). Returns the parsed intent or a human-readable error.
fn parse_args(args: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut args = args;
    let mut config_path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(Cli::Help),
            "--version" | "-V" => return Ok(Cli::Version),
            "--config" | "-c" => {
                config_path = Some(args.next().ok_or("--config requires a path argument")?);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    config_path
        .map(|config_path| Cli::Run { config_path })
        .ok_or_else(|| "missing required --config <path>".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{parse_args, Cli};

    fn args(items: &[&str]) -> std::vec::IntoIter<String> {
        items
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn parses_config_flag() {
        assert_eq!(
            parse_args(args(&["--config", "c.toml"])),
            Ok(Cli::Run {
                config_path: "c.toml".to_owned()
            })
        );
        assert_eq!(
            parse_args(args(&["-c", "c.toml"])),
            Ok(Cli::Run {
                config_path: "c.toml".to_owned()
            })
        );
    }

    #[test]
    fn parses_help_and_version() {
        assert_eq!(parse_args(args(&["--help"])), Ok(Cli::Help));
        assert_eq!(parse_args(args(&["-V"])), Ok(Cli::Version));
    }

    #[test]
    fn errors_on_missing_or_unknown_args() {
        assert!(parse_args(args(&[])).is_err()); // no --config
        assert!(parse_args(args(&["--config"])).is_err()); // missing value
        assert!(parse_args(args(&["--bogus"])).is_err()); // unknown flag
    }
}
