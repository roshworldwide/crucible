//! Crucible server binary: loads TOML config, parses CLI, and wires the engine
//! together. See `CLAUDE.md` for the project constitution.
//!
//! **Status:** Milestone 0 scaffold — no server wired yet.

fn main() {
    // A clear startup message in `main` is permitted by CLAUDE.md §2.6; the
    // no-`println!` rule applies to libraries, not the binary entry point.
    println!(
        "crucible-server {} — Milestone 0 scaffold; engine not yet wired.",
        env!("CARGO_PKG_VERSION")
    );
}
