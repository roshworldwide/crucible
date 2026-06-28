//! Crucible developer task runner — pure `std`, no dependencies, runs offline.
//!
//! Tasks:
//!   * `lint-no-outbound` — fail if any crate other than `crucible-net` references a
//!     networking symbol (CLAUDE.md §2.2). CI-enforced.
//!   * `lint-deps` — fail if any crate declares, renames-in, patches-in, or resolves
//!     (per `Cargo.lock`) a forbidden dependency (CLAUDE.md §2.1: no ML frameworks,
//!     BLAS/LAPACK, or C/asm crypto).
//!   * `lint-unsafe-allow` — fail if any crate outside the §4 allow-list
//!     ({crucible-core, crucible-gguf, crucible-metal}) opts into `#![allow(unsafe_code)]`.
//!   * `lint-all` — run every lint (the default when no task is given).
//!
//! SCOPE AND LIMITS (honest about what these checks do — CLAUDE.md §9):
//!   * The source scan covers the ENTIRE workspace (so a root `build.rs`, top-level
//!     `tests/`/`benches/`, and `xtask` itself are all in scope), excluding only the
//!     `crucible-net` crate and this one file — the lint's own definition, which
//!     necessarily names every forbidden symbol. `target/`, `.git/`, and `reference/`
//!     are skipped everywhere.
//!   * The source scan is a line-oriented substring heuristic. It deliberately
//!     OVER-flags (it will hit symbols inside block comments / string literals) rather
//!     than risk under-flagging; only `//` line comments are skipped.
//!   * It is a denylist, so it lags new networking/ML crates. The STRONG backstop is
//!     the `Cargo.lock` resolved-name scan in `lint-deps` (catches renamed, patched,
//!     replaced, and transitive forbidden crates) plus air-gapped CI with no network
//!     namespace. A future hardening is a per-crate dependency-closure check via
//!     `cargo metadata` so that *any* networking crate in a non-`crucible-net` crate's
//!     transitive graph fails — see ARCHITECTURE.md.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Networking symbols forbidden in any crate other than `crucible-net` (§2.2).
const FORBIDDEN_NET_SYMBOLS: &[&str] = &[
    // std / async runtimes
    "std::net",
    "tokio::net",
    "async_std::net",
    "smol::net",
    "async_net",
    "mio::net",
    "socket2",
    "std::os::unix::net",
    // socket primitives & outbound verbs
    "TcpStream",
    "TcpListener",
    "UdpSocket",
    "SocketAddr",
    ".connect(",
    "connect_timeout",
    "to_socket_addrs",
    "lookup_host",
    // HTTP / gRPC / QUIC / WS clients & servers
    "hyper",
    "axum",
    "tonic",
    "reqwest",
    "ureq",
    "isahc",
    "surf",
    "attohttpc",
    "quinn",
    "quiche",
    "tungstenite",
    "websocket",
    // DNS
    "hickory",
    "trust_dns",
    // TLS (enables outbound encrypted transport)
    "native_tls",
    "rustls",
    "openssl",
];

/// Dependency crate names forbidden in every shipped crate (§2.1): neural-net
/// frameworks, BLAS/LAPACK (incl. Apple Accelerate), GPU/FFI loaders, and C/asm crypto.
/// Matched against the EXACT resolved/declared dependency name.
const FORBIDDEN_DEPS: &[&str] = &[
    // Tensor / NN frameworks & bindings
    "torch",
    "tch",
    "libtorch",
    "candle",
    "candle-core",
    "candle-nn",
    "candle-transformers",
    "burn",
    "dfdx",
    "ort",
    "ort-sys",
    "onnxruntime",
    "tract",
    "tract-core",
    "tract-onnx",
    "tract-linalg",
    "llama-cpp",
    "llama-cpp-sys",
    "llama_cpp",
    // Tokenizer / model-IO FFI
    "tokenizers",
    "sentencepiece",
    "sentencepiece-sys",
    "esaxx-rs",
    "safetensors",
    // Python bridges
    "pyo3",
    "cpython",
    "rustpython",
    // BLAS / LAPACK backends (CLAUDE.md §2.1 explicitly forbids Accelerate)
    "blas",
    "blas-src",
    "cblas",
    "cblas-sys",
    "openblas-src",
    "netlib-src",
    "blis-src",
    "lapack",
    "lapack-src",
    "lapacke",
    "intel-mkl-src",
    "mkl-sys",
    "ndarray-linalg",
    "matrixmultiply",
    "accelerate-src",
    // GPU / dynamic FFI loaders
    "cublas",
    "cudarc",
    "cuda-sys",
    "rustacuda",
    "cust",
    "libloading",
    // C/asm crypto & TLS backends
    "openssl",
    "openssl-sys",
    "ring",
    "boring",
    "boring-sys",
    "aws-lc-rs",
    "aws-lc-sys",
    "libsodium-sys",
    "sodiumoxide",
    // TLS transport stacks & HTTP clients — never wanted. The engine is air-gapped and serves
    // inbound plaintext only; TLS enables outbound encrypted transport and on some platforms
    // pulls a backend the crypto rows above would miss (e.g. macOS Security.framework). NOTE:
    // `tonic`/`h2` are deliberately omitted — a future *inbound* gRPC/HTTP2 server may use them
    // inside `crucible-net`; they are already blocked everywhere else as networking *symbols*.
    "rustls",
    "tokio-rustls",
    "hyper-rustls",
    "rustls-pemfile",
    "rustls-native-certs",
    "webpki",
    "webpki-roots",
    "native-tls",
    "tokio-native-tls",
    "hyper-tls",
    "schannel",
    "security-framework-sys",
    "reqwest", // HTTP client — this is a server; never a client
];

/// Crates permitted to opt into `unsafe` (CLAUDE.md §2.3 / §4 "may use unsafe").
const UNSAFE_ALLOWED_CRATES: &[&str] = &["crucible-core", "crucible-gguf", "crucible-metal"];

/// A single lint hit: file, 1-based line number, and the offending token.
type Violation = (PathBuf, usize, String);

fn main() -> ExitCode {
    let task = std::env::args().nth(1);
    let task = task.as_deref().unwrap_or("lint-all");

    let root = match workspace_root() {
        Some(r) => r,
        None => {
            eprintln!("xtask: could not locate the workspace root");
            return ExitCode::FAILURE;
        }
    };

    let ok = match task {
        "lint-no-outbound" => lint_no_outbound(&root),
        "lint-deps" => lint_deps(&root),
        "lint-unsafe-allow" => lint_unsafe_allow(&root),
        "lint-all" => {
            // Run all three regardless of individual outcome, then AND the results so
            // every failure is reported in one pass.
            let a = lint_no_outbound(&root);
            let b = lint_deps(&root);
            let c = lint_unsafe_allow(&root);
            a && b && c
        }
        other => {
            eprintln!(
                "xtask: unknown task `{other}` (expected: lint-no-outbound, \
                 lint-deps, lint-unsafe-allow, lint-all)"
            );
            return ExitCode::FAILURE;
        }
    };

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// The workspace root is this crate's parent directory (xtask lives at the root).
fn workspace_root() -> Option<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
}

/// §2.2: no crate other than `crucible-net` may reference a networking symbol. The
/// ENTIRE workspace is scanned (so a root `build.rs`, top-level `tests/`/`benches/`,
/// and the `xtask` tooling are covered), excluding only the `crucible-net` crate and
/// this lint's own definition file (which necessarily names every forbidden symbol).
fn lint_no_outbound(root: &Path) -> bool {
    let net_crate = root.join("crates").join("crucible-net");
    let self_file = root.join("xtask").join("src").join("main.rs");
    let mut violations = Vec::new();
    for file in files_named(root, |p| has_extension(p, "rs")) {
        if file.starts_with(&net_crate) || file == self_file {
            continue;
        }
        scan_lines(&file, &mut violations, |line| {
            FORBIDDEN_NET_SYMBOLS
                .iter()
                .filter(|sym| line.contains(**sym))
                .map(|sym| (*sym).to_string())
                .collect()
        });
    }
    report(
        "lint-no-outbound",
        "forbidden networking symbol",
        &violations,
    );
    violations.is_empty()
}

/// §2.1: no crate may declare OR resolve a forbidden dependency. Manifests are scanned
/// for declared and `package = "..."`-renamed names; `Cargo.lock` is scanned for every
/// resolved package name, which also catches `[patch]`/`[replace]` substitutions and
/// transitive pulls.
fn lint_deps(root: &Path) -> bool {
    let mut violations = Vec::new();
    for manifest in files_named(root, |p| file_name_is(p, "Cargo.toml")) {
        scan_manifest_for_deps(&manifest, &mut violations);
    }
    scan_lockfile_for_deps(&root.join("Cargo.lock"), &mut violations);
    report("lint-deps", "forbidden dependency", &violations);
    violations.is_empty()
}

/// §2.3 / §4: only the three sanctioned crates may carry `#![allow(unsafe_code)]`.
/// Any other crate opting in (which would let it compile `unsafe`) is a violation.
fn lint_unsafe_allow(root: &Path) -> bool {
    let crates_dir = root.join("crates");
    let mut violations = Vec::new();
    for file in files_named(&crates_dir, |p| has_extension(p, "rs")) {
        let allowed = crate_name_for(&file, &crates_dir)
            .as_deref()
            .map(|c| UNSAFE_ALLOWED_CRATES.contains(&c))
            .unwrap_or(false);
        if allowed {
            continue;
        }
        scan_lines(&file, &mut violations, |line| {
            if line.contains("allow(unsafe_code") {
                vec!["#![allow(unsafe_code)] outside the §4 allow-list".to_string()]
            } else {
                Vec::new()
            }
        });
    }
    report(
        "lint-unsafe-allow",
        "unsanctioned unsafe opt-in",
        &violations,
    );
    violations.is_empty()
}

/// Scan a source file line by line, skipping `//` line comments. `find` returns the
/// offending tokens on a line (usually zero).
fn scan_lines(path: &Path, out: &mut Vec<Violation>, find: impl Fn(&str) -> Vec<String>) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return,
    };
    for (idx, line) in content.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        for token in find(line) {
            out.push((path.to_path_buf(), idx + 1, token));
        }
    }
}

/// Walk a `Cargo.toml`, tracking dependency sections, and flag forbidden names in the
/// `name = ...` form, the `[dependencies.name]` sub-table form, and any
/// `package = "name"` rename.
fn scan_manifest_for_deps(path: &Path, out: &mut Vec<Violation>) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return,
    };
    let mut in_deps = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            let (is_dep_table, explicit) = parse_dep_header(trimmed);
            in_deps = is_dep_table;
            if let Some(name) = explicit {
                push_if_forbidden(path, idx, &name, out);
            }
            continue;
        }
        if !in_deps {
            continue;
        }
        if let Some(eq) = trimmed.find('=') {
            // The declared key (left of `=`), e.g. `foo` in `foo = "1"` or `foo.workspace`.
            let name = trimmed[..eq]
                .trim()
                .split('.')
                .next()
                .unwrap_or("")
                .trim()
                .trim_matches('"');
            push_if_forbidden(path, idx, name, out);
        }
        // A `package = "real"` rename anywhere on the line (defeats the alias bypass).
        if let Some(renamed) = quoted_value_after(trimmed, "package") {
            push_if_forbidden(path, idx, &renamed, out);
        }
    }
}

/// Scan `Cargo.lock` for every resolved `[[package]] name`, catching renamed, patched,
/// replaced, and transitive forbidden crates regardless of how they entered the graph.
fn scan_lockfile_for_deps(path: &Path, out: &mut Vec<Violation>) {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return,
    };
    for (idx, line) in content.lines().enumerate() {
        if let Some(name) = line.trim().strip_prefix("name = ") {
            push_if_forbidden(path, idx, name.trim().trim_matches('"'), out);
        }
    }
}

/// Record a violation if `name` exactly matches a forbidden dependency.
fn push_if_forbidden(path: &Path, idx: usize, name: &str, out: &mut Vec<Violation>) {
    if FORBIDDEN_DEPS.contains(&name) {
        out.push((path.to_path_buf(), idx + 1, name.to_string()));
    }
}

/// Extract the first quoted value following `key` on a line, e.g.
/// `quoted_value_after("package = \"ring\"", "package")` → `Some("ring")`.
fn quoted_value_after(line: &str, key: &str) -> Option<String> {
    let after = line.split_once(key)?.1;
    let after = after.split_once('=')?.1;
    let start = after.find('"')? + 1;
    let rest = after.get(start..)?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Classify a TOML section header. Returns `(is_dependency_table, explicit_name)`,
/// where `explicit_name` is set for `[dependencies.foo]` / `[*.dependencies.foo]`.
fn parse_dep_header(header: &str) -> (bool, Option<String>) {
    let inner = header.trim().trim_start_matches('[').trim_end_matches(']');
    let segments: Vec<&str> = inner.split('.').collect();
    let dep_pos = segments.iter().position(|s| {
        matches!(
            s.trim(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        )
    });
    match dep_pos {
        Some(pos) => {
            let name = segments
                .get(pos + 1)
                .map(|s| s.trim().trim_matches('\'').trim_matches('"').to_string());
            (true, name)
        }
        None => (false, None),
    }
}

/// The crate that owns a file under `crates/`, i.e. the first path segment after it.
fn crate_name_for(file: &Path, crates_dir: &Path) -> Option<String> {
    file.strip_prefix(crates_dir)
        .ok()?
        .components()
        .next()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
}

/// Print an OK line or the list of violations for one lint.
fn report(task: &str, kind: &str, violations: &[Violation]) {
    if violations.is_empty() {
        println!("xtask {task}: OK — no {kind} found.");
        return;
    }
    eprintln!(
        "xtask {task}: FAILED — found {} {kind}(s):",
        violations.len()
    );
    for (path, line, token) in violations {
        eprintln!("  {}:{}: {}", path.display(), line, token);
    }
}

/// Collect every file under `root` matching `pred`, skipping `target/`, `.git/`,
/// and `reference/`.
fn files_named(root: &Path, pred: impl Fn(&Path) -> bool + Copy) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_files(root, pred, &mut out);
    out
}

fn collect_files(dir: &Path, pred: impl Fn(&Path) -> bool + Copy, out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let skip = matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("target" | ".git" | "reference")
            );
            if !skip {
                collect_files(&path, pred, out);
            }
        } else if pred(&path) {
            out.push(path);
        }
    }
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some(ext)
}

fn file_name_is(path: &Path, name: &str) -> bool {
    path.file_name().and_then(|n| n.to_str()) == Some(name)
}
