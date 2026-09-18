use std::path::{Path, PathBuf};
use std::process::ExitCode;

const FORBIDDEN_NET_SYMBOLS: &[&str] = &[
    "std::net",
    "tokio::net",
    "async_std::net",
    "smol::net",
    "async_net",
    "mio::net",
    "socket2",
    "std::os::unix::net",
    "TcpStream",
    "TcpListener",
    "UdpSocket",
    "SocketAddr",
    ".connect(",
    "connect_timeout",
    "to_socket_addrs",
    "lookup_host",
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
    "hickory",
    "trust_dns",
    "native_tls",
    "rustls",
    "openssl",
];

const FORBIDDEN_DEPS: &[&str] = &[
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
    "tokenizers",
    "sentencepiece",
    "sentencepiece-sys",
    "esaxx-rs",
    "safetensors",
    "pyo3",
    "cpython",
    "rustpython",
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
    "cublas",
    "cudarc",
    "cuda-sys",
    "rustacuda",
    "cust",
    "libloading",
    "openssl",
    "openssl-sys",
    "ring",
    "boring",
    "boring-sys",
    "aws-lc-rs",
    "aws-lc-sys",
    "libsodium-sys",
    "sodiumoxide",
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
    "reqwest",
];

const UNSAFE_ALLOWED_CRATES: &[&str] = &["crucible-core", "crucible-gguf", "crucible-metal"];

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

fn workspace_root() -> Option<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
}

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

fn lint_deps(root: &Path) -> bool {
    let mut violations = Vec::new();
    for manifest in files_named(root, |p| file_name_is(p, "Cargo.toml")) {
        scan_manifest_for_deps(&manifest, &mut violations);
    }
    scan_lockfile_for_deps(&root.join("Cargo.lock"), &mut violations);
    report("lint-deps", "forbidden dependency", &violations);
    violations.is_empty()
}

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
            let name = trimmed[..eq]
                .trim()
                .split('.')
                .next()
                .unwrap_or("")
                .trim()
                .trim_matches('"');
            push_if_forbidden(path, idx, name, out);
        }
        if let Some(renamed) = quoted_value_after(trimmed, "package") {
            push_if_forbidden(path, idx, &renamed, out);
        }
    }
}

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

fn push_if_forbidden(path: &Path, idx: usize, name: &str, out: &mut Vec<Violation>) {
    if FORBIDDEN_DEPS.contains(&name) {
        out.push((path.to_path_buf(), idx + 1, name.to_string()));
    }
}

fn quoted_value_after(line: &str, key: &str) -> Option<String> {
    let after = line.split_once(key)?.1;
    let after = after.split_once('=')?.1;
    let start = after.find('"')? + 1;
    let rest = after.get(start..)?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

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

fn crate_name_for(file: &Path, crates_dir: &Path) -> Option<String> {
    file.strip_prefix(crates_dir)
        .ok()?
        .components()
        .next()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
}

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
