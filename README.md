# Crucible

A from-scratch, multi-tenant, **air-gapped LLM inference engine** in Rust. It loads a
quantized GGUF model and emits tokens — like `llama.cpp` or `vLLM` — with three
**design goals** nothing else combines (these are the target; see *Status* for what is
actually built today):

1. **Built from raw math.** Every GEMM, attention head, normalization, and sampler is
   hand-written. No PyTorch, no libtorch, no Python, no BLAS in the shipped engine.
2. **Multi-tenant cryptographic isolation.** Each tenant gets a physically segregated,
   cryptographically tagged KV-cache namespace, so Tenant A's context will be provably
   unable to influence Tenant B's completions. (Design target — the enforcing machinery
   lands in a later milestone; see [ISOLATION_MODEL.md](ISOLATION_MODEL.md).)
3. **Zero outbound traffic by design.** No code path can open an outbound connection.
   Networking is confined to one audited crate that binds inbound-only.

The project constitution lives in [CLAUDE.md](CLAUDE.md) and is binding. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the component map and `unsafe` inventory,
[ISOLATION_MODEL.md](ISOLATION_MODEL.md) for the formal guarantee, and
[BENCHMARKS.md](BENCHMARKS.md) for measured results.

## Status

**Milestone 0 — scaffold.** A 13-crate Cargo virtual workspace plus an `xtask` dev
runner. Every crate compiles green and offline with **zero external dependencies**;
real functionality lands milestone by milestone. The workspace lints already encode
parts of the constitution (`unsafe` denied outside three crates; every public item
documented).

## Build & check

```bash
cargo build --all-targets                                      # compile everything
cargo test --all                                               # run unit tests
cargo fmt --all --check                                        # formatting gate
cargo clippy --all-targets --all-features -- -D warnings       # lint gate
cargo xtask lint-no-outbound                                   # zero-outbound gate (§2.2)
cargo xtask lint-all                                           # + forbidden-deps (§2.1) & unsafe-allow (§2.3)
cargo run -p crucible-server                                   # run the (stub) server binary
```

## Layout

```
crates/
  crucible-core        dtypes, tensors, SIMD GEMM, softmax, FlashAttention tiling
  crucible-gguf        GGUF parser, mmap loader, dequantization
  crucible-tokenizer   BPE tokenizer
  crucible-model       RoPE, attention, FFN, RMSNorm, LM head
  crucible-cache       paged KV cache + per-tenant page table   (isolation)
  crucible-sampler     greedy / temperature / top-K / top-P / min-P
  crucible-tenant      256-bit identity + AES-256 page tags      (isolation)
  crucible-scheduler   within-tenant continuous batching
  crucible-specdec     speculative decoding (draft/verify)
  crucible-engine      orchestration
  crucible-net         the ONLY networking crate (axum + tonic, inbound-only)
  crucible-metal       optional Metal GPU kernels (feature `metal`)
  crucible-server      binary: config, CLI, wiring
xtask/                 dev tasks: lint-no-outbound, lint-deps
```
