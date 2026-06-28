# Crucible

A multi-tenant, air-gapped LLM inference engine written from scratch in Rust.

> Crucible loads a quantized GGUF model and a prompt and emits tokens — the same job as `llama.cpp` or `vLLM` — but with three properties nothing else has: it is built from raw math (no PyTorch, no BLAS), it gives each tenant cryptographically isolated KV-cache memory, and it has no code path that can open an outbound connection.

---

## Why Crucible

**1. Built from raw math.** Every matrix multiply, attention head, normalization, and sampler is hand-written. There is **no PyTorch, no libtorch, no Python, and no BLAS in the shipped engine**. GEMM is hand-written with `std::arch` SIMD — a 4-lane NEON FMA kernel on Apple Silicon (aarch64) with a portable scalar fallback elsewhere. (AVX2 is the named x86 target in the spec; today the only intrinsic path in source is NEON, with the scalar fallback covering everything else.) Crypto is pure Rust too — `aes`, `rand_chacha`, `sha2`, `subtle` — with no OpenSSL and no `ring`.

**2. Multi-tenant cryptographic isolation.** Each tenant gets a KV-cache namespace that is cryptographically tagged and physically segregated. The formal guarantee is:

> ∀ page p, ∀ tenants A ≠ B: a computation owned by tenant A can never read or write a page allocated to tenant B.

Equivalently, tenant outputs are non-interfering: Tenant B's completions are a function only of B's own prompts, parameters, and seed — never of any other tenant's context, even when A and B share the same process and physical memory. **The allocator is the wall; the AES-256 page tag is the seal.** Each tenant owns a disjoint range of physical page IDs, and no public cache method accepts a raw physical page id — a caller can only name a *logical* page resolved through its own per-tenant page table, so a tenant cannot even name another tenant's page. The explicit `range.contains(physical)` check is a redundant cross-check, not the wall itself. Each page additionally carries a keyed CBC-MAC over `(tenant_id, logical_page, contents)` under the tenant's secret key, verified in constant time on every read. Requests from different tenants are **never** combined in a single attention computation.

**3. Zero outbound traffic by design.** There is no code path that can open an outbound connection. Networking is confined to one audited crate (`crucible-net`), which **binds/listens inbound only** — no `connect()`, no DNS, no HTTP client anywhere — and logs all well-formed routed I/O to a `tracing` audit log. This is a code-structural guarantee (CI-enforced) plus OS-level defense-in-depth in deployment; it is **not** a hardware claim by the code alone.

---

## Architecture

The request flows top to bottom:

```
Client (HTTP)
   → API Layer            [crucible-net]       axum, inbound-only, audit log
   → Tenant Registry      [crucible-tenant]    256-bit identity (ChaCha20 CSPRNG), in-memory
   → Scheduler            [crucible-scheduler] within-tenant continuous batching, priority, preemption
   → Paged KV Cache Mgr   [crucible-cache]     per-tenant page table, AES-256 tags, LRU within namespace
   → Inference Engine     [crucible-model]     Tokenizer→Embed→[block: RoPE·Attn·FFN·RMSNorm]→LMHead→Sampler
                          [crucible-specdec]   speculative decoding (draft→verify)
   → Model Loader         [crucible-gguf]      GGUF parse, mmap, Q4_K_M/Q8_0/FP16/FP32
```

The dependency graph *is* the architecture: only `crucible-net` can reach the network, and isolation logic lives only in `crucible-cache` + `crucible-tenant`.

| Crate | Responsibility | May use net? | May use `unsafe`? |
|---|---|---|---|
| `crucible-core` | dtypes, tensors, hand-written SIMD math, GEMM, softmax, FlashAttention tiling | no | yes (SIMD) |
| `crucible-gguf` | GGUF binary parser, `mmap` loader, dequantization (Q4_K_M/Q8_0/FP16/FP32) | no | yes (mmap) |
| `crucible-tokenizer` | SentencePiece (SPM / llama-type) tokenizer; special-token-aware parsing deferred | no | no |
| `crucible-model` | model config, weights, RoPE, attention, FFN (SwiGLU), RMSNorm, blocks, LM head | no | no |
| `crucible-cache` | paged KV cache: page allocator, per-tenant page table, LRU eviction | no | no |
| `crucible-sampler` | greedy, temperature, top-K, top-P, min-P; explicitly seeded RNG | no | no |
| `crucible-tenant` | tenant registry, 256-bit identities (ChaCha20), AES-256 page tags | no | no |
| `crucible-scheduler` | within-tenant continuous batching, priority queues, preemption | no | no |
| `crucible-specdec` | speculative decoding (draft then verify) | no | no |
| `crucible-engine` | orchestration: ties model, cache, scheduler, sampler together | no | no |
| `crucible-net` | **the only** networking crate: axum (HTTP), inbound-only, audit log | **yes** | no |
| `crucible-metal` | optional Metal GPU kernels for Apple Silicon (feature `metal`) | no | yes (FFI) |
| `crucible-server` | server binary: TOML config, CLI, engine wiring | via `crucible-net` | no |

(`xtask` is a dev/lint task crate, not one of the 13 shipped crates.)

---

## The constitution

These are non-negotiable invariants, each backed by a CI lint in `xtask`:

- **No forbidden dependencies.** No `torch`/`libtorch`/`tch`/`candle`/`ort`(ONNX)/Python; no BLAS/LAPACK/MKL/OpenBLAS/cuBLAS/Accelerate; no OpenSSL or `ring`. Enforced by `cargo xtask lint-deps`, which scans every `Cargo.toml` **and** `Cargo.lock` for forbidden resolved names — defeating `package =` renames, `[patch]`/`[replace]` overrides, and transitive pulls.
- **Zero-outbound networking.** Only `crucible-net` may reference `std::net`/`tokio::net`/`hyper`/`axum`/`tonic` or any socket type. Sockets bind/listen only. Enforced by `cargo xtask lint-no-outbound` (a deliberately over-flagging substring denylist over the whole workspace; the `Cargo.lock` scan is the strong backstop).
- **Memory safety.** `unsafe_code = "deny"` workspace-wide. Only three crates (`crucible-core`, `crucible-gguf`, and `crucible-metal`) contain any `unsafe` (SIMD, `mmap`, Metal FFI), each `unsafe` block carrying a `// SAFETY:` comment. Enforced by `cargo xtask lint-unsafe-allow`.
- **The isolation invariant.** Each tenant owns a disjoint physical page range; the page table rejects any access outside the caller's range; no cross-tenant batching. Backed by debug assertions on every allocate/free/read/write and by `proptest`.
- **Determinism.** Greedy decoding is intended to be bit-identical to `llama.cpp`; sampling is reproducible from an explicitly seeded RNG (`(prompt, seed, params)` → same tokens); softmax subtracts the row max before `exp`.
- **Hygiene.** No `unwrap()`/`expect()`/`panic!` in library code (`Result` + `thiserror`); `clippy -D warnings` and `cargo fmt --check` must pass; every public item is documented.

---

## Technology

| Concern | Choice | Why |
|---|---|---|
| Language | Rust (stable, pinned `1.96.0`) | memory safety underpins the isolation guarantee; no GC pauses |
| Math | hand-written SIMD via `std::arch` (NEON; AVX2 named target) | control, zero deps, auditable, air-gap |
| Model format | GGUF | largest ready-model ecosystem; single quantized file |
| GPU (optional) | Metal (`metal` crate), feature-gated | Apple Silicon, no proprietary driver |
| KV cache | custom page allocator | isolation invariants live in the allocator |
| API | `axum` (HTTP) on Tokio | async, safe, same ecosystem |
| Config | TOML + `serde` | human-auditable |
| Tests | `proptest` (invariants) + `criterion` (benches) | random-input safety + rigorous perf numbers |
| Logging | `tracing` | structured, async-safe, doubles as audit log |
| Crypto | `aes` (AES-256) + `rand_chacha` (CSPRNG) | pure Rust, no C, fully auditable |

---

## Build, test, run

The Definition-of-Done gate (mirrors CI):

```bash
cargo build --all-targets
cargo test --all
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --all --check
cargo xtask lint-all      # lint-no-outbound (§2.2) + lint-deps (§2.1) + lint-unsafe-allow (§2.3)
```

Run an individual lint or the core benches:

```bash
cargo xtask lint-no-outbound
cargo bench -p crucible-core
```

Optional Metal GPU kernels (macOS / Apple Silicon only):

```bash
cargo clippy -p crucible-metal --all-targets --features metal -- -D warnings
cargo test -p crucible-metal --features metal -- --nocapture
```

Run the server:

```bash
cargo run -p crucible-server -- --config crucible.toml
```

CI is GitHub Actions (`.github/workflows/ci.yml`) with two jobs: a `gate` on `ubuntu-latest` (fmt, clippy, build, test, `xtask lint-all`) and a `metal-gate-macos` on `macos-14` that builds and tests `crucible-metal --features metal`. The Metal GPU parity test runs only if the runner exposes a Metal device and **skips cleanly** (does not fail) when headless.

---

## What's implemented / verified

Milestones M0 through M13 are committed — all 13 crates are real, and the full request flow (HTTP → `crucible-net` → tenant registry → scheduler → engine → model) is wired end to end into an air-gapped daemon. Verified component behavior includes:

- **Multi-tenant non-interference.** `crucible-cache/tests/isolation.rs` runs a `proptest` (`isolation_invariant_holds`, 150 cases, sequences of up to 300 tenant ops) through the public API against a shadow model, asserting after every step that ranges are pairwise disjoint, every page-table/owner entry stays within its tenant's range, and a read returns the tenant's own data or zeros — never another tenant's. Frames are zeroed on alloc. An explicit `cross_tenant_no_contamination` test covers the A/B case.
- **End-to-end output non-interference (M11).** `crucible-engine`'s `MultiTenantEngine` interleaves two tenants' requests through the scheduler and asserts each output is bit-identical to running that request alone.
- **Attention / RoPE parity to 1e-3.** `crucible-model/tests/parity.rs` (`rope_matches_numpy_reference`, `attention_matches_numpy_reference`) checks against checked-in **numpy** reference fixtures (CI runs no Python), with grouped-query (GQA) causal attention and the interleaved "NORM" RoPE convention used by `llama.cpp` for Llama.
- **Sampler laws.** `temperature == 0` ⇒ argmax; top-K keeps exactly K; seeded sampling reproducible; a `proptest` (`always_in_range`) guarantees the result is always a valid id in `[0, vocab)`.
- **Speculative-decoding losslessness (M10).** The standalone accept/reject/resample step is proven per-position (acceptance probability equals overlap `Σ min(p, q)`), including at positions > 0 and at the bonus position.
- **Scheduler no-starvation.** `low_priority_tenant_is_never_starved`, plus `proptest` invariants and determinism tests; priority aging gives a provable no-starvation bound.
- **GGUF dequant.** Hand-traced tests for Q4_K, Q6_K, Q8_0, and F16, plus `never_panics` proptests. Supported types: F32, F16, Q8_0, Q4_K, Q6_K (covering `Q4_K_M/Q8_0/FP16/FP32`).
- **Tenant identity & GPU parity.** Deterministic-from-seed registry and AES-256 tag roundtrip proptests; the `crucible-metal` `matmul_bt` kernel is parity-verified against the CPU reference to `< 1e-3` on Apple M3 hardware (skips cleanly with `SKIP matmul_bt parity: no Metal device present in this environment` when no device is available).
- **End-to-end daemon (M12).** `crucible-server/tests/e2e.rs` drives the handler path over a toy in-process GGUF (1-layer Llama, d=4, 8-token SPM vocab), asserting that distinct tenants with identical inputs produce identical, uncontaminated completions (`a.completion == b.completion`).

The only **measured** performance data are the M1a core-kernel microbenchmarks in `BENCHMARKS.md` (Apple Silicon, stable 1.96.0, `opt-level=3`, criterion medians), e.g. a NEON `dot` of length 2048 at roughly 3× the scalar baseline. These are an explicitly **naive, unblocked, single-threaded** dot-per-element GEMM — order-of-magnitude, not tuned. Register blocking, tiling, and threading are future perf work.

---

## Status & limitations

This section is deliberately honest about what is *not* done.

- **Greedy bit-identical to `llama.cpp` is the headline correctness target, but is not yet demonstrated.** It is blocked on a real GGUF model fixture that is not in the repo and is an explicit later integration milestone. What is verified today is a 1e-3 parity check for RoPE and attention against an independent numpy reference — not the `llama.cpp` bit-identical greedy test.
- **Most performance numbers are unmeasured.** End-to-end decode throughput (prefill and decode tokens/s), RoPE bench timing, multi-tenancy overhead (single-tenant vs 8-tenant delta, AES-256 page-tag per-page cost), and **all** Metal GPU throughput rows are still `<measured>` placeholders in `BENCHMARKS.md`. No real-model throughput has been measured (it needs a GGUF fixture plus an optimized GEMM). No GPU speedup is claimed until measured. This README states none of those numbers as fact.
- **KV physical segregation is not yet wired into the forward pass.** The model currently reads KV as a contiguous slice while the paged cache scatters it; physically segregating KV into `crucible-cache`'s tenant pages within attention needs a KV-access rework and is the remaining integration step. Today's memory/output non-interference rests on **per-request private caches and samplers**, not on the paged physical pages within the live forward pass. The disjoint-range allocator + AES-256 tag is enforced and proptested for the **standalone** cache and adds defense-in-depth.
- **Speculative decoding runs no model.** `crucible-specdec` is the standalone, proven-lossless accept/reject/resample algorithm over probability distributions; integration with a draft+main forward pass is future work.
- **gRPC (tonic) is deferred.** Only HTTP via `axum` exists in `crucible-net`, intentionally avoiding the TLS/protoc surface.
- **Tenant auth is auto-register-per-credential.** A first-seen `x-crucible-tenant` credential mints a fresh 256-bit identity and always resolves to the same isolated namespace, but a configured allowlist that rejects unknown credentials (→ 401) is future work. The server does not authenticate the operator — that is the deployment's responsibility.
- **Audit scope.** Only well-formed, routed HTTP requests (including 401/400/500/404/405) are recorded; connection-level and malformed-frame events below the router are out of scope.
- **Tenant removal reserves, does not reclaim.** `remove_tenant` frees pages and clears ownership but keeps the physical range reserved, so a removed tenant's frames can never be reassigned. Range reclamation (compaction / free-range allocator) is future work; current behavior is safe but not space-optimal.
- **Tokenizer / model coverage.** The SentencePiece/SPM (llama-type) family is implemented (Mistral / Llama 2), with special-token-aware parsing deferred; the implemented path is SPM encode + byte-fallback decode with roundtrip. Only the `llama` architecture string is accepted; Mistral and Qwen2 are named targets because they share the Llama architecture, but no model-specific code exists and no real model has been run through the engine. Big-endian GGUF is not supported. Only SwiGLU FFN is implemented (ReLU FFN is deferred). On-the-fly dequant is not implemented — weights are fully dequantized to f32 at load time.
- **Out of scope.** Side-channel hardening (timing, cache-occupancy, Spectre-class leaks) is explicitly out of scope / future work — the guarantee covers memory + output non-interference only. "Zero outbound" is code-structural plus deployment defense-in-depth, not a hardware claim. The OS, the Rust compiler, and the hardware are trusted. **Crucible does inference, not training.**

---

## Repository layout

```
crates/
  crucible-core        crucible-cache       crucible-specdec
  crucible-gguf        crucible-sampler     crucible-engine
  crucible-tokenizer   crucible-tenant      crucible-net
  crucible-model       crucible-scheduler   crucible-metal
  crucible-server
xtask/                 # dev/lint task runner (lint-no-outbound, lint-deps, lint-unsafe-allow)
Cargo.toml             # Cargo virtual workspace
Cargo.lock             # committed
ARCHITECTURE.md  ISOLATION_MODEL.md  BENCHMARKS.md  CLAUDE.md
```

## License

No license file is present in the repository yet; licensing is **to be determined**. Until a `LICENSE` file is added, no license is granted — please open an issue if you need clarity on usage terms.