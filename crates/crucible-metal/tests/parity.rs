//! GPU↔CPU parity for `matmul_bt`. Runs the kernel and checks it against the CPU reference on a
//! host with a live Metal device; **skips** (never fails) where no device is present (headless/CI).
//! Gated on the `metal` feature AND a macOS target (the kernel only exists there), so the default
//! test build — and any non-macOS build — compiles it to nothing.
#![cfg(all(feature = "metal", target_os = "macos"))]

use crucible_metal::{MetalContext, MetalError};

/// Deterministic pseudo-random `f32`s in roughly `[-4, 4)` — a seeded LCG, no `rand` dependency,
/// reproducible per §2.5 (so a parity failure is always the same inputs).
fn gen(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (s >> 33) as u32; // top 31 bits → decorrelated low bits
            (bits % 1000) as f32 * 0.008 - 4.0
        })
        .collect()
}

#[test]
fn matmul_bt_matches_cpu_or_skips() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        // No GPU in this environment — a legitimate limitation, not a failure.
        Err(MetalError::NoDevice) => {
            eprintln!("SKIP matmul_bt parity: no Metal device present in this environment");
            return;
        }
        // A device exists but the kernel/pipeline failed to build → a real bug; fail loudly on
        // exactly the hosts that have a GPU.
        Err(e) => panic!("Metal device present but kernel setup failed (bug): {e}"),
    };

    // (m, k, n): asymmetric (catches a transpose / row-col swap, since m≠n); m=1 (the decode-time
    // shape); k=1 / n=1 degenerate dims; 16×16 (one threadgroup edge); 17×20 and 20×18 which are
    // > 16 and not multiples of 16 — so the rounded-up 2-D grid spawns guard-only threads in BOTH
    // dims, exercising the `i>=m || j>=n` bounds guard and multi-threadgroup tiling; and a larger
    // k (512) where the GPU's sequential fp sum diverges most from the CPU SIMD reduction.
    let shapes = [
        (5usize, 7usize, 6usize),
        (1, 8, 4),
        (4, 1, 3),
        (3, 5, 1),
        (16, 4, 16),
        (17, 3, 20),
        (20, 9, 18),
        (2, 512, 4),
    ];

    for (si, &(m, k, n)) in shapes.iter().enumerate() {
        let a = gen(si as u64 * 2 + 1, m * k);
        let b = gen(si as u64 * 2 + 2, n * k);

        let gpu = ctx.matmul_bt(&a, &b, m, k, n).expect("gpu matmul_bt");
        let mut cpu = vec![0.0f32; m * n];
        crucible_core::matmul_bt(&a, &b, &mut cpu, m, k, n).expect("cpu matmul_bt");

        // Mixed abs/rel bound: GPU sequential accumulation vs CPU 4-lane FMA reduction diverge with
        // k and element magnitude, so scale the tolerance by the CPU value instead of a flat 1e-3
        // (which would be both too tight at large k and too loose for tiny outputs).
        let max_rel = gpu
            .iter()
            .zip(&cpu)
            .map(|(g, c)| (g - c).abs() / (1.0 + c.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel < 1e-3,
            "shape {m}x{k}x{n}: max rel diff {max_rel} >= 1e-3\ngpu = {gpu:?}\ncpu = {cpu:?}"
        );
    }
}
