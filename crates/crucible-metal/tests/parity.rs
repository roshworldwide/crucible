//! GPU↔CPU parity for `matmul_bt`. Runs the kernel and checks it against the CPU reference on a
//! host with a live Metal device; **skips** (never fails) where no device is present (headless/CI).
//! The whole file is `metal`-feature-gated, so the default test build compiles it to nothing.
#![cfg(feature = "metal")]

use crucible_metal::{MetalContext, MetalError};

#[test]
fn matmul_bt_matches_cpu_or_skips() {
    let (m, k, n) = (5usize, 7usize, 6usize);
    // Deterministic, non-trivial inputs (no rand dependency needed).
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.5)
        .collect();
    let b: Vec<f32> = (0..n * k)
        .map(|i| ((i * 53 % 23) as f32 - 11.0) * 0.5)
        .collect();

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

    let gpu = ctx.matmul_bt(&a, &b, m, k, n).expect("gpu matmul_bt");
    let mut cpu = vec![0.0f32; m * n];
    crucible_core::matmul_bt(&a, &b, &mut cpu, m, k, n).expect("cpu matmul_bt");

    let max_diff = gpu
        .iter()
        .zip(&cpu)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "GPU/CPU max abs diff {max_diff} >= 1e-3\ngpu = {gpu:?}\ncpu = {cpu:?}"
    );
}
