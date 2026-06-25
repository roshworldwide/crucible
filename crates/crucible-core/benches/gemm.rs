//! Criterion benchmarks for the `crucible-core` SIMD primitives.
//!
//! Run with `cargo bench -p crucible-core`. Reported throughput for `matmul_bt` is
//! in FLOP/s (`2*m*k*n` per call); for `dot` it is elements/s. The `scalar` dot
//! baseline is reimplemented here so the SIMD speedup is visible without exposing
//! crate internals.

// The `criterion_group!`/`criterion_main!` macros expand to undocumented `pub`
// items; allow `missing_docs` for this bench harness (it is not public API).
#![allow(missing_docs)]

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use crucible_core::{dot, matmul_bt};
use std::hint::black_box;

/// FMA-free scalar dot, mirroring `crucible_core`'s internal reference, for the
/// speedup baseline.
fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (x, y)| acc + x * y)
}

fn bench_dot(c: &mut Criterion) {
    let n = 2048usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
    let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).cos()).collect();

    let mut group = c.benchmark_group("dot");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("simd", |bn| {
        bn.iter(|| black_box(dot(black_box(&a), black_box(&b))));
    });
    group.bench_function("scalar", |bn| {
        bn.iter(|| black_box(scalar_dot(black_box(&a), black_box(&b))));
    });
    group.finish();
}

fn bench_matmul_bt(c: &mut Criterion) {
    // (m, k, n): single decode token, a small prefill batch, and an attention-ish tile.
    let shapes = [
        (1usize, 2048usize, 2048usize),
        (32, 2048, 2048),
        (128, 128, 128),
    ];

    let mut group = c.benchmark_group("matmul_bt");
    for &(m, k, n) in &shapes {
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.001).sin()).collect();
        let b: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.001).cos()).collect();
        let mut out = vec![0.0f32; m * n];

        group.throughput(Throughput::Elements((2 * m * k * n) as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{m}x{k}x{n}")),
            &(m, k, n),
            |bn, &(m, k, n)| {
                bn.iter(|| {
                    // Dimensions are valid by construction; discard the always-Ok result
                    // (no unwrap/expect — denied in non-test code by §2.6).
                    let _ = matmul_bt(black_box(&a), black_box(&b), black_box(&mut out), m, k, n);
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_dot, bench_matmul_bt);
criterion_main!(benches);
