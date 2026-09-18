#![cfg(all(feature = "metal", target_os = "macos"))]

use crucible_metal::{MetalContext, MetalError};

fn gen(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (s >> 33) as u32;
            (bits % 1000) as f32 * 0.008 - 4.0
        })
        .collect()
}

#[test]
fn matmul_bt_matches_cpu_or_skips() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(MetalError::NoDevice) => {
            eprintln!("SKIP matmul_bt parity: no Metal device present in this environment");
            return;
        }
        Err(e) => panic!("Metal device present but kernel setup failed (bug): {e}"),
    };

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
