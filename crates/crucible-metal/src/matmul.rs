//! A Metal GPU `matmul_bt` kernel matching `crucible_core::matmul_bt`.

use std::ffi::c_void;

use metal::{
    CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};

use crate::error::MetalError;

/// MSL source for the matmul kernel, compiled from source at runtime via the Metal framework
/// (no standalone Metal Toolchain CLI is required). One thread computes one output element; the
/// `i >= m || j >= n` guard discards threads from the rounded-up dispatch grid.
const MATMUL_BT_MSL: &str = r"
#include <metal_stdlib>
using namespace metal;

struct Dims { uint m; uint k; uint n; };

// c[i,j] = sum_l a[i*k + l] * b[j*k + l]   (b is B-transposed: [n,k] row-major)
kernel void matmul_bt(
    device const float*  a    [[buffer(0)]],
    device const float*  b    [[buffer(1)]],
    device       float*  c    [[buffer(2)]],
    constant     Dims&   dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint i = gid.y;   // row of A   (0..m)
    const uint j = gid.x;   // row of Bt  (0..n)
    if (i >= dims.m || j >= dims.n) { return; }
    const uint k = dims.k;
    float acc = 0.0f;
    for (uint l = 0; l < k; ++l) {
        acc += a[i * k + l] * b[j * k + l];
    }
    c[i * dims.n + j] = acc;
}
";

/// Owns the Metal device, command queue, and compiled `matmul_bt` pipeline. Construct once and
/// reuse across calls. Not `Send`/`Sync` — Metal objects are not thread-safe handles.
pub struct MetalContext {
    device: Device,
    queue: CommandQueue,
    pipeline: ComputePipelineState,
}

impl MetalContext {
    /// Acquires the default Metal device, compiles the kernel from MSL source at runtime, and
    /// builds its compute pipeline.
    ///
    /// # Errors
    /// [`MetalError::NoDevice`] if no Metal device is present (headless/CI — not a bug);
    /// [`MetalError::Compile`] / [`MetalError::PipelineCreation`] if, on a host that *does* have a
    /// device, the kernel fails to compile or the pipeline cannot be built (a real defect).
    pub fn new() -> Result<Self, MetalError> {
        let device = Device::system_default().ok_or(MetalError::NoDevice)?;
        let library = device
            .new_library_with_source(MATMUL_BT_MSL, &CompileOptions::new())
            .map_err(MetalError::Compile)?;
        let function = library
            .get_function("matmul_bt", None)
            .map_err(MetalError::PipelineCreation)?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(MetalError::PipelineCreation)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }

    /// Computes `C[m,n] = A[m,k] · Bᵀ` on the GPU, with `b` stored `[n,k]` row-major — the same
    /// layout as [`crucible_core::matmul_bt`], agreeing to ~`1e-3` (GPU fp summation order differs
    /// from the CPU SIMD reduction, so the result is not bit-identical).
    ///
    /// # Errors
    /// [`MetalError::ZeroDim`] if any dimension is zero (or a product overflows), or
    /// [`MetalError::DimensionMismatch`] if `a.len() != m*k` or `b.len() != n*k`.
    pub fn matmul_bt(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, MetalError> {
        if m == 0 || k == 0 || n == 0 {
            return Err(MetalError::ZeroDim {
                context: "m, k, n must all be > 0",
            });
        }
        let expect_a = m.checked_mul(k).ok_or(MetalError::ZeroDim {
            context: "m*k overflow",
        })?;
        if a.len() != expect_a {
            return Err(MetalError::DimensionMismatch {
                expected: expect_a,
                actual: a.len(),
                context: "a",
            });
        }
        let expect_b = n.checked_mul(k).ok_or(MetalError::ZeroDim {
            context: "n*k overflow",
        })?;
        if b.len() != expect_b {
            return Err(MetalError::DimensionMismatch {
                expected: expect_b,
                actual: b.len(),
                context: "b",
            });
        }
        let out_len = m.checked_mul(n).ok_or(MetalError::ZeroDim {
            context: "m*n overflow",
        })?;

        let shared = MTLResourceOptions::StorageModeShared;
        // `new_buffer_with_data` copies the slice into a freshly-allocated Shared buffer during
        // the call (the pointer is not retained), so passing the borrowed slices is sound.
        let buf_a = self.device.new_buffer_with_data(
            a.as_ptr().cast::<c_void>(),
            a.len() as u64 * 4,
            shared,
        );
        let buf_b = self.device.new_buffer_with_data(
            b.as_ptr().cast::<c_void>(),
            b.len() as u64 * 4,
            shared,
        );
        let buf_c = self.device.new_buffer(out_len as u64 * 4, shared);
        let dims = [m as u32, k as u32, n as u32];
        let buf_dims = self
            .device
            .new_buffer_with_data(dims.as_ptr().cast::<c_void>(), 12, shared);

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(&buf_a), 0);
        encoder.set_buffer(1, Some(&buf_b), 0);
        encoder.set_buffer(2, Some(&buf_c), 0);
        encoder.set_buffer(3, Some(&buf_dims), 0);
        // 2-D grid (x = output column 0..n, y = output row 0..m), rounded up to whole threadgroups.
        let threadgroup = MTLSize::new(16, 16, 1);
        let groups = MTLSize::new((n as u64).div_ceil(16), (m as u64).div_ceil(16), 1);
        encoder.dispatch_thread_groups(groups, threadgroup);
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        let mut out = vec![0.0f32; out_len];
        // SAFETY: `buf_c` was allocated with `out_len * 4` bytes and StorageModeShared (host-
        // visible). The GPU write completed (`wait_until_completed` returned), so `contents()`
        // points to `out_len` fully-initialized, non-aliased `f32`s; we only read them.
        unsafe {
            let src = std::slice::from_raw_parts(buf_c.contents().cast::<f32>(), out_len);
            out.copy_from_slice(src);
        }
        Ok(out)
    }
}
