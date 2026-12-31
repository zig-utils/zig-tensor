//! Unified compute backend seam (`cpu_simd`, `accelerate`, `metal`, plus future `vulkan`/`cuda`).
//! Keeps `zig-ml` and `zig-vision` completely backend-agnostic while allowing Linux NVIDIA/AMD
//! GPU compute backends to drop in without touching model or trainer code.
const std = @import("std");
const build_options = @import("build_options");
const cpu = @import("cpu.zig");
const gemm = @import("gemm.zig");
const ops = @import("ops.zig");
const metal = @import("metal.zig");

pub const BackendKind = enum(u8) {
    cpu_simd = 0,
    accelerate = 1,
    metal = 2,
    vulkan = 3,
    cuda = 4,

    pub fn name(self: BackendKind) []const u8 {
        return switch (self) {
            .cpu_simd => "cpu-simd",
            .accelerate => "apple-accelerate",
            .metal => "apple-metal",
            .vulkan => "vulkan",
            .cuda => "cuda",
        };
    }
};

pub const BackendInfo = struct {
    kind: BackendKind,
    cpu_variant: cpu.Variant,
    has_accelerate: bool,
    has_metal: bool,
    gpu_available: bool,
};

/// Detect the highest-throughput available compute backend on this host.
pub fn detectBest() BackendInfo {
    const has_metal_gpu = build_options.use_metal and metal.isAvailable();
    const kind: BackendKind = if (has_metal_gpu)
        .metal
    else if (build_options.use_accelerate)
        .accelerate
    else
        .cpu_simd;

    return .{
        .kind = kind,
        .cpu_variant = cpu.detect(),
        .has_accelerate = build_options.use_accelerate,
        .has_metal = build_options.use_metal,
        .gpu_available = has_metal_gpu,
    };
}

/// Dispatch row-major SGEMM through the active compute backend.
pub fn sgemmDispatch(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: []const f32,
    lda: usize,
    b: []const f32,
    ldb: usize,
    beta: f32,
    c: []f32,
    ldc: usize,
) void {
    gemm.sgemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Dispatch GELU activation in place through the active compute backend.
pub fn geluInplaceDispatch(x: []f32) void {
    ops.geluInplace(x);
}

/// Dispatch LayerNorm through the active compute backend.
pub fn layerNormDispatch(
    x: []const f32,
    gamma: []const f32,
    beta: []const f32,
    y: []f32,
    rows: usize,
    d: usize,
    eps: f32,
) void {
    ops.layerNorm(x, gamma, beta, y, rows, d, eps);
}

test "detectBest returns valid backend info and dispatches sgemm" {
    const info = detectBest();
    try std.testing.expect(info.kind.name().len > 0);
    const a = [_]f32{ 1, 2, 3, 4 };
    const b = [_]f32{ 5, 6, 7, 8 };
    var c = [_]f32{ 0, 0, 0, 0 };
    sgemmDispatch(false, false, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &c, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 19.0), c[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), c[3], 1e-5);
}
