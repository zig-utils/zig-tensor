//! Versioned C99 ABI for `zig-tensor` (`zt_*_v1`).
const std = @import("std");
const tensor = @import("tensor");

pub const Status = enum(c_int) {
    ok = 0,
    invalid_argument = 1,
    invalid_format = 2,
    out_of_memory = 3,
};

pub const Capabilities = extern struct {
    size: u32,
    use_accelerate: u8,
    use_metal: u8,
    cpu_variant: u8,
    _pad0: u8,
    max_workers: u32,
};

export fn zt_version_v1() u32 {
    const v = tensor.version;
    return @intCast(v.major * 10_000 + v.minor * 100 + v.patch);
}

export fn zt_capabilities_v1(out: ?*Capabilities) Status {
    const dst = out orelse return .invalid_argument;
    if (dst.size < @sizeOf(Capabilities)) return .invalid_argument;
    dst.* = .{
        .size = @sizeOf(Capabilities),
        .use_accelerate = if (tensor.use_accelerate) 1 else 0,
        .use_metal = if (tensor.use_metal) 1 else 0,
        .cpu_variant = @backingInt(tensor.cpu.detect()),
        ._pad0 = 0,
        .max_workers = @intCast(tensor.thread_pool.MaxWorkers),
    };
    return .ok;
}

/// Detect container format: 0=unknown, 1=safetensors, 2=gguf, 3=ggml.
export fn zt_detect_format_v1(data: ?[*]const u8, len: usize) u32 {
    if (len == 0 or data == null) return 0;
    return switch (tensor.formats.ggml.detectFormat(data.?[0..len])) {
        .unknown => 0,
        .safetensors => 1,
        .gguf => 2,
        .ggml => 3,
    };
}

/// Row-major SGEMM: C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C[m, n].
export fn zt_sgemm_v1(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: ?[*]const f32,
    b: ?[*]const f32,
    beta: f32,
    c: ?[*]f32,
) Status {
    if (m == 0 or n == 0 or k == 0) return .ok;
    const ap = a orelse return .invalid_argument;
    const bp = b orelse return .invalid_argument;
    const cp = c orelse return .invalid_argument;
    tensor.gemm.sgemm(false, false, m, n, k, alpha, ap[0 .. m * k], k, bp[0 .. k * n], n, beta, cp[0 .. m * n], n);
    return .ok;
}

test "C ABI capabilities, format detection, and SGEMM" {
    try std.testing.expect(zt_version_v1() >= 100);
    var caps = Capabilities{ .size = @sizeOf(Capabilities), .use_accelerate = 0, .use_metal = 0, .cpu_variant = 0, ._pad0 = 0, .max_workers = 0 };
    try std.testing.expectEqual(Status.ok, zt_capabilities_v1(&caps));
    try std.testing.expect(caps.max_workers >= 1);
    try std.testing.expectEqual(@as(u32, 2), zt_detect_format_v1("GGUF\x03\x00\x00\x00", 8));

    const a = [_]f32{ 1, 2, 3, 4 };
    const b = [_]f32{ 5, 6, 7, 8 };
    var c = [_]f32{ 0, 0, 0, 0 };
    try std.testing.expectEqual(Status.ok, zt_sgemm_v1(2, 2, 2, 1.0, &a, &b, 0.0, &c));
    try std.testing.expectApproxEqAbs(@as(f32, 19.0), c[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), c[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 43.0), c[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), c[3], 1e-5);
}
