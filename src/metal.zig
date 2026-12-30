//! Optional native Apple Metal GPU compute backend (`-Dmetal=true` on macOS).
//! Compiles embedded vectorized MSL compute shaders (`matmul_f32`, `matmul_f16`, `matmul_q8_0`,
//! `matmul_q4_0`, `matmul_q5_0`, `matmul_q5_1`) at runtime via Objective-C runtime (`objc_msgSend`)
//! with model-owned GPU weight `MTLBuffer` caching and zero-allocation reusable unified-memory
//! scratch buffers. Zero Xcode or C++ dependencies!
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const quant = @import("quant.zig");

pub const enabled: bool = build_options.use_metal and builtin.os.tag == .macos;

const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct MatmulParams { uint M; uint N; uint K; uint has_bias; };
    \\
    \\kernel void matmul_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    device const float* xrow = X + row * p.K;
    \\    device const float* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    uint k = 0;
    \\    for (; k + 4 <= p.K; k += 4) {
    \\        acc4 = fma(*(device const float4*)(xrow + k), *(device const float4*)(wrow + k), acc4);
    \\    }
    \\    float acc = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (; k < p.K; ++k) acc = fma(xrow[k], wrow[k], acc);
    \\    if (p.has_bias != 0) acc += B[col];
    \\    Y[row * p.N + col] = acc;
    \\}
    \\
    \\kernel void matmul_f16(
    \\    device const float* X [[buffer(0)]],
    \\    device const half* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    device const float* xrow = X + row * p.K;
    \\    device const half* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    uint k = 0;
    \\    for (; k + 4 <= p.K; k += 4) {
    \\        float4 w4 = float4(*(device const half4*)(wrow + k));
    \\        acc4 = fma(*(device const float4*)(xrow + k), w4, acc4);
    \\    }
    \\    float acc = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (; k < p.K; ++k) acc = fma(xrow[k], float(wrow[k]), acc);
    \\    if (p.has_bias != 0) acc += B[col];
    \\    Y[row * p.N + col] = acc;
    \\}
    \\
    \\kernel void matmul_q8_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 34;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        device const uchar* blk = wrow + b * 34;
    \\        half d = *(device const half*)blk;
    \\        device const char* qs = (device const char*)(blk + 2);
    \\        device const float* xb = xrow + b * 32;
    \\        float4 acc4 = float4(0.0f);
    \\        for (uint j = 0; j < 32; j += 4) {
    \\            float4 q4 = float4(float(qs[j]), float(qs[j+1]), float(qs[j+2]), float(qs[j+3]));
    \\            acc4 = fma(q4, *(device const float4*)(xb + j), acc4);
    \\        }
    \\        total = fma(acc4.x + acc4.y + acc4.z + acc4.w, float(d), total);
    \\    }
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void matmul_q4_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 18;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        device const uchar* blk = wrow + b * 18;
    \\        half d = *(device const half*)blk;
    \\        device const float* xb = xrow + b * 32;
    \\        float4 s0 = float4(0.0f);
    \\        float4 s1 = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar b0 = blk[2 + j], b1 = blk[3 + j], b2 = blk[4 + j], b3 = blk[5 + j];
    \\            float4 lo = float4(int(b0 & 15) - 8, int(b1 & 15) - 8, int(b2 & 15) - 8, int(b3 & 15) - 8);
    \\            float4 hi = float4(int(b0 >> 4) - 8, int(b1 >> 4) - 8, int(b2 >> 4) - 8, int(b3 >> 4) - 8);
    \\            s0 = fma(lo, *(device const float4*)(xb + j), s0);
    \\            s1 = fma(hi, *(device const float4*)(xb + 16 + j), s1);
    \\        }
    \\        float4 st = s0 + s1;
    \\        total = fma(st.x + st.y + st.z + st.w, float(d), total);
    \\    }
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void matmul_q4_1(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 20;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        device const uchar* blk = wrow + b * 20;
    \\        half d = *(device const half*)blk;
    \\        half m = *(device const half*)(blk + 2);
    \\        device const float* xb = xrow + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f), sx = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar b0 = blk[4 + j], b1 = blk[5 + j], b2 = blk[6 + j], b3 = blk[7 + j];
    \\            float4 lo = float4(b0 & 15, b1 & 15, b2 & 15, b3 & 15);
    \\            float4 hi = float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);
    \\            float4 x0 = *(device const float4*)(xb + j);
    \\            float4 x1 = *(device const float4*)(xb + 16 + j);
    \\            s0 = fma(lo, x0, s0);
    \\            s1 = fma(hi, x1, s1);
    \\            sx += x0 + x1;
    \\        }
    \\        float4 st = s0 + s1;
    \\        total = fma(st.x + st.y + st.z + st.w, float(d), total) + (sx.x + sx.y + sx.z + sx.w) * float(m);
    \\    }
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void matmul_q5_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 22;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        device const uchar* blk = wrow + b * 22;
    \\        half d = *(device const half*)blk;
    \\        uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
    \\        device const float* xb = xrow + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar c0 = blk[6 + j], c1 = blk[7 + j], c2 = blk[8 + j], c3 = blk[9 + j];
    \\            float4 lo = float4(
    \\                int((c0 & 15) | (((qh >> (j + 0)) & 1) << 4)) - 16,
    \\                int((c1 & 15) | (((qh >> (j + 1)) & 1) << 4)) - 16,
    \\                int((c2 & 15) | (((qh >> (j + 2)) & 1) << 4)) - 16,
    \\                int((c3 & 15) | (((qh >> (j + 3)) & 1) << 4)) - 16);
    \\            float4 hi = float4(
    \\                int((c0 >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16,
    \\                int((c1 >> 4) | (((qh >> (j + 17)) & 1) << 4)) - 16,
    \\                int((c2 >> 4) | (((qh >> (j + 18)) & 1) << 4)) - 16,
    \\                int((c3 >> 4) | (((qh >> (j + 19)) & 1) << 4)) - 16);
    \\            s0 = fma(lo, *(device const float4*)(xb + j), s0);
    \\            s1 = fma(hi, *(device const float4*)(xb + 16 + j), s1);
    \\        }
    \\        float4 st = s0 + s1;
    \\        total = fma(st.x + st.y + st.z + st.w, float(d), total);
    \\    }
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void matmul_q5_1(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 24;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) {
    \\        device const uchar* blk = wrow + b * 24;
    \\        half d = *(device const half*)blk;
    \\        half m = *(device const half*)(blk + 2);
    \\        uint qh = uint(blk[4]) | (uint(blk[5]) << 8) | (uint(blk[6]) << 16) | (uint(blk[7]) << 24);
    \\        device const float* xb = xrow + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f), sx = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar c0 = blk[8 + j], c1 = blk[9 + j], c2 = blk[10 + j], c3 = blk[11 + j];
    \\            float4 lo = float4(
    \\                float((c0 & 15) | (((qh >> (j + 0)) & 1) << 4)),
    \\                float((c1 & 15) | (((qh >> (j + 1)) & 1) << 4)),
    \\                float((c2 & 15) | (((qh >> (j + 2)) & 1) << 4)),
    \\                float((c3 & 15) | (((qh >> (j + 3)) & 1) << 4)));
    \\            float4 hi = float4(
    \\                float((c0 >> 4) | (((qh >> (j + 16)) & 1) << 4)),
    \\                float((c1 >> 4) | (((qh >> (j + 17)) & 1) << 4)),
    \\                float((c2 >> 4) | (((qh >> (j + 18)) & 1) << 4)),
    \\                float((c3 >> 4) | (((qh >> (j + 19)) & 1) << 4)));
    \\            float4 x0 = *(device const float4*)(xb + j);
    \\            float4 x1 = *(device const float4*)(xb + 16 + j);
    \\            s0 = fma(lo, x0, s0);
    \\            s1 = fma(hi, x1, s1);
    \\            sx += x0 + x1;
    \\        }
    \\        float4 st = s0 + s1;
    \\        total = fma(st.x + st.y + st.z + st.w, float(d), total) + (sx.x + sx.y + sx.z + sx.w) * float(m);
    \\    }
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q8_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const uchar* wrow = W + col * nb * 34;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) {
    \\        device const uchar* blk = wrow + b * 34;
    \\        half d = *(device const half*)blk;
    \\        device const char* qs = (device const char*)(blk + 2);
    \\        device const float* xb = X + b * 32;
    \\        float4 acc4 = float4(0.0f);
    \\        for (uint j = 0; j < 32; j += 4) {
    \\            float4 q4 = float4(float(qs[j]), float(qs[j+1]), float(qs[j+2]), float(qs[j+3]));
    \\            acc4 = fma(q4, *(device const float4*)(xb + j), acc4);
    \\        }
    \\        partial = fma(acc4.x + acc4.y + acc4.z + acc4.w, float(d), partial);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    device const float* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    for (uint k = lane * 4; k + 4 <= p.K; k += 128) {
    \\        acc4 = fma(*(device const float4*)(X + k), *(device const float4*)(wrow + k), acc4);
    \\    }
    \\    float partial = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (uint k = (p.K & ~3u) + lane; k < p.K; k += 32) partial = fma(X[k], wrow[k], partial);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_f16(
    \\    device const float* X [[buffer(0)]],
    \\    device const half* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    device const half* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    for (uint k = lane * 4; k + 4 <= p.K; k += 128) {
    \\        acc4 = fma(*(device const float4*)(X + k), float4(*(device const half4*)(wrow + k)), acc4);
    \\    }
    \\    float partial = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (uint k = (p.K & ~3u) + lane; k < p.K; k += 32) partial = fma(X[k], float(wrow[k]), partial);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_q4_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const uchar* wrow = W + col * nb * 18;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) {
    \\        device const uchar* blk = wrow + b * 18;
    \\        half d = *(device const half*)blk;
    \\        device const float* xb = X + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar b0 = blk[2 + j], b1 = blk[3 + j], b2 = blk[4 + j], b3 = blk[5 + j];
    \\            float4 lo = float4(int(b0 & 15) - 8, int(b1 & 15) - 8, int(b2 & 15) - 8, int(b3 & 15) - 8);
    \\            float4 hi = float4(int(b0 >> 4) - 8, int(b1 >> 4) - 8, int(b2 >> 4) - 8, int(b3 >> 4) - 8);
    \\            s0 = fma(lo, *(device const float4*)(xb + j), s0);
    \\            s1 = fma(hi, *(device const float4*)(xb + 16 + j), s1);
    \\        }
    \\        float4 st = s0 + s1;
    \\        partial = fma(st.x + st.y + st.z + st.w, float(d), partial);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_q5_0(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const uchar* wrow = W + col * nb * 22;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) {
    \\        device const uchar* blk = wrow + b * 22;
    \\        half d = *(device const half*)blk;
    \\        uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
    \\        device const float* xb = X + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar c0 = blk[6 + j], c1 = blk[7 + j], c2 = blk[8 + j], c3 = blk[9 + j];
    \\            float4 lo = float4(
    \\                int((c0 & 15) | (((qh >> (j + 0)) & 1) << 4)) - 16,
    \\                int((c1 & 15) | (((qh >> (j + 1)) & 1) << 4)) - 16,
    \\                int((c2 & 15) | (((qh >> (j + 2)) & 1) << 4)) - 16,
    \\                int((c3 & 15) | (((qh >> (j + 3)) & 1) << 4)) - 16);
    \\            float4 hi = float4(
    \\                int((c0 >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16,
    \\                int((c1 >> 4) | (((qh >> (j + 17)) & 1) << 4)) - 16,
    \\                int((c2 >> 4) | (((qh >> (j + 18)) & 1) << 4)) - 16,
    \\                int((c3 >> 4) | (((qh >> (j + 19)) & 1) << 4)) - 16);
    \\            s0 = fma(lo, *(device const float4*)(xb + j), s0);
    \\            s1 = fma(hi, *(device const float4*)(xb + 16 + j), s1);
    \\        }
    \\        float4 st = s0 + s1;
    \\        partial = fma(st.x + st.y + st.z + st.w, float(d), partial);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_q5_1(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const uchar* wrow = W + col * nb * 24;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) {
    \\        device const uchar* blk = wrow + b * 24;
    \\        half d = *(device const half*)blk;
    \\        half m = *(device const half*)(blk + 2);
    \\        uint qh = uint(blk[4]) | (uint(blk[5]) << 8) | (uint(blk[6]) << 16) | (uint(blk[7]) << 24);
    \\        device const float* xb = X + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f), sx = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar c0 = blk[8 + j], c1 = blk[9 + j], c2 = blk[10 + j], c3 = blk[11 + j];
    \\            float4 lo = float4(
    \\                float((c0 & 15) | (((qh >> (j + 0)) & 1) << 4)),
    \\                float((c1 & 15) | (((qh >> (j + 1)) & 1) << 4)),
    \\                float((c2 & 15) | (((qh >> (j + 2)) & 1) << 4)),
    \\                float((c3 & 15) | (((qh >> (j + 3)) & 1) << 4)));
    \\            float4 hi = float4(
    \\                float((c0 >> 4) | (((qh >> (j + 16)) & 1) << 4)),
    \\                float((c1 >> 4) | (((qh >> (j + 17)) & 1) << 4)),
    \\                float((c2 >> 4) | (((qh >> (j + 18)) & 1) << 4)),
    \\                float((c3 >> 4) | (((qh >> (j + 19)) & 1) << 4)));
    \\            float4 x0 = *(device const float4*)(xb + j);
    \\            float4 x1 = *(device const float4*)(xb + 16 + j);
    \\            s0 = fma(lo, x0, s0);
    \\            s1 = fma(hi, x1, s1);
    \\            sx += x0 + x1;
    \\        }
    \\        float4 st = s0 + s1;
    \\        partial = fma(st.x + st.y + st.z + st.w, float(d), partial) + (sx.x + sx.y + sx.z + sx.w) * float(m);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void matmul_bf16(
    \\    device const float* X [[buffer(0)]],
    \\    device const ushort* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y;
    \\    uint col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    device const float* xrow = X + row * p.K;
    \\    device const ushort* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    uint k = 0;
    \\    for (; k + 4 <= p.K; k += 4) {
    \\        uint4 u = uint4(wrow[k], wrow[k+1], wrow[k+2], wrow[k+3]) << 16;
    \\        acc4 = fma(*(device const float4*)(xrow + k), as_type<float4>(u), acc4);
    \\    }
    \\    float acc = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (; k < p.K; ++k) acc = fma(xrow[k], as_type<float>(uint(wrow[k]) << 16), acc);
    \\    if (p.has_bias != 0) acc += B[col];
    \\    Y[row * p.N + col] = acc;
    \\}
    \\
    \\kernel void gemv_bf16(
    \\    device const float* X [[buffer(0)]],
    \\    device const ushort* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    device const ushort* wrow = W + col * p.K;
    \\    float4 acc4 = float4(0.0f);
    \\    for (uint k = lane * 4; k + 4 <= p.K; k += 128) {
    \\        uint4 u = uint4(wrow[k], wrow[k+1], wrow[k+2], wrow[k+3]) << 16;
    \\        acc4 = fma(*(device const float4*)(X + k), as_type<float4>(u), acc4);
    \\    }
    \\    float partial = acc4.x + acc4.y + acc4.z + acc4.w;
    \\    for (uint k = (p.K & ~3u) + lane; k < p.K; k += 32) {
    \\        partial = fma(X[k], as_type<float>(uint(wrow[k]) << 16), partial);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_q4_1(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 32;
    \\    device const uchar* wrow = W + col * nb * 20;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) {
    \\        device const uchar* blk = wrow + b * 20;
    \\        half d = *(device const half*)blk;
    \\        half m = *(device const half*)(blk + 2);
    \\        device const float* xb = X + b * 32;
    \\        float4 s0 = float4(0.0f), s1 = float4(0.0f), sx = float4(0.0f);
    \\        for (uint j = 0; j < 16; j += 4) {
    \\            uchar b0 = blk[4 + j], b1 = blk[5 + j], b2 = blk[6 + j], b3 = blk[7 + j];
    \\            float4 lo = float4(b0 & 15, b1 & 15, b2 & 15, b3 & 15);
    \\            float4 hi = float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4);
    \\            float4 x0 = *(device const float4*)(xb + j);
    \\            float4 x1 = *(device const float4*)(xb + 16 + j);
    \\            s0 = fma(lo, x0, s0);
    \\            s1 = fma(hi, x1, s1);
    \\            sx += x0 + x1;
    \\        }
    \\        float4 st = s0 + s1;
    \\        partial = fma(st.x + st.y + st.z + st.w, float(d), partial) + (sx.x + sx.y + sx.z + sx.w) * float(m);
    \\    }
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\inline float dot_q2_k_blk(device const uchar* blk, device const float* xb) {
    \\    device const uchar* scales = blk;
    \\    device const uchar* qs = blk + 16;
    \\    float d = float(*(device const half*)(blk + 80));
    \\    float dmin = float(*(device const half*)(blk + 82));
    \\    float total = 0.0f;
    \\    uint is = 0, q_off = 0, y_off = 0;
    \\    for (uint half_i = 0; half_i < 2; ++half_i) {
    \\        for (uint s = 0; s < 4; ++s) {
    \\            uint shift = s * 2;
    \\            uchar sc0 = scales[is++];
    \\            float dl0 = d * float(sc0 & 15), ml0 = dmin * float(sc0 >> 4);
    \\            float4 s0 = float4(0.0f), sx0 = float4(0.0f);
    \\            for (uint l = 0; l < 16; l += 4) {
    \\                float4 x0 = *(device const float4*)(xb + y_off + l);
    \\                float4 q0 = float4(
    \\                    (qs[q_off + l + 0] >> shift) & 3,
    \\                    (qs[q_off + l + 1] >> shift) & 3,
    \\                    (qs[q_off + l + 2] >> shift) & 3,
    \\                    (qs[q_off + l + 3] >> shift) & 3);
    \\                s0 = fma(q0, x0, s0);
    \\                sx0 += x0;
    \\            }
    \\            total = fma(s0.x + s0.y + s0.z + s0.w, dl0, total) - (sx0.x + sx0.y + sx0.z + sx0.w) * ml0;
    \\            y_off += 16;
    \\
    \\            uchar sc1 = scales[is++];
    \\            float dl1 = d * float(sc1 & 15), ml1 = dmin * float(sc1 >> 4);
    \\            float4 s1 = float4(0.0f), sx1 = float4(0.0f);
    \\            for (uint l = 0; l < 16; l += 4) {
    \\                float4 x1 = *(device const float4*)(xb + y_off + l);
    \\                float4 q1 = float4(
    \\                    (qs[q_off + 16 + l + 0] >> shift) & 3,
    \\                    (qs[q_off + 16 + l + 1] >> shift) & 3,
    \\                    (qs[q_off + 16 + l + 2] >> shift) & 3,
    \\                    (qs[q_off + 16 + l + 3] >> shift) & 3);
    \\                s1 = fma(q1, x1, s1);
    \\                sx1 += x1;
    \\            }
    \\            total = fma(s1.x + s1.y + s1.z + s1.w, dl1, total) - (sx1.x + sx1.y + sx1.z + sx1.w) * ml1;
    \\            y_off += 16;
    \\        }
    \\        q_off += 32;
    \\    }
    \\    return total;
    \\}
    \\
    \\kernel void matmul_q2_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y, col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 84;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) total += dot_q2_k_blk(wrow + b * 84, xrow + b * 256);
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q2_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const uchar* wrow = W + col * nb * 84;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) partial += dot_q2_k_blk(wrow + b * 84, X + b * 256);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\inline float dot_q3_k_blk(device const uchar* blk, device const float* xb) {
    \\    device const uchar* hmask = blk;
    \\    device const uchar* qs = blk + 32;
    \\    device const uchar* raw_sc = blk + 96;
    \\    float d_all = float(*(device const half*)(blk + 108));
    \\    int sc[16];
    \\    for (uint i = 0; i < 4; ++i) {
    \\        uchar hi = raw_sc[8 + i];
    \\        sc[i + 0] = int((raw_sc[i] & 0x0F) | ((hi & 3) << 4)) - 32;
    \\        sc[i + 4] = int((raw_sc[4 + i] & 0x0F) | (((hi >> 2) & 3) << 4)) - 32;
    \\        sc[i + 8] = int((raw_sc[i] >> 4) | (((hi >> 4) & 3) << 4)) - 32;
    \\        sc[i + 12] = int((raw_sc[4 + i] >> 4) | (((hi >> 6) & 3) << 4)) - 32;
    \\    }
    \\    float total = 0.0f;
    \\    uint is = 0, q_off = 0, y_off = 0;
    \\    uchar m_bit = 1;
    \\    for (uint half_i = 0; half_i < 2; ++half_i) {
    \\        for (uint s = 0; s < 4; ++s) {
    \\            uint shift = s * 2;
    \\            float dl0 = d_all * float(sc[is++]);
    \\            float4 s0 = float4(0.0f);
    \\            for (uint l = 0; l < 16; l += 4) {
    \\                float4 x0 = *(device const float4*)(xb + y_off + l);
    \\                float4 q0 = float4(
    \\                    int((qs[q_off + l + 0] >> shift) & 3) - ((hmask[l + 0] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + l + 1] >> shift) & 3) - ((hmask[l + 1] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + l + 2] >> shift) & 3) - ((hmask[l + 2] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + l + 3] >> shift) & 3) - ((hmask[l + 3] & m_bit) ? 0 : 4));
    \\                s0 = fma(q0, x0, s0);
    \\            }
    \\            total = fma(s0.x + s0.y + s0.z + s0.w, dl0, total);
    \\            y_off += 16;
    \\
    \\            float dl1 = d_all * float(sc[is++]);
    \\            float4 s1 = float4(0.0f);
    \\            for (uint l = 0; l < 16; l += 4) {
    \\                float4 x1 = *(device const float4*)(xb + y_off + l);
    \\                float4 q1 = float4(
    \\                    int((qs[q_off + 16 + l + 0] >> shift) & 3) - ((hmask[16 + l + 0] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + 16 + l + 1] >> shift) & 3) - ((hmask[16 + l + 1] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + 16 + l + 2] >> shift) & 3) - ((hmask[16 + l + 2] & m_bit) ? 0 : 4),
    \\                    int((qs[q_off + 16 + l + 3] >> shift) & 3) - ((hmask[16 + l + 3] & m_bit) ? 0 : 4));
    \\                s1 = fma(q1, x1, s1);
    \\            }
    \\            total = fma(s1.x + s1.y + s1.z + s1.w, dl1, total);
    \\            y_off += 16;
    \\            m_bit <<= 1;
    \\        }
    \\        q_off += 32;
    \\    }
    \\    return total;
    \\}
    \\
    \\kernel void matmul_q3_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y, col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 110;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) total += dot_q3_k_blk(wrow + b * 110, xrow + b * 256);
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q3_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const uchar* wrow = W + col * nb * 110;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) partial += dot_q3_k_blk(wrow + b * 110, X + b * 256);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& d, thread uchar& m) {
    \\    if (j < 4) {
    \\        d = q[j] & 63;
    \\        m = q[j + 4] & 63;
    \\    } else {
    \\        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    \\        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    \\    }
    \\}
    \\
    \\inline float dot_q4_k_blk(device const uchar* blk, device const float* xb) {
    \\    float d = float(*(device const half*)blk);
    \\    float dmin = float(*(device const half*)(blk + 2));
    \\    device const uchar* scales = blk + 4;
    \\    device const uchar* qs = blk + 16;
    \\    float total = 0.0f;
    \\    uint is = 0, q_off = 0, x_off = 0;
    \\    for (uint j = 0; j < 4; ++j) {
    \\        uchar sc0, m0, sc1, m1;
    \\        get_scale_min_k4(is, scales, sc0, m0);
    \\        get_scale_min_k4(is + 1, scales, sc1, m1);
    \\        float d1 = d * float(sc0), mn1 = dmin * float(m0);
    \\        float d2 = d * float(sc1), mn2 = dmin * float(m1);
    \\        float4 s0 = float4(0.0f), sx0 = float4(0.0f);
    \\        float4 s1 = float4(0.0f), sx1 = float4(0.0f);
    \\        for (uint l = 0; l < 32; l += 4) {
    \\            uchar b0 = qs[q_off + l], b1 = qs[q_off + l + 1], b2 = qs[q_off + l + 2], b3 = qs[q_off + l + 3];
    \\            float4 x0 = *(device const float4*)(xb + x_off + l);
    \\            float4 x1 = *(device const float4*)(xb + x_off + 32 + l);
    \\            s0 = fma(float4(b0 & 15, b1 & 15, b2 & 15, b3 & 15), x0, s0);
    \\            sx0 += x0;
    \\            s1 = fma(float4(b0 >> 4, b1 >> 4, b2 >> 4, b3 >> 4), x1, s1);
    \\            sx1 += x1;
    \\        }
    \\        total = fma(s0.x + s0.y + s0.z + s0.w, d1, total) - (sx0.x + sx0.y + sx0.z + sx0.w) * mn1;
    \\        total = fma(s1.x + s1.y + s1.z + s1.w, d2, total) - (sx1.x + sx1.y + sx1.z + sx1.w) * mn2;
    \\        is += 2; q_off += 32; x_off += 64;
    \\    }
    \\    return total;
    \\}
    \\
    \\kernel void matmul_q4_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y, col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 144;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) total += dot_q4_k_blk(wrow + b * 144, xrow + b * 256);
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q4_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const uchar* wrow = W + col * nb * 144;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) partial += dot_q4_k_blk(wrow + b * 144, X + b * 256);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\inline float dot_q5_k_blk(device const uchar* blk, device const float* xb) {
    \\    float d = float(*(device const half*)blk);
    \\    float dmin = float(*(device const half*)(blk + 2));
    \\    device const uchar* scales = blk + 4;
    \\    device const uchar* qh = blk + 16;
    \\    device const uchar* qs = blk + 48;
    \\    float total = 0.0f;
    \\    uint is = 0, q_off = 0, x_off = 0;
    \\    uchar u1 = 1, u2 = 2;
    \\    for (uint j = 0; j < 4; ++j) {
    \\        uchar sc0, m0, sc1, m1;
    \\        get_scale_min_k4(is, scales, sc0, m0);
    \\        get_scale_min_k4(is + 1, scales, sc1, m1);
    \\        float d1 = d * float(sc0), mn1 = dmin * float(m0);
    \\        float d2 = d * float(sc1), mn2 = dmin * float(m1);
    \\        float4 s0 = float4(0.0f), sx0 = float4(0.0f);
    \\        float4 s1 = float4(0.0f), sx1 = float4(0.0f);
    \\        for (uint l = 0; l < 32; l += 4) {
    \\            uchar b0 = qs[q_off + l], b1 = qs[q_off + l + 1], b2 = qs[q_off + l + 2], b3 = qs[q_off + l + 3];
    \\            uchar h0 = qh[l], h1 = qh[l + 1], h2 = qh[l + 2], h3 = qh[l + 3];
    \\            float4 x0 = *(device const float4*)(xb + x_off + l);
    \\            float4 x1 = *(device const float4*)(xb + x_off + 32 + l);
    \\            float4 q0 = float4(
    \\                float((b0 & 15) + ((h0 & u1) ? 16 : 0)),
    \\                float((b1 & 15) + ((h1 & u1) ? 16 : 0)),
    \\                float((b2 & 15) + ((h2 & u1) ? 16 : 0)),
    \\                float((b3 & 15) + ((h3 & u1) ? 16 : 0)));
    \\            float4 q1 = float4(
    \\                float((b0 >> 4) + ((h0 & u2) ? 16 : 0)),
    \\                float((b1 >> 4) + ((h1 & u2) ? 16 : 0)),
    \\                float((b2 >> 4) + ((h2 & u2) ? 16 : 0)),
    \\                float((b3 >> 4) + ((h3 & u2) ? 16 : 0)));
    \\            s0 = fma(q0, x0, s0);
    \\            sx0 += x0;
    \\            s1 = fma(q1, x1, s1);
    \\            sx1 += x1;
    \\        }
    \\        total = fma(s0.x + s0.y + s0.z + s0.w, d1, total) - (sx0.x + sx0.y + sx0.z + sx0.w) * mn1;
    \\        total = fma(s1.x + s1.y + s1.z + s1.w, d2, total) - (sx1.x + sx1.y + sx1.z + sx1.w) * mn2;
    \\        is += 2; q_off += 32; x_off += 64; u1 <<= 2; u2 <<= 2;
    \\    }
    \\    return total;
    \\}
    \\
    \\kernel void matmul_q5_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y, col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 176;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) total += dot_q5_k_blk(wrow + b * 176, xrow + b * 256);
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q5_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const uchar* wrow = W + col * nb * 176;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) partial += dot_q5_k_blk(wrow + b * 176, X + b * 256);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\inline float dot_q6_k_blk(device const uchar* blk, device const float* xb) {
    \\    device const uchar* ql = blk;
    \\    device const uchar* qh = blk + 128;
    \\    device const char* sc = (device const char*)(blk + 192);
    \\    float d = float(*(device const half*)(blk + 208));
    \\    float total = 0.0f;
    \\    for (uint half_i = 0; half_i < 2; ++half_i) {
    \\        device const uchar* qlp = ql + half_i * 64;
    \\        device const uchar* qhp = qh + half_i * 32;
    \\        device const char* scp = sc + half_i * 8;
    \\        device const float* xp = xb + half_i * 128;
    \\        for (uint l = 0; l < 32; ++l) {
    \\            uint is = l / 16;
    \\            int q1 = int((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
    \\            int q2 = int((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
    \\            int q3 = int((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
    \\            int q4 = int((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
    \\            total = fma(float(scp[is + 0]) * float(q1), xp[l + 0], total);
    \\            total = fma(float(scp[is + 2]) * float(q2), xp[l + 32], total);
    \\            total = fma(float(scp[is + 4]) * float(q3), xp[l + 64], total);
    \\            total = fma(float(scp[is + 6]) * float(q4), xp[l + 96], total);
    \\        }
    \\    }
    \\    return d * total;
    \\}
    \\
    \\kernel void matmul_q6_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint row = gid.y, col = gid.x;
    \\    if (row >= p.M || col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const float* xrow = X + row * p.K;
    \\    device const uchar* wrow = W + col * nb * 210;
    \\    float total = 0.0f;
    \\    for (uint b = 0; b < nb; ++b) total += dot_q6_k_blk(wrow + b * 210, xrow + b * 256);
    \\    if (p.has_bias != 0) total += B[col];
    \\    Y[row * p.N + col] = total;
    \\}
    \\
    \\kernel void gemv_q6_k(
    \\    device const float* X [[buffer(0)]],
    \\    device const uchar* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant MatmulParams& p [[buffer(4)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    uint col = tgid;
    \\    if (col >= p.N) return;
    \\    uint nb = p.K / 256;
    \\    device const uchar* wrow = W + col * nb * 210;
    \\    float partial = 0.0f;
    \\    for (uint b = lane; b < nb; b += 32) partial += dot_q6_k_blk(wrow + b * 210, X + b * 256);
    \\    float total = simd_sum(partial);
    \\    if (lane == 0) {
    \\        if (p.has_bias != 0) total += B[col];
    \\        Y[col] = total;
    \\    }
    \\}
    \\
    \\struct AdaInParams { uint channels; uint frames; float eps; };
    \\
    \\kernel void adain1d_f32(
    \\    device float* X [[buffer(0)]],
    \\    device const float* G [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    constant AdaInParams& p [[buffer(3)]],
    \\    uint c [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    if (c >= p.channels) return;
    \\    device float* row = X + c * p.frames;
    \\    float psum = 0.0f;
    \\    for (uint t = lane; t < p.frames; t += 32) psum += row[t];
    \\    float mean = simd_sum(psum) / float(p.frames);
    \\    float pvar = 0.0f;
    \\    for (uint t = lane; t < p.frames; t += 32) {
    \\        float d = row[t] - mean;
    \\        pvar = fma(d, d, pvar);
    \\    }
    \\    float inv_std = rsqrt(simd_sum(pvar) / float(p.frames) + p.eps);
    \\    float scale = (1.0f + G[c]) * inv_std;
    \\    float shift = B[c] - mean * scale;
    \\    for (uint t = lane; t < p.frames; t += 32) {
    \\        row[t] = fma(row[t], scale, shift);
    \\    }
    \\}
    \\
    \\struct SnakeParams { uint channels; uint frames; };
    \\
    \\kernel void snake_f32(
    \\    device float* X [[buffer(0)]],
    \\    device const float* A [[buffer(1)]],
    \\    constant SnakeParams& p [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint t = gid.x;
    \\    uint c = gid.y;
    \\    if (c >= p.channels || t >= p.frames) return;
    \\    float a = A[c];
    \\    float inv_a = 1.0f / max(abs(a), 1e-9f);
    \\    uint idx = c * p.frames + t;
    \\    float v = X[idx];
    \\    float s = sin(a * v);
    \\    X[idx] = fma(s * s, inv_a, v);
    \\}
    \\
    \\struct LeakyParams { uint n; float slope; };
    \\
    \\kernel void leaky_relu_f32(
    \\    device float* X [[buffer(0)]],
    \\    constant LeakyParams& p [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]])
    \\{
    \\    if (gid >= p.n) return;
    \\    float v = X[gid];
    \\    X[gid] = v >= 0.0f ? v : v * p.slope;
    \\}
;

pub const Projection = struct {
    storage: ?*Storage = null,
    qtype: quant.QuantType,
    n: usize,
    weights: []const u8,
    bias: ?[]const f32 = null,
    y: []f32,
};
const batch_size = 8;

const Impl = if (enabled) struct {
    const id = ?*anyopaque;
    const SEL = ?*anyopaque;
    const MTLSize = extern struct { width: usize, height: usize, depth: usize };
    const MatmulParams = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };

    extern "c" fn MTLCreateSystemDefaultDevice() id;
    extern "c" fn sel_registerName([*:0]const u8) SEL;
    extern "c" fn objc_getClass([*:0]const u8) id;
    extern "c" fn objc_msgSend() void;

    inline fn send0(obj: id, sel: SEL) id {
        const Fn = *const fn (id, SEL) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel);
    }
    inline fn send1Ptr(obj: id, sel: SEL, a0: ?*const anyopaque) id {
        const Fn = *const fn (id, SEL, ?*const anyopaque) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel, a0);
    }
    inline fn send1Void(obj: id, sel: SEL) void {
        const Fn = *const fn (id, SEL) callconv(.c) void;
        @as(Fn, @ptrCast(&objc_msgSend))(obj, sel);
    }
    inline fn sendNewLib(obj: id, sel: SEL, src: id, opts: id, err_out: *id) id {
        const Fn = *const fn (id, SEL, id, id, *id) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel, src, opts, err_out);
    }
    inline fn sendNewPso(obj: id, sel: SEL, func: id, err_out: *id) id {
        const Fn = *const fn (id, SEL, id, *id) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel, func, err_out);
    }
    inline fn sendNewBufBytes(obj: id, sel: SEL, ptr: *const anyopaque, len: usize, opts: usize) id {
        const Fn = *const fn (id, SEL, *const anyopaque, usize, usize) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel, ptr, len, opts);
    }
    inline fn sendNewBufLen(obj: id, sel: SEL, len: usize, opts: usize) id {
        const Fn = *const fn (id, SEL, usize, usize) callconv(.c) id;
        return @as(Fn, @ptrCast(&objc_msgSend))(obj, sel, len, opts);
    }
    inline fn sendSetBuf(enc: id, sel: SEL, buf: id, offset: usize, idx: usize) void {
        const Fn = *const fn (id, SEL, id, usize, usize) callconv(.c) void;
        @as(Fn, @ptrCast(&objc_msgSend))(enc, sel, buf, offset, idx);
    }
    inline fn sendSetBytes(enc: id, sel: SEL, ptr: *const anyopaque, len: usize, idx: usize) void {
        const Fn = *const fn (id, SEL, *const anyopaque, usize, usize) callconv(.c) void;
        @as(Fn, @ptrCast(&objc_msgSend))(enc, sel, ptr, len, idx);
    }
    inline fn sendSetPso(enc: id, sel: SEL, pso: id) void {
        const Fn = *const fn (id, SEL, id) callconv(.c) void;
        @as(Fn, @ptrCast(&objc_msgSend))(enc, sel, pso);
    }
    inline fn sendDispatch(enc: id, sel: SEL, grid: MTLSize, tg: MTLSize) void {
        const Fn = *const fn (id, SEL, MTLSize, MTLSize) callconv(.c) void;
        @as(Fn, @ptrCast(&objc_msgSend))(enc, sel, grid, tg);
    }

    var state_lock: std.Io.Mutex = .init;
    var initialized: bool = false;
    var ready: bool = false;
    var device: id = null;
    var queue: id = null;
    var pso_f32: id = null;
    var pso_gemv_f32: id = null;
    var pso_f16: id = null;
    var pso_gemv_f16: id = null;
    var pso_bf16: id = null;
    var pso_gemv_bf16: id = null;
    var pso_q8: id = null;
    var pso_gemv_q8: id = null;
    var pso_q4: id = null;
    var pso_gemv_q4: id = null;
    var pso_q4_1: id = null;
    var pso_gemv_q4_1: id = null;
    var pso_q5_0: id = null;
    var pso_gemv_q5_0: id = null;
    var pso_q5_1: id = null;
    var pso_gemv_q5_1: id = null;
    var pso_q2_k: id = null;
    var pso_gemv_q2_k: id = null;
    var pso_q3_k: id = null;
    var pso_gemv_q3_k: id = null;
    var pso_q4_k: id = null;
    var pso_gemv_q4_k: id = null;
    var pso_q5_k: id = null;
    var pso_gemv_q5_k: id = null;
    var pso_q6_k: id = null;
    var pso_gemv_q6_k: id = null;
    var pso_adain1d: id = null;
    var pso_snake: id = null;
    var pso_leaky_relu: id = null;
    var dummy_bias_buf: id = null;

    const AdaInParams = extern struct { channels: u32, frames: u32, eps: f32 };
    const SnakeParams = extern struct { channels: u32, frames: u32 };
    const LeakyParams = extern struct { n: u32, slope: f32 };

    // Independent leases let one caller encode while another waits for the GPU.
    const Scratch = struct {
        lock: std.Io.Mutex = .init,
        x: Buffer = .{},
        outputs: [batch_size]Output = @splat(.{}),
    };
    const Output = struct {
        y: Buffer = .{},
        weights: Buffer = .{},
        bias: Buffer = .{},
    };
    const Buffer = struct {
        buf: id = null,
        cap: usize = 0,
        fn upload(self: *Buffer, bytes: []const u8) id {
            const buf = ensureScratchLocked(&self.buf, &self.cap, bytes.len) orelse return null;
            const dst: [*]u8 = @ptrCast(send0(buf, sel_registerName("contents")) orelse return null);
            @memcpy(dst[0..bytes.len], bytes);
            return buf;
        }
    };
    var lanes: [2]Scratch = @splat(.{});
    var next_lane = std.atomic.Value(usize).init(0);

    fn frozenBuffer(storage: *Storage, bytes: []const u8) id {
        const io = std.Io.Threaded.global_single_threaded.io();
        storage.lock.lockUncancelable(io);
        defer storage.lock.unlock(io);
        if (storage.buf == null) storage.buf = sendNewBufBytes(device, sel_registerName("newBufferWithBytes:length:options:"), bytes.ptr, bytes.len, 0);
        return storage.buf;
    }

    fn ensureScratchLocked(buf: *id, cap: *usize, needed: usize) id {
        if (buf.* != null and cap.* >= needed) return buf.*;
        const alloc_sz = @max(needed, cap.* * 2);
        const nb = sendNewBufLen(device, sel_registerName("newBufferWithLength:options:"), alloc_sz, 0);
        if (nb == null) return null;
        if (buf.* != null) send1Void(buf.*, sel_registerName("release"));
        buf.* = nb;
        cap.* = alloc_sz;
        return nb;
    }

    fn nsString(s: [*:0]const u8) id {
        const cls = objc_getClass("NSString");
        return send1Ptr(cls, sel_registerName("stringWithUTF8String:"), s);
    }

    fn buildPso(lib: id, name: [*:0]const u8) id {
        const fn_obj = send1Ptr(lib, sel_registerName("newFunctionWithName:"), nsString(name));
        if (fn_obj == null) return null;
        defer send1Void(fn_obj, sel_registerName("release"));
        var err_obj: id = null;
        return sendNewPso(device, sel_registerName("newComputePipelineStateWithFunction:error:"), fn_obj, &err_obj);
    }

    fn ensureInit() bool {
        state_lock.lockUncancelable(std.Io.Threaded.global_single_threaded.io());
        defer state_lock.unlock(std.Io.Threaded.global_single_threaded.io());
        if (initialized) return ready;
        initialized = true;

        device = MTLCreateSystemDefaultDevice();
        if (device == null) return false;
        queue = send0(device, sel_registerName("newCommandQueue"));
        if (queue == null) return false;

        var err_obj: id = null;
        const lib = sendNewLib(device, sel_registerName("newLibraryWithSource:options:error:"), nsString(msl_source.ptr), null, &err_obj);
        if (lib == null) return false;
        defer send1Void(lib, sel_registerName("release"));

        pso_f32 = buildPso(lib, "matmul_f32");
        pso_gemv_f32 = buildPso(lib, "gemv_f32");
        pso_f16 = buildPso(lib, "matmul_f16");
        pso_gemv_f16 = buildPso(lib, "gemv_f16");
        pso_bf16 = buildPso(lib, "matmul_bf16");
        pso_gemv_bf16 = buildPso(lib, "gemv_bf16");
        pso_q8 = buildPso(lib, "matmul_q8_0");
        pso_gemv_q8 = buildPso(lib, "gemv_q8_0");
        pso_q4 = buildPso(lib, "matmul_q4_0");
        pso_gemv_q4 = buildPso(lib, "gemv_q4_0");
        pso_q4_1 = buildPso(lib, "matmul_q4_1");
        pso_gemv_q4_1 = buildPso(lib, "gemv_q4_1");
        pso_q5_0 = buildPso(lib, "matmul_q5_0");
        pso_gemv_q5_0 = buildPso(lib, "gemv_q5_0");
        pso_q5_1 = buildPso(lib, "matmul_q5_1");
        pso_gemv_q5_1 = buildPso(lib, "gemv_q5_1");
        pso_q2_k = buildPso(lib, "matmul_q2_k");
        pso_gemv_q2_k = buildPso(lib, "gemv_q2_k");
        pso_q3_k = buildPso(lib, "matmul_q3_k");
        pso_gemv_q3_k = buildPso(lib, "gemv_q3_k");
        pso_q4_k = buildPso(lib, "matmul_q4_k");
        pso_gemv_q4_k = buildPso(lib, "gemv_q4_k");
        pso_q5_k = buildPso(lib, "matmul_q5_k");
        pso_gemv_q5_k = buildPso(lib, "gemv_q5_k");
        pso_q6_k = buildPso(lib, "matmul_q6_k");
        pso_gemv_q6_k = buildPso(lib, "gemv_q6_k");
        pso_adain1d = buildPso(lib, "adain1d_f32");
        pso_snake = buildPso(lib, "snake_f32");
        pso_leaky_relu = buildPso(lib, "leaky_relu_f32");
        var zero_f: [1]f32 = .{0.0};
        dummy_bias_buf = sendNewBufBytes(device, sel_registerName("newBufferWithBytes:length:options:"), &zero_f, 4, 0);
        ready = (pso_f32 != null and pso_gemv_f32 != null and pso_f16 != null and pso_gemv_f16 != null and pso_bf16 != null and pso_gemv_bf16 != null and pso_q8 != null and pso_gemv_q8 != null and pso_q4 != null and pso_gemv_q4 != null and pso_q4_1 != null and pso_gemv_q4_1 != null and pso_q5_0 != null and pso_gemv_q5_0 != null and pso_q5_1 != null and pso_gemv_q5_1 != null and pso_q2_k != null and pso_gemv_q2_k != null and pso_q3_k != null and pso_gemv_q3_k != null and pso_q4_k != null and pso_gemv_q4_k != null and pso_q5_k != null and pso_gemv_q5_k != null and pso_q6_k != null and pso_gemv_q6_k != null and pso_adain1d != null and pso_snake != null and pso_leaky_relu != null and dummy_bias_buf != null);
        return ready;
    }

    extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
    extern "c" fn objc_autoreleasePoolPop(token: ?*anyopaque) void;

    fn encode(enc: id, out: *Output, x_buf: id, m: usize, k: usize, p: Projection) bool {
        const n = p.n;
        const qtype = p.qtype;
        const bias = p.bias;
        const use_gemv = (m == 1 and n >= 16_384 and k >= 768 and (qtype == .q8_0 or qtype == .q5_1 or qtype == .q5_0 or qtype == .q4_0 or qtype == .q4_1 or ((qtype == .q2_k or qtype == .q3_k or qtype == .q4_k or qtype == .q5_k or qtype == .q6_k) and k % 256 == 0) or qtype == .f32 or qtype == .f16 or qtype == .bf16));
        const pso: id = if (use_gemv) switch (qtype) {
            .f32 => pso_gemv_f32,
            .q8_0 => pso_gemv_q8,
            .q5_1 => pso_gemv_q5_1,
            .q5_0 => pso_gemv_q5_0,
            .q4_0 => pso_gemv_q4,
            .q4_1 => pso_gemv_q4_1,
            .q2_k => pso_gemv_q2_k,
            .q3_k => pso_gemv_q3_k,
            .q4_k => pso_gemv_q4_k,
            .q5_k => pso_gemv_q5_k,
            .q6_k => pso_gemv_q6_k,
            .f16 => pso_gemv_f16,
            .bf16 => pso_gemv_bf16,
        } else switch (qtype) {
            .f32 => pso_f32,
            .f16 => pso_f16,
            .bf16 => pso_bf16,
            .q8_0 => pso_q8,
            .q4_0 => pso_q4,
            .q4_1 => pso_q4_1,
            .q5_0 => pso_q5_0,
            .q5_1 => pso_q5_1,
            .q2_k => if (k % 256 == 0) pso_q2_k else return false,
            .q3_k => if (k % 256 == 0) pso_q3_k else return false,
            .q4_k => if (k % 256 == 0) pso_q4_k else return false,
            .q5_k => if (k % 256 == 0) pso_q5_k else return false,
            .q6_k => if (k % 256 == 0) pso_q6_k else return false,
        };

        const y_buf = ensureScratchLocked(&out.y.buf, &out.y.cap, p.y.len * 4) orelse return false;
        const w_buf = (if (p.storage) |st| frozenBuffer(st, p.weights) else out.weights.upload(p.weights)) orelse return false;
        const b_buf = if (bias) |b| out.bias.upload(std.mem.sliceAsBytes(b)) orelse return false else dummy_bias_buf;
        sendSetPso(enc, sel_registerName("setComputePipelineState:"), pso);
        const sel_set_buf = sel_registerName("setBuffer:offset:atIndex:");
        sendSetBuf(enc, sel_set_buf, x_buf, 0, 0);
        sendSetBuf(enc, sel_set_buf, w_buf, 0, 1);
        sendSetBuf(enc, sel_set_buf, b_buf, 0, 2);
        sendSetBuf(enc, sel_set_buf, y_buf, 0, 3);

        const params: MatmulParams = .{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
        };
        sendSetBytes(enc, sel_registerName("setBytes:length:atIndex:"), &params, @sizeOf(MatmulParams), 4);

        if (use_gemv) {
            sendDispatch(
                enc,
                sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"),
                .{ .width = n, .height = 1, .depth = 1 },
                .{ .width = 32, .height = 1, .depth = 1 },
            );
        } else {
            const tg_w: usize = @min(n, 16);
            const tg_h: usize = @min(m, 16);
            sendDispatch(
                enc,
                sel_registerName("dispatchThreads:threadsPerThreadgroup:"),
                .{ .width = n, .height = m, .depth = 1 },
                .{ .width = tg_w, .height = tg_h, .depth = 1 },
            );
        }
        return true;
    }

    fn dispatch(m: usize, k: usize, x: []const f32, targets: []const Projection) bool {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (!ensureInit()) return false;
        const lane = &lanes[next_lane.fetchAdd(1, .monotonic) % lanes.len];
        const io = std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);
        const x_buf = lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const cmd = send0(queue, sel_registerName("commandBuffer")) orelse return false;
        const enc = send0(cmd, sel_registerName("computeCommandEncoder")) orelse return false;
        for (targets, 0..) |p, index| {
            if (!encode(enc, &lane.outputs[index], x_buf, m, k, p)) {
                send1Void(enc, sel_registerName("endEncoding"));
                return false;
            }
        }
        send1Void(enc, sel_registerName("endEncoding"));
        send1Void(cmd, sel_registerName("commit"));
        send1Void(cmd, sel_registerName("waitUntilCompleted"));

        const StatusFn = *const fn (id, SEL) callconv(.c) usize;
        const completed = 4; // MTLCommandBufferStatusCompleted
        if (@as(StatusFn, @ptrCast(&objc_msgSend))(cmd, sel_registerName("status")) != completed) return false;
        for (targets, 0..) |p, index| {
            const contents = send0(lane.outputs[index].y.buf, sel_registerName("contents")) orelse return false;
            const src: [*]const f32 = @ptrCast(@alignCast(contents));
            @memcpy(p.y, src[0..p.y.len]);
        }
        return true;
    }

    fn dispatchAdaIn1d(x: []f32, gamma: []const f32, beta: []const f32, channels: usize, frames: usize, eps: f32) bool {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (!ensureInit()) return false;
        const lane = &lanes[next_lane.fetchAdd(1, .monotonic) % lanes.len];
        const io = std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);
        const x_buf = lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const g_buf = lane.outputs[0].weights.upload(std.mem.sliceAsBytes(gamma)) orelse return false;
        const b_buf = lane.outputs[0].bias.upload(std.mem.sliceAsBytes(beta)) orelse return false;
        const cmd = send0(queue, sel_registerName("commandBuffer")) orelse return false;
        const enc = send0(cmd, sel_registerName("computeCommandEncoder")) orelse return false;
        sendSetPso(enc, sel_registerName("setComputePipelineState:"), pso_adain1d);
        const sel_set_buf = sel_registerName("setBuffer:offset:atIndex:");
        sendSetBuf(enc, sel_set_buf, x_buf, 0, 0);
        sendSetBuf(enc, sel_set_buf, g_buf, 0, 1);
        sendSetBuf(enc, sel_set_buf, b_buf, 0, 2);
        const params: AdaInParams = .{ .channels = @intCast(channels), .frames = @intCast(frames), .eps = eps };
        sendSetBytes(enc, sel_registerName("setBytes:length:atIndex:"), &params, @sizeOf(AdaInParams), 3);
        sendDispatch(
            enc,
            sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"),
            .{ .width = channels, .height = 1, .depth = 1 },
            .{ .width = 32, .height = 1, .depth = 1 },
        );
        send1Void(enc, sel_registerName("endEncoding"));
        send1Void(cmd, sel_registerName("commit"));
        send1Void(cmd, sel_registerName("waitUntilCompleted"));
        const StatusFn = *const fn (id, SEL) callconv(.c) usize;
        if (@as(StatusFn, @ptrCast(&objc_msgSend))(cmd, sel_registerName("status")) != 4) return false;
        const contents = send0(x_buf, sel_registerName("contents")) orelse return false;
        const src: [*]const f32 = @ptrCast(@alignCast(contents));
        @memcpy(x, src[0..x.len]);
        return true;
    }

    fn dispatchSnake(x: []f32, alpha: []const f32, channels: usize, frames: usize) bool {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (!ensureInit()) return false;
        const lane = &lanes[next_lane.fetchAdd(1, .monotonic) % lanes.len];
        const io = std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);
        const x_buf = lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const a_buf = lane.outputs[0].weights.upload(std.mem.sliceAsBytes(alpha)) orelse return false;
        const cmd = send0(queue, sel_registerName("commandBuffer")) orelse return false;
        const enc = send0(cmd, sel_registerName("computeCommandEncoder")) orelse return false;
        sendSetPso(enc, sel_registerName("setComputePipelineState:"), pso_snake);
        const sel_set_buf = sel_registerName("setBuffer:offset:atIndex:");
        sendSetBuf(enc, sel_set_buf, x_buf, 0, 0);
        sendSetBuf(enc, sel_set_buf, a_buf, 0, 1);
        const params: SnakeParams = .{ .channels = @intCast(channels), .frames = @intCast(frames) };
        sendSetBytes(enc, sel_registerName("setBytes:length:atIndex:"), &params, @sizeOf(SnakeParams), 2);
        sendDispatch(
            enc,
            sel_registerName("dispatchThreads:threadsPerThreadgroup:"),
            .{ .width = frames, .height = channels, .depth = 1 },
            .{ .width = @min(frames, 16), .height = @min(channels, 16), .depth = 1 },
        );
        send1Void(enc, sel_registerName("endEncoding"));
        send1Void(cmd, sel_registerName("commit"));
        send1Void(cmd, sel_registerName("waitUntilCompleted"));
        const StatusFn = *const fn (id, SEL) callconv(.c) usize;
        if (@as(StatusFn, @ptrCast(&objc_msgSend))(cmd, sel_registerName("status")) != 4) return false;
        const contents = send0(x_buf, sel_registerName("contents")) orelse return false;
        const src: [*]const f32 = @ptrCast(@alignCast(contents));
        @memcpy(x, src[0..x.len]);
        return true;
    }

    fn dispatchLeakyRelu(x: []f32, slope: f32) bool {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if (!ensureInit()) return false;
        const lane = &lanes[next_lane.fetchAdd(1, .monotonic) % lanes.len];
        const io = std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);
        const x_buf = lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const cmd = send0(queue, sel_registerName("commandBuffer")) orelse return false;
        const enc = send0(cmd, sel_registerName("computeCommandEncoder")) orelse return false;
        sendSetPso(enc, sel_registerName("setComputePipelineState:"), pso_leaky_relu);
        sendSetBuf(enc, sel_registerName("setBuffer:offset:atIndex:"), x_buf, 0, 0);
        const params: LeakyParams = .{ .n = @intCast(x.len), .slope = slope };
        sendSetBytes(enc, sel_registerName("setBytes:length:atIndex:"), &params, @sizeOf(LeakyParams), 1);
        sendDispatch(
            enc,
            sel_registerName("dispatchThreads:threadsPerThreadgroup:"),
            .{ .width = x.len, .height = 1, .depth = 1 },
            .{ .width = @min(x.len, 256), .height = 1, .depth = 1 },
        );
        send1Void(enc, sel_registerName("endEncoding"));
        send1Void(cmd, sel_registerName("commit"));
        send1Void(cmd, sel_registerName("waitUntilCompleted"));
        const StatusFn = *const fn (id, SEL) callconv(.c) usize;
        if (@as(StatusFn, @ptrCast(&objc_msgSend))(cmd, sel_registerName("status")) != 4) return false;
        const contents = send0(x_buf, sel_registerName("contents")) orelse return false;
        const src: [*]const f32 = @ptrCast(@alignCast(contents));
        @memcpy(x, src[0..x.len]);
        return true;
    }
} else struct {
    fn ensureInit() bool {
        return false;
    }
};

pub fn hasDevice() bool {
    if (comptime !enabled) return false;
    return Impl.MTLCreateSystemDefaultDevice() != null;
}

pub fn isAvailable() bool {
    return Impl.ensureInit();
}

/// One immutable checkpoint matrix owns one GPU buffer for its lifetime.
/// Arbitrary caller buffers are uploaded afresh into the dispatch lease.
pub const Storage = struct {
    lock: std.Io.Mutex = .init,
    buf: ?*anyopaque = null,

    pub fn create(a: std.mem.Allocator) !?*Storage {
        if (!enabled) return null;
        const storage = try a.create(Storage);
        storage.* = .{};
        return storage;
    }

    pub fn clear(self: *Storage) void {
        if (comptime enabled) {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.lock.lockUncancelable(io);
            defer self.lock.unlock(io);
            if (self.buf != null) {
                Impl.send1Void(self.buf, Impl.sel_registerName("release"));
                self.buf = null;
            }
        }
    }

    pub fn destroy(self: *Storage, a: std.mem.Allocator) void {
        self.clear();
        a.destroy(self);
    }
};

pub fn matmul(
    qtype: quant.QuantType,
    m: usize,
    n: usize,
    k: usize,
    x: []const f32,
    w_bytes: []const u8,
    bias: ?[]const f32,
    y: []f32,
) bool {
    return matmulStored(null, qtype, m, n, k, x, w_bytes, bias, y);
}

pub fn matmulStored(
    storage: ?*Storage,
    qtype: quant.QuantType,
    m: usize,
    n: usize,
    k: usize,
    x: []const f32,
    w_bytes: []const u8,
    bias: ?[]const f32,
    y: []f32,
) bool {
    if (comptime !enabled) return false;
    if (!eligible(qtype, m, n, k)) return false;
    return Impl.dispatch(m, k, x, &.{.{ .storage = storage, .qtype = qtype, .n = n, .weights = w_bytes, .bias = bias, .y = y }});
}

/// Projections sharing activations have independent weight, bias and output
/// bindings. A bounded group uploads X once and waits on one command buffer.
pub fn project(m: usize, k: usize, x: []const f32, targets: []const Projection) bool {
    if (comptime !enabled) return false;
    if (x.len < m * k or targets.len == 0) return false;
    for (targets) |p| {
        if (!eligible(p.qtype, m, p.n, k) or p.y.len != m * p.n) return false;
        if (p.bias) |bias| if (bias.len < p.n) return false;
    }
    var rest = targets;
    while (rest.len != 0) {
        const len = @min(rest.len, batch_size);
        if (!Impl.dispatch(m, k, x[0 .. m * k], rest[0..len])) return false;
        rest = rest[len..];
    }
    return true;
}

pub fn eligible(qtype: quant.QuantType, m: usize, n: usize, k: usize) bool {
    if (!enabled) return false;
    // Dispatch huge large-model M=1 Q8_0 vocab heads via SIMDgroup-cooperative GEMV, and large
    // encoder/prefill GEMMs via 2D Metal shaders; keep tiny M=1 hidden layers on zero-latency CPU!
    if (m == 1) {
        if (!(n >= 16_384 and k >= 768 and (qtype == .q8_0 or qtype == .q5_1 or qtype == .q5_0 or qtype == .q4_0 or qtype == .q4_1 or ((qtype == .q2_k or qtype == .q3_k or qtype == .q4_k or qtype == .q5_k or qtype == .q6_k) and k % 256 == 0) or qtype == .f32 or qtype == .f16 or qtype == .bf16))) return false;
    } else if (m < 8 or @as(u128, m) * @as(u128, n) * @as(u128, k) < 524_288) {
        return false;
    }
    return switch (qtype) {
        .f32, .f16, .bf16 => true,
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1 => k % 32 == 0,
        .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => k % 256 == 0,
    };
}

/// Optional GPU-accelerated AdaIN1D (`[C, T]`). Returns `false` when Metal is unavailable or the
/// tensor is small enough that CPU SIMD is faster.
pub fn adaIN1d(x: []f32, gamma: []const f32, beta: []const f32, channels: usize, frames: usize, eps: f32) bool {
    if (comptime !enabled) return false;
    if (channels == 0 or frames == 0 or channels * frames < 8192) return false;
    if (x.len < channels * frames or gamma.len < channels or beta.len < channels) return false;
    return Impl.dispatchAdaIn1d(x[0 .. channels * frames], gamma[0..channels], beta[0..channels], channels, frames, eps);
}

/// Optional GPU-accelerated Snake activation (`x + sin^2(alpha * x) / alpha`) on `[C, T]`.
pub fn snakeInplace(x: []f32, alpha: []const f32, channels: usize, frames: usize) bool {
    if (comptime !enabled) return false;
    if (channels == 0 or frames == 0 or channels * frames < 16_384) return false;
    if (x.len < channels * frames or alpha.len < channels) return false;
    return Impl.dispatchSnake(x[0 .. channels * frames], alpha[0..channels], channels, frames);
}

/// Optional GPU-accelerated LeakyReLU on large feature maps.
pub fn leakyReluInplace(x: []f32, slope: f32) bool {
    if (comptime !enabled) return false;
    if (x.len < 32_768) return false;
    return Impl.dispatchLeakyRelu(x, slope);
}

test "a reused matrix address must reflect the new contents" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 64 * 128);
    defer a.free(x);
    const y = try a.alloc(f32, 64 * 128);
    defer a.free(y);
    const w = try a.alloc(f32, 128 * 128);
    defer a.free(w);
    @memset(x, 1);
    for ([_]f32{ 1, 2 }) |value| {
        @memset(w, value);
        if (!matmul(.f32, 64, 128, 128, x, std.mem.sliceAsBytes(w), null, y)) return error.SkipZigTest;

        try std.testing.expectEqual(value * 128, y[0]);
    }
}
