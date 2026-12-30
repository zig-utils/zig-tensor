const std = @import("std");
const bench = @import("bench");
const tensor = @import("tensor");

var mat_a: [256 * 256]f32 = undefined;
var mat_b: [256 * 256]f32 = undefined;
var mat_c: [256 * 256]f32 = undefined;

var lin_x: [64 * 512]f32 = undefined;
var lin_y: [64 * 512]f32 = undefined;
var lin_w_q8: tensor.WeightMatrix = .{};
var lin_w_q4: tensor.WeightMatrix = .{};
var lin_w_q2k: tensor.WeightMatrix = .{};
var lin_w_q3k: tensor.WeightMatrix = .{};
var lin_w_q4k: tensor.WeightMatrix = .{};
var lin_w_q5k: tensor.WeightMatrix = .{};
var lin_w_q6k: tensor.WeightMatrix = .{};

var attn_q: [64 * 512]f32 = undefined;
var attn_k: [64 * 512]f32 = undefined;
var attn_v: [64 * 512]f32 = undefined;
var attn_o: [64 * 512]f32 = undefined;

var norm_x: [256 * 512]f32 = undefined;
var norm_y: [256 * 512]f32 = undefined;
var norm_g: [512]f32 = undefined;
var norm_b: [512]f32 = undefined;

var act_buf: [65536]f32 = undefined;
var sm_buf: [32000]f32 = undefined;

var conv_in: [64 * 256]f32 = undefined;
var conv_out: [64 * 256]f32 = undefined;
var conv_w: tensor.WeightMatrix = .{};
var dw1d_w: [64 * 7]f32 = undefined;

var conv2d_in: [32 * 32 * 32]f32 = undefined;
var conv2d_out: [32 * 32 * 32]f32 = undefined;
var conv2d_w: tensor.WeightMatrix = .{};
var convt2d_in: [16 * 16 * 16]f32 = undefined;
var convt2d_out: [16 * 32 * 32]f32 = undefined;
var convt2d_w: tensor.WeightMatrix = .{};
var dw2d_w: [32 * 9]f32 = undefined;

var pcm_buf: [2048]f32 = undefined;
var biquad_buf: [2048]f32 = undefined;
var rope_cache: tensor.ops.RopeCache = undefined;
var rope_x: [64 * 8 * 64]f32 = undefined;
var kv_f16: tensor.kv_cache.SelfKVCacheF16 = undefined;
var kv_q8: tensor.kv_cache.SelfKVCacheQ8 = undefined;
var kv_step: [512]f32 = undefined;
var kv_k_out: [64 * 512]f32 = undefined;
var kv_v_out: [64 * 512]f32 = undefined;
var rgb_in: [128 * 128 * 3]u8 = undefined;
var chw_out: [128 * 128 * 3]f32 = undefined;
var ctc_lp: [100 * 64]f32 = undefined;
var bench_alloc: std.mem.Allocator = undefined;
var sink: f32 = 0.0;

fn benchSgemmNN256() void {
    tensor.gemm.sgemm(false, false, 256, 256, 256, 1.0, &mat_a, 256, &mat_b, 256, 0.0, &mat_c, 256);
    sink += mat_c[0];
}

fn benchSgemmNT256() void {
    tensor.gemm.sgemm(false, true, 256, 256, 256, 1.0, &mat_a, 256, &mat_b, 256, 0.0, &mat_c, 256);
    sink += mat_c[0];
}

fn benchLinearQ8() void {
    tensor.gemm.linearForward(64, &lin_w_q8, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ4() void {
    tensor.gemm.linearForward(64, &lin_w_q4, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ2K() void {
    tensor.gemm.linearForward(64, &lin_w_q2k, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ3K() void {
    tensor.gemm.linearForward(64, &lin_w_q3k, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ4K() void {
    tensor.gemm.linearForward(64, &lin_w_q4k, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ5K() void {
    tensor.gemm.linearForward(64, &lin_w_q5k, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchLinearQ6K() void {
    tensor.gemm.linearForward(64, &lin_w_q6k, &lin_x, null, &lin_y, 1);
    sink += lin_y[0];
}

fn benchFlashAttention() void {
    tensor.ops.flashAttention(&attn_q, &attn_k, &attn_v, &attn_o, 64, 64, 8, 64, false, 0, null);
    sink += attn_o[0];
}

fn benchGqaAttention() void {
    tensor.ops.flashAttentionGqaMT(&attn_q, attn_k[0 .. 64 * 128], attn_v[0 .. 64 * 128], &attn_o, 64, 64, 8, 2, 64, true, 0, 32, 1) catch unreachable;
    sink += attn_o[0];
}

fn benchLayerNorm() void {
    tensor.ops.layerNorm(&norm_x, &norm_g, &norm_b, &norm_y, 256, 512, 1e-5);
    sink += norm_y[0];
}

fn benchRmsNorm() void {
    tensor.ops.rmsNorm(&norm_x, &norm_g, &norm_y, 256, 512, 1e-5);
    sink += norm_y[0];
}

fn benchGelu() void {
    tensor.ops.geluInplace(&act_buf);
    sink += act_buf[0];
}

fn benchGeluApprox() void {
    tensor.ops.geluApproxInplace(&act_buf);
    sink += act_buf[0];
}

fn benchSoftmax() void {
    tensor.ops.softmaxInplace(&sm_buf);
    sink += sm_buf[0];
}

fn benchConv1d() void {
    tensor.conv.conv1d(bench_alloc, &conv_in, 64, 256, &conv_w, null, 3, .{ .padding = 1 }, &conv_out, 1) catch unreachable;
    sink += conv_out[0];
}

fn benchDepthwiseConv1d() void {
    tensor.conv.depthwiseConv1d(&conv_in, 64, 256, &dw1d_w, null, 7, .{ .padding = 3 }, &conv_out) catch unreachable;
    sink += conv_out[0];
}

fn benchConv2d() void {
    tensor.conv2d.conv2d(bench_alloc, &conv2d_in, 32, 32, 32, &conv2d_w, null, 3, 3, .{ .pad_h = 1, .pad_w = 1 }, &conv2d_out, 1) catch unreachable;
    sink += conv2d_out[0];
}

fn benchConvTranspose2d() void {
    tensor.conv2d.convTranspose2d(bench_alloc, &convt2d_in, 16, 16, 16, &convt2d_w, null, 16, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, &convt2d_out) catch unreachable;
    sink += convt2d_out[0];
}

fn benchDepthwiseConv2d() void {
    tensor.conv2d.depthwiseConv2d(&conv2d_in, 32, 32, 32, &dw2d_w, null, 3, 3, 1, 1, 1, 1, 1, 1, &conv2d_out) catch unreachable;
    sink += conv2d_out[0];
}

fn benchRopeCached() void {
    rope_cache.applyNeoX(&rope_x, 64, 8, 64, 0) catch unreachable;
    sink += rope_x[0];
}

fn benchBiquadHpf() void {
    @memcpy(&biquad_buf, &pcm_buf);
    var f = tensor.spectral.BiquadFilter.highPass(16000, 80.0, 0.7071) catch unreachable;
    f.processInplace(&biquad_buf);
    sink += biquad_buf[0];
}

fn benchKvCacheF16() void {
    kv_f16.writeStepF32(0, 0, &kv_step, &kv_step);
    kv_f16.readPrefixF32(0, 64, &kv_k_out, &kv_v_out);
    sink += kv_k_out[0] + kv_v_out[0];
}

fn benchKvCacheQ8() void {
    kv_q8.writeStepF32(0, 0, &kv_step, &kv_step);
    kv_q8.readPrefixF32(0, 64, &kv_k_out, &kv_v_out);
    sink += kv_k_out[0] + kv_v_out[0];
}

fn benchRgbToChw() void {
    tensor.vision.rgbU8ToChwF32(&rgb_in, 128, 128, .{ 0.485, 0.456, 0.406 }, .{ 0.229, 0.224, 0.225 }, &chw_out);
    sink += chw_out[0];
}

fn benchCtcGreedy() void {
    var g = tensor.ctc.ctcGreedyDecode(bench_alloc, &ctc_lp, 100, 64, 0) catch unreachable;
    defer g.deinit(bench_alloc);
    sink += g.avg_log_prob;
}

fn benchMfcc() void {
    const cfg = tensor.spectral.StftConfig{ .n_fft = 256, .hop_length = 64, .win_length = 256 };
    const m = tensor.spectral.mfcc(bench_alloc, &pcm_buf, 16000, cfg, 40, 13, 0.0, 8000.0, .slaney) catch unreachable;
    defer bench_alloc.free(m.data);
    sink += m.data[0];
}

fn benchStft256() void {
    const cfg = tensor.spectral.StftConfig{ .n_fft = 256, .hop_length = 64, .win_length = 256 };
    const s = tensor.spectral.stft(bench_alloc, &pcm_buf, cfg) catch unreachable;
    defer bench_alloc.free(s.data);
    const wav = tensor.spectral.istftComplex(bench_alloc, s.data, s.n_frames, cfg) catch unreachable;
    defer bench_alloc.free(wav);
    sink += wav[0];
}

fn benchStftKokoro20() void {
    const cfg = tensor.spectral.StftConfig{ .n_fft = 20, .hop_length = 5, .win_length = 20 };
    const s = tensor.spectral.stft(bench_alloc, &pcm_buf, cfg) catch unreachable;
    defer bench_alloc.free(s.data);
    const wav = tensor.spectral.istftComplex(bench_alloc, s.data, s.n_frames, cfg) catch unreachable;
    defer bench_alloc.free(wav);
    sink += wav[0];
}

pub fn main(init: std.process.Init) !void {
    bench_alloc = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const out_path = if (args.len > 1) args[1] else "zig-out/bench.json";
    if (std.fs.path.dirname(out_path)) |dir| try std.Io.Dir.cwd().createDirPath(init.io, dir);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (&mat_a) |*v| v.* = rng.float(f32) - 0.5;
    for (&mat_b) |*v| v.* = rng.float(f32) - 0.5;
    for (&lin_x) |*v| v.* = rng.float(f32) - 0.5;
    for (&attn_q) |*v| v.* = rng.float(f32) - 0.5;
    for (&attn_k) |*v| v.* = rng.float(f32) - 0.5;
    for (&attn_v) |*v| v.* = rng.float(f32) - 0.5;
    for (&norm_x) |*v| v.* = rng.float(f32) - 0.5;
    for (&norm_g) |*v| v.* = 1.0;
    for (&norm_b) |*v| v.* = 0.0;
    for (&act_buf) |*v| v.* = rng.float(f32) * 4.0 - 2.0;
    for (&sm_buf) |*v| v.* = rng.float(f32) * 10.0 - 5.0;
    for (&conv_in) |*v| v.* = rng.float(f32) - 0.5;
    for (&dw1d_w) |*v| v.* = rng.float(f32) - 0.5;
    for (&conv2d_in) |*v| v.* = rng.float(f32) - 0.5;
    for (&convt2d_in) |*v| v.* = rng.float(f32) - 0.5;
    for (&dw2d_w) |*v| v.* = rng.float(f32) - 0.5;
    for (&rope_x) |*v| v.* = rng.float(f32) - 0.5;
    for (&kv_step) |*v| v.* = rng.float(f32) - 0.5;
    for (&pcm_buf, 0..) |*v, i| v.* = @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 24000.0);

    rope_cache = try tensor.ops.RopeCache.init(init.gpa, 256, 64, 10000.0);
    defer rope_cache.deinit(init.gpa);

    kv_f16 = try tensor.kv_cache.SelfKVCacheF16.init(init.gpa, 1, 64, 512);
    defer kv_f16.deinit(init.gpa);
    kv_q8 = try tensor.kv_cache.SelfKVCacheQ8.init(init.gpa, 1, 64, 512);
    defer kv_q8.deinit(init.gpa);
    for (0..64) |pos| {
        kv_f16.writeStepF32(0, pos, &kv_step, &kv_step);
        kv_q8.writeStepF32(0, pos, &kv_step, &kv_step);
    }
    try kv_f16.advance(64);
    try kv_q8.advance(64);
    rng.bytes(&rgb_in);
    for (&ctc_lp) |*v| v.* = rng.float(f32) * -5.0;

    const w_dense = try init.gpa.alloc(f32, 512 * 512);
    defer init.gpa.free(w_dense);
    for (w_dense) |*v| v.* = rng.float(f32) - 0.5;
    lin_w_q8 = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q8_0);
    defer lin_w_q8.deinit(init.gpa);
    lin_w_q4 = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q4_0);
    defer lin_w_q4.deinit(init.gpa);
    lin_w_q2k = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q2_k);
    defer lin_w_q2k.deinit(init.gpa);
    lin_w_q3k = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q3_k);
    defer lin_w_q3k.deinit(init.gpa);
    lin_w_q4k = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q4_k);
    defer lin_w_q4k.deinit(init.gpa);
    lin_w_q5k = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q5_k);
    defer lin_w_q5k.deinit(init.gpa);
    lin_w_q6k = try tensor.WeightMatrix.fromQuantized(init.gpa, 512, 512, w_dense, .q6_k);
    defer lin_w_q6k.deinit(init.gpa);

    const cw_dense = try init.gpa.alloc(f32, 64 * 64 * 3);
    defer init.gpa.free(cw_dense);
    for (cw_dense) |*v| v.* = rng.float(f32) - 0.5;
    conv_w = try tensor.WeightMatrix.fromF32(init.gpa, 64, 64 * 3, cw_dense);
    defer conv_w.deinit(init.gpa);

    const c2w_dense = try init.gpa.alloc(f32, 32 * 32 * 9);
    defer init.gpa.free(c2w_dense);
    for (c2w_dense) |*v| v.* = rng.float(f32) - 0.5;
    conv2d_w = try tensor.WeightMatrix.fromF32(init.gpa, 32, 32 * 9, c2w_dense);
    defer conv2d_w.deinit(init.gpa);

    const ct2w_dense = try init.gpa.alloc(f32, 16 * 16 * 16);
    defer init.gpa.free(ct2w_dense);
    for (ct2w_dense) |*v| v.* = rng.float(f32) - 0.5;
    convt2d_w = try tensor.WeightMatrix.fromF32(init.gpa, 16, 16 * 16, ct2w_dense);
    defer convt2d_w.deinit(init.gpa);

    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("sgemm NN 256x256x256", benchSgemmNN256);
    try suite.add("sgemm NT 256x256x256", benchSgemmNT256);
    try suite.add("linear Q8_0 64x512x512", benchLinearQ8);
    try suite.add("linear Q4_0 64x512x512", benchLinearQ4);
    try suite.add("linear Q2_K 64x512x512", benchLinearQ2K);
    try suite.add("linear Q3_K 64x512x512", benchLinearQ3K);
    try suite.add("linear Q4_K 64x512x512", benchLinearQ4K);
    try suite.add("linear Q5_K 64x512x512", benchLinearQ5K);
    try suite.add("linear Q6_K 64x512x512", benchLinearQ6K);
    try suite.add("flashAttention 64x64 8h", benchFlashAttention);
    try suite.add("gqaAttention 64x64 8q/2kv w32", benchGqaAttention);
    try suite.add("layerNorm 256x512", benchLayerNorm);
    try suite.add("rmsNorm 256x512", benchRmsNorm);
    try suite.add("geluInplace 65536", benchGelu);
    try suite.add("geluApproxInplace 65536", benchGeluApprox);
    try suite.add("softmaxInplace 32000", benchSoftmax);
    try suite.add("conv1d 64->64 k=3 T=256", benchConv1d);
    try suite.add("depthwiseConv1d 64c k=7 T=256", benchDepthwiseConv1d);
    try suite.add("conv2d 32->32 3x3 32x32", benchConv2d);
    try suite.add("depthwiseConv2d 32c 3x3 32x32", benchDepthwiseConv2d);
    try suite.add("convTranspose2d 16->16 4x4 s2", benchConvTranspose2d);
    try suite.add("ropeCache NeoX 64x8x64", benchRopeCached);
    try suite.add("kvCacheF16 read64x512", benchKvCacheF16);
    try suite.add("kvCacheQ8 read64x512", benchKvCacheQ8);
    try suite.add("rgbU8ToChwF32 128x128", benchRgbToChw);
    try suite.add("ctcGreedy 100x64", benchCtcGreedy);
    try suite.add("biquad highPass 2048", benchBiquadHpf);
    try suite.add("stft+istft n_fft=256", benchStft256);
    try suite.add("stft+istft n_fft=20", benchStftKokoro20);
    try suite.add("mfcc 13x40", benchMfcc);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(sink);
}
