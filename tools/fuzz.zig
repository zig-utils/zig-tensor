//! Deterministic fuzzing for `zig-tensor` parsers (`safetensors`, `gguf`, `npy`, `wav`), quantizers,
//! neural activations, KV-caches, autograd losses, sampling, and spectral DSP primitives.
const std = @import("std");
const tensor = @import("tensor");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const iterations = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 10_000;
    const seed = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 0x5eed_5eed;

    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();
    var buf: [2048]u8 = undefined;

    for (0..iterations) |iter| {
        const len = random.uintLessThan(usize, buf.len + 1);
        random.bytes(buf[0..len]);

        // Bias iterations with valid magic prefixes to reach deeper parser paths.
        if (len >= 8 and (iter % 5) == 1) {
            @memcpy(buf[0..4], "GGUF");
            std.mem.writeInt(u32, buf[4..8], 3, .little);
        } else if (len >= 16 and (iter % 5) == 2) {
            const hlen = @min(len - 8, 64);
            std.mem.writeInt(u64, buf[0..8], hlen, .little);
            buf[8] = '{';
        } else if (len >= 16 and (iter % 5) == 3) {
            @memcpy(buf[0..6], "\x93NUMPY");
            buf[6] = 1;
            buf[7] = 0;
            const hlen: u16 = @intCast(@min(len - 10, 64));
            std.mem.writeInt(u16, buf[8..10], hlen, .little);
            buf[10] = '{';
        } else if (len >= 24 and (iter % 5) == 4) {
            @memcpy(buf[0..4], "RIFF");
            std.mem.writeInt(u32, buf[4..8], @intCast(len - 8), .little);
            @memcpy(buf[8..12], "WAVE");
            @memcpy(buf[12..16], "fmt ");
        }

        if (tensor.formats.gguf.parse(init.gpa, buf[0..len])) |parsed_val| {
            var p = parsed_val;
            defer p.deinit();
            var it = p.tensors.iterator();
            var checked: usize = 0;
            while (it.next()) |kv| {
                if (checked >= 4) break;
                checked += 1;
                if (kv.value_ptr.numel() <= 4096) {
                    if (p.readF32Alloc(init.gpa, kv.key_ptr.*)) |vals| {
                        init.gpa.free(vals);
                    } else |_| {}
                }
            }
        } else |_| {}

        if (tensor.formats.safetensors.parseHeader(init.gpa, buf[0..len])) |parsed_val| {
            var p = parsed_val;
            defer p.deinit(init.gpa);
            var it = p.entries.iterator();
            var checked: usize = 0;
            while (it.next()) |kv| {
                if (checked >= 4) break;
                checked += 1;
                if (kv.value_ptr.numel() <= 4096) {
                    if (p.readF32Alloc(init.gpa, kv.key_ptr.*)) |vals| {
                        init.gpa.free(vals);
                    } else |_| {}
                }
            }
        } else |_| {}

        if (tensor.formats.npy.parse(buf[0..len])) |p| {
            if (p.numel() <= 4096) {
                if (p.readF32Alloc(init.gpa)) |vals| {
                    init.gpa.free(vals);
                } else |_| {}
            }
        } else |_| {}

        if (tensor.formats.wav.parse(buf[0..len])) |w| {
            if (w.num_frames <= 4096) {
                if (w.readMonoF32Alloc(init.gpa)) |pcm| {
                    init.gpa.free(pcm);
                } else |_| {}
            }
        } else |_| {}

        _ = tensor.formats.ggml.detectFormat(buf[0..len]);

        // Quantizer & fused dot-product round-trip fuzzing (including 256-elem Q4_K/Q5_K/Q6_K!)
        if ((iter & 15) == 0) {
            var src: [256]f32 = undefined;
            var x: [256]f32 = undefined;
            const scale: f32 = switch (iter & 48) {
                0 => 1.0,
                16 => 1e-4,
                32 => 50.0,
                else => 0.0,
            };
            for (0..256) |i| {
                src[i] = (random.float(f32) * 2.0 - 1.0) * scale;
                x[i] = (random.float(f32) * 2.0 - 1.0) * 2.0;
            }
            var x_q8: [8 * 34]u8 = undefined;
            tensor.quant.quantizeRowQ8_0(&x, &x_q8);
            const qtypes = [_]tensor.QuantType{ .f32, .f16, .bf16, .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k };
            const qt = qtypes[(iter >> 4) % qtypes.len];
            var qbuf: [1024]u8 = undefined;
            var dq: [256]f32 = undefined;
            try tensor.quant.quantizeRow(qt, &src, &qbuf);
            const rb = qt.rowBytes(256);
            tensor.quant.dequantizeRow(qt, qbuf[0..rb], &dq);
            for (dq) |v| {
                if (!std.math.isFinite(v)) return error.NonFiniteQuantOutput;
            }
            const qm = tensor.quant.quantErrorMetrics(&src, &dq);
            if (!std.math.isFinite(qm.rmse) or !std.math.isFinite(qm.max_abs)) return error.NonFiniteQuantMetrics;
            const d_f32 = tensor.quant.vecDot(qt, qbuf[0..rb], &x, null);
            if (!std.math.isFinite(d_f32)) return error.NonFiniteDotOutput;
            if (qt == .q8_0 or qt == .q4_0 or qt == .q4_1 or qt == .q5_0 or qt == .q5_1 or qt == .q4_k or qt == .q5_k or qt == .q6_k) {
                const d_q8 = tensor.quant.vecDot(qt, qbuf[0..rb], &x, &x_q8);
                if (!std.math.isFinite(d_q8)) return error.NonFiniteDotOutput;
            }
        }

        // Activations, sampling, autograd, KV-cache, & spectral DSP fuzzing
        if ((iter & 31) == 0) {
            const n = 1 + random.uintLessThan(usize, 64);
            var vals: [64]f32 = undefined;
            for (0..n) |i| vals[i] = (random.float(f32) * 2.0 - 1.0) * 20.0;
            var s = vals;
            tensor.ops.softmaxInplace(s[0..n]);
            for (s[0..n]) |v| if (!std.math.isFinite(v) or v < 0.0) return error.InvalidSoftmax;
            var g = vals;
            tensor.ops.geluInplace(g[0..n]);
            tensor.ops.geluApproxInplace(g[0..n]);
            tensor.ops.siluInplace(g[0..n]);
            tensor.tts_ops.hardSwishInplace(g[0..n]);
            tensor.tts_ops.eluInplace(g[0..n], 1.0);
            tensor.tts_ops.geluQuickInplace(g[0..n]);
            for (g[0..n]) |v| if (!std.math.isFinite(v)) return error.NonFiniteActivation;
            const ent = tensor.sampling.softmaxEntropy(vals[0..n]);
            if (!std.math.isFinite(ent) or ent < 0.0) return error.InvalidEntropy;
            var targets: [64]f32 = undefined;
            var bce_g: [64]f32 = undefined;
            for (0..n) |i| targets[i] = if (vals[i] > 0.0) 1.0 else 0.0;
            const bce = tensor.autograd.bceWithLogitsLossAndGrad(vals[0..n], targets[0..n], bce_g[0..n]);
            if (!std.math.isFinite(bce) or bce < 0.0) return error.InvalidBce;
            const fl = tensor.autograd.focalLossAndGrad(vals[0..n], targets[0..n], 0.25, 2.0, bce_g[0..n]);
            if (!std.math.isFinite(fl) or fl < 0.0) return error.InvalidFocal;
            const ls_ce = try tensor.autograd.labelSmoothedCrossEntropyLossAndGrad(vals[0..n], 0, 0.1, bce_g[0..n]);
            if (!std.math.isFinite(ls_ce)) return error.InvalidLabelSmoothedCe;
            const flat = tensor.spectral.spectralFlatness(vals[0..n]);
            if (!std.math.isFinite(flat) or flat < 0.0 or flat > 1.0) return error.InvalidFlatness;
            const cent = tensor.spectral.spectralCentroid(vals[0..n], 16000, 128);
            if (!std.math.isFinite(cent) or cent < 0.0) return error.InvalidCentroid;
            const rms = tensor.spectral.rmsEnergy(vals[0..n]);
            const zcr = tensor.spectral.zeroCrossingRate(vals[0..n]);
            if (!std.math.isFinite(rms) or !std.math.isFinite(zcr)) return error.InvalidDspMetric;
            _ = tensor.spectral.trimSilence(vals[0..n], -30.0, 8);
            var faded = vals;
            _ = tensor.spectral.dcOffsetRemoveInplace(faded[0..n]);
            var hpf = try tensor.spectral.BiquadFilter.highPass(16000, 80.0, 0.7071);
            hpf.processInplace(faded[0..n]);
            tensor.spectral.fadeInOutInplace(faded[0..n], @min(n, 4), @min(n, 4));
            for (faded[0..n]) |v| if (!std.math.isFinite(v)) return error.NonFiniteFade;
            var samp = vals;
            tensor.sampling.applyNoRepeatNgram(samp[0..n], &.{ 0, 0 }, 2);
            const tok = try tensor.sampling.sampleToken(init.gpa, samp[0..n], .{
                .temperature = 0.8,
                .top_k = @min(n, 8),
                .top_p = 0.9,
                .min_p = 0.05,
                .repetition_penalty = 1.1,
                .presence_penalty = 0.2,
                .frequency_penalty = 0.1,
            }, &.{0}, random);
            if (tok >= n) return error.InvalidSampledToken;
            var mstate = tensor.sampling.MirostatV2State.init(3.0, 0.1);
            var msamp = vals;
            const mtok = try tensor.sampling.sampleMirostatV2(init.gpa, msamp[0..n], &mstate, 0.9, random);
            if (mtok >= n or !std.math.isFinite(mstate.mu)) return error.InvalidMirostat;
            if (n >= 4) {
                var durs: [4]u32 = undefined;
                try tensor.tts_ops.monotonicAlignmentSearch(init.gpa, vals[0..n], 2, n / 2, durs[0..2]);
                if (durs[0] + durs[1] != n / 2) return error.InvalidMas;
                var cg = try tensor.ctc.ctcGreedyDecode(init.gpa, vals[0..n], n / 4, 4, 0);
                defer cg.deinit(init.gpa);
                var ctc_lps = vals;
                tensor.ops.logSoftmaxRowsInplace(ctc_lps[0..((n / 4) * 4)], n / 4, 4);
                const cbeams = try tensor.ctc.ctcPrefixBeamSearch(init.gpa, ctc_lps[0..((n / 4) * 4)], n / 4, 4, 0, 3, 3);
                defer tensor.ctc.deinitHypotheses(init.gpa, cbeams);
                var mask: [64]u8 = undefined;
                tensor.vision.thresholdMask(vals[0..n], 0.0, mask[0..n]);
                const blobs = try tensor.vision.connectedComponentsBboxes(init.gpa, mask[0..n], vals[0..n], 1, n, 1);
                defer init.gpa.free(blobs);
                const segs = try tensor.spectral.vadEnergySegments(init.gpa, vals[0..n], 1000, .{
                    .frame_ms = 2,
                    .min_speech_ms = 2,
                    .min_silence_ms = 2,
                    .pad_ms = 1,
                });
                defer init.gpa.free(segs);
            }
            tensor.spectral.preEmphasisInplace(vals[0..n], 0.97);
            tensor.spectral.deEmphasisInplace(vals[0..n], 0.97);
            for (vals[0..n]) |v| if (!std.math.isFinite(v)) return error.NonFiniteEmphasis;
        }
    }

    std.debug.print("zig-tensor fuzz: {d} cases, seed {d}, ok\n", .{ iterations, seed });
}
