const std = @import("std");
const tensor = @import("tensor");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const out = &stdout.interface;

    const args = try init.minimal.args.toSlice(arena);
    const cmd: []const u8 = if (args.len > 1) args[1] else "info";

    if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try printUsage(out);
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "info") or std.mem.eql(u8, cmd, "version")) {
        const feats = tensor.cpu.detectFeatures();
        try out.print("zig-tensor {f}\n", .{tensor.version});
        try out.print("cpu: {s}\n", .{@tagName(tensor.cpu.detect())});
        try out.print("features: avx2={} fma={} neon={} dotprod={} fp16={} bf16={} i8mm={}\n", .{
            feats.avx2, feats.fma, feats.neon, feats.dotprod, feats.fp16, feats.bf16, feats.i8mm,
        });
        try out.print("accelerate: {}\n", .{tensor.use_accelerate});
        try out.print("metal: {}\n", .{tensor.use_metal});
        try out.print("max_workers: {d} (optimal: {d})\n", .{
            tensor.thread_pool.MaxWorkers,
            tensor.cpu.optimalThreads(tensor.thread_pool.MaxWorkers),
        });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect") and args.len >= 3) {
        const path = args[2];
        var list_tensors = false;
        var json_out = false;
        for (args[3..]) |arg| {
            if (std.mem.eql(u8, arg, "--tensors") or std.mem.eql(u8, arg, "-v")) list_tensors = true;
            if (std.mem.eql(u8, arg, "--json")) json_out = true;
        }
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size > 2 * 1024 * 1024 * 1024) return error.FileTooLarge;
        const bytes = try arena.alloc(u8, @intCast(stat.size));
        const n = try file.readPositionalAll(io, bytes, 0);
        const fmt = tensor.formats.ggml.detectFormat(bytes[0..n]);

        switch (fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, bytes[0..n]);
                defer parsed.deinit(arena);
                var total_params: u64 = 0;
                var it = parsed.entries.iterator();
                while (it.next()) |kv| total_params += kv.value_ptr.numel();
                if (json_out) {
                    try out.print("{{\"file\":\"{s}\",\"format\":\"safetensors\",\"bytes\":{d},\"tensors\":{d},\"params\":{d},\"metadata\":{d}}}\n", .{
                        path, n, parsed.entries.count(), total_params, parsed.metadata.count(),
                    });
                } else {
                    try out.print("file: {s}\nformat: safetensors\nbytes: {d}\ntensors: {d}\nparams: {d}\nmetadata: {d}\n", .{
                        path, n, parsed.entries.count(), total_params, parsed.metadata.count(),
                    });
                    if (list_tensors) {
                        var lit = parsed.entries.iterator();
                        while (lit.next()) |kv| {
                            const e = kv.value_ptr.*;
                            try out.print("  {s}: {s} [", .{ e.name, @tagName(e.dtype) });
                            for (e.shape, 0..) |d, di| {
                                if (di > 0) try out.writeAll(", ");
                                try out.print("{d}", .{d});
                            }
                            try out.print("] ({d} bytes)\n", .{e.byteLen()});
                        }
                    }
                }
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, bytes[0..n]);
                defer parsed.deinit();
                var total_params: u64 = 0;
                var it = parsed.tensors.iterator();
                while (it.next()) |kv| total_params += kv.value_ptr.numel();
                if (json_out) {
                    try out.print("{{\"file\":\"{s}\",\"format\":\"gguf\",\"gguf_version\":{d},\"bytes\":{d},\"tensors\":{d},\"params\":{d},\"metadata\":{d}}}\n", .{
                        path, parsed.version, n, parsed.tensors.count(), total_params, parsed.metadata.count(),
                    });
                } else {
                    try out.print("file: {s}\nformat: gguf\ngguf_version: {d}\nbytes: {d}\ntensors: {d}\nparams: {d}\nmetadata: {d}\n", .{
                        path, parsed.version, n, parsed.tensors.count(), total_params, parsed.metadata.count(),
                    });
                    if (list_tensors) {
                        var lit = parsed.tensors.iterator();
                        while (lit.next()) |kv| {
                            const t = kv.value_ptr.*;
                            try out.print("  {s}: {s} [", .{ t.name, @tagName(t.qtype) });
                            for (0..t.n_dims) |di| {
                                if (di > 0) try out.writeAll(", ");
                                try out.print("{d}", .{t.ne[di]});
                            }
                            try out.print("] ({d} bytes)\n", .{t.byte_len});
                        }
                    }
                }
            },
            .npy => {
                const parsed = try tensor.formats.npy.parse(bytes[0..n]);
                if (json_out) {
                    try out.print("{{\"file\":\"{s}\",\"format\":\"npy\",\"npy_version\":\"{d}.{d}\",\"dtype\":\"{s}\",\"bytes\":{d},\"params\":{d},\"shape\":[", .{
                        path, parsed.major, parsed.minor, @tagName(parsed.dtype), n, parsed.numel(),
                    });
                    for (parsed.shapeSlice(), 0..) |d, di| {
                        if (di > 0) try out.writeAll(",");
                        try out.print("{d}", .{d});
                    }
                    try out.writeAll("]}\n");
                } else {
                    try out.print("file: {s}\nformat: npy\nnpy_version: {d}.{d}\ndtype: {s}\nbytes: {d}\nparams: {d}\nshape: [", .{
                        path, parsed.major, parsed.minor, @tagName(parsed.dtype), n, parsed.numel(),
                    });
                    for (parsed.shapeSlice(), 0..) |d, di| {
                        if (di > 0) try out.writeAll(", ");
                        try out.print("{d}", .{d});
                    }
                    try out.writeAll("]\n");
                }
            },
            else => {
                if (json_out) {
                    try out.print("{{\"file\":\"{s}\",\"format\":\"{s}\",\"bytes\":{d}}}\n", .{ path, @tagName(fmt), n });
                } else {
                    try out.print("file: {s}\nformat: {s}\nbytes: {d}\n", .{ path, @tagName(fmt), n });
                }
            },
        }
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "quantize") and args.len >= 4) {
        const in_path = args[2];
        const out_path = args[3];
        var target_qtype: tensor.QuantType = .q8_0;
        var ai: usize = 4;
        while (ai < args.len) : (ai += 1) {
            if ((std.mem.eql(u8, args[ai], "--type") or std.mem.eql(u8, args[ai], "-t")) and ai + 1 < args.len) {
                ai += 1;
                target_qtype = parseQuantArg(args[ai]) catch {
                    try out.print("unsupported --type '{s}' (use q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k, f16, bf16, f32)\n", .{args[ai]});
                    try out.flush();
                    return error.UnsupportedQuantType;
                };
            }
        }

        const in_file = try std.Io.Dir.cwd().openFile(io, in_path, .{});
        defer in_file.close(io);
        const stat = try in_file.stat(io);
        if (stat.size > 2 * 1024 * 1024 * 1024) return error.FileTooLarge;
        const in_bytes = try arena.alloc(u8, @intCast(stat.size));
        const n = try in_file.readPositionalAll(io, in_bytes, 0);
        const in_fmt = tensor.formats.ggml.detectFormat(in_bytes[0..n]);

        var write_meta: std.ArrayList(tensor.formats.gguf.WriteMeta) = .empty;
        try write_meta.append(arena, .{ .key = "general.quantizer", .value = .{ .string = "zig-tensor" } });
        var write_tensors: std.ArrayList(tensor.formats.gguf.WriteTensor) = .empty;
        var quantized_count: usize = 0;
        var kept_f32_count: usize = 0;

        switch (in_fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, in_bytes[0..n]);
                defer parsed.deinit(arena);
                var mit = parsed.metadata.iterator();
                while (mit.next()) |kv| {
                    try write_meta.append(arena, .{ .key = kv.key_ptr.*, .value = .{ .string = kv.value_ptr.* } });
                }
                var tit = parsed.entries.iterator();
                while (tit.next()) |kv| {
                    const entry = kv.value_ptr.*;
                    if (entry.shape.len == 0 or entry.shape.len > 4) continue;
                    const f32_vals = try parsed.readF32Alloc(arena, entry.name);
                    // Reverse PyTorch shape `[d0, ..., d_{k-1}]` to GGML dimension order `ne[0] = innermost`.
                    const ne = try arena.alloc(usize, entry.shape.len);
                    for (0..entry.shape.len) |d| ne[d] = entry.shape[entry.shape.len - 1 - d];
                    const res = try quantizeTensorPayload(arena, entry.name, ne, f32_vals, target_qtype);
                    if (res.qtype == .f32 and target_qtype != .f32) kept_f32_count += 1 else quantized_count += 1;
                    try write_tensors.append(arena, res);
                }
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, in_bytes[0..n]);
                defer parsed.deinit();
                var mit = parsed.metadata.iterator();
                while (mit.next()) |kv| {
                    if (std.mem.eql(u8, kv.key_ptr.*, "general.quantizer")) continue;
                    try write_meta.append(arena, .{ .key = kv.key_ptr.*, .value = kv.value_ptr.* });
                }
                var tit = parsed.tensors.iterator();
                while (tit.next()) |kv| {
                    const info = kv.value_ptr.*;
                    const f32_vals = try parsed.readF32Alloc(arena, info.name);
                    const ne = try arena.dupe(usize, info.ne[0..info.n_dims]);
                    const res = try quantizeTensorPayload(arena, info.name, ne, f32_vals, target_qtype);
                    if (res.qtype == .f32 and target_qtype != .f32) kept_f32_count += 1 else quantized_count += 1;
                    try write_tensors.append(arena, res);
                }
            },
            else => {
                try out.print("unsupported input format for quantize (expected .safetensors or .gguf): {s}\n", .{in_path});
                try out.flush();
                return error.InvalidModel;
            },
        }

        const gguf_bytes = try tensor.formats.gguf.writeToBytes(arena, write_meta.items, write_tensors.items);
        if (std.fs.path.dirname(out_path)) |dir| {
            if (dir.len > 0) std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
        defer out_file.close(io);
        try out_file.writeStreamingAll(io, gguf_bytes);

        const ratio: f64 = if (n > 0) @as(f64, @floatFromInt(gguf_bytes.len)) / @as(f64, @floatFromInt(n)) else 1.0;
        try out.print("quantized {s} -> {s} ({s})\n", .{ in_path, out_path, @tagName(target_qtype) });
        try out.print("tensors: {d} quantized, {d} kept f32\n", .{ quantized_count, kept_f32_count });
        try out.print("size: {d} -> {d} bytes ({d:.2}x)\n", .{ n, gguf_bytes.len, ratio });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "validate") and args.len >= 3) {
        const path = args[2];
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size > 2 * 1024 * 1024 * 1024) return error.FileTooLarge;
        const bytes = try arena.alloc(u8, @intCast(stat.size));
        const n = try file.readPositionalAll(io, bytes, 0);
        const fmt = tensor.formats.ggml.detectFormat(bytes[0..n]);

        var stats = ValidateStats{};
        switch (fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, bytes[0..n]);
                defer parsed.deinit(arena);
                var it = parsed.entries.iterator();
                while (it.next()) |kv| {
                    const vals = try parsed.readF32Alloc(arena, kv.key_ptr.*);
                    if (stats.accumulate(vals)) {
                        try out.print("INVALID (NaN/Inf): {s}\n", .{kv.key_ptr.*});
                    }
                }
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, bytes[0..n]);
                defer parsed.deinit();
                var it = parsed.tensors.iterator();
                while (it.next()) |kv| {
                    const vals = try parsed.readF32Alloc(arena, kv.key_ptr.*);
                    if (stats.accumulate(vals)) {
                        try out.print("INVALID (NaN/Inf): {s}\n", .{kv.key_ptr.*});
                    }
                }
            },
            .npy => {
                const parsed = try tensor.formats.npy.parse(bytes[0..n]);
                const vals = try parsed.readF32Alloc(arena);
                if (stats.accumulate(vals)) {
                    try out.print("INVALID (NaN/Inf): {s}\n", .{path});
                }
            },
            else => {
                try out.print("unsupported or corrupt model header: {s}\n", .{path});
                try out.flush();
                return error.InvalidModel;
            },
        }
        if (stats.has_finite) {
            try out.print("validated {s} ({s}): {d} tensors, {d} params, range=[{d:.4}, {d:.4}], zeros={d}, bad={d}\n", .{
                path, @tagName(fmt), stats.checked, stats.total_params, stats.global_min, stats.global_max, stats.zero_tensors, stats.bad_tensors,
            });
        } else {
            try out.print("validated {s} ({s}): {d} tensors, {d} params, range=n/a, zeros={d}, bad={d}\n", .{
                path, @tagName(fmt), stats.checked, stats.total_params, stats.zero_tensors, stats.bad_tensors,
            });
        }
        try out.flush();
        if (stats.bad_tensors > 0) return error.InvalidModel;
        return;
    }

    if (std.mem.eql(u8, cmd, "diff") and args.len >= 4) {
        const path_a = args[2];
        const path_b = args[3];
        const bytes_a = try readModelFile(io, arena, path_a);
        const bytes_b = try readModelFile(io, arena, path_b);
        var map_a = try loadTensorMap(arena, bytes_a);
        defer map_a.deinit();
        var map_b = try loadTensorMap(arena, bytes_b);
        defer map_b.deinit();

        var matched: usize = 0;
        var missing_b: usize = 0;
        var mismatched_len: usize = 0;
        var global_max_err: f32 = 0.0;
        var worst_cos: f32 = 1.0;
        var worst_name: []const u8 = "";
        var rmse_sum: f64 = 0.0;

        var it = map_a.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            const va = kv.value_ptr.*;
            const vb = map_b.get(name) orelse {
                missing_b += 1;
                continue;
            };
            if (va.len != vb.len) {
                mismatched_len += 1;
                continue;
            }
            const d = computeTensorDiff(va, vb);
            matched += 1;
            rmse_sum += d.rmse;
            if (d.max_abs > global_max_err) global_max_err = d.max_abs;
            if (d.cosine < worst_cos) {
                worst_cos = d.cosine;
                worst_name = name;
            }
        }
        var extra_b: usize = 0;
        var it_b = map_b.keyIterator();
        while (it_b.next()) |k| {
            if (!map_a.contains(k.*)) extra_b += 1;
        }
        const mean_rmse: f64 = if (matched > 0) rmse_sum / @as(f64, @floatFromInt(matched)) else 0.0;
        try out.print("diff {s} vs {s}\n", .{ path_a, path_b });
        try out.print("matched: {d}, missing_in_b: {d}, extra_in_b: {d}, shape_mismatch: {d}\n", .{
            matched, missing_b, extra_b, mismatched_len,
        });
        try out.print("max_abs_err: {d:.6}, mean_rmse: {d:.6}, worst_cosine: {d:.6} ({s})\n", .{
            global_max_err, mean_rmse, worst_cos, worst_name,
        });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "convert") and args.len >= 4) {
        const in_path = args[2];
        const out_path = args[3];
        var target_dtype: tensor.QuantType = .f32;
        var ai: usize = 4;
        while (ai < args.len) : (ai += 1) {
            if ((std.mem.eql(u8, args[ai], "--dtype") or std.mem.eql(u8, args[ai], "-d")) and ai + 1 < args.len) {
                ai += 1;
                target_dtype = parseDenseDtypeArg(args[ai]) catch {
                    try out.print("unsupported --dtype '{s}' (use f32, f16, or bf16)\n", .{args[ai]});
                    try out.flush();
                    return error.UnsupportedQuantType;
                };
            }
        }
        const in_bytes = try readModelFile(io, arena, in_path);
        const st_bytes = try convertToSafetensorsBytes(arena, in_bytes, target_dtype);
        if (std.fs.path.dirname(out_path)) |dir| {
            if (dir.len > 0) std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
        defer out_file.close(io);
        try out_file.writeStreamingAll(io, st_bytes);
        try out.print("converted {s} -> {s} ({s}, {d} bytes)\n", .{ in_path, out_path, @tagName(target_dtype), st_bytes.len });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "wav-info") and args.len >= 3) {
        const path = args[2];
        var json_out = false;
        for (args[3..]) |arg| {
            if (std.mem.eql(u8, arg, "--json")) json_out = true;
        }
        const bytes = try readModelFile(io, arena, path);
        const w = try tensor.formats.wav.parse(bytes);
        const mono = try w.readMonoF32Alloc(arena);
        const rms = tensor.spectral.rmsEnergy(mono);
        const rms_db = tensor.spectral.amplitudeToDb(rms);
        const zcr = tensor.spectral.zeroCrossingRate(mono);
        var peak: f32 = 0.0;
        for (mono) |s| {
            const av = @abs(s);
            if (av > peak) peak = av;
        }
        if (json_out) {
            try out.print("{{\"file\":\"{s}\",\"format\":\"{s}\",\"sample_rate\":{d},\"channels\":{d},\"bits_per_sample\":{d},\"frames\":{d},\"duration_s\":{d:.4},\"rms\":{d:.6},\"rms_db\":{d:.2},\"peak\":{d:.6},\"zcr\":{d:.6}}}\n", .{
                path, @tagName(w.audio_format), w.sample_rate, w.num_channels, w.bits_per_sample, w.num_frames, w.durationSeconds(), rms, rms_db, peak, zcr,
            });
        } else {
            try out.print("file: {s}\nformat: wav ({s}, {d}-bit)\nsample_rate: {d} Hz\nchannels: {d}\nframes: {d} ({d:.3}s)\nrms: {d:.5} ({d:.2} dBFS)\npeak: {d:.5}\nzcr: {d:.5}\n", .{
                path, @tagName(w.audio_format), w.bits_per_sample, w.sample_rate, w.num_channels, w.num_frames, w.durationSeconds(), rms, rms_db, peak, zcr,
            });
        }
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "export-npy") and args.len >= 5) {
        const in_path = args[2];
        const tensor_name = args[3];
        const out_path = args[4];
        const in_bytes = try readModelFile(io, arena, in_path);
        const npy_bytes = try exportTensorToNpyBytes(arena, in_bytes, tensor_name);
        if (std.fs.path.dirname(out_path)) |dir| {
            if (dir.len > 0) std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
        defer out_file.close(io);
        try out_file.writeStreamingAll(io, npy_bytes);
        try out.print("exported '{s}' from {s} -> {s} ({d} bytes)\n", .{ tensor_name, in_path, out_path, npy_bytes.len });
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "stats") and args.len >= 3) {
        const path = args[2];
        const bytes = try readModelFile(io, arena, path);
        const fmt = tensor.formats.ggml.detectFormat(bytes);
        var buckets = std.EnumArray(tensor.QuantType, DtypeBucket).initFill(.{});
        var total_params: u64 = 0;
        var total_tensor_bytes: u64 = 0;
        var total_tensors: usize = 0;

        switch (fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, bytes);
                defer parsed.deinit(arena);
                var it = parsed.entries.iterator();
                while (it.next()) |kv| {
                    const e = kv.value_ptr.*;
                    const b = buckets.getPtr(e.dtype);
                    b.tensors += 1;
                    b.params += e.numel();
                    b.bytes += e.byteLen();
                    total_tensors += 1;
                    total_params += e.numel();
                    total_tensor_bytes += e.byteLen();
                }
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, bytes);
                defer parsed.deinit();
                var it = parsed.tensors.iterator();
                while (it.next()) |kv| {
                    const t = kv.value_ptr.*;
                    const b = buckets.getPtr(t.qtype);
                    b.tensors += 1;
                    b.params += t.numel();
                    b.bytes += t.byte_len;
                    total_tensors += 1;
                    total_params += t.numel();
                    total_tensor_bytes += t.byte_len;
                }
            },
            else => return error.InvalidModel,
        }

        const avg_bpp: f64 = if (total_params > 0)
            (@as(f64, @floatFromInt(total_tensor_bytes)) * 8.0) / @as(f64, @floatFromInt(total_params))
        else
            0.0;
        try out.print("model: {s} ({s})\ntensors: {d}, params: {d}, payload: {d} bytes ({d:.2} bits/param)\n", .{
            path, @tagName(fmt), total_tensors, total_params, total_tensor_bytes, avg_bpp,
        });
        inline for (std.enums.values(tensor.QuantType)) |qt| {
            const b = buckets.get(qt);
            if (b.tensors > 0) {
                try out.print("  {s}: {d} tensors, {d} params, {d} bytes\n", .{ @tagName(qt), b.tensors, b.params, b.bytes });
            }
        }
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "split-wav") and args.len >= 4) {
        const in_path = args[2];
        const out_dir = args[3];
        var cfg = tensor.spectral.VadConfig{};
        var ai: usize = 4;
        while (ai < args.len) : (ai += 1) {
            if (std.mem.eql(u8, args[ai], "--threshold-db") and ai + 1 < args.len) {
                ai += 1;
                cfg.threshold_db = try std.fmt.parseFloat(f32, args[ai]);
            } else if (std.mem.eql(u8, args[ai], "--min-silence-ms") and ai + 1 < args.len) {
                ai += 1;
                cfg.min_silence_ms = try std.fmt.parseInt(u32, args[ai], 10);
            } else if (std.mem.eql(u8, args[ai], "--min-speech-ms") and ai + 1 < args.len) {
                ai += 1;
                cfg.min_speech_ms = try std.fmt.parseInt(u32, args[ai], 10);
            }
        }
        const bytes = try readModelFile(io, arena, in_path);
        const w = try tensor.formats.wav.parse(bytes);
        const mono = try w.readMonoF32Alloc(arena);
        const segs = try tensor.spectral.vadEnergySegments(arena, mono, w.sample_rate, cfg);
        std.Io.Dir.cwd().createDirPath(io, out_dir) catch {};
        const sr_f: f64 = @floatFromInt(w.sample_rate);
        for (segs, 0..) |seg, idx| {
            const seg_wav = try tensor.formats.wav.writePcm16ToBytes(arena, mono[seg.start_sample..seg.end_sample], w.sample_rate, 1);
            const seg_path = try std.fmt.allocPrint(arena, "{s}/seg_{d:0>4}.wav", .{ out_dir, idx });
            const f = try std.Io.Dir.cwd().createFile(io, seg_path, .{ .truncate = true });
            defer f.close(io);
            try f.writeStreamingAll(io, seg_wav);
            try out.print("  {s}: {d:.2}s .. {d:.2}s ({d} samples)\n", .{
                seg_path,
                @as(f64, @floatFromInt(seg.start_sample)) / sr_f,
                @as(f64, @floatFromInt(seg.end_sample)) / sr_f,
                seg.end_sample - seg.start_sample,
            });
        }
        try out.print("split {s} -> {d} segments in {s}\n", .{ in_path, segs.len, out_dir });
        try out.flush();
        return;
    }

    try printUsage(out);
    try out.flush();
}

const ValidateStats = struct {
    checked: usize = 0,
    bad_tensors: usize = 0,
    zero_tensors: usize = 0,
    total_params: u64 = 0,
    has_finite: bool = false,
    global_min: f32 = std.math.inf(f32),
    global_max: f32 = -std.math.inf(f32),

    fn accumulate(self: *ValidateStats, vals: []const f32) bool {
        var has_bad = false;
        var all_zero = vals.len > 0;
        for (vals) |v| {
            if (!std.math.isFinite(v)) {
                has_bad = true;
                all_zero = false;
            } else {
                if (v != 0.0) all_zero = false;
                if (!self.has_finite or v < self.global_min) self.global_min = v;
                if (!self.has_finite or v > self.global_max) self.global_max = v;
                self.has_finite = true;
            }
        }
        if (has_bad) self.bad_tensors += 1;
        if (all_zero) self.zero_tensors += 1;
        self.total_params += vals.len;
        self.checked += 1;
        return has_bad;
    }
};

fn readModelFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.size > 2 * 1024 * 1024 * 1024) return error.FileTooLarge;
    const bytes = try allocator.alloc(u8, @intCast(stat.size));
    const n = try file.readPositionalAll(io, bytes, 0);
    return bytes[0..n];
}

fn loadTensorMap(allocator: std.mem.Allocator, bytes: []const u8) !std.StringHashMap([]f32) {
    var map = std.StringHashMap([]f32).init(allocator);
    switch (tensor.formats.ggml.detectFormat(bytes)) {
        .safetensors => {
            var parsed = try tensor.formats.safetensors.parseHeader(allocator, bytes);
            var it = parsed.entries.iterator();
            while (it.next()) |kv| {
                const name = try allocator.dupe(u8, kv.key_ptr.*);
                const vals = try parsed.readF32Alloc(allocator, kv.key_ptr.*);
                try map.put(name, vals);
            }
            parsed.deinit(allocator);
        },
        .gguf => {
            var parsed = try tensor.formats.gguf.parse(allocator, bytes);
            var it = parsed.tensors.iterator();
            while (it.next()) |kv| {
                const name = try allocator.dupe(u8, kv.key_ptr.*);
                const vals = try parsed.readF32Alloc(allocator, kv.key_ptr.*);
                try map.put(name, vals);
            }
            parsed.deinit();
        },
        .npy => {
            const parsed = try tensor.formats.npy.parse(bytes);
            const name = try allocator.dupe(u8, "tensor");
            const vals = try parsed.readF32Alloc(allocator);
            try map.put(name, vals);
        },
        else => return error.InvalidModel,
    }
    return map;
}

const TensorDiff = struct {
    max_abs: f32,
    rmse: f32,
    cosine: f32,
};

fn computeTensorDiff(a: []const f32, b: []const f32) TensorDiff {
    if (a.len == 0) return .{ .max_abs = 0.0, .rmse = 0.0, .cosine = 1.0 };
    var max_abs: f32 = 0.0;
    var sq_err: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        sq_err += @as(f64, d) * @as(f64, d);
    }
    return .{
        .max_abs = max_abs,
        .rmse = @floatCast(@sqrt(sq_err / @as(f64, @floatFromInt(a.len)))),
        .cosine = tensor.autograd.cosineSimilarity(a, b),
    };
}

const DtypeBucket = struct {
    tensors: usize = 0,
    params: u64 = 0,
    bytes: u64 = 0,
};

fn printUsage(out: anytype) !void {
    try out.print(
        \\usage: zig-tensor <command> [options]
        \\  info
        \\  inspect <model> [--tensors|-v] [--json]
        \\  stats <model>
        \\  validate <model>
        \\  diff <model_a> <model_b>
        \\  convert <in.gguf|in.safetensors|in.npy> <out.safetensors> [--dtype f32|f16|bf16]
        \\  export-npy <in.safetensors|in.gguf> <tensor_name> <out.npy>
        \\  wav-info <audio.wav> [--json]
        \\  split-wav <in.wav> <out_dir> [--threshold-db -35] [--min-silence-ms 300] [--min-speech-ms 150]
        \\  quantize <in.safetensors|in.gguf> <out.gguf> [--type q8_0|q6_k|q5_k|q5_1|q5_0|q4_k|q4_1|q4_0|q3_k|q2_k|f16|bf16|f32]
        \\
    , .{});
}

fn exportTensorToNpyBytes(allocator: std.mem.Allocator, in_bytes: []const u8, tensor_name: []const u8) ![]u8 {
    switch (tensor.formats.ggml.detectFormat(in_bytes)) {
        .safetensors => {
            var parsed = try tensor.formats.safetensors.parseHeader(allocator, in_bytes);
            defer parsed.deinit(allocator);
            const entry = parsed.entries.get(tensor_name) orelse return error.TensorNotFound;
            const vals = try parsed.readF32Alloc(allocator, tensor_name);
            defer allocator.free(vals);
            return tensor.formats.npy.writeF32ToBytes(allocator, entry.shape, vals);
        },
        .gguf => {
            var parsed = try tensor.formats.gguf.parse(allocator, in_bytes);
            defer parsed.deinit();
            const info = parsed.tensors.get(tensor_name) orelse return error.TensorNotFound;
            const vals = try parsed.readF32Alloc(allocator, tensor_name);
            defer allocator.free(vals);
            var shape: [4]usize = undefined;
            for (0..info.n_dims) |d| shape[d] = info.ne[info.n_dims - 1 - d];
            return tensor.formats.npy.writeF32ToBytes(allocator, shape[0..info.n_dims], vals);
        },
        else => return error.InvalidModel,
    }
}

fn parseDenseDtypeArg(s: []const u8) !tensor.QuantType {
    if (std.mem.eql(u8, s, "f32")) return .f32;
    if (std.mem.eql(u8, s, "f16")) return .f16;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    return error.UnsupportedQuantType;
}

fn encodeDenseBytes(allocator: std.mem.Allocator, vals: []const f32, dtype: tensor.QuantType) ![]u8 {
    const out = try allocator.alloc(u8, vals.len * dtype.blockBytes());
    try tensor.quant.quantizeRow(dtype, vals, out);
    return out;
}

fn convertToSafetensorsBytes(allocator: std.mem.Allocator, in_bytes: []const u8, dtype: tensor.QuantType) ![]u8 {
    var tensors: std.ArrayList(tensor.formats.safetensors.WriteTensor) = .empty;
    var meta: std.ArrayList(tensor.formats.safetensors.MetaKV) = .empty;
    try meta.append(allocator, .{ .key = "converter", .value = "zig-tensor" });

    switch (tensor.formats.ggml.detectFormat(in_bytes)) {
        .safetensors => {
            var parsed = try tensor.formats.safetensors.parseHeader(allocator, in_bytes);
            defer parsed.deinit(allocator);
            var mit = parsed.metadata.iterator();
            while (mit.next()) |kv| {
                if (std.mem.eql(u8, kv.key_ptr.*, "converter")) continue;
                try meta.append(allocator, .{ .key = try allocator.dupe(u8, kv.key_ptr.*), .value = try allocator.dupe(u8, kv.value_ptr.*) });
            }
            var tit = parsed.entries.iterator();
            while (tit.next()) |kv| {
                const e = kv.value_ptr.*;
                const vals = try parsed.readF32Alloc(allocator, e.name);
                defer allocator.free(vals);
                try tensors.append(allocator, .{
                    .name = try allocator.dupe(u8, e.name),
                    .dtype = dtype,
                    .shape = try allocator.dupe(usize, e.shape),
                    .data = try encodeDenseBytes(allocator, vals, dtype),
                });
            }
        },
        .gguf => {
            var parsed = try tensor.formats.gguf.parse(allocator, in_bytes);
            defer parsed.deinit();
            var tit = parsed.tensors.iterator();
            while (tit.next()) |kv| {
                const info = kv.value_ptr.*;
                const vals = try parsed.readF32Alloc(allocator, info.name);
                defer allocator.free(vals);
                // Reverse GGML innermost-first dims back to PyTorch row-major shape
                const shape = try allocator.alloc(usize, info.n_dims);
                for (0..info.n_dims) |d| shape[d] = info.ne[info.n_dims - 1 - d];
                try tensors.append(allocator, .{
                    .name = try allocator.dupe(u8, info.name),
                    .dtype = dtype,
                    .shape = shape,
                    .data = try encodeDenseBytes(allocator, vals, dtype),
                });
            }
        },
        .npy => {
            const parsed = try tensor.formats.npy.parse(in_bytes);
            const vals = try parsed.readF32Alloc(allocator);
            defer allocator.free(vals);
            try tensors.append(allocator, .{
                .name = "tensor",
                .dtype = dtype,
                .shape = try allocator.dupe(usize, parsed.shapeSlice()),
                .data = try encodeDenseBytes(allocator, vals, dtype),
            });
        },
        else => return error.InvalidModel,
    }
    return tensor.formats.safetensors.writeToBytes(allocator, tensors.items, meta.items);
}

fn shouldBlockQuantize(name: []const u8, n_dims: usize, cols: usize, qtype: tensor.QuantType) bool {
    const be = qtype.blockElements();
    return n_dims >= 2 and cols >= be and (cols % be == 0) and
        !std.mem.endsWith(u8, name, ".bias") and !std.mem.containsAtLeast(u8, name, 1, "norm");
}

fn quantizeTensorPayload(
    allocator: std.mem.Allocator,
    name: []const u8,
    ne: []const usize,
    f32_vals: []const f32,
    target_qtype: tensor.QuantType,
) !tensor.formats.gguf.WriteTensor {
    const cols = ne[0];
    const rows = if (cols > 0) f32_vals.len / cols else 0;
    const qtype: tensor.QuantType = switch (target_qtype) {
        .q8_0, .q6_k, .q5_k, .q5_1, .q5_0, .q4_k, .q4_1, .q4_0, .q3_k, .q2_k => if (shouldBlockQuantize(name, ne.len, cols, target_qtype)) target_qtype else .f32,
        .f16, .bf16 => if (ne.len >= 2) target_qtype else .f32,
        else => .f32,
    };
    const rb = qtype.rowBytes(cols);
    const qdata = try allocator.alloc(u8, rows * rb);
    for (0..rows) |r| {
        try tensor.quant.quantizeRow(qtype, f32_vals[r * cols .. (r + 1) * cols], qdata[r * rb .. (r + 1) * rb]);
    }
    return .{
        .name = name,
        .ne = ne,
        .qtype = qtype,
        .data = qdata,
    };
}

fn parseQuantArg(s: []const u8) !tensor.QuantType {
    if (std.mem.eql(u8, s, "q8_0") or std.mem.eql(u8, s, "q8")) return .q8_0;
    if (std.mem.eql(u8, s, "q6_k") or std.mem.eql(u8, s, "q6k")) return .q6_k;
    if (std.mem.eql(u8, s, "q5_k") or std.mem.eql(u8, s, "q5k") or std.mem.eql(u8, s, "q5_k_m")) return .q5_k;
    if (std.mem.eql(u8, s, "q5_1")) return .q5_1;
    if (std.mem.eql(u8, s, "q5_0") or std.mem.eql(u8, s, "q5")) return .q5_0;
    if (std.mem.eql(u8, s, "q4_k") or std.mem.eql(u8, s, "q4k") or std.mem.eql(u8, s, "q4_k_m")) return .q4_k;
    if (std.mem.eql(u8, s, "q4_1")) return .q4_1;
    if (std.mem.eql(u8, s, "q4_0") or std.mem.eql(u8, s, "q4")) return .q4_0;
    if (std.mem.eql(u8, s, "q3_k") or std.mem.eql(u8, s, "q3k") or std.mem.eql(u8, s, "q3_k_m")) return .q3_k;
    if (std.mem.eql(u8, s, "q2_k") or std.mem.eql(u8, s, "q2k")) return .q2_k;
    if (std.mem.eql(u8, s, "f16")) return .f16;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "f32")) return .f32;
    return error.UnsupportedQuantType;
}

test "parseQuantArg, shouldBlockQuantize, ValidateStats, computeTensorDiff, and convert" {
    try std.testing.expectEqual(tensor.QuantType.q8_0, try parseQuantArg("q8"));
    try std.testing.expectEqual(tensor.QuantType.q6_k, try parseQuantArg("q6_k"));
    try std.testing.expectEqual(tensor.QuantType.q5_k, try parseQuantArg("q5_k_m"));
    try std.testing.expectEqual(tensor.QuantType.q5_1, try parseQuantArg("q5_1"));
    try std.testing.expectEqual(tensor.QuantType.q5_0, try parseQuantArg("q5"));
    try std.testing.expectEqual(tensor.QuantType.q4_k, try parseQuantArg("q4_k_m"));
    try std.testing.expectEqual(tensor.QuantType.q4_1, try parseQuantArg("q4_1"));
    try std.testing.expectEqual(tensor.QuantType.q4_0, try parseQuantArg("q4_0"));
    try std.testing.expectEqual(tensor.QuantType.q3_k, try parseQuantArg("q3_k_m"));
    try std.testing.expectEqual(tensor.QuantType.q2_k, try parseQuantArg("q2_k"));
    try std.testing.expectEqual(tensor.QuantType.bf16, try parseQuantArg("bf16"));
    try std.testing.expectError(error.UnsupportedQuantType, parseQuantArg("nope"));
    try std.testing.expectEqual(tensor.QuantType.f16, try parseDenseDtypeArg("f16"));
    try std.testing.expectError(error.UnsupportedQuantType, parseDenseDtypeArg("q8_0"));

    try std.testing.expect(shouldBlockQuantize("encoder.proj.weight", 2, 64, .q8_0));
    try std.testing.expect(shouldBlockQuantize("encoder.proj.weight", 2, 256, .q4_k));
    try std.testing.expect(shouldBlockQuantize("encoder.proj.weight", 2, 256, .q5_k));
    try std.testing.expect(!shouldBlockQuantize("encoder.proj.weight", 2, 128, .q4_k));
    try std.testing.expect(!shouldBlockQuantize("encoder.proj.bias", 2, 64, .q8_0));
    try std.testing.expect(!shouldBlockQuantize("encoder.layernorm.weight", 2, 64, .q8_0));
    try std.testing.expect(!shouldBlockQuantize("encoder.proj.weight", 1, 64, .q8_0));
    try std.testing.expect(!shouldBlockQuantize("encoder.proj.weight", 2, 48, .q8_0));

    var st = ValidateStats{};
    try std.testing.expect(!st.accumulate(&[_]f32{ 0.0, 0.0 }));
    try std.testing.expect(!st.accumulate(&[_]f32{ -1.5, 2.5 }));
    try std.testing.expect(st.accumulate(&[_]f32{ std.math.nan(f32), 1.0 }));
    try std.testing.expectEqual(@as(usize, 3), st.checked);
    try std.testing.expectEqual(@as(usize, 1), st.zero_tensors);
    try std.testing.expectEqual(@as(usize, 1), st.bad_tensors);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), st.global_min, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), st.global_max, 1e-6);

    const d = computeTensorDiff(&.{ 1.0, 2.0, 3.0, 4.0 }, &.{ 1.0, 2.1, 3.0, 3.9 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), d.max_abs, 1e-5);
    try std.testing.expect(d.cosine > 0.999);

    // End-to-end NPY -> safetensors conversion round-trip
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const aa = arena_state.allocator();
    const vals = [_]f32{ 1.0, -2.5, 3.25, 0.5, 4.0, -1.0 };
    const npy_bytes = try tensor.formats.npy.writeF32ToBytes(aa, &.{ 2, 3 }, &vals);
    const st_bytes = try convertToSafetensorsBytes(aa, npy_bytes, .f16);
    var parsed = try tensor.formats.safetensors.parseHeader(aa, st_bytes);
    defer parsed.deinit(aa);
    const out_vals = try parsed.readF32Alloc(aa, "tensor");
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, parsed.entries.get("tensor").?.shape);
    for (vals, out_vals) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-2);

    // End-to-end safetensors -> export-npy round-trip
    const exported = try exportTensorToNpyBytes(aa, st_bytes, "tensor");
    const parsed_npy = try tensor.formats.npy.parse(exported);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, parsed_npy.shapeSlice());
    const npy_vals = try parsed_npy.readF32Alloc(aa);
    for (vals, npy_vals) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-2);
    try std.testing.expectError(error.TensorNotFound, exportTensorToNpyBytes(aa, st_bytes, "missing"));
}
