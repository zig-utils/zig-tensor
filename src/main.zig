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
        try out.print("zig-tensor {f}\n", .{tensor.version});
        try out.print("cpu: {s}\n", .{@tagName(tensor.cpu.detect())});
        try out.print("accelerate: {}\n", .{tensor.use_accelerate});
        try out.print("metal: {}\n", .{tensor.use_metal});
        try out.print("max_workers: {d}\n", .{tensor.thread_pool.MaxWorkers});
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
                    try out.print("unsupported --type '{s}' (use q8_0, q5_1, q5_0, q4_1, q4_0, f16, bf16, f32)\n", .{args[ai]});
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
                    if (kv.value_ptr.* == .skipped_array) continue;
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

fn printUsage(out: anytype) !void {
    try out.print(
        \\usage: zig-tensor <command> [options]
        \\  info
        \\  inspect <model> [--tensors|-v] [--json]
        \\  validate <model>
        \\  quantize <in.safetensors|in.gguf> <out.gguf> [--type q8_0|q5_1|q5_0|q4_1|q4_0|f16|bf16|f32]
        \\
    , .{});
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
        .q8_0, .q5_1, .q5_0, .q4_1, .q4_0 => if (shouldBlockQuantize(name, ne.len, cols, target_qtype)) target_qtype else .f32,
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
    if (std.mem.eql(u8, s, "q5_1")) return .q5_1;
    if (std.mem.eql(u8, s, "q5_0") or std.mem.eql(u8, s, "q5")) return .q5_0;
    if (std.mem.eql(u8, s, "q4_1")) return .q4_1;
    if (std.mem.eql(u8, s, "q4_0") or std.mem.eql(u8, s, "q4")) return .q4_0;
    if (std.mem.eql(u8, s, "f16")) return .f16;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "f32")) return .f32;
    return error.UnsupportedQuantType;
}

test "parseQuantArg, shouldBlockQuantize, and ValidateStats" {
    try std.testing.expectEqual(tensor.QuantType.q8_0, try parseQuantArg("q8"));
    try std.testing.expectEqual(tensor.QuantType.q5_1, try parseQuantArg("q5_1"));
    try std.testing.expectEqual(tensor.QuantType.q5_0, try parseQuantArg("q5"));
    try std.testing.expectEqual(tensor.QuantType.q4_1, try parseQuantArg("q4_1"));
    try std.testing.expectEqual(tensor.QuantType.q4_0, try parseQuantArg("q4_0"));
    try std.testing.expectEqual(tensor.QuantType.bf16, try parseQuantArg("bf16"));
    try std.testing.expectError(error.UnsupportedQuantType, parseQuantArg("nope"));

    try std.testing.expect(shouldBlockQuantize("encoder.proj.weight", 2, 64, .q8_0));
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
}
