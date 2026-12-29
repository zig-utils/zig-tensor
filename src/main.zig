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

    if (std.mem.eql(u8, cmd, "info") or std.mem.eql(u8, cmd, "version")) {
        try out.print("zig-tensor {f}\n", .{tensor.version});
        try out.print("cpu: {s}\n", .{@tagName(tensor.cpu.detect())});
        try out.print("accelerate: {}\n", .{tensor.use_accelerate});
        try out.print("metal: {}\n", .{tensor.use_metal});
        try out.flush();
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect") and args.len >= 3) {
        const path = args[2];
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size > 512 * 1024 * 1024) return error.FileTooLarge;
        const bytes = try arena.alloc(u8, @intCast(stat.size));
        const n = try file.readPositionalAll(io, bytes, 0);
        const fmt = tensor.formats.ggml.detectFormat(bytes[0..n]);
        try out.print("file: {s}\nformat: {s}\nbytes: {d}\n", .{ path, @tagName(fmt), n });
        switch (fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, bytes[0..n]);
                defer parsed.deinit(arena);
                try out.print("tensors: {d}\n", .{parsed.entries.count()});
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, bytes[0..n]);
                defer parsed.deinit();
                try out.print("gguf_version: {d}\ntensors: {d}\nmetadata: {d}\n", .{
                    parsed.version,
                    parsed.tensors.count(),
                    parsed.metadata.count(),
                });
            },
            else => {},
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
                    try out.print("unsupported --type '{s}' (use q8_0, q4_0, f16, bf16, f32)\n", .{args[ai]});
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

        var parsed = try tensor.formats.safetensors.parseHeader(arena, in_bytes[0..n]);
        defer parsed.deinit(arena);

        var write_meta: std.ArrayList(tensor.formats.gguf.WriteMeta) = .empty;
        try write_meta.append(arena, .{ .key = "general.quantizer", .value = .{ .string = "zig-tensor" } });
        var mit = parsed.metadata.iterator();
        while (mit.next()) |kv| {
            try write_meta.append(arena, .{ .key = kv.key_ptr.*, .value = .{ .string = kv.value_ptr.* } });
        }

        var write_tensors: std.ArrayList(tensor.formats.gguf.WriteTensor) = .empty;
        var quantized_count: usize = 0;
        var kept_f32_count: usize = 0;

        var tit = parsed.entries.iterator();
        while (tit.next()) |kv| {
            const entry = kv.value_ptr.*;
            if (entry.shape.len == 0 or entry.shape.len > 4) continue;
            const f32_vals = try parsed.readF32Alloc(arena, entry.name);

            // Reverse PyTorch shape `[d0, ..., d_{k-1}]` to GGML dimension order `ne[0] = innermost`.
            const ne = try arena.alloc(usize, entry.shape.len);
            for (0..entry.shape.len) |d| ne[d] = entry.shape[entry.shape.len - 1 - d];
            const cols = ne[0];
            const rows = if (cols > 0) f32_vals.len / cols else 0;

            const can_block_quant = entry.shape.len >= 2 and cols >= 32 and (cols % 32 == 0) and
                !std.mem.endsWith(u8, entry.name, ".bias") and !std.mem.containsAtLeast(u8, entry.name, 1, "norm");

            const qtype: tensor.QuantType = switch (target_qtype) {
                .q8_0, .q4_0 => if (can_block_quant) target_qtype else .f32,
                .f16, .bf16 => if (entry.shape.len >= 2) target_qtype else .f32,
                else => .f32,
            };

            const rb = qtype.rowBytes(cols);
            const qdata = try arena.alloc(u8, rows * rb);
            switch (qtype) {
                .q8_0 => {
                    for (0..rows) |r| tensor.quant.quantizeRowQ8_0(f32_vals[r * cols .. (r + 1) * cols], qdata[r * rb .. (r + 1) * rb]);
                    quantized_count += 1;
                },
                .q4_0 => {
                    for (0..rows) |r| tensor.quant.quantizeRowQ4_0(f32_vals[r * cols .. (r + 1) * cols], qdata[r * rb .. (r + 1) * rb]);
                    quantized_count += 1;
                },
                .f16 => {
                    for (0..rows) |r| tensor.quant.quantizeRowF16(f32_vals[r * cols .. (r + 1) * cols], qdata[r * rb .. (r + 1) * rb]);
                    quantized_count += 1;
                },
                .bf16 => {
                    for (0..rows) |r| tensor.quant.quantizeRowBF16(f32_vals[r * cols .. (r + 1) * cols], qdata[r * rb .. (r + 1) * rb]);
                    quantized_count += 1;
                },
                else => {
                    @memcpy(qdata, std.mem.sliceAsBytes(f32_vals));
                    kept_f32_count += 1;
                },
            }

            try write_tensors.append(arena, .{
                .name = entry.name,
                .ne = ne,
                .qtype = qtype,
                .data = qdata,
            });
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

        var checked: usize = 0;
        var bad_tensors: usize = 0;
        var total_params: u64 = 0;
        var global_min: f32 = std.math.inf(f32);
        var global_max: f32 = -std.math.inf(f32);

        switch (fmt) {
            .safetensors => {
                var parsed = try tensor.formats.safetensors.parseHeader(arena, bytes[0..n]);
                defer parsed.deinit(arena);
                var it = parsed.entries.iterator();
                while (it.next()) |kv| {
                    const vals = try parsed.readF32Alloc(arena, kv.key_ptr.*);
                    var has_bad = false;
                    for (vals) |v| {
                        if (!std.math.isFinite(v)) {
                            has_bad = true;
                        } else {
                            if (v < global_min) global_min = v;
                            if (v > global_max) global_max = v;
                        }
                    }
                    if (has_bad) {
                        bad_tensors += 1;
                        try out.print("INVALID (NaN/Inf): {s}\n", .{kv.key_ptr.*});
                    }
                    total_params += vals.len;
                    checked += 1;
                }
            },
            .gguf => {
                var parsed = try tensor.formats.gguf.parse(arena, bytes[0..n]);
                defer parsed.deinit();
                var it = parsed.tensors.iterator();
                while (it.next()) |kv| {
                    const vals = try parsed.readF32Alloc(arena, kv.key_ptr.*);
                    var has_bad = false;
                    for (vals) |v| {
                        if (!std.math.isFinite(v)) {
                            has_bad = true;
                        } else {
                            if (v < global_min) global_min = v;
                            if (v > global_max) global_max = v;
                        }
                    }
                    if (has_bad) {
                        bad_tensors += 1;
                        try out.print("INVALID (NaN/Inf): {s}\n", .{kv.key_ptr.*});
                    }
                    total_params += vals.len;
                    checked += 1;
                }
            },
            else => {
                try out.print("unsupported or corrupt model header: {s}\n", .{path});
                try out.flush();
                return error.InvalidModel;
            },
        }
        try out.print("validated {s} ({s}): {d} tensors, {d} params, range=[{d:.4}, {d:.4}], bad={d}\n", .{
            path,
            @tagName(fmt),
            checked,
            total_params,
            global_min,
            global_max,
            bad_tensors,
        });
        try out.flush();
        if (bad_tensors > 0) return error.InvalidModel;
        return;
    }

    try out.print("usage: zig-tensor [info | inspect <model> | validate <model> | quantize <in.safetensors> <out.gguf> --type q8_0|q4_0|f16|bf16|f32]\n", .{});
    try out.flush();
}

fn parseQuantArg(s: []const u8) !tensor.QuantType {
    if (std.mem.eql(u8, s, "q8_0") or std.mem.eql(u8, s, "q8")) return .q8_0;
    if (std.mem.eql(u8, s, "q4_0") or std.mem.eql(u8, s, "q4")) return .q4_0;
    if (std.mem.eql(u8, s, "f16")) return .f16;
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "f32")) return .f32;
    return error.UnsupportedQuantType;
}
