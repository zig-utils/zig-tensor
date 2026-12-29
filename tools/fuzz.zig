//! Deterministic fuzzing for `zig-tensor` parsers (`safetensors`, `gguf`) and quantizers.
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

        // Bias half the iterations with valid magic prefixes to reach deeper parser paths.
        if (len >= 8 and (iter & 3) == 1) {
            @memcpy(buf[0..4], "GGUF");
            std.mem.writeInt(u32, buf[4..8], 3, .little);
        } else if (len >= 16 and (iter & 3) == 2) {
            const hlen = @min(len - 8, 64);
            std.mem.writeInt(u64, buf[0..8], hlen, .little);
            buf[8] = '{';
        }

        if (tensor.formats.gguf.parse(init.gpa, buf[0..len])) |parsed_val| {
            var p = parsed_val;
            p.deinit();
        } else |_| {}

        if (tensor.formats.safetensors.parseHeader(init.gpa, buf[0..len])) |parsed_val| {
            var p = parsed_val;
            p.deinit(init.gpa);
        } else |_| {}

        _ = tensor.formats.ggml.detectFormat(buf[0..len]);
    }

    std.debug.print("zig-tensor fuzz: {d} cases, seed {d}, ok\n", .{ iterations, seed });
}
