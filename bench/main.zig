const std = @import("std");
const bench = @import("bench");
const tensor = @import("tensor");

var mat_a: [256 * 256]f32 = undefined;
var mat_b: [256 * 256]f32 = undefined;
var mat_c: [256 * 256]f32 = undefined;
var sink: f32 = 0.0;

fn benchSgemm256() void {
    tensor.gemm.sgemm(false, false, 256, 256, 256, 1.0, &mat_a, 256, &mat_b, 256, 0.0, &mat_c, 256);
    sink += mat_c[0];
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const out_path = if (args.len > 1) args[1] else "zig-out/bench.json";
    if (std.fs.path.dirname(out_path)) |dir| try std.Io.Dir.cwd().createDirPath(init.io, dir);

    var prng = std.Random.DefaultPrng.init(42);
    for (&mat_a) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&mat_b) |*v| v.* = prng.random().float(f32) - 0.5;

    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("sgemm 256x256x256", benchSgemm256);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(sink);
}
