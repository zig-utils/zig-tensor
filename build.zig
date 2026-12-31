const std = @import("std");
const zon = @import("build.zig.zon");

const lib_name = "zig-tensor";
const bin_name = "zig-tensor";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug info from release artifacts") orelse (optimize == .fast or optimize == .small);
    const lto = b.option(bool, "lto", "Enable full link-time optimization") orelse false;
    const accelerate = b.option(bool, "accelerate", "Link Apple Accelerate BLAS (cblas_sgemm / AMX) on native macOS") orelse false;
    const metal = b.option(bool, "metal", "Link Apple Metal GPU compute shaders on native macOS") orelse false;

    const use_accelerate = accelerate and target.result.os.tag == .macos;
    const use_metal = metal and target.result.os.tag == .macos;

    const options = b.addOptions();
    options.addOption([]const u8, "package_name", lib_name);
    options.addOption([]const u8, "version", zon.version);
    options.addOption(bool, "use_accelerate", use_accelerate);
    options.addOption(bool, "use_metal", use_metal);

    const unwind_tables = unwindTables(target, strip);
    const error_tracing: ?bool = if (strip) false else null;
    const omit_frame_pointer: ?bool = if (strip) true else null;

    // The library module other Zig packages import as `tensor`.
    const lib_mod = b.addModule("tensor", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwind_tables,
        .error_tracing = error_tracing,
        .omit_frame_pointer = omit_frame_pointer,
    });
    lib_mod.addOptions("build_options", options);
    if (use_accelerate) {
        lib_mod.linkFramework("Accelerate", .{});
    }
    if (use_metal) {
        lib_mod.linkFramework("Metal", .{});
        lib_mod.linkFramework("Foundation", .{});
        lib_mod.linkSystemLibrary("objc", .{});
    }

    // Utility CLI executable.
    const exe = b.addExecutable(.{
        .name = bin_name,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,
            .imports = &.{.{ .name = "tensor", .module = lib_mod }},
        }),
    });
    if (lto) exe.lto = .full;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run the zig-tensor CLI").dependOn(&run_cmd.step);

    // C ABI: static and shared library + header.
    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = lib_name,
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
    });
    if (lto) shared_lib.lto = .full;
    const lib_step = b.step("lib", "Build the static and shared C ABI libraries and install the header");
    lib_step.dependOn(&b.addInstallArtifact(static_lib, .{}).step);
    lib_step.dependOn(&b.addInstallArtifact(shared_lib, .{}).step);
    lib_step.dependOn(&b.addInstallHeaderFile(b.path("include/zig_tensor.h"), "zig_tensor.h").step);

    // Cross-compiled release binaries for 7 platforms.
    const release_step = b.step("release", "Cross-compile release CLI binaries into zig-out/release/<platform>");
    const release_targets = [_]struct { query: []const u8, slug: []const u8 }{
        .{ .query = "x86_64-linux-gnu.2.17", .slug = "linux-x64" },
        .{ .query = "aarch64-linux-gnu.2.17", .slug = "linux-arm64" },
        .{ .query = "x86_64-macos", .slug = "darwin-x64" },
        .{ .query = "aarch64-macos", .slug = "darwin-arm64" },
        .{ .query = "x86_64-windows", .slug = "windows-x64" },
        .{ .query = "aarch64-windows", .slug = "windows-arm64" },
        .{ .query = "x86_64-freebsd", .slug = "freebsd-x64" },
    };
    const rel_options = b.addOptions();
    rel_options.addOption([]const u8, "package_name", lib_name);
    rel_options.addOption([]const u8, "version", zon.version);
    rel_options.addOption(bool, "use_accelerate", false);
    rel_options.addOption(bool, "use_metal", false);
    for (release_targets) |rt| {
        const parsed = std.Target.Query.parse(.{ .arch_os_abi = rt.query }) catch unreachable;
        const resolved = b.resolveTargetQuery(parsed);
        const rel_unwind = unwindTables(resolved, true);
        const rel_lib_mod = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = resolved,
            .optimize = .fast,
            .strip = true,
            .unwind_tables = rel_unwind,
            .error_tracing = false,
            .omit_frame_pointer = true,
        });
        rel_lib_mod.addOptions("build_options", rel_options);
        const rel_exe = b.addExecutable(.{
            .name = bin_name,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/main.zig"),
                .target = resolved,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = rel_unwind,
                .error_tracing = false,
                .omit_frame_pointer = true,
                .imports = &.{.{ .name = "tensor", .module = rel_lib_mod }},
            }),
        });
        const inst = b.addInstallArtifact(rel_exe, .{
            .dest_dir = .{ .override = .{ .custom = b.fmt("release/{s}", .{rt.slug}) } },
        });
        release_step.dependOn(&inst.step);
    }

    // Tests: split into memory-bounded test binaries (`test-spectral`, `test-ops`, `test-capi`, `test-main`, `c-smoke`)
    // plus full `lib_mod` test so 18 GB hosts can run either full or granular suites cleanly.
    const test_step = b.step("test", "Run all tests");
    const test_filters = b.option([]const []const u8, "test-filter", "Run only tests matching this filter") orelse &.{};

    const granular_files = [_]struct { step: []const u8, path: []const u8 }{
        .{ .step = "test-cpu", .path = "src/cpu.zig" },
        .{ .step = "test-backend", .path = "src/backend.zig" },
        .{ .step = "test-tensor", .path = "src/Tensor.zig" },
        .{ .step = "test-quant", .path = "src/quant.zig" },
        .{ .step = "test-gemm", .path = "src/gemm.zig" },
        .{ .step = "test-ops", .path = "src/ops.zig" },
        .{ .step = "test-spectral", .path = "src/spectral.zig" },
        .{ .step = "test-sampling", .path = "src/sampling.zig" },
        .{ .step = "test-ctc", .path = "src/ctc.zig" },
        .{ .step = "test-autograd", .path = "src/autograd.zig" },
        .{ .step = "test-tts-ops", .path = "src/tts_ops.zig" },
        .{ .step = "test-conv", .path = "src/conv.zig" },
        .{ .step = "test-conv2d", .path = "src/conv2d.zig" },
        .{ .step = "test-vision", .path = "src/vision.zig" },
        .{ .step = "test-rnn", .path = "src/rnn.zig" },
        .{ .step = "test-kv", .path = "src/kv_cache.zig" },
    };
    const fast_test_step = b.step("test-fast", "Run memory-bounded granular unit tests + C99 smoke");
    for (granular_files) |gf| {
        const gmod = b.createModule(.{
            .root_source_file = b.path(gf.path),
            .target = target,
            .optimize = optimize,
            .strip = strip,
        });
        gmod.addOptions("build_options", options);
        const run_g = b.addRunArtifact(b.addTest(.{ .root_module = gmod, .filters = test_filters }));
        b.step(gf.step, b.fmt("Run unit tests in {s}", .{gf.path})).dependOn(&run_g.step);
        fast_test_step.dependOn(&run_g.step);
    }

    const run_capi_test = b.addRunArtifact(b.addTest(.{
        .root_module = capiModule(b, target, optimize, lib_mod, strip),
        .filters = test_filters,
    }));
    const run_main_test = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{.{ .name = "tensor", .module = lib_mod }},
        }),
        .filters = test_filters,
    }));
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lib_mod, .filters = test_filters })).step);
    test_step.dependOn(&run_capi_test.step);
    test_step.dependOn(&run_main_test.step);
    fast_test_step.dependOn(&run_capi_test.step);
    fast_test_step.dependOn(&run_main_test.step);

    const c_smoke = b.addExecutable(.{
        .name = "c-smoke",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    c_smoke.root_module.addCSourceFile(.{ .file = b.path("tests/c/smoke.c"), .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" } });
    c_smoke.root_module.addIncludePath(b.path("include"));
    c_smoke.root_module.linkLibrary(static_lib);
    const run_c_smoke = b.addRunArtifact(c_smoke);
    test_step.dependOn(&run_c_smoke.step);
    fast_test_step.dependOn(&run_c_smoke.step);

    // Deterministic fuzzing.
    const fuzz_optimize: std.lang.Optimize = if (optimize == .debug) .safe else optimize;
    const fuzz_lib_mod = if (fuzz_optimize == optimize) lib_mod else blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/lib.zig"),
            .target = target,
            .optimize = fuzz_optimize,
        });
        m.addOptions("build_options", options);
        break :blk m;
    };
    const fuzz_exe = b.addExecutable(.{
        .name = "fuzz",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/fuzz.zig"),
            .target = target,
            .optimize = fuzz_optimize,
            .imports = &.{.{ .name = "tensor", .module = fuzz_lib_mod }},
        }),
    });
    const run_fuzz = b.addRunArtifact(fuzz_exe);
    const fuzz_iterations = b.option(usize, "fuzz-iterations", "Deterministic fuzz case count") orelse 10_000;
    const fuzz_seed = b.option(u64, "fuzz-seed", "Deterministic fuzz seed") orelse 0x5eed_5eed;
    run_fuzz.addArgs(&.{ b.fmt("{d}", .{fuzz_iterations}), b.fmt("{d}", .{fuzz_seed}) });
    b.step("fuzz", "Run deterministic fuzz cases").dependOn(&run_fuzz.step);

    // Benchmarks with zig-bench (lazy).
    const bench_step = b.step("bench", "Run benchmarks and write a JSON result file");
    if (b.lazyDependency("bench", .{ .target = target, .optimize = .fast })) |bench_dep| {
        const bench_lib_mod = if (optimize == .fast) lib_mod else blk: {
            const m = b.createModule(.{
                .root_source_file = b.path("src/lib.zig"),
                .target = target,
                .optimize = .fast,
                .strip = true,
                .unwind_tables = unwindTables(target, true),
                .error_tracing = false,
                .omit_frame_pointer = true,
            });
            m.addOptions("build_options", options);
            break :blk m;
        };
        const bench_mod = bench_dep.module("bench");
        bench_mod.strip = bench_lib_mod.strip;
        const bench_exe = b.addExecutable(.{
            .name = "bench",
            .root_module = b.createModule(.{
                .root_source_file = b.path("bench/main.zig"),
                .target = target,
                .optimize = .fast,
                .strip = bench_lib_mod.strip,
                .imports = &.{
                    .{ .name = "tensor", .module = bench_lib_mod },
                    .{ .name = "bench", .module = bench_mod },
                },
            }),
        });
        const run_bench = b.addRunArtifact(bench_exe);
        run_bench.addPassthruArgs();
        bench_step.dependOn(&run_bench.step);
    }
}

fn capiModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, lib_mod: *std.Build.Module, strip: bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .unwind_tables = unwindTables(target, strip),
        .error_tracing = if (strip) false else null,
        .omit_frame_pointer = if (strip) true else null,
        .imports = &.{.{ .name = "tensor", .module = lib_mod }},
    });
}

fn unwindTables(target: std.Build.ResolvedTarget, strip: bool) ?std.builtin.UnwindTables {
    const needed = target.result.os.tag == .windows;
    return if (strip and !needed) .none else null;
}
