//! Runtime CPU-variant dispatch, the pattern libraries use to ship one binary that runs the fastest
//! kernels the machine supports. Zig only uses instruction-set extensions the target enables at
//! compile time (std.crypto picks SHA-NI or ARMv8 SHA2 that way), so a portable baseline build gets
//! software paths. The fix: compile the hot code once per variant and pick one at startup.
const std = @import("std");
const builtin = @import("builtin");

pub const Variant = enum {
    baseline,
    x86_64_v2,
    x86_64_v3,
    x86_64_v3_sha,
    aarch64_crypto,
    aarch64_dotprod,
};

pub const Features = struct {
    avx2: bool = false,
    fma: bool = false,
    avx512f: bool = false,
    sha: bool = false,
    neon: bool = false,
    dotprod: bool = false,
    fp16: bool = false,
    bf16: bool = false,
    i8mm: bool = false,
    crypto: bool = false,
};

/// Detailed runtime CPU ISA feature flags.
pub fn detectFeatures() Features {
    var f = Features{};
    switch (builtin.cpu.arch) {
        .x86_64 => {
            const leaf1 = cpuid(1, 0);
            const ecx1 = leaf1[2];
            const has_avx = (ecx1 >> 28) & 1 == 1;
            f.fma = has_avx and ((ecx1 >> 12) & 1 == 1);
            const leaf7 = cpuid(7, 0);
            const ebx7 = leaf7[1];
            f.avx2 = has_avx and ((ebx7 >> 5) & 1 == 1);
            f.avx512f = has_avx and ((ebx7 >> 16) & 1 == 1);
            f.sha = (ebx7 >> 29) & 1 == 1;
        },
        .aarch64 => {
            f.neon = true;
            f.crypto = aarch64HasSha2();
            f.dotprod = aarch64HasDotprod();
            f.fp16 = std.Target.aarch64.featureSetHas(builtin.cpu.features, .fullfp16) or
                (builtin.os.tag == .macos);
            f.bf16 = std.Target.aarch64.featureSetHas(builtin.cpu.features, .bf16);
            f.i8mm = std.Target.aarch64.featureSetHas(builtin.cpu.features, .i8mm);
        },
        else => {},
    }
    return f;
}

/// Recommended worker thread count for compute kernels (clamped to `[1, max_workers]`).
pub fn optimalThreads(max_workers: usize) usize {
    const cap = @max(max_workers, 1);
    const n = std.Thread.getCpuCount() catch return 1;
    return @min(@max(n, 1), cap);
}

/// The best variant the running CPU supports.
pub fn detect() Variant {
    return switch (builtin.cpu.arch) {
        .x86_64 => detectX86(),
        .aarch64 => if (aarch64HasDotprod()) .aarch64_dotprod else if (aarch64HasSha2()) .aarch64_crypto else .baseline,
        else => .baseline,
    };
}

fn cpuid(leaf: u32, subleaf: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ eax, ebx, ecx, edx };
}

fn detectX86() Variant {
    if (builtin.cpu.arch != .x86_64) return .baseline;
    const leaf1 = cpuid(1, 0);
    const ecx1 = leaf1[2];
    const has_v2 = (ecx1 >> 0) & 1 == 1 and // sse3
        (ecx1 >> 9) & 1 == 1 and // ssse3
        (ecx1 >> 19) & 1 == 1 and // sse4.1
        (ecx1 >> 20) & 1 == 1 and // sse4.2
        (ecx1 >> 23) & 1 == 1; // popcnt
    if (!has_v2) return .baseline;
    const leaf7 = cpuid(7, 0);
    const ebx7 = leaf7[1];
    const has_avx = (ecx1 >> 28) & 1 == 1;
    const has_v3 = has_avx and (ebx7 >> 5) & 1 == 1 and (ebx7 >> 3) & 1 == 1 and (ebx7 >> 8) & 1 == 1; // avx2, bmi1, bmi2
    if (!has_v3) return .x86_64_v2;
    const has_sha = (ebx7 >> 29) & 1 == 1;
    return if (has_sha) .x86_64_v3_sha else .x86_64_v3;
}

fn aarch64HasSha2() bool {
    if (builtin.cpu.arch != .aarch64) return false;
    switch (builtin.os.tag) {
        // Every Apple silicon CPU implements the ARMv8 crypto extensions.
        .macos, .ios, .tvos, .watchos, .visionos => return true,
        .linux => {
            const AT_HWCAP: usize = 16;
            const HWCAP_SHA2: usize = 1 << 6;
            return std.os.linux.getauxval(AT_HWCAP) & HWCAP_SHA2 != 0;
        },
        else => return std.Target.aarch64.featureSetHas(builtin.cpu.features, .sha2),
    }
}

fn aarch64HasDotprod() bool {
    if (builtin.cpu.arch != .aarch64) return false;
    switch (builtin.os.tag) {
        .macos, .ios, .tvos, .watchos, .visionos => return true,
        .linux => {
            const AT_HWCAP: usize = 16;
            const HWCAP_ASIMDDP: usize = 1 << 20;
            return std.os.linux.getauxval(AT_HWCAP) & HWCAP_ASIMDDP != 0;
        },
        else => return std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod),
    }
}

test detect {
    const variant = detect();
    // A variant must never claim more than the compile-time target guarantees is false; it can
    // only claim at least the baseline.
    _ = @tagName(variant);
    if (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2)) {
        try std.testing.expect(variant == .x86_64_v3 or variant == .x86_64_v3_sha);
    }
    const feats = detectFeatures();
    if (builtin.cpu.arch == .aarch64) try std.testing.expect(feats.neon);
    const nt = optimalThreads(8);
    try std.testing.expect(nt >= 1 and nt <= 8);
}
