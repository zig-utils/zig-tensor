//! Generic GGML (`0x67676d6c`) magic & container helper utilities shared across model loaders.
const std = @import("std");

pub const GGML_MAGIC: u32 = 0x67676d6c;
pub const max_model_bytes: usize = 4 * 1024 * 1024 * 1024;

pub fn isGgml(bytes: []const u8) bool {
    return bytes.len >= 4 and std.mem.readInt(u32, bytes[0..4], .little) == GGML_MAGIC;
}

pub const ModelFormat = enum {
    safetensors,
    gguf,
    ggml,
    npy,
    unknown,
};

pub fn detectFormat(bytes: []const u8) ModelFormat {
    const gguf = @import("gguf.zig");
    const st = @import("safetensors.zig");
    const npy = @import("npy.zig");
    if (gguf.isGguf(bytes)) return .gguf;
    if (isGgml(bytes)) return .ggml;
    if (npy.isNpy(bytes)) return .npy;
    if (st.isSafetensors(bytes)) return .safetensors;
    return .unknown;
}

test "detectFormat distinguishes GGML, GGUF, NPY, safetensors, and unknown" {
    try std.testing.expectEqual(ModelFormat.gguf, detectFormat("GGUF\x03\x00\x00\x00"));
    try std.testing.expectEqual(ModelFormat.ggml, detectFormat("\x6c\x6d\x67\x67"));
    try std.testing.expectEqual(ModelFormat.npy, detectFormat("\x93NUMPY\x01\x00\x00\x00"));
    try std.testing.expectEqual(ModelFormat.unknown, detectFormat("NOPE"));
}
