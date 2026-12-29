//! Zero-dependency RIFF/WAV audio container parser & writer for ASR/TTS/DSP pipelines.
//! Supports PCM 8/16/24/32-bit, IEEE Float32, and `WAVE_FORMAT_EXTENSIBLE` (mono & multi-channel),
//! skips arbitrary RIFF metadata chunks (`LIST`, `JUNK`, `fact`, `bext`), and provides
//! one-call mono FP32 decoding and PCM16 / Float32 `.wav` serialization.
const std = @import("std");
const math = std.math;

pub const AudioFormat = enum {
    pcm,
    ieee_float,
};

pub fn isWav(bytes: []const u8) bool {
    return bytes.len >= 12 and
        std.mem.eql(u8, bytes[0..4], "RIFF") and
        std.mem.eql(u8, bytes[8..12], "WAVE");
}

pub const ParsedWav = struct {
    audio_format: AudioFormat,
    num_channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    num_frames: usize,
    data: []const u8,

    pub fn durationSeconds(self: *const ParsedWav) f64 {
        if (self.sample_rate == 0) return 0.0;
        return @as(f64, @floatFromInt(self.num_frames)) / @as(f64, @floatFromInt(self.sample_rate));
    }

    /// Decode all interleaved samples into an owned FP32 slice normalized to `[-1.0, 1.0]`.
    pub fn readInterleavedF32Alloc(self: *const ParsedWav, allocator: std.mem.Allocator) ![]f32 {
        const total_samples = std.math.mul(usize, self.num_frames, self.num_channels) catch return error.InvalidWav;
        const bps: usize = self.bits_per_sample / 8;
        const need_bytes = std.math.mul(usize, total_samples, bps) catch return error.InvalidWav;
        if (self.data.len < need_bytes) return error.InvalidWav;

        const out = try allocator.alloc(f32, total_samples);
        errdefer allocator.free(out);

        switch (self.audio_format) {
            .pcm => switch (self.bits_per_sample) {
                8 => for (0..total_samples) |i| {
                    out[i] = (@as(f32, @floatFromInt(self.data[i])) - 128.0) / 128.0;
                },
                16 => {
                    const inv: f32 = 1.0 / 32768.0;
                    for (0..total_samples) |i| {
                        const s = std.mem.readInt(i16, self.data[i * 2 ..][0..2], .little);
                        out[i] = @as(f32, @floatFromInt(s)) * inv;
                    }
                },
                24 => {
                    const inv: f32 = 1.0 / 8388608.0;
                    for (0..total_samples) |i| {
                        const off = i * 3;
                        const b0: u32 = self.data[off];
                        const b1: u32 = self.data[off + 1];
                        const b2: u32 = self.data[off + 2];
                        const raw: u32 = b0 | (b1 << 8) | (b2 << 16);
                        const signed: i32 = @bitCast(if ((raw & 0x0080_0000) != 0) raw | 0xFF00_0000 else raw);
                        out[i] = @as(f32, @floatFromInt(signed)) * inv;
                    }
                },
                32 => {
                    const inv: f64 = 1.0 / 2147483648.0;
                    for (0..total_samples) |i| {
                        const s = std.mem.readInt(i32, self.data[i * 4 ..][0..4], .little);
                        out[i] = @floatCast(@as(f64, @floatFromInt(s)) * inv);
                    }
                },
                else => return error.UnsupportedWavFormat,
            },
            .ieee_float => switch (self.bits_per_sample) {
                32 => for (0..total_samples) |i| {
                    out[i] = @bitCast(std.mem.readInt(u32, self.data[i * 4 ..][0..4], .little));
                },
                else => return error.UnsupportedWavFormat,
            },
        }
        return out;
    }

    /// Decode WAV audio into a mono FP32 slice (averaging channels when `num_channels > 1`).
    pub fn readMonoF32Alloc(self: *const ParsedWav, allocator: std.mem.Allocator) ![]f32 {
        if (self.num_channels == 1) return self.readInterleavedF32Alloc(allocator);
        const inter = try self.readInterleavedF32Alloc(allocator);
        defer allocator.free(inter);
        const out = try allocator.alloc(f32, self.num_frames);
        const ch: usize = self.num_channels;
        const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(ch));
        for (0..self.num_frames) |f| {
            var acc: f32 = 0.0;
            const base = f * ch;
            for (0..ch) |c| acc += inter[base + c];
            out[f] = acc * inv_ch;
        }
        return out;
    }
};

/// Parse a RIFF/WAV buffer without copying the audio payload.
pub fn parse(bytes: []const u8) !ParsedWav {
    if (!isWav(bytes)) return error.InvalidWav;

    var got_fmt = false;
    var fmt_kind: AudioFormat = .pcm;
    var num_channels: u16 = 0;
    var sample_rate: u32 = 0;
    var bits_per_sample: u16 = 0;
    var data_slice: ?[]const u8 = null;

    var pos: usize = 12;
    while (pos + 8 <= bytes.len) {
        const chunk_id = bytes[pos .. pos + 4];
        const chunk_size: usize = std.mem.readInt(u32, bytes[pos + 4 ..][0..4], .little);
        pos += 8;
        if (chunk_size > bytes.len - pos) return error.InvalidWav;
        const payload = bytes[pos .. pos + chunk_size];

        if (std.mem.eql(u8, chunk_id, "fmt ")) {
            if (chunk_size < 16) return error.InvalidWav;
            var raw_fmt = std.mem.readInt(u16, payload[0..2], .little);
            num_channels = std.mem.readInt(u16, payload[2..4], .little);
            sample_rate = std.mem.readInt(u32, payload[4..8], .little);
            bits_per_sample = std.mem.readInt(u16, payload[14..16], .little);
            if (raw_fmt == 0xFFFE) {
                // WAVE_FORMAT_EXTENSIBLE: subformat tag sits at offset 24..26
                if (chunk_size < 40) return error.InvalidWav;
                raw_fmt = std.mem.readInt(u16, payload[24..26], .little);
            }
            fmt_kind = switch (raw_fmt) {
                1 => .pcm,
                3 => .ieee_float,
                else => return error.UnsupportedWavFormat,
            };
            if (num_channels == 0 or sample_rate == 0) return error.InvalidWav;
            const valid_bps = switch (fmt_kind) {
                .pcm => bits_per_sample == 8 or bits_per_sample == 16 or bits_per_sample == 24 or bits_per_sample == 32,
                .ieee_float => bits_per_sample == 32,
            };
            if (!valid_bps) return error.UnsupportedWavFormat;
            got_fmt = true;
        } else if (std.mem.eql(u8, chunk_id, "data")) {
            data_slice = payload;
            if (got_fmt) break;
        }

        // RIFF chunks are padded to even byte boundaries
        const padded = chunk_size + (chunk_size & 1);
        if (padded > bytes.len - pos) break;
        pos += padded;
    }

    if (!got_fmt or data_slice == null) return error.InvalidWav;
    const data = data_slice.?;
    const block_align: usize = @as(usize, num_channels) * @as(usize, bits_per_sample / 8);
    if (block_align == 0) return error.InvalidWav;

    return .{
        .audio_format = fmt_kind,
        .num_channels = num_channels,
        .sample_rate = sample_rate,
        .bits_per_sample = bits_per_sample,
        .num_frames = data.len / block_align,
        .data = data,
    };
}

/// Serialize normalized FP32 samples (`[-1.0, 1.0]`, interleaved if `num_channels > 1`) into a
/// standard 16-bit PCM `.wav` byte buffer.
pub fn writePcm16ToBytes(
    allocator: std.mem.Allocator,
    samples: []const f32,
    sample_rate: u32,
    num_channels: u16,
) ![]u8 {
    if (sample_rate == 0 or num_channels == 0 or (samples.len % num_channels) != 0) return error.InvalidArgument;
    const data_bytes = try std.math.mul(usize, samples.len, 2);
    if (data_bytes > math.maxInt(u32) - 36) return error.Overflow;
    const out = try allocator.alloc(u8, 44 + data_bytes);
    writeHeader(out[0..44], 1, num_channels, sample_rate, 16, @intCast(data_bytes));

    for (samples, 0..) |s, i| {
        const clamped = if (math.isFinite(s)) math.clamp(s, -1.0, 1.0) else 0.0;
        const scaled = @round(clamped * 32767.0);
        const qi: i16 = @intFromFloat(math.clamp(scaled, -32768.0, 32767.0));
        std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], qi, .little);
    }
    return out;
}

/// Serialize FP32 samples (interleaved if `num_channels > 1`) into a 32-bit IEEE float `.wav` buffer.
pub fn writeF32ToBytes(
    allocator: std.mem.Allocator,
    samples: []const f32,
    sample_rate: u32,
    num_channels: u16,
) ![]u8 {
    if (sample_rate == 0 or num_channels == 0 or (samples.len % num_channels) != 0) return error.InvalidArgument;
    const data_bytes = try std.math.mul(usize, samples.len, 4);
    if (data_bytes > math.maxInt(u32) - 36) return error.Overflow;
    const out = try allocator.alloc(u8, 44 + data_bytes);
    writeHeader(out[0..44], 3, num_channels, sample_rate, 32, @intCast(data_bytes));

    for (samples, 0..) |s, i| {
        std.mem.writeInt(u32, out[44 + i * 4 ..][0..4], @bitCast(s), .little);
    }
    return out;
}

fn writeHeader(hdr: *[44]u8, format_tag: u16, num_channels: u16, sample_rate: u32, bits_per_sample: u16, data_bytes: u32) void {
    const block_align: u16 = num_channels * (bits_per_sample / 8);
    const byte_rate: u32 = sample_rate * @as(u32, block_align);
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], 36 + data_bytes, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], format_tag, .little);
    std.mem.writeInt(u16, hdr[22..24], num_channels, .little);
    std.mem.writeInt(u32, hdr[24..28], sample_rate, .little);
    std.mem.writeInt(u32, hdr[28..32], byte_rate, .little);
    std.mem.writeInt(u16, hdr[32..34], block_align, .little);
    std.mem.writeInt(u16, hdr[34..36], bits_per_sample, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);
}

test "WAV PCM16 and IEEE Float32 write -> parse -> mono/interleaved round-trip" {
    const a = std.testing.allocator;
    const stereo = [_]f32{ 0.5, -0.5, 0.25, 0.75, -1.0, 1.0, 0.0, 0.0 };

    // PCM16 stereo round-trip + downmix to mono
    const w16 = try writePcm16ToBytes(a, &stereo, 16000, 2);
    defer a.free(w16);
    try std.testing.expect(isWav(w16));
    const p16 = try parse(w16);
    try std.testing.expectEqual(AudioFormat.pcm, p16.audio_format);
    try std.testing.expectEqual(@as(u16, 2), p16.num_channels);
    try std.testing.expectEqual(@as(u32, 16000), p16.sample_rate);
    try std.testing.expectEqual(@as(usize, 4), p16.num_frames);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 16000.0), p16.durationSeconds(), 1e-9);

    const mono = try p16.readMonoF32Alloc(a);
    defer a.free(mono);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mono[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), mono[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mono[2], 1e-3);

    // IEEE Float32 exact round-trip
    const wf32 = try writeF32ToBytes(a, &stereo, 24000, 1);
    defer a.free(wf32);
    const pf32 = try parse(wf32);
    try std.testing.expectEqual(AudioFormat.ieee_float, pf32.audio_format);
    const out_f32 = try pf32.readInterleavedF32Alloc(a);
    defer a.free(out_f32);
    try std.testing.expectEqualSlices(f32, &stereo, out_f32);

    // Skips arbitrary JUNK chunk with odd size padding
    var with_junk: std.ArrayList(u8) = .empty;
    defer with_junk.deinit(a);
    try with_junk.appendSlice(a, w16[0..12]);
    try with_junk.appendSlice(a, "JUNK");
    var jsz: [4]u8 = undefined;
    std.mem.writeInt(u32, &jsz, 3, .little);
    try with_junk.appendSlice(a, &jsz);
    try with_junk.appendSlice(a, "abc\x00"); // 3 bytes + 1 pad byte
    try with_junk.appendSlice(a, w16[12..]);
    const pj = try parse(with_junk.items);
    try std.testing.expectEqual(@as(usize, 4), pj.num_frames);

    // Rejects truncated/corrupt buffers cleanly
    try std.testing.expectError(error.InvalidWav, parse("NOT_A_WAV_FILE"));
    try std.testing.expectError(error.InvalidWav, parse(w16[0..20]));
}
