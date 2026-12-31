//! `zig-tensor` (`tensor` module):
//! Shared pure-Zig ML tensor runtime for `zig-asr`, `zig-tts`, and `zig-ocr`.
//! Provides dense & quantized `WeightMatrix` storage, 3-tier SIMD/Accelerate/Metal GEMM,
//! GGML quantizers (`F32`..`Q6_K`), `Conv1d`/`ConvTranspose1d`/`WeightNorm`, `BiLSTM`/`GRU`,
//! Flash-style MHA, `AdaIN1d`, `Snake`, `STFT`/`iSTFT`/`Mel`, `AdamW`, and generic
//! `.safetensors` / GGUF / GGML parsers.
const std = @import("std");
const build_options = @import("build_options");

pub const version = std.SemanticVersion.parse(build_options.version) catch unreachable;
pub const use_accelerate: bool = build_options.use_accelerate;
pub const use_metal: bool = build_options.use_metal;

pub const cpu = @import("cpu.zig");
pub const backend = @import("backend.zig");
pub const thread_pool = @import("thread_pool.zig");
pub const quant = @import("quant.zig");
pub const Tensor_mod = @import("Tensor.zig");
pub const Tensor = Tensor_mod.Tensor;
pub const WeightMatrix = Tensor_mod.WeightMatrix;
pub const LoraAdapter = Tensor_mod.LoraAdapter;
pub const Packed = Tensor_mod.Packed;
pub const QuantType = quant.QuantType;
pub const kv_cache = @import("kv_cache.zig");
pub const metal = @import("metal.zig");
pub const gemm = @import("gemm.zig");
pub const ops = @import("ops.zig");
pub const tts_ops = @import("tts_ops.zig");
pub const conv = @import("conv.zig");
pub const conv2d = @import("conv2d.zig");
pub const vision = @import("vision.zig");
pub const rnn = @import("rnn.zig");
pub const spectral = @import("spectral.zig");
pub const sampling = @import("sampling.zig");
pub const ctc = @import("ctc.zig");
pub const autograd = @import("autograd.zig");

pub const formats = struct {
    pub const safetensors = @import("formats/safetensors.zig");
    pub const gguf = @import("formats/gguf.zig");
    pub const ggml = @import("formats/ggml.zig");
    pub const npy = @import("formats/npy.zig");
    pub const wav = @import("formats/wav.zig");
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(formats);
}
