---
title: zig-tensor
description: Pure-Zig tensor, quantized GEMM, DSP/STFT, autograd, and Apple Metal runtime shared across zig-utils AI libraries.
---

# zig-tensor

A pure-Zig tensor and neural inference runtime shared across `zig-tts`, `zig-asr`, and other `zig-utils` AI libraries — built with Zig `0.17.1` and zero external C++, Python, PyTorch, or ONNX runtime dependencies.

## Features

- **3-Tier Compute Backends**: Cache-blocked SIMD SGEMM (`NN`/`NT`/`TN`/`TT`, `sgemmBatched`, `matvec`, AVX2/FMA 8-wide & NEON 4-wide), opt-in Apple Accelerate AMX (`-Daccelerate=true`), and opt-in Apple Metal GPU compute shaders (`-Dmetal=true`, including `matmul_*`, `gemv_*`, `adain1d_f32`, `snake_f32`, `leaky_relu_f32`).
- **Full GGML Quantization**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and 256-element K-Quants (`Q2_K`–`Q6_K`) with native `Q4_K`/`Q6_K` superblock quantizers, symmetric `quantizeRow`/`dequantizeRow`, `WeightMatrix.fromQuantized`, fused SIMD dot products, and on-the-fly `Q8_0` activation quantization.
- **Neural, Vision & Audio Primitives**: `conv1d`, `convTranspose1d`, `foldWeightNorm`, `wavenetGatedLayer`, 2D vision/OCR (`conv2d`, `maxPool2d`, `avgPool2d`, `globalAvgPool2d`, `batchNorm2dInplace`, `resizeBilinear2d`), fused SIMD `LSTM`/`BiLSTM`/`GRU`/`BiGRU`, MHA/GQA/sliding-window FlashAttention, `AdaIN1d`, `AdaLayerNorm`, `GroupNorm1d`, `RMSNorm`, `Snake`, `SiLU`, interleaved & NeoX split-half `RoPE`, quantized `embeddingLookup`, `sampling` (`top_k`/`top_p`/`min_p`/repetition penalty), precomputed-table `STFT`/`iSTFT`, sparse Mel & `mfcc`, LUT-accelerated `resampleSinc`, `griffinLim`, YIN pitch (`estimatePitchYin`), `trimSilence`, and vectorized `AdamW`/`Sgd`/Huber/CrossEntropy autograd.
- **Generic Model Containers & CLI**: Zero-copy `.safetensors`, GGUF v2/v3 (including typed array metadata read/write passthrough), and GGML readers/writers plus `zig-tensor inspect [--tensors] [--json]`, `zig-tensor validate`, `zig-tensor diff`, and `zig-tensor quantize` (`.safetensors` and `.gguf` -> `q8_0`/`q6_k`/`q5_1`/`q5_0`/`q4_k`/`q4_1`/`q4_0`/`f16`/`bf16`/`f32`).
- **FFI Ready**: Expanded versioned C99 ABI (`include/zig_tensor.h`) and zero-copy Bun FFI (`ts/index.ts`) covering SGEMM, `matvec`, `transpose2D`, `argmax`, activations, norms, BatchNorm2d, quantization (`Q4_K`/`Q6_K` included), cosine similarity, and audio DSP.

## Install

```sh
zig fetch --save=tensor https://github.com/zig-utils/zig-tensor/archive/main.tar.gz
```

```zig
const tensor_dep = b.dependency("tensor", .{
    .target = target,
    .optimize = optimize,
    .accelerate = false,
    .metal = false,
});
exe.root_module.addImport("tensor", tensor_dep.module("tensor"));
```

## CLI Usage

```sh
zig build -Doptimize=fast
./zig-out/bin/zig-tensor info
./zig-out/bin/zig-tensor inspect model.safetensors
./zig-out/bin/zig-tensor validate model.safetensors
./zig-out/bin/zig-tensor quantize model.safetensors model-q8_0.gguf --type q8_0
```
