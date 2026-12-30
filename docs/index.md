---
title: zig-tensor
description: Pure-Zig tensor, quantized GEMM, DSP/STFT, autograd, and Apple Metal runtime shared across zig-utils AI libraries.
---

# zig-tensor

A pure-Zig tensor and neural inference runtime shared across `zig-tts`, `zig-asr`, and other `zig-utils` AI libraries — built with Zig `0.17.1` and zero external C++, Python, PyTorch, or ONNX runtime dependencies.

## Features

- **3-Tier Compute Backends**: Cache-blocked SIMD SGEMM (`NN`/`NT`/`TN`/`TT`, `sgemmBatched`, `matvec`, AVX2/FMA 8-wide & NEON 4-wide), opt-in Apple Accelerate AMX (`-Daccelerate=true`), and opt-in Apple Metal GPU compute shaders (`-Dmetal=true`, full `matmul_*`/`gemv_*` coverage across all 13 GGML quant types `F32`..`Q6_K`, plus `adain1d_f32`, `snake_f32`, `leaky_relu_f32`).
- **Full GGML Quantization**: All 13 GGML types (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and 256-element K-Quants `Q2_K`–`Q6_K`) with complete native symmetric `quantizeRow`/`dequantizeRow`, `quantErrorMetrics`, `WeightMatrix.fromQuantized`, fused SIMD dot products, and on-the-fly `Q8_0` activation quantization.
- **Neural, Vision & Audio Primitives**: `conv1d`, `depthwiseConv1d`, `glu1d`, `convTranspose1d`, `foldWeightNorm`, `wavenetGatedLayer`, 2D vision/OCR (`conv2d`, `depthwiseConv2d`, `convTranspose2d`, `maxPool2d`, `avgPool2d`, `adaptiveAvgPool2d`, `globalAvgPool2d`, `batchNorm2dInplace`, `layerNorm2dInplace`, `pad2d`, `resizeBilinear2d`, `upsampleNearest2d`, `pixelShuffle2d`, `vision` NMS/IoU/RGB-to-CHW/connected-component OCR boxes), fused SIMD `LSTM`/`BiLSTM`/`GRU`/`BiGRU` + streaming `lstmCellStep`/`gruCellStep`, MHA/GQA/sliding-window/direct-FP16-KV (`flashAttentionF16Kv`)/`scaledDotProductAttention`, `alibiSlopes`, `monotonicAlignmentSearch` (MAS), FP32 / FP16 (`SelfKVCacheF16`) / INT8 (`SelfKVCacheQ8`) KV-caches with `shiftLeft`, `loraBackward` QLoRA training, `WeightMatrix.mergeLora`, `linearForwardAct`, `outerProductAdd`, precomputed `RopeCache` + interleaved/NeoX `RoPE`, `gatherRows`, `repeatKV`, `causalMaskInplace`, `l2NormalizeRowsInplace`, `AdaIN1d`, `AdaLayerNorm`, `GroupNorm1d`, `RMSNorm`, fused residual norms, `Snake`, `SiLU`, `HardSwish`, `ELU`, `geluApprox`/`geluQuick`/`geglu`, `concatLastDim`/`splitLastDim`/`maskedFillInplace`, quantized `embeddingLookup`, `sampling` + `ctc` (`ctcGreedyDecode`, `ctcPrefixBeamSearch`, `ctcLoss`), precomputed-table `STFT`/`stftMagnitude`/`iSTFT`, sparse Mel & `melFilterbank`, `mfcc`/`deltaFeatures`, streaming RBJ `BiquadFilter`, `vadEnergySegments`, `pitchTrackYin`, `dcOffsetRemoveInplace`, `applyGainDbInplace`, `mixAudioInplace`, `crossfadeAppend`, spectral centroid/bandwidth/rolloff, `fadeInOutInplace`, LUT-accelerated `resampleSinc`, `griffinLim`, `trimSilence`, and vectorized `AdamW`/`Sgd`/`RmsProp`/`AdaGrad`/`emaUpdateInplace` autograd.
- **Generic Model & Audio Containers & CLI**: Zero-copy `.safetensors` & GGUF v2/v3 (`readIntoF32` zero-alloc decode & typed array metadata passthrough), NumPy `.npy` v1–v3 (C & Fortran order, F32/F16/I32 writers), RIFF/WAV (PCM 8/16/24/32 & Float32), and GGML readers/writers plus `zig-tensor inspect [--tensors] [--json]`, `stats`, `validate`, `diff`, `convert`, `export-npy`, `wav-info`, `split-wav`, and `quantize` (all 13 GGML quant types).
- **FFI Ready**: Expanded versioned C99 ABI (`include/zig_tensor.h`) and zero-copy Bun FFI (`ts/index.ts`) covering SGEMM, `matvec`, `transpose2D`, `argmax`, activations (`geluApprox`, `hardSwish`, `elu`), norms (`rmsNormResidual`, `BatchNorm2d`, `l2NormalizeRows`), `causalMaskInplace`, `alibiSlopes`, `conv2dOutDim`, `boxIou`, `rgbU8ToChwF32`, `ctcGreedyDecode`, all 13 GGML quantizers, `softmaxEntropy`, `gradNorm`, `emaUpdateInplace`, `bceWithLogitsLossAndGrad`, `focalLossAndGrad`, `labelSmoothedCrossEntropy`, cosine similarity, and audio DSP.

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
