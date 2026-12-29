# zig-tensor

A pure-Zig tensor and neural inference runtime shared across `zig-asr`, `zig-tts`, and other `zig-utils` AI libraries.

Built with Zig `0.17.1` and zero external C++, Python, PyTorch, or ONNX runtime dependencies.

## Highlights

- **3-Tier Compute Backends**: Cache-blocked SIMD SGEMM (`NN`/`NT`/`TN`/`TT`, AVX2/FMA 8-wide & NEON 4-wide), opt-in Apple Accelerate AMX (`-Daccelerate=true`), and opt-in Apple Metal GPU compute shaders (`-Dmetal=true`).
- **Full GGML Quantization Suite**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and 256-element K-Quants (`Q2_K`–`Q6_K`) with symmetric `quantizeRow`/`dequantizeRow`, `WeightMatrix.fromQuantized`, fused SIMD dot products, and on-the-fly `Q8_0` activation quantization.
- **Neural Primitives for ASR, TTS & Vision**:
  - 1D–4D `Tensor` storage (`init1D`–`init4D`, `fromSlice`, zero-copy `view`) and `WeightMatrix` with LoRA adapters (`W_eff = W + (alpha/r) * B @ A`).
  - `Conv1d` (stride, padding, dilation, groups, reflect/replicate padding), `ConvTranspose1d`, `foldWeightNorm`, and `WaveNet` gated residual blocks.
  - Fused SIMD `LSTM`/`BiLSTM` and `GRU`/`BiGRU` (PyTorch gate order) with `WeightMatrix` quantized projections.
  - Flash-style online-softmax tiled Multi-Head Attention, shared & per-head Relative-Position Attention, KV-Cache, `LayerNorm`, `RMSNorm`, `GroupNorm1d`, `InstanceNorm1d`, `AdaIN1d`, `AdaLayerNorm`, interleaved & NeoX split-half `RoPE`, `GELU`, `SiLU`/`SwiGLU`, `LeakyReLU`, `Snake`/`SnakeBeta`, `Mish`, `lengthRegulate`.
  - Precomputed-table `STFT` / `iSTFT` (Hann/Hamming/Blackman/Rectangular), Slaney/HTK Log-Mel filterbanks, LUT-accelerated Kaiser-sinc resampling (`resampleSinc`), Fast Griffin-Lim, pre/de-emphasis, and spectral flatness.
  - Vectorized `AdamW` & `Sgd` optimizers, `cosineLrSchedule`, `mseLossAndGrad`, `l1LossAndGrad`, `huberLossAndGrad`, `crossEntropyLossAndGrad`, `clipGradNorm`, and `cosineSimilarity`.
- **Generic Model Container Loaders, Writers & CLI**: Zero-copy `.safetensors`, GGUF v2/v3, and GGML readers/writers plus `zig-tensor inspect [--tensors] [--json]`, `validate`, and `quantize` (`.safetensors` or `.gguf` -> quantized `.gguf`).
- **Expanded C99 ABI (`include/zig_tensor.h`) & Bun FFI (`ts/index.ts`)**: SGEMM (`NN`/`NT`/`TN`/`TT`), activations, LayerNorm/RMSNorm, row quant/dequant/dot, cosine similarity, and audio DSP.

## Quick Start

```sh
zig build -Doptimize=fast
zig build test --summary all
zig build lib -Doptimize=fast && bun test ts
```
