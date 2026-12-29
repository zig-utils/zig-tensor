# zig-tensor

A pure-Zig tensor and neural inference runtime shared across `zig-asr`, `zig-tts`, and other `zig-utils` AI libraries.

Built with Zig `0.17.1` and zero external C++, Python, PyTorch, or ONNX runtime dependencies.

## Highlights

- **3-Tier Compute Backends**: Cache-blocked SIMD SGEMM (AVX2/FMA 8-wide & NEON 4-wide), opt-in Apple Accelerate AMX (`-Daccelerate=true`), and opt-in Apple Metal GPU compute shaders (`-Dmetal=true`).
- **Full GGML Quantization Suite**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and 256-element K-Quants (`Q2_K`–`Q6_K`) with fused SIMD dot products and on-the-fly `Q8_0` activation quantization.
- **Neural Primitives for ASR, TTS & Vision**:
  - `Conv1d` (stride, padding, dilation, groups, reflect/replicate padding), `ConvTranspose1d`, `foldWeightNorm`, and `WaveNet` gated residual blocks.
  - Fused SIMD `LSTM`/`BiLSTM` and `GRU`/`BiGRU` (PyTorch `[i, f, g, o]` gate order) with `WeightMatrix` quantized projections.
  - Flash-style online-softmax tiled Multi-Head Attention, Relative-Position Attention, KV-Cache, `LayerNorm`, `RMSNorm`, `InstanceNorm1d`, `AdaIN1d`, `RoPE`, `GELU`, `SiLU`/`SwiGLU`, `LeakyReLU`, `Snake`/`SnakeBeta`, `Mish`, `lengthRegulate`.
  - Exact `STFT` / `iSTFT` (overlap-add Hann/Kaiser window normalization) and Slaney/HTK Mel filterbanks.
  - Lightweight `AdamW` optimizer and LoRA adapter support (`W_eff = W + (alpha/r) * B @ A`).
- **Generic Model Container Loaders & Writers**: Zero-copy `.safetensors`, GGUF v2/v3, and GGML readers/writers.
- **C99 ABI (`include/zig_tensor.h`) & Bun FFI (`ts/index.ts`)**.

## Quick Start

```sh
zig build -Doptimize=fast
zig build test --summary all
zig build lib -Doptimize=fast && bun test ts
```
