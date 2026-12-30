# zig-tensor

A pure-Zig tensor and neural inference runtime shared across `zig-asr`, `zig-tts`, and other `zig-utils` AI libraries.

Built with Zig `0.17.1` and zero external C++, Python, PyTorch, or ONNX runtime dependencies.

## Highlights

- **3-Tier Compute Backends**: Cache-blocked SIMD SGEMM (`NN`/`NT`/`TN`/`TT`, `sgemmBatched`, `matvec`, AVX2/FMA 8-wide & NEON 4-wide), opt-in Apple Accelerate AMX (`-Daccelerate=true`), and opt-in Apple Metal GPU compute shaders (`-Dmetal=true`, including `Q4_K`/`Q5_K`/`Q6_K`, `gemv_f32`/`gemv_f16`/`gemv_bf16`, `adain1d_f32`, `snake_f32`, `leaky_relu_f32`).
- **Full GGML Quantization Suite**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, and 256-element K-Quants (`Q2_K`–`Q6_K`) with native `Q4_K`/`Q5_K`/`Q6_K` superblock quantizers, `quantErrorMetrics` (RMSE/max-abs/SQNR), symmetric `quantizeRow`/`dequantizeRow`, `WeightMatrix.fromQuantized`, fused SIMD dot products, and on-the-fly `Q8_0` activation quantization.
- **Neural Primitives for ASR, TTS & Vision**:
  - 1D–4D `Tensor` storage (`init1D`–`init4D`, `fromSlice`, zero-copy `view`/`reshape`, `clone`, SIMD `sum`/`mean`/`stdDev`/`l2Norm`/`dot`/`addInplace`/`scaleInplace`/`clipInplace`) and `WeightMatrix` with LoRA adapters (`W_eff = W + (alpha/r) * B @ A`), `loraBackward` QLoRA training, and `mergeLora` zero-overhead folding.
  - `Conv1d` (stride, padding, dilation, groups, reflect/replicate padding), `ConvTranspose1d`, `foldWeightNorm`, and `WaveNet` gated residual blocks.
  - 2D Vision/OCR primitives (`conv2d`, zero-alloc SIMD `depthwiseConv2d`, `convTranspose2d`, `maxPool2d`, `avgPool2d`, `adaptiveAvgPool2d`, `globalAvgPool2d`, SIMD `batchNorm2dInplace`, `layerNorm2dInplace`, `pad2d`, `resizeBilinear2d`, `upsampleNearest2d`, `pixelShuffle2d`).
  - Fused SIMD `LSTM`/`BiLSTM`, `GRU`/`BiGRU`, and zero-alloc streaming `lstmCellStep`/`gruCellStep` (PyTorch gate order) with `WeightMatrix` quantized projections.
  - Flash-style online-softmax tiled Multi-Head, Grouped-Query (GQA/MQA), and Sliding-Window Attention, shared & per-head Relative-Position Attention, `alibiSlopes`, `monotonicAlignmentSearch` (VITS/Matcha-TTS MAS), `sinusoidalPositionalEncoding`, FP32 & FP16 (`SelfKVCacheF16`) KV-Caches with sliding-window `shiftLeft`, precomputed `RopeCache` + interleaved/NeoX `RoPE`, quantized `embeddingLookup`, `gatherRows`, `repeatKV`, `causalMaskInplace`, `transpose2D`, `concatLastDim`/`splitLastDim`, `maskedFillInplace`, `LayerNorm`, `RMSNorm`, `GroupNorm1d`, `InstanceNorm1d`, `AdaIN1d`, `AdaLayerNorm`, exact & tanh-approx `GELU`, `GeGLU`, `SiLU`/`SwiGLU`, `LeakyReLU`, `Snake`/`SnakeBeta`, `Mish`, `lengthRegulate`.
  - Autoregressive `sampling` (`argmax`, `topKIndices`, `banTokens`, `applyLogitBias`, repetition/presence/frequency penalties, temperature, `top_k`, `top_p` nucleus, `min_p`, Mirostat v2 `sampleMirostatV2`, `softmaxEntropy`, `perplexityFromLogProbs`).
  - Precomputed-table `STFT`/`stftMagnitude`/`iSTFT` (Hann/Hamming/Blackman/Rectangular), sparse Slaney/HTK Log-Mel, `mfcc`/`dctType2`/`deltaFeatures`, LUT-accelerated Kaiser-sinc resampling (`resampleSinc`), Fast Griffin-Lim, YIN F0 pitch tracking (`estimatePitchYin`), streaming RBJ `BiquadFilter` (LPF/HPF/BPF/Notch), `dcOffsetRemoveInplace`, `spectralCentroid`/`spectralBandwidth`/`spectralRolloff`, `fadeInOutInplace`, `powerToDb`/`dbToPower`, `amplitudeToDb`/`dbToAmplitude`, `rmsEnergy`, `zeroCrossingRate`, `peakNormalizeInplace`, `trimSilence`, pre/de-emphasis, and spectral flatness.
  - Vectorized `AdamW`, `Sgd`, & `RmsProp` optimizers, `cosineLrSchedule`/`linearWarmupDecayLr`/`stepDecayLr`, `mseLossAndGrad`, `l1LossAndGrad`, `huberLossAndGrad`, `crossEntropyLossAndGrad`, `bceWithLogitsLossAndGrad`, `focalLossAndGrad`, `klDivergenceLossAndGrad`, `gradNorm`, `clipGradNorm`, SIMD grad utilities (`zeroGrad`/`scaleGrad`/`addGrad`/`l2RegularizeGrad`), and `cosineSimilarity`.
- **Generic Model & Audio Container Loaders, Writers & CLI**: Zero-copy `.safetensors`, GGUF v2/v3 (with typed array metadata read/write passthrough), NumPy `.npy` v1–v3, RIFF/WAV (PCM 8/16/24/32-bit & IEEE Float32), and GGML readers/writers plus `zig-tensor inspect [--tensors] [--json]`, `validate`, `diff`, `convert`, `export-npy`, `wav-info [--json]`, and `quantize` (`.safetensors` or `.gguf` -> `q8_0`/`q6_k`/`q5_k`/`q5_1`/`q5_0`/`q4_k`/`q4_1`/`q4_0`/`f16`/`bf16`/`f32` `.gguf`).
- **Expanded C99 ABI (`include/zig_tensor.h`) & Bun FFI (`ts/index.ts`)**: SGEMM (`NN`/`NT`/`TN`/`TT`), `matvec`, `transpose2D`, `argmax`, activations (`gelu`, `geluApprox`, `silu`, `leakyRelu`), norms (`LayerNorm`/`RMSNorm`/`BatchNorm2d`), `causalMaskInplace`, `alibiSlopes`, `conv2dOutDim`, row quant/dequant/dot (including `Q4_K`/`Q5_K`/`Q6_K`), `softmaxEntropy`, `gradNorm`, `bceWithLogitsLossAndGrad`, `focalLossAndGrad`, cosine similarity, and audio DSP (`dcOffsetRemove`, `fadeInOut`, `spectralCentroid`, `rmsEnergy`, `zeroCrossingRate`, `peakNormalize`).

## Quick Start

```sh
zig build -Doptimize=fast
zig build test --summary all
zig build lib -Doptimize=fast && bun test ts
```
