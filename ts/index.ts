/**
 * Bun FFI binding for `zig-tensor` (`libzig-tensor`).
 */
import { existsSync } from 'node:fs'
import { arch, platform } from 'node:os'
import { join } from 'node:path'
import { dlopen, FFIType, ptr, suffix } from 'bun:ffi'

const NAME = 'zig-tensor'
const FILE = suffix === 'dll' ? `${NAME}.dll` : `lib${NAME}.${suffix}`

export function platformSlug(): string | null {
  const key = `${platform()}-${arch()}`
  const slugs: Record<string, string> = {
    'darwin-arm64': 'darwin-arm64',
    'darwin-x64': 'darwin-x64',
    'linux-arm64': 'linux-arm64',
    'linux-x64': 'linux-x64',
    'win32-x64': 'windows-x64',
    'win32-arm64': 'windows-arm64',
    'freebsd-x64': 'freebsd-x64',
  }
  return slugs[key] ?? null
}

export function candidatePaths(root = join(import.meta.dir, '..')): string[] {
  const slug = platformSlug()
  const paths = [join(root, 'zig-out', 'lib', FILE), join(root, 'zig-out', 'bin', FILE)]
  if (slug) paths.push(join(root, 'prebuilt', slug, FILE))
  return paths
}

const symbols = {
  zt_version_v1: { args: [], returns: FFIType.u32 },
  zt_capabilities_v1: { args: [FFIType.ptr], returns: FFIType.i32 },
  zt_detect_format_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.u32 },
  zt_sgemm_v1: {
    args: [FFIType.u64, FFIType.u64, FFIType.u64, FFIType.f32, FFIType.ptr, FFIType.ptr, FFIType.f32, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_sgemm_ex_v1: {
    args: [
      FFIType.u8, FFIType.u8, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.ptr, FFIType.u64,
    ],
    returns: FFIType.i32,
  },
  zt_softmax_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_log_softmax_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_gelu_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_silu_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_leaky_relu_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_layer_norm_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.f32],
    returns: FFIType.i32,
  },
  zt_rms_norm_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.f32],
    returns: FFIType.i32,
  },
  zt_quant_row_bytes_v1: { args: [FFIType.u32, FFIType.u64], returns: FFIType.u64 },
  zt_quantize_row_v1: {
    args: [FFIType.u32, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
    returns: FFIType.i32,
  },
  zt_dequantize_row_v1: {
    args: [FFIType.u32, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
    returns: FFIType.i32,
  },
  zt_vec_dot_v1: {
    args: [FFIType.u32, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_cosine_similarity_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_spectral_flatness_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_pre_emphasis_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_de_emphasis_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_argmax_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_transpose_2d_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64], returns: FFIType.i32 },
  zt_matvec_v1: { args: [FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zt_batch_norm_2d_inplace_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.f32],
    returns: FFIType.i32,
  },
  zt_rms_energy_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_zero_crossing_rate_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_peak_normalize_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.ptr], returns: FFIType.i32 },
  zt_gelu_approx_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_fade_in_out_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64], returns: FFIType.i32 },
  zt_spectral_centroid_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_softmax_entropy_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_bce_with_logits_loss_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_conv2d_out_dim_v1: {
    args: [FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64],
    returns: FFIType.u64,
  },
  zt_dc_offset_remove_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_causal_mask_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64], returns: FFIType.i32 },
  zt_grad_norm_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_focal_loss_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.f32, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_alibi_slopes_v1: { args: [FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zt_hard_swish_inplace_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zt_elu_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_apply_gain_db_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_rms_norm_residual_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.f32],
    returns: FFIType.i32,
  },
  zt_label_smoothed_ce_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.f32, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_l2_normalize_rows_inplace_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_ema_update_inplace_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.f32], returns: FFIType.i32 },
  zt_box_iou_v1: {
    args: [FFIType.f32, FFIType.f32, FFIType.f32, FFIType.f32, FFIType.f32, FFIType.f32, FFIType.f32, FFIType.f32],
    returns: FFIType.f32,
  },
  zt_rgb_u8_to_chw_f32_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_ctc_greedy_decode_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u32, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_backend_kind_v1: { args: [], returns: FFIType.u8 },
  zt_group_norm_2d_inplace_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.f32],
    returns: FFIType.i32,
  },
  zt_resize_bicubic_2d_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u8, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_global_avg_pool_2d_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zt_linear_backward_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
} as const

function load() {
  const paths = candidatePaths()
  const found = paths.find(p => existsSync(p))
  if (!found) {
    throw new Error(`zig-tensor: no native library for ${platform()}-${arch()}. Looked in:\n${paths.map(p => `  ${p}`).join('\n')}\nRun \`zig build lib\`.`)
  }
  return dlopen(found, symbols)
}

const lib = load()

export const Status = { ok: 0, invalidArgument: 1, invalidFormat: 2, outOfMemory: 3 } as const
export const QuantType = {
  f32: 0,
  f16: 1,
  q4_0: 2,
  q4_1: 3,
  q5_0: 6,
  q5_1: 7,
  q8_0: 8,
  q2_k: 10,
  q3_k: 11,
  q4_k: 12,
  q5_k: 13,
  q6_k: 14,
  bf16: 30,
} as const
export type QuantTypeId = (typeof QuantType)[keyof typeof QuantType]
export type ModelFormat = 'unknown' | 'safetensors' | 'gguf' | 'ggml' | 'npy'

export class TensorError extends Error {
  constructor(public readonly status: number) {
    super(`zig-tensor call failed with status ${status}`)
  }
}

function check(rc: number): void {
  if (rc !== Status.ok) throw new TensorError(rc)
}

export function version(): number {
  return lib.symbols.zt_version_v1()
}

export interface Capabilities {
  useAccelerate: boolean
  useMetal: boolean
  cpuVariant: number
  maxWorkers: number
}

export function capabilities(): Capabilities {
  const buf = new ArrayBuffer(12)
  const view = new DataView(buf)
  view.setUint32(0, 12, true)
  check(lib.symbols.zt_capabilities_v1(ptr(new Uint8Array(buf))))
  return {
    useAccelerate: view.getUint8(4) !== 0,
    useMetal: view.getUint8(5) !== 0,
    cpuVariant: view.getUint8(6),
    maxWorkers: view.getUint32(8, true),
  }
}

export function detectFormat(bytes: Uint8Array): ModelFormat {
  if (bytes.length === 0) return 'unknown'
  const code = lib.symbols.zt_detect_format_v1(ptr(bytes), bytes.length)
  return (['unknown', 'safetensors', 'gguf', 'ggml', 'npy'] as const)[code] ?? 'unknown'
}

export function sgemm(m: number, n: number, k: number, a: Float32Array, b: Float32Array, c = new Float32Array(m * n), alpha = 1, beta = 0): Float32Array {
  if (a.length < m * k || b.length < k * n || c.length < m * n) throw new TensorError(Status.invalidArgument)
  check(lib.symbols.zt_sgemm_v1(m, n, k, alpha, ptr(a), ptr(b), beta, ptr(c)))
  return c
}

export function sgemmEx(
  transA: boolean,
  transB: boolean,
  m: number,
  n: number,
  k: number,
  a: Float32Array,
  lda: number,
  b: Float32Array,
  ldb: number,
  c = new Float32Array(m * n),
  ldc = n,
  alpha = 1,
  beta = 0,
): Float32Array {
  check(lib.symbols.zt_sgemm_ex_v1(transA ? 1 : 0, transB ? 1 : 0, m, n, k, alpha, ptr(a), lda, ptr(b), ldb, beta, ptr(c), ldc))
  return c
}

export function softmaxInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_softmax_inplace_v1(ptr(x), x.length))
  return x
}

export function logSoftmaxInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_log_softmax_inplace_v1(ptr(x), x.length))
  return x
}

export function geluInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_gelu_inplace_v1(ptr(x), x.length))
  return x
}

export function siluInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_silu_inplace_v1(ptr(x), x.length))
  return x
}

export function leakyReluInplace(x: Float32Array, negativeSlope = 0.01): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_leaky_relu_inplace_v1(ptr(x), x.length, negativeSlope))
  return x
}

export function layerNorm(x: Float32Array, gamma: Float32Array, beta: Float32Array | null, rows: number, d: number, eps = 1e-5, y = new Float32Array(rows * d)): Float32Array {
  if (x.length < rows * d || gamma.length < d || y.length < rows * d || (beta && beta.length < d)) throw new TensorError(Status.invalidArgument)
  if (rows > 0 && d > 0) check(lib.symbols.zt_layer_norm_v1(ptr(x), ptr(gamma), beta ? ptr(beta) : null, ptr(y), rows, d, eps))
  return y
}

export function rmsNorm(x: Float32Array, gamma: Float32Array, rows: number, d: number, eps = 1e-5, y = new Float32Array(rows * d)): Float32Array {
  if (x.length < rows * d || gamma.length < d || y.length < rows * d) throw new TensorError(Status.invalidArgument)
  if (rows > 0 && d > 0) check(lib.symbols.zt_rms_norm_v1(ptr(x), ptr(gamma), ptr(y), rows, d, eps))
  return y
}

export function quantRowBytes(qtype: QuantTypeId, cols: number): number {
  return Number(lib.symbols.zt_quant_row_bytes_v1(qtype, cols))
}

export function quantizeRow(qtype: QuantTypeId, src: Float32Array): Uint8Array {
  const byteLen = quantRowBytes(qtype, src.length)
  if (byteLen === 0 && src.length > 0) throw new TensorError(Status.invalidArgument)
  const dst = new Uint8Array(byteLen)
  if (src.length > 0) check(lib.symbols.zt_quantize_row_v1(qtype, ptr(src), src.length, ptr(dst), dst.length))
  return dst
}

export function dequantizeRow(qtype: QuantTypeId, src: Uint8Array, cols: number): Float32Array {
  const dst = new Float32Array(cols)
  if (cols > 0) check(lib.symbols.zt_dequantize_row_v1(qtype, ptr(src), src.length, ptr(dst), cols))
  return dst
}

export function vecDot(qtype: QuantTypeId, wRow: Uint8Array, x: Float32Array): number {
  const out = new Float32Array(1)
  if (x.length > 0) check(lib.symbols.zt_vec_dot_v1(qtype, ptr(wRow), wRow.length, ptr(x), x.length, ptr(out)))
  return out[0]!
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) throw new TensorError(Status.invalidArgument)
  const out = new Float32Array(1)
  if (a.length > 0) check(lib.symbols.zt_cosine_similarity_v1(ptr(a), ptr(b), a.length, ptr(out)))
  return out[0]!
}

export function spectralFlatness(mag: Float32Array): number {
  const out = new Float32Array(1)
  if (mag.length > 0) check(lib.symbols.zt_spectral_flatness_v1(ptr(mag), mag.length, ptr(out)))
  return out[0]!
}

export function preEmphasisInplace(x: Float32Array, coeff = 0.97): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_pre_emphasis_inplace_v1(ptr(x), x.length, coeff))
  return x
}

export function deEmphasisInplace(x: Float32Array, coeff = 0.97): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_de_emphasis_inplace_v1(ptr(x), x.length, coeff))
  return x
}

export function argmax(x: Float32Array): number {
  if (x.length === 0) throw new TensorError(Status.invalidArgument)
  const out = new BigUint64Array(1)
  check(lib.symbols.zt_argmax_v1(ptr(x), x.length, ptr(out)))
  return Number(out[0]!)
}

export function transpose2D(src: Float32Array, rows: number, cols: number, dst = new Float32Array(rows * cols)): Float32Array {
  if (src.length < rows * cols || dst.length < rows * cols) throw new TensorError(Status.invalidArgument)
  if (rows > 0 && cols > 0) check(lib.symbols.zt_transpose_2d_v1(ptr(src), ptr(dst), rows, cols))
  return dst
}

export function matvec(m: number, n: number, a: Float32Array, x: Float32Array, y = new Float32Array(m)): Float32Array {
  if (a.length < m * n || x.length < n || y.length < m) throw new TensorError(Status.invalidArgument)
  if (m > 0) check(lib.symbols.zt_matvec_v1(m, n, ptr(a), ptr(x), ptr(y)))
  return y
}

export function batchNorm2dInplace(
  x: Float32Array,
  channels: number,
  spatial: number,
  runningMean: Float32Array,
  runningVar: Float32Array,
  gamma: Float32Array | null = null,
  beta: Float32Array | null = null,
  eps = 1e-5,
): Float32Array {
  if (x.length < channels * spatial || runningMean.length < channels || runningVar.length < channels) throw new TensorError(Status.invalidArgument)
  if (channels > 0 && spatial > 0) {
    check(lib.symbols.zt_batch_norm_2d_inplace_v1(ptr(x), channels, spatial, ptr(runningMean), ptr(runningVar), gamma ? ptr(gamma) : null, beta ? ptr(beta) : null, eps))
  }
  return x
}

export function rmsEnergy(pcm: Float32Array): number {
  const out = new Float32Array(1)
  if (pcm.length > 0) check(lib.symbols.zt_rms_energy_v1(ptr(pcm), pcm.length, ptr(out)))
  return out[0]!
}

export function zeroCrossingRate(pcm: Float32Array): number {
  const out = new Float32Array(1)
  if (pcm.length > 1) check(lib.symbols.zt_zero_crossing_rate_v1(ptr(pcm), pcm.length, ptr(out)))
  return out[0]!
}

export function peakNormalizeInplace(pcm: Float32Array, targetPeak = 0.95): number {
  const out = new Float32Array(1)
  if (pcm.length > 0) check(lib.symbols.zt_peak_normalize_inplace_v1(ptr(pcm), pcm.length, targetPeak, ptr(out)))
  return out[0]!
}

export function geluApproxInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_gelu_approx_inplace_v1(ptr(x), x.length))
  return x
}

export function fadeInOutInplace(pcm: Float32Array, fadeIn: number, fadeOut: number): Float32Array {
  if (pcm.length > 0) check(lib.symbols.zt_fade_in_out_inplace_v1(ptr(pcm), pcm.length, fadeIn, fadeOut))
  return pcm
}

export function spectralCentroid(mag: Float32Array, sampleRate: number, nFft: number): number {
  const out = new Float32Array(1)
  if (mag.length > 0) check(lib.symbols.zt_spectral_centroid_v1(ptr(mag), mag.length, sampleRate, nFft, ptr(out)))
  return out[0]!
}

export function softmaxEntropy(logits: Float32Array): number {
  const out = new Float32Array(1)
  if (logits.length > 0) check(lib.symbols.zt_softmax_entropy_v1(ptr(logits), logits.length, ptr(out)))
  return out[0]!
}

export function bceWithLogitsLossAndGrad(
  logits: Float32Array,
  targets: Float32Array,
  gradOut = new Float32Array(logits.length),
): { loss: number; grad: Float32Array } {
  if (logits.length !== targets.length || gradOut.length < logits.length) throw new TensorError(Status.invalidArgument)
  const out = new Float32Array(1)
  if (logits.length > 0) check(lib.symbols.zt_bce_with_logits_loss_v1(ptr(logits), ptr(targets), ptr(gradOut), logits.length, ptr(out)))
  return { loss: out[0]!, grad: gradOut }
}

export function conv2dOutDim(inSize: number, kernel: number, stride = 1, pad = 0, dilation = 1): number {
  return Number(lib.symbols.zt_conv2d_out_dim_v1(inSize, kernel, stride, pad, dilation))
}

export function dcOffsetRemoveInplace(pcm: Float32Array): number {
  const out = new Float32Array(1)
  if (pcm.length > 0) check(lib.symbols.zt_dc_offset_remove_inplace_v1(ptr(pcm), pcm.length, ptr(out)))
  return out[0]!
}

export function causalMaskInplace(scores: Float32Array, qLen: number, kLen: number, qOffset = 0): Float32Array {
  if (scores.length < qLen * kLen) throw new TensorError(Status.invalidArgument)
  if (qLen > 0 && kLen > 0) check(lib.symbols.zt_causal_mask_inplace_v1(ptr(scores), qLen, kLen, qOffset))
  return scores
}

export function gradNorm(grads: Float32Array): number {
  const out = new Float32Array(1)
  if (grads.length > 0) check(lib.symbols.zt_grad_norm_v1(ptr(grads), grads.length, ptr(out)))
  return out[0]!
}

export function focalLossAndGrad(
  logits: Float32Array,
  targets: Float32Array,
  alpha = 0.25,
  gamma = 2.0,
  gradOut = new Float32Array(logits.length),
): { loss: number; grad: Float32Array } {
  if (logits.length !== targets.length || gradOut.length < logits.length) throw new TensorError(Status.invalidArgument)
  const out = new Float32Array(1)
  if (logits.length > 0) check(lib.symbols.zt_focal_loss_v1(ptr(logits), ptr(targets), ptr(gradOut), logits.length, alpha, gamma, ptr(out)))
  return { loss: out[0]!, grad: gradOut }
}

export function alibiSlopes(nHeads: number): Float32Array {
  const out = new Float32Array(nHeads)
  if (nHeads > 0) check(lib.symbols.zt_alibi_slopes_v1(nHeads, ptr(out)))
  return out
}

export function hardSwishInplace(x: Float32Array): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_hard_swish_inplace_v1(ptr(x), x.length))
  return x
}

export function eluInplace(x: Float32Array, alpha = 1.0): Float32Array {
  if (x.length > 0) check(lib.symbols.zt_elu_inplace_v1(ptr(x), x.length, alpha))
  return x
}

export function applyGainDbInplace(pcm: Float32Array, gainDb: number): Float32Array {
  if (pcm.length > 0) check(lib.symbols.zt_apply_gain_db_inplace_v1(ptr(pcm), pcm.length, gainDb))
  return pcm
}

export function rmsNormResidualInplace(
  x: Float32Array,
  residual: Float32Array,
  gamma: Float32Array,
  rows: number,
  d: number,
  eps = 1e-5,
  y = new Float32Array(rows * d),
): Float32Array {
  if (x.length < rows * d || residual.length < rows * d || gamma.length < d || y.length < rows * d) throw new TensorError(Status.invalidArgument)
  if (rows > 0 && d > 0) check(lib.symbols.zt_rms_norm_residual_v1(ptr(x), ptr(residual), ptr(gamma), ptr(y), rows, d, eps))
  return y
}

export function labelSmoothedCrossEntropy(
  logits: Float32Array,
  targetIdx: number,
  smoothing = 0.1,
  gradOut = new Float32Array(logits.length),
): { loss: number; grad: Float32Array } {
  if (logits.length === 0 || targetIdx >= logits.length || gradOut.length < logits.length) throw new TensorError(Status.invalidArgument)
  const out = new Float32Array(1)
  check(lib.symbols.zt_label_smoothed_ce_v1(ptr(logits), logits.length, targetIdx, smoothing, ptr(gradOut), ptr(out)))
  return { loss: out[0]!, grad: gradOut }
}

export function l2NormalizeRowsInplace(x: Float32Array, rows: number, d: number, eps = 1e-12): Float32Array {
  if (x.length < rows * d) throw new TensorError(Status.invalidArgument)
  if (rows > 0 && d > 0) check(lib.symbols.zt_l2_normalize_rows_inplace_v1(ptr(x), rows, d, eps))
  return x
}

export function emaUpdateInplace(ema: Float32Array, model: Float32Array, decay: number): Float32Array {
  if (ema.length !== model.length) throw new TensorError(Status.invalidArgument)
  if (ema.length > 0) check(lib.symbols.zt_ema_update_inplace_v1(ptr(ema), ptr(model), ema.length, decay))
  return ema
}

export function boxIou(ax1: number, ay1: number, ax2: number, ay2: number, bx1: number, by1: number, bx2: number, by2: number): number {
  return lib.symbols.zt_box_iou_v1(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)
}

export function rgbU8ToChwF32(
  rgb: Uint8Array,
  height: number,
  width: number,
  mean = new Float32Array([0.485, 0.456, 0.406]),
  stdDev = new Float32Array([0.229, 0.224, 0.225]),
  out = new Float32Array(height * width * 3),
): Float32Array {
  if (rgb.length < height * width * 3 || mean.length < 3 || stdDev.length < 3 || out.length < height * width * 3) {
    throw new TensorError(Status.invalidArgument)
  }
  if (height > 0 && width > 0) {
    check(lib.symbols.zt_rgb_u8_to_chw_f32_v1(ptr(rgb), height, width, ptr(mean), ptr(stdDev), ptr(out)))
  }
  return out
}

export function ctcGreedyDecode(logProbs: Float32Array, timeSteps: number, vocabSize: number, blankId = 0): Uint32Array {
  if (logProbs.length < timeSteps * vocabSize) throw new TensorError(Status.invalidArgument)
  const buf = new Uint32Array(timeSteps)
  const outLen = new BigUint64Array(1)
  if (timeSteps > 0) {
    check(lib.symbols.zt_ctc_greedy_decode_v1(ptr(logProbs), timeSteps, vocabSize, blankId, ptr(buf), buf.length, ptr(outLen)))
  }
  return buf.slice(0, Number(outLen[0]!))
}

export type BackendKind = 'cpu-simd' | 'apple-accelerate' | 'apple-metal' | 'vulkan' | 'cuda'

export function backendKind(): BackendKind {
  const names: BackendKind[] = ['cpu-simd', 'apple-accelerate', 'apple-metal', 'vulkan', 'cuda']
  return names[lib.symbols.zt_backend_kind_v1()] ?? 'cpu-simd'
}

export function groupNorm2dInplace(
  x: Float32Array,
  channels: number,
  spatial: number,
  numGroups: number,
  gamma: Float32Array | null = null,
  beta: Float32Array | null = null,
  eps = 1e-5,
): Float32Array {
  if (x.length < channels * spatial) throw new TensorError(Status.invalidArgument)
  check(lib.symbols.zt_group_norm_2d_inplace_v1(ptr(x), channels, spatial, numGroups, gamma ? ptr(gamma) : null, beta ? ptr(beta) : null, eps))
  return x
}

export function resizeBicubic2d(
  input: Float32Array,
  channels: number,
  hIn: number,
  wIn: number,
  hOut: number,
  wOut: number,
  alignCorners = false,
  out = new Float32Array(channels * hOut * wOut),
): Float32Array {
  if (input.length < channels * hIn * wIn || out.length < channels * hOut * wOut) throw new TensorError(Status.invalidArgument)
  check(lib.symbols.zt_resize_bicubic_2d_v1(ptr(input), channels, hIn, wIn, hOut, wOut, alignCorners ? 1 : 0, ptr(out)))
  return out
}

export function globalAvgPool2d(input: Float32Array, channels: number, h: number, w: number, out = new Float32Array(channels)): Float32Array {
  if (input.length < channels * h * w || out.length < channels) throw new TensorError(Status.invalidArgument)
  check(lib.symbols.zt_global_avg_pool_2d_v1(ptr(input), channels, h, w, ptr(out)))
  return out
}
