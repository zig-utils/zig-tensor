import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'bun:test'
import {
  alibiSlopes,
  applyGainDbInplace,
  argmax,
  batchNorm2dInplace,
  bceWithLogitsLossAndGrad,
  boxIou,
  capabilities,
  causalMaskInplace,
  conv2dOutDim,
  cosineSimilarity,
  ctcGreedyDecode,
  dcOffsetRemoveInplace,
  deEmphasisInplace,
  dequantizeRow,
  detectFormat,
  eluInplace,
  emaUpdateInplace,
  fadeInOutInplace,
  focalLossAndGrad,
  geluApproxInplace,
  geluInplace,
  gradNorm,
  hardSwishInplace,
  l2NormalizeRowsInplace,
  labelSmoothedCrossEntropy,
  layerNorm,
  leakyReluInplace,
  logSoftmaxInplace,
  matvec,
  peakNormalizeInplace,
  preEmphasisInplace,
  quantizeRow,
  QuantType,
  rgbU8ToChwF32,
  rmsEnergy,
  rmsNorm,
  rmsNormResidualInplace,
  sgemm,
  sgemmEx,
  siluInplace,
  softmaxEntropy,
  softmaxInplace,
  spectralCentroid,
  spectralFlatness,
  transpose2D,
  vecDot,
  version,
  zeroCrossingRate,
} from './index'

const pkgVersion = (JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')) as { version: string }).version
const [major = 0, minor = 0, patch = 0] = pkgVersion.split('.').map(Number)

describe('zig-tensor Bun FFI', () => {
  it('reports matching semantic version', () => {
    expect(version()).toBe(major * 10_000 + minor * 100 + patch)
  })

  it('reports runtime capabilities', () => {
    const caps = capabilities()
    expect(caps.maxWorkers).toBeGreaterThanOrEqual(1)
  })

  it('detects GGUF, NPY, and unknown headers', () => {
    expect(detectFormat(new Uint8Array([0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0]))).toBe('gguf')
    expect(detectFormat(new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, 0, 0]))).toBe('npy')
    expect(detectFormat(new Uint8Array([1, 2, 3, 4]))).toBe('unknown')
  })

  it('computes SGEMM and transposed SGEMM accurately', () => {
    const a = new Float32Array([1, 2, 3, 4])
    const b = new Float32Array([5, 6, 7, 8])
    expect(Array.from(sgemm(2, 2, 2, a, b))).toEqual([19, 22, 43, 50])
    expect(Array.from(sgemmEx(false, true, 2, 2, 2, a, 2, b, 2))).toEqual([17, 23, 39, 53])
  })

  it('runs activations and normalizations', () => {
    const sm = softmaxInplace(new Float32Array([1, 2, 3]))
    expect(sm[0]! + sm[1]! + sm[2]!).toBeCloseTo(1, 5)
    const lsm = logSoftmaxInplace(new Float32Array([1, 2, 3]))
    expect(lsm[2]!).toBeCloseTo(Math.log(sm[2]!), 5)

    const g = geluInplace(new Float32Array([0, 1]))
    expect(g[0]!).toBeCloseTo(0, 5)
    expect(g[1]!).toBeCloseTo(0.8413, 3)

    const si = siluInplace(new Float32Array([0, 1]))
    expect(si[1]!).toBeCloseTo(0.73106, 4)

    const lr = leakyReluInplace(new Float32Array([-2, 3]), 0.1)
    expect(lr[0]!).toBeCloseTo(-0.2, 5)
    expect(lr[1]!).toBeCloseTo(3, 5)

    const rms = rmsNorm(new Float32Array([3, 4, 0, 0]), new Float32Array([1, 1, 1, 1]), 1, 4, 1e-6)
    expect(rms[0]!).toBeCloseTo(1.2, 4)
    expect(rms[1]!).toBeCloseTo(1.6, 4)

    const ln = layerNorm(new Float32Array([1, 2, 3, 4]), new Float32Array([1, 1, 1, 1]), null, 1, 4, 1e-5)
    expect((ln[0]! + ln[1]! + ln[2]! + ln[3]!) / 4).toBeCloseTo(0, 5)
  })

  it('quantizes, dequantizes, and computes fused Q8_0 dot product', () => {
    const row = Float32Array.from({ length: 32 }, (_, i) => i * 0.1)
    const q = quantizeRow(QuantType.q8_0, row)
    expect(q.length).toBe(34)
    const dq = dequantizeRow(QuantType.q8_0, q, 32)
    expect(dq[10]!).toBeCloseTo(1.0, 1)
    const dot = vecDot(QuantType.q8_0, q, row)
    expect(dot).toBeGreaterThan(100)

    const row256 = Float32Array.from({ length: 256 }, (_, i) => Math.sin(i * 0.1))
    const q4k = quantizeRow(QuantType.q4_k, row256)
    expect(q4k.length).toBe(144)
    const dq4k = dequantizeRow(QuantType.q4_k, q4k, 256)
    expect(dq4k[10]!).toBeCloseTo(row256[10]!, 1)

    const q5k = quantizeRow(QuantType.q5_k, row256)
    expect(q5k.length).toBe(176)
    const dq5k = dequantizeRow(QuantType.q5_k, q5k, 256)
    expect(dq5k[10]!).toBeCloseTo(row256[10]!, 1)

    const q2k = quantizeRow(QuantType.q2_k, row256)
    expect(q2k.length).toBe(84)
    const q3k = quantizeRow(QuantType.q3_k, row256)
    expect(q3k.length).toBe(110)
    expect(dequantizeRow(QuantType.q3_k, q3k, 256).length).toBe(256)
  })

  it('computes cosine similarity, matrix utilities, BatchNorm2d, and audio DSP primitives', () => {
    const a = new Float32Array([1, 2, 3, 4])
    expect(cosineSimilarity(a, a)).toBeCloseTo(1, 5)
    expect(argmax(new Float32Array([-1, 5, 2, 3]))).toBe(1)
    expect(Array.from(transpose2D(a, 2, 2))).toEqual([1, 3, 2, 4])
    expect(Array.from(matvec(2, 2, a, new Float32Array([1, 2])))).toEqual([5, 11])

    const bn = batchNorm2dInplace(new Float32Array([1, 3, 5, 7]), 1, 4, new Float32Array([4]), new Float32Array([4]), new Float32Array([2]), new Float32Array([0]), 0)
    expect(bn[0]!).toBeCloseTo(-3, 5)

    expect(spectralFlatness(new Float32Array([1, 1, 1, 1]))).toBeGreaterThan(0.99)
    const sig = new Float32Array([0.2, -0.5, 0.8, 0.1])
    preEmphasisInplace(sig, 0.97)
    deEmphasisInplace(sig, 0.97)
    expect(sig[2]!).toBeCloseTo(0.8, 4)

    const audio = new Float32Array([0.5, -0.5, 0.5, -0.5])
    expect(rmsEnergy(audio)).toBeCloseTo(0.5, 5)
    expect(zeroCrossingRate(audio)).toBeCloseTo(1, 5)
    expect(peakNormalizeInplace(audio, 1.0)).toBeCloseTo(0.5, 5)
    expect(audio[0]!).toBeCloseTo(1, 5)

    const ga = geluApproxInplace(new Float32Array([0, 1]))
    expect(ga[1]!).toBeCloseTo(0.8412, 3)

    const fade = fadeInOutInplace(new Float32Array([1, 1, 1, 1, 1, 1]), 2, 2)
    expect(fade[0]!).toBeCloseTo(0, 5)
    expect(fade[3]!).toBeCloseTo(1, 5)
    expect(fade[5]!).toBeCloseTo(0, 5)

    const spec = new Float32Array(33)
    spec[4] = 1
    expect(spectralCentroid(spec, 16000, 64)).toBeCloseTo(1000, 2)

    expect(softmaxEntropy(new Float32Array([0, 0, 0, 0]))).toBeCloseTo(Math.log(4), 5)
    const bce = bceWithLogitsLossAndGrad(new Float32Array([0, 0]), new Float32Array([1, 0]))
    expect(bce.loss).toBeCloseTo(Math.log(2), 5)
    expect(conv2dOutDim(28, 3, 2, 1, 1)).toBe(14)

    const dc = new Float32Array([3, 5, 3, 5])
    expect(dcOffsetRemoveInplace(dc)).toBeCloseTo(4, 5)
    expect(dc[0]!).toBeCloseTo(-1, 5)

    const cm = causalMaskInplace(new Float32Array([1, 1, 1, 1]), 2, 2, 0)
    expect(cm[1]!).toBe(-Infinity)
    expect(cm[3]!).toBe(1)

    expect(gradNorm(new Float32Array([3, 4]))).toBeCloseTo(5, 5)
    const fl = focalLossAndGrad(new Float32Array([0, 0]), new Float32Array([1, 0]), -1, 0)
    expect(fl.loss).toBeCloseTo(bce.loss, 5)
    expect(alibiSlopes(4)[0]!).toBeCloseTo(0.25, 5)

    expect(hardSwishInplace(new Float32Array([-3, 0, 3]))[2]!).toBeCloseTo(3, 5)
    expect(eluInplace(new Float32Array([-1, 2]), 1)[1]!).toBeCloseTo(2, 5)
    expect(applyGainDbInplace(new Float32Array([1, -0.5]), 6.0206)[0]!).toBeCloseTo(2, 1)
    const ry = rmsNormResidualInplace(new Float32Array([2, 2, 0, 0]), new Float32Array([1, 2, 0, 0]), new Float32Array([1, 1, 1, 1]), 1, 4, 1e-6)
    expect(ry[0]!).toBeCloseTo(1.2, 4)
    const lsce = labelSmoothedCrossEntropy(new Float32Array([0, 0, 0, 0]), 1, 0.1)
    expect(lsce.loss).toBeCloseTo(Math.log(4), 5)

    expect(l2NormalizeRowsInplace(new Float32Array([3, 4]), 1, 2)[0]!).toBeCloseTo(0.6, 5)
    expect(emaUpdateInplace(new Float32Array([1, 2]), new Float32Array([5, 6]), 0.75)[0]!).toBeCloseTo(2, 5)
    expect(boxIou(0, 0, 10, 10, 1, 1, 11, 11)).toBeCloseTo(81 / 119, 3)
    const chw = rgbU8ToChwF32(new Uint8Array([255, 0, 0]), 1, 1, new Float32Array([0.5, 0.5, 0.5]), new Float32Array([0.5, 0.5, 0.5]))
    expect(chw[0]!).toBeCloseTo(1, 3)
    expect(Array.from(ctcGreedyDecode(new Float32Array([-5, -0.1, -5, -5, -0.1, -5, -0.1, -5, -5, -5, -0.1, -5]), 4, 3, 0))).toEqual([1, 1])
  })
})
