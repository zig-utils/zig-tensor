import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'bun:test'
import {
  capabilities,
  cosineSimilarity,
  deEmphasisInplace,
  dequantizeRow,
  detectFormat,
  geluInplace,
  layerNorm,
  leakyReluInplace,
  logSoftmaxInplace,
  preEmphasisInplace,
  quantizeRow,
  QuantType,
  rmsNorm,
  sgemm,
  sgemmEx,
  siluInplace,
  softmaxInplace,
  spectralFlatness,
  vecDot,
  version,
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

  it('detects GGUF and unknown headers', () => {
    expect(detectFormat(new Uint8Array([0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0]))).toBe('gguf')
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
  })

  it('computes cosine similarity and audio DSP primitives', () => {
    const a = new Float32Array([1, 2, 3, 4])
    expect(cosineSimilarity(a, a)).toBeCloseTo(1, 5)
    expect(spectralFlatness(new Float32Array([1, 1, 1, 1]))).toBeGreaterThan(0.99)
    const sig = new Float32Array([0.2, -0.5, 0.8, 0.1])
    preEmphasisInplace(sig, 0.97)
    deEmphasisInplace(sig, 0.97)
    expect(sig[2]!).toBeCloseTo(0.8, 4)
  })
})
