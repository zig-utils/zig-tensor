import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'bun:test'
import { capabilities, detectFormat, sgemm, version } from './index'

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

  it('computes SGEMM accurately', () => {
    const out = sgemm(2, 2, 2, new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8]))
    expect(Array.from(out)).toEqual([19, 22, 43, 50])
  })
})
