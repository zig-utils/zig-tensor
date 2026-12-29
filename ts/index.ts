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
export type ModelFormat = 'unknown' | 'safetensors' | 'gguf' | 'ggml'

export class TensorError extends Error {
  constructor(public readonly status: number) {
    super(`zig-tensor call failed with status ${status}`)
  }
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
  const rc = lib.symbols.zt_capabilities_v1(ptr(new Uint8Array(buf)))
  if (rc !== Status.ok) throw new TensorError(rc)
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
  return (['unknown', 'safetensors', 'gguf', 'ggml'] as const)[code] ?? 'unknown'
}

export function sgemm(m: number, n: number, k: number, a: Float32Array, b: Float32Array, c = new Float32Array(m * n), alpha = 1, beta = 0): Float32Array {
  if (a.length < m * k || b.length < k * n || c.length < m * n) throw new TensorError(Status.invalidArgument)
  const rc = lib.symbols.zt_sgemm_v1(m, n, k, alpha, ptr(a), ptr(b), beta, ptr(c))
  if (rc !== Status.ok) throw new TensorError(rc)
  return c
}
