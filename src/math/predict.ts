// Maps 16 observed digits and variables to a bounded pen for each missing glyph.
// The base coverage tables travel with the network, independent of Canvas engines.
import { dense, unpack, loader, type Layer } from '../transfer.ts'

export const alphabet = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
const layers = [
  [294, 48],
  [48, 32],
  [32, 32],
  [176, 64],
  [64, 48],
  [48, 7],
]
const base = [0.056, 0.107, 1, -0.02, 1, 0, 0]
const span = [0.043, 0.29, 0.32, 0.14, 0.145, 0.053, 0.053]
let weights: Layer[] = []
let coverage: number[][] = []
export function initSymbols(buffer: ArrayBuffer) {
  const bytes = 4 * (31575 + alphabet.length * 144)
  if (buffer.byteLength !== bytes) throw Error('公式笔形模型不完整。')
  const table = new Float32Array(buffer, 31575 * 4)
  if (!table.every((v) => v >= 0 && v <= 1)) throw Error('公式笔形模板损坏。')
  for (let start = 0; start < table.length; start += 144)
    if (!table.subarray(start, start + 144).some((v) => v > 0)) throw Error('公式笔形模板为空。')
  weights = unpack(buffer.slice(0, 31575 * 4), layers)
  coverage = Array.from(alphabet, (_, i) => Array.from(table.subarray(i * 144, (i + 1) * 144)))
}
export const loadSymbols = loader('./math-pen-v1.bin', initSymbols, 12000)

function moments(grid: number[]) {
  let mass = 0,
    x = 0,
    y = 0,
    xx = 0,
    yy = 0,
    xy = 0
  for (let i = 0; i < 144; i++) {
    const a = grid[i],
      u = ((i % 12) * 2) / 11 - 1,
      v = (Math.floor(i / 12) * 2) / 11 - 1
    mass += a
    x += u * a
    y += v * a
    xx += u * u * a
    yy += v * v * a
    xy += u * v * a
  }
  const s = Math.max(1, mass)
  return [mass / 16, x / s, y / s, xx / s, yy / s, xy / s]
}
function observations(ref: Float32Array) {
  const a = Array<number>(144).fill(0)
  if (ref.length !== 2304) throw Error('公式参考字尺寸有误。')
  for (let y = 0; y < 48; y++)
    for (let x = 0; x < 48; x++) a[(y >> 2) * 12 + (x >> 2)] += ref[y * 48 + x] / 16
  return a
}

export function representatives<T>(input: T[]) {
  if (input.length < 16) return []
  return Array.from({ length: 16 }, (_, i) => input[Math.floor(((i + 0.5) * input.length) / 16)])
}

export function predictSymbols(support: { char: string; alpha: Float32Array }[]) {
  if (!weights.length || support.length !== 16 || new Set(support.map((s) => s.char)).size !== 16)
    throw Error('需要 16 种不同的数字或字母。')
  const z = Array<number>(32).fill(0)
  for (const { char, alpha } of support) {
    const ref = observations(alpha),
      src = coverage[alphabet.indexOf(char)]
    if (char.length !== 1 || !src || !ref.every((v) => v >= 0 && v <= 1) || !ref.some((v) => v > 0))
      throw Error('公式参考字无效。')
    const m = moments(src)
    const feat = src
      .map((v) => 2 * v)
      .concat(
        ref.map((v, i) => (v - src[i]) * 2.5),
        moments(ref).map((v, i) => (v - m[i]) * 4),
      )
    const obs = dense(weights[1], dense(weights[0], feat))
    for (let j = 0; j < 32; j++) z[j] += obs[j] / 16
  }
  const style = dense(weights[2], z)
  const result: Record<string, number[]> = {}
  for (let i = 0; i < alphabet.length; i++) {
    const input = style.concat(coverage[i].map((v) => (v - 0.1) * 2))
    const raw = dense(weights[5], dense(weights[4], dense(weights[3], input)))
    const params = raw.map((v, j) => base[j] + span[j] * v)
    params[0] = Math.max(0.026, Math.min(0.099, params[0]))
    result[alphabet[i]] = params
  }
  return result
}
