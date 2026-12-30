// The 48-d style comes from either a distilled local encoder or native MLX.
// Both use exactly the same spatial decoder. See ml/qwen/network.py.
import { limit, type Base, type InkStyle, type TuneReport } from './core.ts'
import { dense, unpack, loader, poolPairs, project, loadTransfer, type Layer } from './transfer.ts'
let net: Layer[] = []
export function initRefine(data: ArrayBuffer) {
  net = unpack(data, [
    [360, 96],
    [96, 64],
    [117, 96],
    [96, 48],
    [245, 160],
    [160, 112],
    [112, 73],
    [101, 24],
    [46, 40],
    [40, 2],
  ])
}
export const loadRefine = loader('./refine-v1.bin', initRefine)
export function loadProfileModels(style: InkStyle) {
  return Promise.all([style.code && loadTransfer(), style.refinement && loadRefine()])
}
export function hasLocalQwen() {
  return (
    location.hostname === '127.0.0.1' &&
    !!document.querySelector('meta[name="inktwin-qwen"][content="native"]')
  )
}
function rasterBytes(samples: Float32Array[], header = 0) {
  const payload = new Uint8Array(header + samples.length * 48 * 48)
  samples.forEach((sample, i) => {
    if (sample.length !== 48 * 48) throw Error('参考字尺寸有误。')
    payload.set(
      Uint8Array.from(sample, (x) => Math.round(limit(x, 0, 1) * 255)),
      header + i * 48 * 48,
    )
  })
  return payload
}
async function localRequest(
  path: 'style' | 'tune',
  payload: Uint8Array<ArrayBuffer>,
  signal?: AbortSignal,
) {
  if (!hasLocalQwen()) throw Error('请从本机 Qwen 启动器打开。')
  const response = await fetch('/qwen/' + path, {
    method: 'POST',
    body: payload,
    signal,
    redirect: 'error',
    mode: 'same-origin',
    credentials: 'omit',
    cache: 'no-store',
    headers: { 'Content-Type': 'application/octet-stream' },
  })
  if (!response.ok) throw Error('本机 Qwen 处理失败。请检查启动窗口，或改用浏览器增强。')
  return response.json()
}
function checkedVector(vector: unknown): number[] {
  if (
    !Array.isArray(vector) ||
    vector.length !== 48 ||
    !vector.every((v) => Number.isFinite(v) && Math.abs(v) <= 1.00001)
  )
    throw Error('本机风格向量无效，请重试。')
  return vector
}
export async function nativeStyle(samples: Float32Array[], signal?: AbortSignal) {
  if (samples.length !== 16) throw Error('本机推断需要 16 个不同的参考字。')
  return checkedVector(await localRequest('style', rasterBytes(samples), signal))
}
const families = ['j2', 'j8', 'yo', 'xiao']
export function tuneSplit(count: number) {
  if (!Number.isInteger(count) || count < 32) throw Error('个人微调需要 32 个不同的汉字。')
  const validation = Math.min(12, Math.floor((count - 16) / 4))
  return { train: Math.min(32, count - 16 - 2 * validation), validation, audit: validation }
}
export async function nativeTune(
  samples: Float32Array[],
  profile: InkStyle,
  train: number,
  validation: number,
  signal?: AbortSignal,
) {
  if (samples.length !== 16 + 2 * (train + validation) || profile.code?.length !== 48)
    throw Error('个人微调的样本数量不正确。')
  const payload = rasterBytes(samples, 200)
  payload.set([1, families.indexOf(profile.base), train, validation])
  const view = new DataView(payload.buffer)
  ;[profile.weight, ...profile.code].forEach((x, i) => view.setFloat32(4 + i * 4, x, true))
  const result: TuneReport & { initial: number[]; vector: number[] } = await localRequest(
    'tune',
    payload,
    signal,
  )
  const { initial, vector, ...tuning } = result
  if (
    tuning.train !== train ||
    tuning.validation !== validation ||
    !Number.isFinite(tuning.baseline?.density) ||
    !Number.isInteger(tuning.selected) ||
    !Array.isArray(tuning.history) ||
    !tuning.history.length ||
    tuning.history.length > 6 ||
    tuning.selected < 0 ||
    tuning.selected > tuning.history.length ||
    !tuning.history.every(
      (s, i) =>
        s.round === i + 1 &&
        Number.isFinite(s.density) &&
        Number.isFinite(s.score) &&
        typeof s.accepted === 'boolean',
    )
  )
    throw Error('本机微调记录不完整。')
  return { initial: checkedVector(initial), vector: checkedVector(vector), tuning }
}
function condition(code: number[], base: Base, weight: number) {
  return code.concat(
    families.map((k) => Number(k === base)),
    weight,
  )
}
export function distill(
  sources: Float32Array[],
  targets: Float32Array[],
  fields: number[][],
  confidence: number[],
  code: number[],
  base: Base,
  weight: number,
) {
  const pooled = poolPairs(net, sources, targets, fields, confidence)
  return dense(net[3], dense(net[2], pooled.concat(condition(code, base, weight))))
}
export function bilinear(data: ArrayLike<number>, stride: number, x: number, y: number, offset = 0) {
  const ix = Math.floor(x),
    iy = Math.floor(y),
    i = iy * stride + ix + offset
  const u = x - ix,
    v = y - iy
  return (
    (1 - v) * ((1 - u) * data[i] + u * data[i + 1]) +
    v * ((1 - u) * data[i + stride] + u * data[i + stride + 1])
  )
}
function calibratedPen(query: Float32Array, field: number[], weight: number) {
  // Estimate the change in area caused by the warp before adjusting pen width.
  const warped = new Float32Array(48 * 48)
  const padded = new Float32Array(50 * 50)
  for (let y = 0; y < 48; y++) padded.set(query.subarray(y * 48, (y + 1) * 48), 51 + y * 50)
  let original = 0,
    transformed = 0
  for (let j = 0; j < 48; j++)
    for (let i = 0; i < 48; i++) {
      const k = j * 48 + i,
        u = (i * 5) / 47,
        v = (j * 5) / 47
      original += query[k]
      const sx = i + bilinear(field, 6, Math.min(u, 4.999999), Math.min(v, 4.999999)),
        sy = j + bilinear(field, 6, Math.min(u, 4.999999), Math.min(v, 4.999999), 36)
      if (sx <= -1 || sx >= 48 || sy <= -1 || sy >= 48) continue
      warped[k] = bilinear(padded, 50, sx + 1, sy + 1)
      transformed += warped[k]
    }
  const gap = original * Math.exp(weight / 1.2) - transformed
  const op = gap >= 0 ? Math.max : Math.min
  let slope = 0
  for (let y = 0; y < 48; y++)
    for (let x = 0; x < 48; x++) {
      const k = y * 48 + x
      const v = warped[k]
      slope += Math.abs(
        op(
          v,
          x ? warped[k - 1] : v,
          x < 47 ? warped[k + 1] : v,
          y ? warped[k - 48] : v,
          y < 47 ? warped[k + 48] : v,
        ) - v,
      )
    }
  return limit(gap / Math.max(1, (slope * 48) / 112), -0.65, 0.9)
}
export function refine(
  query: Float32Array,
  prior: number[],
  code: number[],
  vector: number[],
  base: Base,
  weight: number,
) {
  const x = project(query),
    style = vector.concat(condition(code, base, weight))
  const coarse = dense(net[6], dense(net[5], dense(net[4], x.concat(style))))
  const local = dense(net[7], style),
    field = Array<number>(72)
  for (let j = 0; j < 6; j++)
    for (let i = 0; i < 6; i++) {
      const k = j * 6 + i,
        patch: number[] = []
      for (let y = 2 * j - 1; y <= 2 * j + 2; y++)
        for (let u = 2 * i - 1; u <= 2 * i + 2; u++)
          patch.push(y >= 0 && y < 12 && u >= 0 && u < 12 ? x[y * 12 + u] : 0)
      const f = patch.concat(local, [
        i * 0.4 - 1,
        j * 0.4 - 1,
        prior[k] * 0.35,
        prior[k + 36] * 0.35,
        coarse[k],
        coarse[k + 36],
      ])
      const d = dense(net[9], dense(net[8], f))
      for (let c = 0; c < 2; c++) {
        const p = k + 36 * c
        field[p] = limit(prior[p] + coarse[p] * 2.5 + d[c] * 1.35, -5, 5)
      }
    }
  const pen = limit(calibratedPen(query, field, weight) + coarse[72] * 0.14, -0.72, 0.98)
  return { field, pen }
}
