// Tanh layers exported as contiguous little-endian float32 weights and biases.
export type Layer = { weight: Float32Array; bias: Float32Array }
export function unpack(data: ArrayBuffer, sizes: number[][]): Layer[] {
  const expected = sizes.reduce((n, [a, b]) => n + (a + 1) * b, 0)
  if (data.byteLength !== expected * 4) throw Error('字迹迁移模型文件不完整，请重新加载。')
  const raw = new Float32Array(data)
  if (!raw.every(Number.isFinite)) throw Error('字迹迁移模型数据异常，请重新加载。')
  let k = 0
  const take = (n: number) => raw.subarray(k, (k += n))
  return sizes.map(([a, b]) => ({ weight: take(a * b), bias: take(b) }))
}
export function loader(file: string, init: (data: ArrayBuffer) => void, timeoutMs?: number) {
  let pending: Promise<void> | undefined
  return () =>
    (pending ??= fetch(
      file,
      timeoutMs && AbortSignal.timeout ? { signal: AbortSignal.timeout(timeoutMs) } : undefined,
    )
      .then(async (r) => {
        if (!r.ok) throw Error('字迹迁移模型下载失败，请检查网络后重试。')
        init(await r.arrayBuffer())
      })
      .catch((error) => {
        pending = undefined
        throw error
      }))
}
let network: Layer[] = []
export function initTransfer(data: ArrayBuffer) {
  network = unpack(data, [
    [360, 96],
    [96, 48],
    [192, 128],
    [128, 96],
    [96, 72],
  ])
}
export const loadTransfer = loader('./transfer-v1.bin', initTransfer)
export function dense({ weight, bias }: Layer, input: number[]) {
  const out = new Array<number>(bias.length)
  let offset = 0
  for (let j = 0; j < bias.length; j++) {
    let v = bias[j]
    for (let x = 0; x < input.length; x++) v += weight[offset++] * input[x]
    out[j] = Math.tanh(v)
  }
  return out
}
export function project(image: Float32Array) {
  const out = Array<number>(144).fill(0)
  for (let i = 0; i < 48; i++)
    for (let j = 0; j < 48; j++) out[(i >> 2) * 12 + (j >> 2)] += image[i * 48 + j] / 16
  return out.map((x) => (x - 0.12) * 3)
}
export function poolPairs(
  layers: Layer[],
  sources: Float32Array[],
  targets: Float32Array[],
  fields: number[][],
  weights: number[],
) {
  const code = Array<number>(layers[1].bias.length).fill(0)
  const total = weights.reduce((a, b) => a + b, 0)
  for (let i = 0; i < sources.length; i++) {
    const a = project(sources[i]),
      b = project(targets[i])
    const input = a.concat(
      b.map((x, j) => x - a[j]),
      fields[i].map((v) => v * 0.45),
    )
    const estimate = dense(layers[1], dense(layers[0], input))
    for (let k = 0; k < code.length; k++) code[k] += (estimate[k] * weights[i]) / total
  }
  return code
}
export function encodeWriter(
  sources: Float32Array[],
  targets: Float32Array[],
  fields: number[][],
  weights: number[],
) {
  return poolPairs(network, sources, targets, fields, weights)
}
export function decodeWriter(query: Float32Array, code: number[]) {
  const vector = project(query).concat(code)
  return dense(network[4], dense(network[3], dense(network[2], vector))).map((v) => v * 4)
}
