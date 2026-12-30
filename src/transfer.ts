// A small feed-forward model learned on character-disjoint support and query sets.
// All five layers use tanh. Weights and biases follow ml/transfer.py parameter order.
type Layer = { weight: Float32Array; bias: Float32Array }
let network: Layer[] = []
let pending: Promise<void> | undefined
export function initTransfer(data: ArrayBuffer) {
  const raw = new Float32Array(data)
  if (raw.length !== 83384) throw Error('字迹迁移模型文件不完整，请重新加载。')
  let k = 0
  const take = (n: number) => raw.subarray(k, (k += n))
  network = [
    [360, 96],
    [96, 48],
    [192, 128],
    [128, 96],
    [96, 72],
  ].map(([a, b]) => ({ weight: take(a * b), bias: take(b) }))
}
export async function loadTransfer() {
  if (network.length) return
  if (!pending)
    pending = fetch('./transfer-v1.bin')
      .then(async (r) => {
        if (!r.ok) throw Error('字迹迁移模型下载失败，请检查网络后重试。')
        initTransfer(await r.arrayBuffer())
      })
      .finally(() => {
        pending = undefined
      })
  return pending
}
function layer(i: number, input: number[]) {
  const { weight, bias } = network[i]
  const out = new Array<number>(bias.length)
  let offset = 0
  for (let j = 0; j < bias.length; j++) {
    let v = bias[j]
    for (let x = 0; x < input.length; x++) v += weight[offset++] * input[x]
    out[j] = Math.tanh(v)
  }
  return out
}
function project(image: Float32Array) {
  const out = Array<number>(144).fill(0)
  for (let i = 0; i < 48; i++)
    for (let j = 0; j < 48; j++) out[(i >> 2) * 12 + (j >> 2)] += image[i * 48 + j] / 16
  return out.map((x) => (x - 0.12) * 3)
}
export function encodeWriter(
  sources: Float32Array[],
  targets: Float32Array[],
  fields: number[][],
  weights: number[],
) {
  const code = Array<number>(48).fill(0)
  const total = weights.reduce((a, b) => a + b, 0)
  for (let i = 0; i < sources.length; i++) {
    const a = project(sources[i]),
      b = project(targets[i])
    const input = a.concat(
      b.map((x, j) => x - a[j]),
      fields[i].map((v) => v * 0.45),
    )
    const estimate = layer(1, layer(0, input))
    for (let k = 0; k < code.length; k++) code[k] += (estimate[k] * weights[i]) / total
  }
  return code
}
export function decodeWriter(query: Float32Array, code: number[]) {
  const vector = project(query).concat(code)
  return layer(4, layer(3, layer(2, vector))).map((v) => v * 4)
}
