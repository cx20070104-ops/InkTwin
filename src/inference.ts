import { ctx, limit, mean, type Progress } from './core.ts'
import { decodeGreedy } from './proof.ts'
import type { Scan, Line } from './vision.ts'
export type Job = 'det' | 'ocr' | 'dino' | 'flow' | 'formula' | 'tiles'
let worker: Worker | undefined
type Pending = { resolve: (v: Float32Array) => void; reject: (e: Error) => void; timer: number }
const queue = new Map<number, Pending>()
let uid = 0
export function stopInference() {
  worker?.terminate()
  worker = undefined
  for (const item of queue.values()) {
    clearTimeout(item.timer)
    item.reject(Error('已停止模型计算。'))
  }
  queue.clear()
}
export async function evaluate(name: Job, data: Float32Array, dims: number[]) {
  if (!worker) {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data: { id, output, error } }) => {
      const p = queue.get(id)
      if (!p) return
      queue.delete(id)
      clearTimeout(p.timer)
      error ? p.reject(Error(error)) : p.resolve(output)
    }
    worker.onerror = () => stopInference()
  }
  const id = ++uid
  return new Promise<Float32Array>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      queue.delete(id)
      reject(Error('模型加载超时，请检查网络后重试。'))
      stopInference()
    }, 180000)
    queue.set(id, { resolve, reject, timer })
    worker!.postMessage({ id, name, data, dims }, [data.buffer])
  })
}
let dictionary: string[] | undefined
export async function readLine(src: HTMLCanvasElement, box: Line) {
  const height = 48,
    hPad = 4,
    vPad = 3,
    factor = (height - 2 * vPad) / box.h
  const width = limit(Math.round(box.w * factor), 8, 2032)
  const stride = Math.max(96, Math.ceil((width + 2 * hPad) / 8) * 8)
  const g = ctx(stride, height, true)
  g.drawImage(src, box.x, box.y, box.w, box.h, hPad, vPad, width, height - 2 * vPad)
  const pixels = g.getImageData(0, 0, stride, height).data
  const n = stride * height,
    arr = new Float32Array(n * 3)
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) arr[c * n + i] = pixels[4 * i + 2 - c] / 127.5 - 1
  const [result, dict] = await Promise.all([
    evaluate('ocr', arr, [1, 3, height, stride]),
    dictionary ?? fetch('./assets/dict.json').then((r) => r.json() as Promise<string[]>),
  ])
  dictionary = dict
  const count = dict.length,
    frames = result.length / count
  let last = -1,
    text = ''
  const centers: number[] = [],
    scores: number[] = []
  for (let t = 0; t < frames; t++) {
    const off = t * count
    let best = 0
    for (let c = 1; c < count; c++) if (result[off + c] > result[off + best]) best = c
    if (best > 0 && best !== last) {
      text += dict[best]
      if (dict[best].trim()) {
        centers.push(limit(((((t + 0.5) / frames) * stride - hPad) * box.w) / width, 0, box.w))
        scores.push(result[off + best])
      }
    }
    last = best
  }
  return { text: text.trim(), centers, confidence: mean(scores), original: text.trim() }
}
export async function recognize(scan: Scan, report: Progress, maxLines = 50, signal?: AbortSignal) {
  const lines = scan.lines.slice(0, maxLines)
  for (const [i, line] of lines.entries()) {
    if (signal?.aborted) throw Error('识别已取消。')
    report('正在识别第 ' + (i + 1) + ' / ' + lines.length + ' 行')
    const result = await readLine(scan.ink, line)
    if (signal?.aborted) throw Error('识别已取消。')
    Object.assign(line, result)
  }
  return lines.map((l) => l.text).join('\n')
}

// Compare isolated glyphs at two scales. The model sees ink, never the text
// label that the caller will later compare with its predictions.
export async function inspectLetters(images: HTMLCanvasElement[], signal?: AbortSignal) {
  if (images.length < 1 || images.length > 12) throw Error('请分批检查字形。')
  const size = 48,
    area = size * size,
    count = images.length * 2
  const data = new Float32Array(count * 3 * area)
  const g = ctx(size, size)
  g.imageSmoothingQuality = 'high'
  images.forEach((image, i) => {
    for (const [j, side] of [size, 42].entries()) {
      g.clearRect(0, 0, size, size)
      g.drawImage(image, (size - side) / 2, (size - side) / 2, side, side)
      const a = g.getImageData(0, 0, size, size).data
      const start = (i * 2 + j) * 3 * area
      for (let p = 0; p < area; p++) {
        const v = 1 - a[p * 4 + 3] / 127.5
        data[start + p] = data[start + area + p] = data[start + 2 * area + p] = v
      }
    }
  })
  signal?.throwIfAborted()
  const [result, words] = await Promise.all([
    evaluate('tiles', data, [count, 3, size, size]),
    dictionary ?? fetch('./assets/dict.json').then((r) => r.json() as Promise<string[]>),
  ])
  signal?.throwIfAborted()
  dictionary = words
  const stride = result.length / count
  if (stride % 2 || !stride) throw Error('模型返回的字形数量不一致。')
  return images.map((_, i) =>
    [0, 1].map((j) => {
      const start = (i * 2 + j) * stride
      return decodeGreedy(result.subarray(start, start + stride), words)
    }),
  )
}
export const inDictionary = (c: string) => dictionary?.includes(c) ?? true
