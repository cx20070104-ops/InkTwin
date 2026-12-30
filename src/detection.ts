import { ctx, limit, type Progress, type Box, type DiagramText } from './core.ts'
import { evaluate, readLine } from './inference.ts'
import type { Line } from './vision.ts'

// The detector emits a dense probability map whose text contours are shrunk.
// Grow each component by an area/perimeter margin, then map it to the source.
export function components(map: Float32Array, w: number, h: number) {
  const visited = new Uint8Array(w * h),
    stack = new Int32Array(w * h)
  const found: Box[] = []
  for (let i = 0; i < map.length; i++) {
    if (visited[i] || map[i] < 0.3) continue
    let left = w,
      right = 0,
      top = h,
      bottom = 0,
      size = 1,
      count = 0,
      score = 0
    stack[0] = i
    visited[i] = 1
    while (size) {
      const j = stack[--size],
        x = j % w,
        y = Math.floor(j / w)
      left = Math.min(left, x)
      right = Math.max(right, x)
      top = Math.min(top, y)
      bottom = Math.max(bottom, y)
      score += map[j]
      count++
      for (let py = Math.max(0, y - 1); py <= Math.min(h - 1, y + 1); py++)
        for (let px = Math.max(0, x - 1); px <= Math.min(w - 1, x + 1); px++) {
          const k = py * w + px
          if (!visited[k] && map[k] >= 0.3) {
            visited[k] = 1
            stack[size++] = k
          }
        }
    }
    const bw = right - left + 1,
      bh = bottom - top + 1
    if (count < 18 || bw < 4 || bh < 4 || score / count < 0.57 || bh > bw * 3) continue
    const pad = (bw * bh * 0.77) / (bw + bh)
    const x = Math.max(0, Math.floor(left - pad)),
      y = Math.max(0, Math.floor(top - pad))
    found.push({
      x,
      y,
      w: Math.min(w, Math.ceil(right + 1 + pad)) - x,
      h: Math.min(h, Math.ceil(bottom + 1 + pad)) - y,
    })
  }
  return found.sort((a, b) => (Math.abs(a.y - b.y) < Math.min(a.h, b.h) * 0.4 ? a.x - b.x : a.y - b.y))
}
export async function detect(src: HTMLCanvasElement): Promise<Line[]> {
  const k = Math.min(2, 960 / Math.max(src.width, src.height))
  const w = limit(Math.round((src.width * k) / 32) * 32, 32, 960),
    h = limit(Math.round((src.height * k) / 32) * 32, 32, 960)
  const g = ctx(w, h, true)
  g.drawImage(src, 0, 0, w, h)
  const rgb = g.getImageData(0, 0, w, h).data
  const n = w * h,
    input = new Float32Array(n * 3)
  for (let c = 0; c < 3; c++)
    for (let j = 0; j < n; j++)
      input[c * n + j] = (rgb[4 * j + 2 - c] / 255 - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c]
  const probs = await evaluate('det', input, [1, 3, h, w])
  return components(probs, w, h).map((r) => {
    const x = Math.floor((r.x * src.width) / w),
      y = Math.floor((r.y * src.height) / h)
    return {
      x,
      y,
      w: Math.min(src.width - x, Math.ceil((r.w * src.width) / w)),
      h: Math.min(src.height - y, Math.ceil((r.h * src.height) / h)),
      active: true,
      text: '',
    }
  })
}
export async function labelImage(src: HTMLCanvasElement, progress: Progress, signal: AbortSignal) {
  progress('正在定位图中文字…')
  const regions = (await detect(src)).slice(0, 32)
  const labels: DiagramText[] = []
  for (const [i, r] of regions.entries()) {
    if (signal.aborted) throw Error('已取消')
    progress('正在识别标注 ' + (i + 1) + ' / ' + regions.length)
    const value = await readLine(src, r)
    labels.push({
      x: r.x,
      y: r.y,
      w: r.w,
      h: r.h,
      text: value.text,
      enabled: value.confidence > 0.72 && !!value.text,
    })
  }
  return labels
}
