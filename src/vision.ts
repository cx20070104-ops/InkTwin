import { ctx, crop, limit, median, chars, random, type Box } from './core.ts'
import { symbolSet } from './math/symbols.ts'
export type Line = Box & {
  text: string
  confidence?: number
  centers?: number[]
  cuts?: number[]
  original?: string
  active: boolean
}
export type Scan = { ink: HTMLCanvasElement; lines: Line[]; mask: Uint8Array }
export type Glyph = {
  char: string
  bitmap: HTMLCanvasElement
  trace?: import('./joins.ts').Strokes
  position?: import('./hand-spacing.ts').Position
}
export function bounds(mask: Uint8Array, w: number, box: Box): Box | null {
  let minX = w,
    minY = mask.length,
    maxX = -1,
    maxY = -1
  for (let y = box.y; y < box.y + box.h; y++)
    for (let x = box.x; x < box.x + box.w; x++) {
      if (mask[y * w + x] < 50) continue
      minX = Math.min(minX, x)
      maxX = Math.max(maxX, x)
      minY = Math.min(minY, y)
      maxY = Math.max(maxY, y)
    }
  return maxX < 0 ? null : { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 }
}

// Local background normalization with an integral image handles shadows on paper.
// Estimate the paper intensity in windows much wider than a pen stroke.
export function isolate(src: HTMLCanvasElement, threshold = 24, destripe = true) {
  const { width: w, height: h } = src
  const rgb = src.getContext('2d')!.getImageData(0, 0, w, h).data
  const lum = new Uint8Array(w * h),
    sat = new Float64Array((w + 1) * (h + 1))
  for (let y = 0; y < h; y++) {
    let sum = 0
    for (let x = 0; x < w; x++) {
      const i = y * w + x,
        j = 4 * i
      const c = rgb[j] * 0.31 + rgb[j + 1] * 0.52 + rgb[j + 2] * 0.17
      lum[i] = Math.round(c)
      sat[(y + 1) * (w + 1) + x + 1] = sat[y * (w + 1) + x + 1] + (sum += lum[i])
    }
  }
  const mask = new Uint8Array(w * h)
  const radius = limit(Math.round(Math.min(w, h) * 0.05), 16, 90)
  for (let y = 0; y < h; y++) {
    const t = Math.max(0, y - radius),
      b = Math.min(h, y + radius + 1)
    for (let x = 0; x < w; x++) {
      const i = y * w + x,
        l = Math.max(0, x - radius),
        r = Math.min(w, x + radius + 1)
      const local =
        (sat[b * (w + 1) + r] + sat[t * (w + 1) + l] - sat[t * (w + 1) + r] - sat[b * (w + 1) + l]) /
        ((r - l) * (b - t))
      const contrast = Math.max(local - lum[i], (local > 120 ? 160 : 100) - lum[i])
      mask[i] = limit(Math.round((contrast - threshold) * 5.6), 0, 255)
    }
  }
  if (destripe) {
    for (const horizontal of [true, false]) {
      const n = horizontal ? h : w,
        m = horizontal ? w : h
      for (let a = 0; a < n; a++) {
        const offset = horizontal ? a * w : a,
          step = horizontal ? 1 : w
        let streak = 0
        for (let k = 0; k <= m; k++) {
          if (k < m && mask[offset + k * step] > 32) streak++
          else {
            if (streak > Math.max(m * 0.65, 35) && n > 30) {
              for (let z = k - streak; z < k; z++) mask[offset + z * step] = 0
            }
            streak = 0
          }
        }
      }
    }
    // Remove isolated dust, preserving adjacent dots.
    const prev = mask.slice()
    for (let i = w + 1; i < mask.length - w - 1; i++) {
      if (
        prev[i] &&
        prev[i - 1] +
          prev[i + 1] +
          prev[i - w] +
          prev[i + w] +
          prev[i - w - 1] +
          prev[i + w + 1] +
          prev[i + w - 1] +
          prev[i - w + 1] <
          80
      )
        mask[i] = 0
    }
  }
  const g = ctx(w, h),
    im = g.createImageData(w, h)
  for (let i = 0; i < w * h; i++) im.data[4 * i + 3] = mask[i]
  g.putImageData(im, 0, 0)
  return { ink: g.canvas, mask }
}
export function scan(src: HTMLCanvasElement, threshold = 24): Scan {
  const { ink, mask } = isolate(src, threshold)
  const { width: w, height: h } = src
  const counts = new Uint32Array(h)
  for (let i = 0; i < mask.length; i++) if (mask[i] > 64) counts[Math.floor(i / w)]++
  const rows: { y: number; h: number }[] = []
  let start = -1
  const gate = limit(Math.round(Math.max(...counts) * 0.018), 1, 18)
  for (let y = 0; y <= h; y++) {
    if (y < h && counts[y] >= gate) {
      if (start < 0) start = y
    } else if (start >= 0) {
      if (y - start >= 2) rows.push({ y: start, h: y - start })
      start = -1
    }
  }
  const typical = median(rows.map((r) => r.h).filter((h) => h >= 5))
  const groups: typeof rows = []
  for (const r of rows) {
    const prev = groups.at(-1)
    if (prev && r.y - prev.y - prev.h <= Math.max(2, typical * 0.17)) {
      prev.h = r.y + r.h - prev.y
    } else groups.push({ ...r })
  }
  const lines: Line[] = []
  for (const row of groups) {
    if (row.h < Math.max(4, typical * 0.22)) continue
    const box = bounds(mask, w, { x: 0, y: row.y, w, h: row.h })
    if (box && box.w >= 4) lines.push({ ...box, text: '', active: true })
  }
  return { ink, mask, lines }
}
export function evenRows(data: Scan, n: number) {
  const { width: w, height: h } = data.ink
  const rect = bounds(data.mask, w, { x: 0, y: 0, w, h })
  if (!rect) return []
  const lines: Line[] = []
  for (let r = 0; r < n; r++) {
    const y = rect.y + Math.round((rect.h * r) / n)
    const row = bounds(data.mask, w, {
      x: 0,
      y,
      w,
      h: rect.y + Math.round((rect.h * (r + 1)) / n) - y,
    })
    if (row) lines.push({ ...row, text: '', active: true })
  }
  return lines
}

// Find cuts by minimizing crossed ink and deviation from expected character widths.
// CTC center positions are weak priors. Manually transcribed rows work without OCR.
export function partition(profile: number[], letters: string[], centers?: number[]) {
  const width = profile.length,
    n = letters.length
  if (!n || n > width) return []
  const weights = letters.map((c) =>
    /[a-zA-Z0-9]/.test(c) ? 0.63 : /[，。！？、,.!?:：；]/.test(c) ? 0.51 : 1,
  )
  const em = width / weights.reduce((a, b) => a + b, 0)
  let expected = 0
  const edges = [0]
  const peak = Math.max(1, ...profile)
  for (let i = 1; i < n; i++) {
    expected += em * weights[i - 1]
    const guess = centers?.length === n ? (centers[i - 1] + centers[i]) / 2 : expected
    const mid = limit(guess, expected - 0.75 * em, expected + 0.75 * em)
    const left = Math.max(edges[i - 1] + 1, Math.floor(mid - 0.46 * em))
    const right = Math.min(width - n + i, Math.ceil(mid + 0.46 * em))
    let best = Infinity,
      cut = limit(Math.round(mid), edges[i - 1] + 1, width - n + i)
    for (let x = left; x <= right; x++) {
      const cost =
        ((profile[x - 1] + profile[x] + 0.4 * (profile[x + 1] || 0)) / peak) * 3 +
        ((x - mid) / em) ** 2 * 2 +
        ((x - edges[i - 1]) / em - weights[i - 1]) ** 2 * 0.45
      if (cost < best) {
        best = cost
        cut = x
      }
    }
    edges.push(cut)
  }
  edges.push(width)
  return edges
}
export function splitPositions(data: Scan, line: Line) {
  const { mask, ink } = data,
    w = ink.width
  const letters = chars(line.text)
  const counts = Array<number>(line.w).fill(0)
  for (let x = 0; x < line.w; x++)
    for (let y = line.y; y < line.y + line.h; y++) counts[x] += mask[y * w + line.x + x]
  return partition(counts, letters, line.centers)
}
export function extract(data: Scan, line: Line): Glyph[] {
  const { mask, ink } = data,
    w = ink.width
  const letters = chars(line.text)
  const edges = line.cuts?.length === letters.length + 1 ? line.cuts : splitPositions(data, line)
  const result: Glyph[] = []
  const row = {}
  for (let i = 0; i < edges.length - 1; i++) {
    const box = bounds(mask, w, {
      x: line.x + edges[i],
      y: line.y,
      w: edges[i + 1] - edges[i],
      h: line.h,
    })
    if (
      !box ||
      !(/[\p{Script=Han}]/u.test(letters[i]) || symbolSet.includes(letters[i]) || letters[i] === '-')
    )
      continue
    if (box.w < 2 || box.h < 2) continue
    const bitmap = crop(ink, box, Math.min(1, 120 / Math.max(box.w, box.h)))
    result.push({
      char: letters[i] === '-' ? '−' : letters[i],
      bitmap,
      position: { row, index: i, center: box.x + box.w / 2, side: Math.max(box.w, box.h) },
    })
  }
  return result
}

export function sketch(src: HTMLCanvasElement, color: string, weight = 0) {
  const { width: w, height: h } = src
  const { mask } = isolate(src, 14, false)
  const g = ctx(w, h),
    image = g.createImageData(w, h)
  const rgb = parseInt(color.slice(1), 16)
  const rand = random(313)
  const amplitude = limit(Math.max(w, h) * 0.00092, 0.5, 3)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4
      const a = x / amplitude,
        b = y / amplitude
      const sx = x + (Math.sin(b * 0.064 + a * 0.027) + Math.cos(b * 0.16 - a * 0.11) * 0.34) * amplitude
      const sy = y + (Math.cos(a * 0.055 + b * 0.033) + Math.sin(a * 0.18 - b * 0.13) * 0.4) * amplitude
      const lx = Math.floor(sx),
        ly = Math.floor(sy),
        dx = sx - lx,
        dy = sy - ly
      if (lx < 0 || ly < 0 || lx >= w - 1 || ly >= h - 1) continue
      const q = ly * w + lx
      const v =
        (mask[q] * (1 - dx) + mask[q + 1] * dx) * (1 - dy) +
        (mask[q + w] * (1 - dx) + mask[q + w + 1] * dx) * dy
      image.data[i] = rgb >> 16
      image.data[i + 1] = (rgb >> 8) & 255
      image.data[i + 2] = rgb & 255
      image.data[i + 3] = v * (0.84 + rand() * 0.16) * (1 + weight * 0.25)
    }
  g.putImageData(image, 0, 0)
  return g.canvas
}
