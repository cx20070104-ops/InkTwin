import { ctx, limit, type Box, type InkStyle } from './core.ts'
import type { Mark } from './math/box.ts'
import type { Page } from './layout.ts'

// Time is relative to the first pen contact. A new stroke always means a
// physical lift. Raster samples have no inferred time or synthetic pen order.
export type Point = [x: number, y: number, ms: number, pressure: number]
export type Strokes = Point[][]
export type JoinSample = {
  text: string
  width: number
  height: number
} & ({ strokes: Strokes; thickness: number } | { pixels: Uint8ClampedArray })
export type JoinMatch = { sample: JoinSample; length: number }
export type JoinIndex = Map<string, JoinSample[]>
const cache = new WeakMap<JoinSample[], JoinIndex>()
export const maxJoins = 64
export const maxPoints = 8192
const hanOnly = /^\p{Script=Han}{2,4}$/u
const mathOnly = /^[A-Za-zα-ωΑ-Ω∂ℓℏϵϕϑϱ]{2,4}$/u
export function joinType(label: string) {
  return hanOnly.test(label) ? 'han' : mathOnly.test(label) ? 'math' : undefined
}
export function joinIndex(style?: InkStyle) {
  const items = style?.joins
  if (!items?.length || style?.joinsDisabled) return
  let dict = cache.get(items)
  if (!dict) {
    dict = new Map()
    for (const item of items) {
      if (!joinType(item.text)) continue
      const all = dict.get(item.text) ?? []
      all.push(item)
      dict.set(item.text, all)
    }
    cache.set(items, dict)
  }
  return dict
}
function match(dict: JoinIndex, words: string[], kind: 'han' | 'math', seed: number) {
  for (let n = Math.min(4, words.length); n >= 2; n--) {
    const text = words.slice(0, n).join('')
    const list = dict.get(text)
    if (list?.length && joinType(text) === kind)
      return { sample: list[(seed >>> 0) % list.length], length: n }
  }
}
export function textMatch(dict: JoinIndex, chars: string[], i: number, seed = 0) {
  return match(dict, chars.slice(i, i + 4), 'han', seed)
}
export function mathMatch(dict: JoinIndex, marks: Mark[], i: number, seed = 0) {
  const row: string[] = []
  for (let j = i; j < Math.min(marks.length, i + 4); j++) {
    const m = marks[j]
    if (m.type !== 'glyph' || (j !== i && !m.sameRow)) break
    row.push(m.char)
  }
  return match(dict, row, 'math', seed)
}
// Compute actual coverage after wrapping, never joining over a line break,
// image, or formula placeholder. Keep other occurrences of the same character.
export function joinCoverage(pages: Page[], style: InkStyle) {
  const dict = joinIndex(style)
  if (!dict) return
  let rest = '',
    units = 0,
    direct = 0
  for (const page of pages)
    for (const row of page) {
      if (row.type === 'image') {
        if (row.image.mode === 'sketch')
          rest +=
            ' ' +
            (row.image.labels ?? [])
              .filter((v) => v.enabled)
              .map((v) => v.text)
              .join(' ')
        continue
      }
      const chars = Array.from(row.text)
      for (let i = 0; i < chars.length;) {
        const box = row.formulas?.get(i)?.box
        if (box) {
          for (let j = 0; j < box.marks.length;) {
            const hit = mathMatch(dict, box.marks, j)
            if (hit) {
              units++
              direct += hit.length
              j += hit.length
            } else rest += box.marks[j++].char
          }
          i++
          continue
        }
        const hit = textMatch(dict, chars, i)
        if (hit) {
          units++
          direct += hit.length
          i += hit.length
        } else rest += chars[i++]
      }
      rest += '\n'
    }
  return { rest, units, direct }
}

export function inkBounds(strokes: Strokes) {
  let left = Infinity,
    top = Infinity,
    right = -Infinity,
    bottom = -Infinity
  for (const line of strokes)
    for (const [x, y] of line) {
      left = Math.min(left, x)
      top = Math.min(top, y)
      right = Math.max(right, x)
      bottom = Math.max(bottom, y)
    }
  return { x: left, y: top, w: right - left, h: bottom - top }
}
export function vectorSample(text: string, strokes: Strokes, pen = 8): JoinSample {
  if (!joinType(text)) throw Error('请填写 2 到 4 个汉字，或连续的公式字母。')
  if (
    !strokes.length ||
    strokes.some((s) => !s.length) ||
    strokes.reduce((n, s) => n + s.length, 0) > maxPoints
  )
    throw Error('请在框里写下完整的连笔。')
  const b = inkBounds(strokes)
  if (b.w < 34 || b.h < 14 || !Number.isFinite(b.w + b.h)) throw Error('请写大一些，保证笔画完整。')
  const thickness = limit(pen, b.h * 0.025, b.h * 0.108)
  const shift = strokes[0][0][2]
  return {
    text,
    width: b.w + 2 * thickness,
    height: b.h + 2 * thickness,
    thickness,
    strokes: strokes.map((line) =>
      line.map(([x, y, t, p]): Point => [x - b.x + thickness, y - b.y + thickness, t - shift, p]),
    ),
  }
}
export function plotStroke(g: CanvasRenderingContext2D, line: Point[], thickness: number) {
  g.lineCap = g.lineJoin = 'round'
  for (let k = 0; k < line.length; k++) {
    const [x, y, , p] = line[k],
      previous = line[Math.max(0, k - 1)]
    g.lineWidth = thickness * (0.58 + 0.84 * (previous[3] + p) * 0.5)
    g.beginPath()
    g.moveTo(previous[0], previous[1])
    g.lineTo(x + (k ? 0 : 0.001), y)
    g.stroke()
  }
}
const stamps = new WeakMap<JoinSample, { color: string; canvas: HTMLCanvasElement }>()
export function paintJoin(
  g: CanvasRenderingContext2D,
  sample: JoinSample,
  area: Box,
  color: string,
  penWidth?: number,
) {
  if (!(area.w > 0 && area.h > 0)) return
  const { width, height } = sample
  const k = Math.min(area.w / width, area.h / height)
  const sx = Math.min(area.w / width, k * 1.24),
    sy = Math.min(area.h / height, k * 1.22)
  g.save()
  g.translate(area.x + (area.w - sx * width) / 2, area.y + (area.h - sy * height) / 2)
  g.scale(sx, sy)
  if ('strokes' in sample) {
    g.strokeStyle = color
    const weight = penWidth
      ? limit(penWidth / Math.sqrt(sx * sy), sample.thickness * 0.76, sample.thickness * 1.9)
      : sample.thickness
    for (const line of sample.strokes) plotStroke(g, line, weight)
  } else {
    let stamp = stamps.get(sample)
    if (!stamp || stamp.color !== color) {
      const a = ctx(width, height),
        alpha = a.createImageData(width, height)
      for (let j = 0; j < sample.pixels.length; j++) alpha.data[j * 4 + 3] = sample.pixels[j]
      a.putImageData(alpha, 0, 0)
      a.globalCompositeOperation = 'source-in'
      a.fillStyle = color
      a.fillRect(0, 0, width, height)
      stamp = { color, canvas: a.canvas }
      stamps.set(sample, stamp)
    }
    g.drawImage(stamp.canvas, 0, 0)
  }
  g.restore()
}
