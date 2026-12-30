import {
  pageWidth as W,
  pageHeight as H,
  limit,
  type Settings,
  type Sheet,
  type Figure,
} from './core.ts'
import { analyzeMath, placeholders, type Formula } from './math/document.ts'
export type PlacedFormula = Formula & { em: number }
export type TextRun = {
  type: 'title' | 'line' | 'heading' | 'question'
  text: string
  x: number
  y: number
  size: number
  width: number
  advances: number[]
  index: number
  formulas?: Map<number, PlacedFormula>
}
export type ImageRun = { type: 'image'; image: Figure; x: number; y: number; w: number; h: number }
export type Page = Array<TextRun | ImageRun>
export const advance = (c: string, size: number, spacing: number) => {
  const factor = /[ilI'.,:;!|()/\[\]]/.test(c)
    ? 0.34
    : /[MW@]/.test(c)
      ? 0.86
      : /[\x20-\x7E]/.test(c)
        ? 0.58
        : /[，。；、：！“”？]/.test(c)
          ? 0.76
          : 1
  return Math.max(size * 0.22, size * factor + spacing)
}
export function wrap(
  text: string,
  width: number,
  size: number,
  spacing: number,
  widths?: Map<string, number>,
) {
  const measure = (c: string) => widths?.get(c) ?? advance(c, size, spacing)
  const lines: { text: string; advances: number[]; width: number }[] = []
  let letters: string[] = [],
    advances: number[] = [],
    used = 0
  const push = () => {
    lines.push({ text: letters.join(''), advances, width: used })
    letters = []
    advances = []
    used = 0
  }
  const tokens = text.match(/[a-zA-Z0-9]+(?:[.'][a-zA-Z0-9]+)*|./gu) ?? []
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i],
      amount = Array.from(token).reduce((n, c) => n + measure(c), 0)
    const reserve = /^[，。；、：！？”）、,.!?]/.test(tokens[i + 1] || '')
      ? advance(tokens[i + 1], size, spacing)
      : 0
    if (used > 0 && used + amount + reserve > width && amount <= width) push()
    for (const ch of token) {
      const step = measure(ch)
      if (used > 0 && used + step > width) push()
      if (!used && ch === ' ' && lines.length) continue
      advances.push(step)
      letters.push(ch)
      used += step
    }
  }
  if (letters.length) push()
  return lines
}
export function paginate(doc: Sheet, s: Settings, math = analyzeMath(doc.text)): Page[] {
  const pages: Page[] = [[]]
  const line = s.size * s.rhythm,
    top = s.margin + line * 0.48,
    bottom = H - s.margin
  const left = s.margin,
    available = W - left * 2
  let y = top,
    idx = 0
  function next() {
    pages.push([])
    y = top
  }
  function ensure(h: number) {
    if (y + h > bottom && pages.at(-1)!.length) next()
  }
  const { text, slots } = placeholders(doc.text, math)
  const paragraphs = text
    .replace(/\r\n?/g, '\n')
    .replace(/\t/g, '　　')
    .replace(/(\[图\d+\])/g, '\n$1\n')
    .replace(/\n\n(\[图\d+\])\n\n/g, '\n$1\n')
    .split('\n')
  for (const [i, raw] of paragraphs.entries()) {
    if (raw === '\f') {
      if (pages.at(-1)!.length) next()
      continue
    }
    if (!raw.trim()) {
      if (pages.at(-1)!.length) y += line
      continue
    }
    const match = /^\[图(\d+)\]$/.exec(raw.trim())
    const fig = match && doc.figures.find((f) => f.id === Number(match[1]))
    if (fig) {
      const aspect = fig.image.width / fig.image.height
      const w = Math.min((available * fig.width) / 100, (bottom - top - line) * aspect)
      const h = w / aspect,
        rows = Math.ceil((h + 8) / line)
      ensure(rows * line - 0.35 * line)
      pages.at(-1)!.push({
        type: 'image',
        image: fig,
        x: (W - w) / 2,
        y: y - line * 0.42 + (rows * line - h) / 2,
        w,
        h,
      })
      y += rows * line
      continue
    }
    const hasMath = slots.size > 0 && Array.from(raw).some((c) => slots.has(c))
    const kind: TextRun['type'] =
      /^# /.test(raw) ||
      (!hasMath && i === 0 && paragraphs.length > 1 && raw.length <= 20 && !/[。？！]$/.test(raw))
        ? 'title'
        : /^(#{2,3} |[一二三四五六七八九十]+[、．]|第[一二三四五六七八九十\d]+[节章])/.test(raw)
          ? 'heading'
          : /^思考[：:]/.test(raw)
            ? 'question'
            : 'line'
    const size = s.size * (kind === 'title' ? 1.43 : kind === 'heading' ? 1.09 : 1)
    const widths = new Map<string, number>(),
      forms = new Map<string, PlacedFormula>()
    if (hasMath)
      for (const ch of raw) {
        const f = slots.get(ch)
        if (!f) continue
        const em = Math.min(
          size * (f.display ? 1.16 : 1),
          (available - 0.3 * size) / f.box.w,
          (bottom - top - line * 2) / (f.box.top + f.box.bottom),
        )
        widths.set(ch, Math.min(available, em * f.box.w + 0.3 * size))
        forms.set(ch, { ...f, em })
      }
    const rows = wrap(raw.replace(/^#{1,3} /, ''), available, size, s.spacing, widths)
    if (kind === 'heading' || kind === 'title') ensure(line * 1.6)
    for (const r of rows) {
      const formulas = new Map<number, PlacedFormula>()
      let above = size * 0.5,
        below = size * 0.5,
        display = false
      if (hasMath)
        Array.from(r.text).forEach((ch, j) => {
          const f = forms.get(ch)
          if (!f) return
          formulas.set(j, f)
          above = Math.max(above, f.box.top * f.em + 0.12 * size)
          below = Math.max(below, f.box.bottom * f.em + 0.12 * size)
          display ||= f.display
        })
      const lines = Math.max(
        kind === 'title' ? 2 : 1,
        formulas.size ? Math.ceil((above + below + 0.18 * size) / line) : 1,
      )
      const shift = formulas.size
        ? (above - below + (lines - 1) * line) / 2
        : kind === 'title'
          ? line * 0.14
          : 0
      ensure(shift + below + 0.11 * size)
      const center = display || kind === 'title' || s.direction === 'center'
      pages.at(-1)!.push({
        ...r,
        type: kind,
        y: y + shift,
        formulas: formulas.size ? formulas : undefined,
        size,
        x: center ? (W - r.width) / 2 : left,
        index: idx,
      })
      idx += r.advances.length
      y += line * lines
    }
  }
  if (pages.length > 1 && !pages.at(-1)!.length) pages.pop()
  return pages
}
export function paperLines(s: Settings) {
  const line = s.size * s.rhythm
  return {
    first: s.margin + line * 0.48 + s.size * 0.58,
    line,
    edge: limit(s.margin * 0.45, 22, 60),
  }
}
