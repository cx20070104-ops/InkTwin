import { ctx, limit, type Box } from '../core.ts'
import { evaluate } from '../inference.ts'

// Pix2Text-MFR produces LaTeX tokens with spaces between individual letters.
// Retain a separator after control words so that \pi r never becomes \pir.
export function cleanPrediction(raw: string) {
  const simplified = raw
    .replace(/\\operatorname\*?\s*\{([A-Za-z ]+)\}/g, (s, name: string) => {
      const word = name.replaceAll(' ', '')
      return /^(sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|lim|limsup|liminf|ln|log|exp|max|min|det)$/.test(
        word,
      )
        ? '\\' + word + ' '
        : s
    })
    .replace(/\\math(?:op|bin|rel)\s*\{\s*([=+\-<>])\s*\}/g, '$1')
    .replace(/\{\s*\\(?:bf|rm)\s+([0-9])\s*\}/g, '$1')
    .replace(/\\!/g, '')
  const tokens = simplified.match(/\\[a-zA-Z]+|\\[^]|\s+|./gu) ?? []
  let keepSpace = false,
    result = '',
    textDepth = 0
  for (const token of tokens) {
    if (/^\s+$/.test(token)) {
      if (textDepth) result += ' '
      continue
    }
    if (keepSpace && /^[a-zA-Z]/.test(token)) result += ' '
    if (token === '{' && (textDepth || /\\(text|mbox|textrm)$/.test(result))) textDepth++
    if (token === '}' && textDepth) textDepth--
    result += token
    keepSpace = /^\\[a-zA-Z]+$/.test(token)
  }
  return result
}
function pixels(src: HTMLCanvasElement, rect: Box) {
  const x = limit(Math.floor(rect.x), 0, src.width),
    y = limit(Math.floor(rect.y), 0, src.height)
  const w = limit(Math.ceil(rect.w), 0, src.width - x),
    h = limit(Math.ceil(rect.h), 0, src.height - y)
  if (w < 5 || h < 5) throw Error('选区太小，请重新框选整条公式。')
  const area = ctx(w, h, true)
  area.drawImage(src, x, y, w, h, 0, 0, w, h)
  const rgba = area.getImageData(0, 0, w, h).data
  let x0 = w,
    y0 = h,
    x1 = -1,
    y1 = -1,
    count = 0
  for (let i = 0; i < w * h; i++) {
    if (rgba[4 * i] * 0.299 + rgba[4 * i + 1] * 0.587 + rgba[4 * i + 2] * 0.114 > 166) continue
    const col = i % w,
      row = Math.floor(i / w)
    count++
    x0 = Math.min(x0, col)
    x1 = Math.max(x1, col)
    y0 = Math.min(y0, row)
    y1 = Math.max(y1, row)
  }
  if (count < 8 || count > w * h * 0.9)
    throw Error('请框选白底深色的单条公式，尽量避开正文和边框。')
  const side = 384,
    g = ctx(side, side, true),
    n = side * side
  g.imageSmoothingQuality = 'high'
  const p = Math.max(1, Math.round((y1 - y0 + 1) * 0.035))
  g.drawImage(
    area.canvas,
    x0 - p,
    y0 - p,
    x1 - x0 + 1 + 2 * p,
    y1 - y0 + 1 + 2 * p,
    0,
    0,
    side,
    side,
  )
  const bytes = g.getImageData(0, 0, side, side).data,
    planar = new Float32Array(n * 3)
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) planar[c * n + i] = bytes[i * 4 + c] / 127.5 - 1
  return planar
}
let vocabulary: number[][] | undefined
export async function recognizeFormula(src: HTMLCanvasElement, rect: Box) {
  const input = pixels(src, rect)
  const [ids, tokens] = await Promise.all([
    evaluate('formula', input, [1, 3, 384, 384]),
    vocabulary ??
      fetch('./assets/formula-tokens.json').then(async (r) => {
        if (!r.ok) throw Error('公式词表未加载，请检查网络后重试。')
        return (await r.json()) as number[][]
      }),
  ])
  vocabulary = tokens
  const bytes = Array.from(ids).flatMap((id) => tokens[id] ?? [])
  const tex = cleanPrediction(new TextDecoder().decode(Uint8Array.from(bytes)))
  if (!tex) throw Error('未识别出公式，请重新框选。')
  return tex
}
