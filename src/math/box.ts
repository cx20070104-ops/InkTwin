import { han, limit } from '../core.ts'
import { largeSymbol, parseMath, type Node } from './parse.ts'

// Coordinates are in em, y = 0 is the horizontal math axis. A symbol has its
// own ink rectangle. Only the rule primitives stretch to fit the expression.
export type Mark = {
  type: 'glyph' | 'rule' | 'root' | 'vec' | 'both' | 'left' | 'hat' | 'wave' | 'dot' | 'ddot'
  char: string
  upright?: boolean
  // Only direct glyph siblings in the same row may share handwriting.
  sameRow?: boolean
  x: number
  y: number
  w: number
  h: number
  em: number
}
export type FormulaBox = { w: number; top: number; bottom: number; marks: Mark[] }
const empty = (): FormulaBox => ({ w: 0, top: 0, bottom: 0, marks: [] })
function add(b: FormulaBox, m: Mark) {
  b.top = Math.max(b.top, -m.y)
  b.bottom = Math.max(b.bottom, m.y + m.h)
  b.w = Math.max(b.w, m.x + m.w)
  b.marks.push(m)
}
function put(b: FormulaBox, child: FormulaBox, x: number, y = 0, k = 1) {
  for (const m of child.marks)
    add(b, { ...m, x: x + m.x * k, y: y + m.y * k, w: m.w * k, h: m.h * k, em: m.em * k })
  b.w = Math.max(b.w, x + k * child.w)
}
const relation = '=≠≈≡≃≅∼><≤≥≪≫∈∉∋⊂⊃⊆⊇∝↦↔→←⇒⇐⇔⟵⟶∥⊥'
const binary = '+−±∓×÷·∗*⋆∧∨∪∩⊗⊕⊙⊖∖'
const small = 'aceimnorsuvwxzαγεηικμνοπρστυχωϵϖςϱϰ'
const desc = 'gjpqyβγζημξρφψχϕϱς'
const tall = 'bdfhjkltδζθλξφψϑϕ∂ℓ'
export function metrics(c: string) {
  let w = 0.53,
    h = 0.7,
    y = -0.4,
    side = 0.054
  if (han(c)) return { w: 0.87, h: 0.87, y: -0.45, side: 0.06 }
  if (/[A-ZΓΔΘΛΞΠΣΥΦΨΩ]/u.test(c)) w = 'MWΩ'.includes(c) ? 0.76 : 'IJ'.includes(c) ? 0.31 : 0.59
  if (/[a-z\p{Script=Greek}]/u.test(c)) {
    w = 'iljıȷι'.includes(c)
      ? 0.19
      : 'tf'.includes(c)
        ? 0.35
        : 'mwωψ'.includes(c)
          ? 0.71
          : 'rsτ'.includes(c)
            ? 0.37
            : 0.48
    if (small.includes(c) || desc.includes(c) || tall.includes(c)) {
      y = tall.includes(c) || 'βij'.includes(c) ? -0.42 : -0.2
      h = 0.3 - y + (desc.includes(c) ? 0.2 : 0)
    }
  }
  if (/[0-9]/.test(c)) w = c === '1' ? 0.31 : 0.45
  if ('()[]{}⟨⟩|‖⌈⌉⌊⌋'.includes(c)) {
    h = 1.02
    y = -0.51
    w = c === '|' ? 0.065 : c === '‖' ? 0.19 : 0.27
    side = 0.085
  }
  if (largeSymbol(c)) {
    h = 1.22
    y = -0.61
    w = '∑∏∐⋂⋃'.includes(c)
      ? 0.91
      : '∫'.includes(c)
        ? 0.47
        : '∬∯'.includes(c)
          ? 0.83
          : c === '∭'
            ? 1.1
            : 0.59
    side = 0.115
  }
  if (relation.includes(c) || binary.includes(c)) {
    w = '⟶⟵'.includes(c) ? 1.3 : '→←↔↦⇔⇒⇐'.includes(c) ? 0.96 : 0.55
    side = relation.includes(c) ? 0.157 : 0.112
    h = c === '−' ? 0.058 : c === '=' ? 0.245 : '·'.includes(c) ? 0.105 : '≡≈∼'.includes(c) ? 0.32 : 0.52
    if (c === '·') {
      w = 0.105
      side = 0.105
    }
    if ('±∓≤≥≠'.includes(c)) h = 0.635
    y = -h * 0.5
  }
  if (c === 'ℓ') {
    w = 0.46
    h = 0.74
    y = -0.42
  }
  if ('∇△□'.includes(c)) {
    w = 0.68
    h = 0.66
    y = -0.36
  }
  if (c === '∞') {
    w = 0.75
    h = 0.39
    y = -0.195
  }
  if ('/\\'.includes(c)) {
    w = 0.38
    h = 0.92
    y = -0.46
  }
  if ('.,;:'.includes(c)) {
    w = 0.11
    h = c === '.' ? 0.085 : c === ',' ? 0.2 : c === ';' ? 0.52 : 0.44
    y = '.,'.includes(c) ? 0.235 : -0.23
    side = 0.085
  }
  if ('∘°'.includes(c)) {
    w = h = 0.26
    y = c === '°' ? -0.46 : -0.13
  }
  if ("′″'".includes(c)) {
    w = c === '″' ? 0.27 : 0.13
    h = 0.36
    y = -0.38
  }
  if ('…⋯'.includes(c)) {
    w = 0.71
    h = 0.1
    y = c === '…' ? 0.19 : -0.05
  }
  return { w, h, y, side }
}
function symbol(c: string, upright = false, stretch = 0) {
  const b = empty()
  let { w, h, y, side } = metrics(c)
  if (stretch > h) {
    w *= limit(Math.sqrt(stretch / h), 1, 1.65)
    h = stretch
    y = -h / 2
  }
  add(b, { type: 'glyph', char: c, upright, x: side, y, w, h, em: 1 })
  b.w += side
  return b
}
function fence(child: FormulaBox, l: string, r: string) {
  const b = empty(),
    height = Math.max(child.top, child.bottom) * 2 + 0.1
  if (l) put(b, symbol(l, true, height), 0)
  put(b, child, b.w)
  if (r) put(b, symbol(r, true, height), b.w)
  return b
}
function matrix(env: string, rows: Node[][], depth: number) {
  const cells = rows.map((r) => r.map((c) => layout(c, depth + 1)))
  const columns = Math.max(...cells.map((r) => r.length))
  const widths = Array.from({ length: columns }, (_, j) => Math.max(...cells.map((r) => r[j]?.w ?? 0)))
  const tops = cells.map((r) => Math.max(0.4, ...r.map((c) => c.top)))
  const bottoms = cells.map((r) => Math.max(0.31, ...r.map((c) => c.bottom)))
  const h = tops.reduce((n, t, i) => n + t + bottoms[i], 0) + (cells.length - 1) * 0.42
  const align = /^align|^split/.test(env),
    b = empty()
  let y = -h / 2
  for (const [i, line] of cells.entries()) {
    let x = 0.09
    y += tops[i]
    for (const [j, cell] of line.entries()) {
      const offset = env === 'cases' ? 0 : align ? (j % 2 ? 0 : 1) : 0.5
      put(b, cell, x + offset * (widths[j] - cell.w), y)
      x += widths[j] + (align && j % 2 === 0 ? 0.025 : 0.57)
    }
    y += bottoms[i] + 0.42
  }
  b.w += 0.09
  const d: Record<string, string> = {
    pmatrix: '()',
    bmatrix: '[]',
    Bmatrix: '{}',
    vmatrix: '||',
    Vmatrix: '‖‖',
    cases: '{',
  }
  const pair = d[env] || ''
  return pair ? fence(b, pair[0], pair[1] || '') : b
}
function layout(n: Node, depth = 0): FormulaBox {
  if (depth > 38) throw Error('公式的层级过多。')
  const b = empty(),
    child = (a: Node) => layout(a, depth + 1)
  const mark = (type: Mark['type'], x: number, y: number, w: number, h: number) =>
    add(b, { type, char: '', x, y, w, h, em: 1 })
  switch (n.kind) {
    case 'glyph':
      return symbol(n.char, n.upright)
    case 'space':
      b.w = n.em
      return b
    case 'row': {
      let x = 0
      for (const [index, a] of n.items.entries()) {
        const c = child(a)
        const prev = n.items[index - 1]
        if (a.kind === 'glyph' && prev?.kind === 'glyph' && prev.upright === a.upright)
          c.marks[0].sameRow = true
        put(b, c, Math.max(0, x))
        x += c.w
      }
      b.w = Math.max(x, b.w)
      break
    }
    case 'fence':
      return fence(child(n.base), n.left, n.right)
    case 'fraction': {
      const num = child(n.num),
        den = child(n.den),
        k = depth > 1 ? 0.88 : 0.86
      if (!num.marks.length || !den.marks.length) throw Error('请补充分子和分母。')
      const w = Math.max(num.w, den.w) * k + 0.36
      put(b, num, (w - num.w * k) / 2, -num.bottom * k - 0.159, k)
      put(b, den, (w - den.w * k) / 2, den.top * k + 0.159, k)
      if (!n.binom) mark('rule', 0.043, -0.025, w - 0.086, 0.05)
      b.w = w
      return n.binom ? fence(b, '(', ')') : b
    }
    case 'root': {
      const rad = child(n.radicand),
        o = n.order ? child(n.order) : null
      if (!rad.marks.length) throw Error('根号内还没有内容。')
      const lead = Math.max(0.56, (o?.w ?? 0) * 0.56 + 0.25),
        top = -Math.max(0.43, rad.top) - 0.145,
        low = Math.max(0.34, rad.bottom) + 0.06
      if (o) put(b, o, lead - 0.225 - o.w * 0.56, Math.min(-0.19, top * 0.37) - o.bottom * 0.56, 0.56)
      mark('root', lead - 0.55, top, rad.w + 0.74, low - top)
      put(b, rad, lead + 0.058)
      b.w += 0.05
      break
    }
    case 'scripts': {
      const main = child(n.base),
        sup = n.sup && child(n.sup),
        sub = n.sub && child(n.sub),
        k = n.limits ? 0.64 : 0.68
      if ((sup && !sup.marks.length) || (sub && !sub.marks.length)) throw Error('请补全上下标。')
      if (n.limits) {
        const width = Math.max(main.w, (sup?.w ?? 0) * k, (sub?.w ?? 0) * k)
        put(b, main, (width - main.w) / 2)
        if (sup) put(b, sup, (width - sup.w * k) / 2, -main.top - 0.125 - sup.bottom * k, k)
        if (sub) put(b, sub, (width - sub.w * k) / 2, main.bottom + 0.125 + sub.top * k, k)
      } else {
        put(b, main, 0)
        const big = n.base.kind === 'glyph' && largeSymbol(n.base.char)
        if (sup)
          put(
            b,
            sup,
            main.w + (big ? -0.035 : 0.025),
            Math.min(-0.12 - sup.bottom * k, -main.top - 0.032),
            k,
          )
        if (sub)
          put(
            b,
            sub,
            main.w + (big ? -0.17 : 0.016),
            Math.max(0.116 + sub.top * k, main.bottom + 0.054),
            k,
          )
        b.w += 0.04
      }
      break
    }
    case 'accent': {
      const base = child(n.base)
      if (!base.marks.length) throw Error('请补充标记下的内容。')
      put(b, base, 0.025)
      const type: Mark['type'] =
        n.mark === 'underline' || n.mark === 'bar' || n.mark === 'overline'
          ? 'rule'
          : n.mark.includes('hat')
            ? 'hat'
            : n.mark.includes('tilde')
              ? 'wave'
              : n.mark === 'dot' || n.mark === 'ddot'
                ? n.mark
                : n.mark === 'overleftarrow'
                  ? 'left'
                  : n.mark === 'overleftrightarrow'
                    ? 'both'
                    : 'vec'
      const h = type === 'rule' ? 0.05 : type === 'dot' || type === 'ddot' ? 0.092 : 0.188
      const y = n.mark === 'underline' ? base.bottom + 0.122 : -base.top - 0.104 - h
      mark(type, 0.025, y, Math.max(0.25, base.w), h)
      b.w += 0.025
      break
    }
    case 'matrix':
      return matrix(n.env, n.rows, depth)
  }
  return b
}
export function mathBox(source: string) {
  const b = layout(parseMath(source))
  if (!b.marks.length || !Number.isFinite(b.w) || b.w <= 0) throw Error('请输入公式内容。')
  return b
}
