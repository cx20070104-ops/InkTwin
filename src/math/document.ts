import { mathBox, type FormulaBox } from './box.ts'

export type Formula = {
  start: number
  end: number
  source: string
  display: boolean
  box: FormulaBox
}
export type FormulaIssue = {
  start: number
  end: number
  source: string
  display: boolean
  message: string
}
export type MathDoc = { formulas: Formula[]; issues: FormulaIssue[] }
// Conservative automatic recognition of entire, single-line equations.
// Currency, paths, URLs, dates, source code and ordinary text stay untouched.
export function looksLikeEquation(line: string) {
  if (
    !line ||
    line.length > 2400 ||
    /[\p{Script=Han}$#@;:？。！\x60]|:\/\/|\/\/|\[图|=+>|==/u.test(line)
  )
    return false
  if (/^\\(?:frac|dfrac|sqrt|int|sum|prod|lim|vec|begin|left|partial|nabla)\b/.test(line))
    return true
  const clean = line
    .replace(/\\[a-zA-Z]+/g, 'a')
    .replace(
      /\b(?:arcsin|arccos|arctan|sin|cos|tan|ln|log|exp|lim|sqrt|max|min|det|mol|rad)\b/g,
      'a',
    )
  return (
    !/[a-zA-Z]{5,}/.test(clean) &&
    !/^[a-zA-Z]{3,}\s*=\s*[\w]+$/.test(clean) &&
    /[A-Za-zα-ωΑ-Ω∫∑√∇∂]/u.test(line) &&
    (/[=≤≥≈≠∝→⇔⇒]/.test(line) || (/[_^]|[₀-₉²³⁰-⁹∫∑√∇∂]/u.test(line) && /[+*/−\-]/.test(line)))
  )
}
export function analyzeMath(text: string): MathDoc {
  const formulas: Formula[] = [],
    issues: FormulaIssue[] = []
  const add = (start: number, end: number, source: string, display: boolean, explicit = true) => {
    source = source.trim()
    try {
      formulas.push({ start, end, source, display, box: mathBox(source) })
    } catch (e) {
      if (explicit || source.includes('\\'))
        issues.push({
          start,
          end,
          source,
          display,
          message: e instanceof Error ? e.message : '请检查公式。',
        })
    }
  }
  let cursor = 0
  const auto = (from: number, to: number) => {
    let i = from
    for (const raw of text.slice(from, to).split('\n')) {
      const line = raw.trim(),
        end = i + raw.length
      if (
        (i === 0 || text[i - 1] === '\n') &&
        (end === text.length || text[end] === '\n') &&
        looksLikeEquation(line)
      )
        add(i, end, line, true, false)
      i = end + 1
    }
  }
  // Read one pair at a time so adjacent Word equations and malformed
  // delimiters are distinguishable. Dollar amounts do not open an equation.
  const openings = /(?<!\\)(\$\$|\\\[|\\\(|\$)/g
  let m: RegExpExecArray | null
  while ((m = openings.exec(text))) {
    const start = m.index,
      open = m[1],
      body = start + open.length,
      single = open === '$'
    const close = single ? '$' : open === '$$' ? '$$' : open === '\\(' ? '\\)' : '\\]'
    const display = open === '$$' || open === '\\['
    let stop = body
    while (stop < text.length && stop - body <= 2400) {
      if (!display && text[stop] === '\n') break
      if (text.startsWith(close, stop)) break
      stop += text[stop] === '\\' && ['$', '\\'].includes(text[stop + 1]) ? 2 : 1
    }
    const matched = text.startsWith(close, stop)
    if (single) {
      const source = text.slice(body, stop),
        equation = looksLikeEquation(source.trim())
      if (!matched && !equation) continue
      if (stop === body || (matched && /\d/.test(text[stop + 1] || ''))) continue
      if (!equation && (/\s/.test(text[body]) || /\s/.test(text[stop - 1]))) continue
      if (/^\d+(?:[.,]\d+)?\s+[^=+*/^_-]/u.test(source)) continue
    }
    auto(cursor, start)
    if (matched) {
      const end = stop + close.length
      add(start, end, text.slice(body, stop), display)
      cursor = end
    } else {
      const newline = text.indexOf('\n', body)
      const end = newline === -1 ? text.length : newline
      issues.push({
        start,
        end,
        source: text.slice(body, end),
        display,
        message:
          stop - body > 2400 ? '单条公式过长，请拆成几行。' : '缺少结束标记「' + close + '」。',
      })
      cursor = end
    }
    openings.lastIndex = cursor
  }
  auto(cursor, text.length)
  return { formulas, issues }
}
export function formulaLetters(doc: MathDoc) {
  return doc.formulas.flatMap((f) =>
    f.box.marks.filter((m) => m.type === 'glyph').map((m) => m.char),
  )
}
export function readable(text: string, doc: MathDoc) {
  let result = '',
    cursor = 0
  for (const f of doc.formulas) {
    result += text.slice(cursor, f.start) + f.box.marks.map((m) => m.char).join('')
    cursor = f.end
  }
  return result + text.slice(cursor)
}
// A private-use character occupies one slot during line wrapping. Never reuse a
// code point present in the source, even for pasted private-use text.
export function placeholders(text: string, doc: MathDoc) {
  const slots = new Map<string, Formula>()
  if (!doc.formulas.length) return { text, slots }
  const taken = new Set(text)
  let str = '',
    i = 0,
    id = 0xf0000
  for (const f of doc.formulas) {
    str += text.slice(i, f.start)
    while (taken.has(String.fromCodePoint(id))) id++
    const key = String.fromCodePoint(id++)
    slots.set(key, f)
    if (f.display && str && !str.endsWith('\n')) str += '\n'
    str += key
    if (f.display && f.end < text.length && text[f.end] !== '\n' && text[f.end] !== '\r')
      str += '\n'
    i = f.end
  }
  return { text: str + text.slice(i), slots }
}
