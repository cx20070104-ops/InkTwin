import { mathBox } from './box.ts'

// Read the WordprocessingML math tree. Only explicit, inert TeX is emitted.
// A run containing a literal backslash must never become a TeX command.
const child = (n: Element, tag: string) => [...n.children].find((e) => e.localName === tag)
function property(n: Element, key: string, fallback = '') {
  const p = child(n, n.localName + 'Pr')
  const item = p && child(p, key)
  if (!item) return fallback
  return [...item.attributes].find((a) => a.localName === 'val')?.value ?? '1'
}
function literal(value: string) {
  return value
    .replace(/[\\{}_$&^#%~]/gu, (c) =>
      c === '\\'
        ? '\\backslash '
        : c === '^'
          ? '\\textasciicircum '
          : c === '~'
            ? '\\sim '
            : '\\' + c,
    )
    .replace(/[\u2061-\u2063\u200b\ufeff]/gu, '')
    .replace(/[\r\n]/gu, ' ')
}
function fn(value: string) {
  const s = value.trim()
  return /^(sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|lim|limsup|liminf|ln|log|exp|max|min|det|sup|inf|lg)$/.test(
    s,
  )
    ? '\\' + s + ' '
    : value
}
const accents: Record<string, string> = {
  '\u20d7': 'vec',
  '→': 'vec',
  '←': 'overleftarrow',
  '↔': 'overleftrightarrow',
  '\u0302': 'hat',
  '^': 'hat',
  ˆ: 'hat',
  '\u0303': 'tilde',
  '~': 'tilde',
  '˜': 'tilde',
  '\u0307': 'dot',
  '˙': 'dot',
  '\u0308': 'ddot',
  '¨': 'ddot',
  '\u0305': 'bar',
  '\u0304': 'bar',
  '¯': 'bar',
  '‾': 'bar',
}
function toTex(n: Element, depth = 0): string {
  if (depth > 70) throw Error('公式嵌套过深。')
  const tag = n.localName
  if (tag === 't') return literal(n.textContent ?? '')
  if (
    tag.endsWith('Pr') ||
    [
      'ctrlPr',
      'argPr',
      'del',
      'bookmarkStart',
      'bookmarkEnd',
      'proofErr',
      'commentRangeStart',
      'commentRangeEnd',
    ].includes(tag)
  )
    return ''
  const read = (e?: Element): string => (e ? toTex(e, depth + 1) : '')
  const part = (key: string) => read(child(n, key))
  const list = (key: string) => [...n.children].filter((e) => e.localName === key).map(read)
  const script = (key: string, prefix: string, hidden = false) => {
    const s = hidden ? '' : part(key)
    return s ? prefix + '{' + s + '}' : ''
  }
  const group = (key: string) => '{' + part(key) + '}'
  const hidden = (key: string) => /^(true|1|on)$/.test(property(n, key))
  switch (tag) {
    case 'oMath':
    case 'r':
    case 'e':
    case 'num':
    case 'den':
    case 'sub':
    case 'sup':
    case 'deg':
    case 'lim':
    case 'fName':
    case 'ins':
    case 'smartTag':
    case 'sdtContent':
    case 'sdt':
      return [...n.children].map(read).join('')
    case 'f': {
      const k = property(n, 'type')
      if (k === 'noBar')
        return '\\begin{smallmatrix}' + part('num') + '\\\\' + part('den') + '\\end{smallmatrix}'
      if (k === 'lin' || k === 'skw') return group('num') + '/' + group('den')
      return '\\frac' + group('num') + group('den')
    }
    case 'sSup':
    case 'sSub':
    case 'sSubSup':
      return group('e') + script('sub', '_') + script('sup', '^')
    case 'sPre':
      return '{}' + script('sub', '_') + script('sup', '^') + group('e')
    case 'rad': {
      const degree = hidden('degHide') ? '' : part('deg')
      return '\\sqrt' + (degree ? '[' + degree + ']' : '') + group('e')
    }
    case 'nary': {
      const symbol = property(n, 'chr', '∫')
      const mode = property(n, 'limLoc')
      return (
        literal(symbol) +
        (mode === 'undOvr' ? '\\limits ' : mode === 'subSup' ? '\\nolimits ' : '') +
        script('sub', '_', hidden('subHide')) +
        script('sup', '^', hidden('supHide')) +
        group('e')
      )
    }
    case 'bar':
      return (property(n, 'pos') === 'bot' ? '\\underline' : '\\overline') + group('e')
    case 'acc': {
      const c = property(n, 'chr', '\u0302')
      if (!Object.hasOwn(accents, c)) throw Error('未知重音符号。')
      return '\\' + accents[c] + group('e')
    }
    case 'd': {
      const delimiter = (key: string, def: string) => {
        const ch = property(n, key, def)
        if (!ch) return '.'
        return ch === '〈' ? '⟨' : ch === '〉' ? '⟩' : ch === '∥' ? '‖' : literal(ch)
      }
      return (
        '\\left' +
        delimiter('begChr', '(') +
        ' ' +
        list('e').join(literal(property(n, 'sepChr', '|'))) +
        '\\right' +
        delimiter('endChr', ')') +
        ' '
      )
    }
    case 'func':
      return fn(part('fName')) + group('e')
    case 'limLow':
    case 'limUpp':
      return '{' + fn(part('e')) + '}\\limits' + script('lim', tag === 'limLow' ? '_' : '^')
    case 'm':
      return '\\begin{matrix}' + list('mr').join('\\\\') + '\\end{matrix}'
    case 'mr':
      return list('e').join('&')
    case 'eqArr':
      return '\\begin{gathered}' + list('e').join('\\\\') + '\\end{gathered}'
    case 'box':
      return group('e')
    case 'groupChr': {
      const symbol = property(n, 'chr', '⏟')
      if (symbol === '→' && property(n, 'pos') === 'top') return '\\overrightarrow' + group('e')
      if (symbol === '←' && property(n, 'pos') === 'top') return '\\overleftarrow' + group('e')
      throw Error('分组符号需要核对。')
    }
    default:
      throw Error('不支持的 Word 公式结构。')
  }
}
export function officeMath(n: Element, notes: Set<string>) {
  const display = n.localName === 'oMathPara'
  const equations = display ? [...n.children].filter((e) => e.localName === 'oMath') : [n]
  if (!equations.length) equations.push(n)
  return equations
    .map((e) => {
      try {
        const source = toTex(e).trim()
        if (!source) return ''
        mathBox(source)
        return display ? '$$' + source + '$$' : '$' + source + '$'
      } catch {
        notes.add('部分 Word 公式暂时无法还原，已标记「待核对」，请对照原文修改。')
        const visible = [...e.getElementsByTagNameNS('*', 't')]
          .map((t) => t.textContent ?? '')
          .join('')
        return '〔Word 公式待核对' + (visible ? ' · ' + visible : '') + '〕'
      }
    })
    .join('\n')
}
