// Keep formula content separate from ink. All supported commands expand into
// inert nodes with no HTML, IO, macro definitions or executable expressions.
export type Node =
  | { kind: 'glyph'; char: string; upright?: boolean }
  | { kind: 'space'; em: number }
  | { kind: 'row'; items: Node[] }
  | { kind: 'fraction'; num: Node; den: Node; binom?: boolean }
  | { kind: 'root'; radicand: Node; order?: Node }
  | { kind: 'accent'; mark: string; base: Node }
  | { kind: 'scripts'; base: Node; sub?: Node; sup?: Node; limits: boolean }
  | { kind: 'fence'; left: string; right: string; base: Node }
  | { kind: 'matrix'; env: string; rows: Node[][] }

const commands: Record<string, string> = {
  backslash: '\\',
  textasciicircum: '^',
  alpha: 'α',
  beta: 'β',
  gamma: 'γ',
  delta: 'δ',
  epsilon: 'ϵ',
  varepsilon: 'ε',
  zeta: 'ζ',
  eta: 'η',
  theta: 'θ',
  vartheta: 'ϑ',
  iota: 'ι',
  kappa: 'κ',
  varkappa: 'ϰ',
  lambda: 'λ',
  mu: 'μ',
  nu: 'ν',
  xi: 'ξ',
  omicron: 'ο',
  pi: 'π',
  varpi: 'ϖ',
  rho: 'ρ',
  varrho: 'ϱ',
  sigma: 'σ',
  varsigma: 'ς',
  tau: 'τ',
  upsilon: 'υ',
  phi: 'ϕ',
  varphi: 'φ',
  chi: 'χ',
  psi: 'ψ',
  omega: 'ω',
  Gamma: 'Γ',
  Delta: 'Δ',
  Theta: 'Θ',
  Lambda: 'Λ',
  Xi: 'Ξ',
  Pi: 'Π',
  Sigma: 'Σ',
  Upsilon: 'Υ',
  Phi: 'Φ',
  Psi: 'Ψ',
  Omega: 'Ω',
  int: '∫',
  iint: '∬',
  iiint: '∭',
  oint: '∮',
  oiint: '∯',
  sum: '∑',
  prod: '∏',
  coprod: '∐',
  bigcap: '⋂',
  bigcup: '⋃',
  partial: '∂',
  nabla: '∇',
  infty: '∞',
  hbar: 'ℏ',
  ell: 'ℓ',
  imath: 'ı',
  jmath: 'ȷ',
  Re: 'ℜ',
  Im: 'ℑ',
  degree: '°',
  circ: '∘',
  prime: '′',
  angle: '∠',
  triangle: '△',
  square: '□',
  Box: '□',
  pm: '±',
  mp: '∓',
  times: '×',
  div: '÷',
  cdot: '·',
  cdotp: '·',
  star: '⋆',
  ast: '∗',
  bullet: '•',
  oplus: '⊕',
  ominus: '⊖',
  otimes: '⊗',
  odot: '⊙',
  perp: '⊥',
  parallel: '∥',
  equiv: '≡',
  approx: '≈',
  sim: '∼',
  simeq: '≃',
  cong: '≅',
  propto: '∝',
  neq: '≠',
  ne: '≠',
  le: '≤',
  leq: '≤',
  leqslant: '≤',
  ge: '≥',
  geq: '≥',
  geqslant: '≥',
  lt: '<',
  gt: '>',
  ll: '≪',
  gg: '≫',
  to: '→',
  rightarrow: '→',
  leftarrow: '←',
  leftrightarrow: '↔',
  longrightarrow: '⟶',
  longleftarrow: '⟵',
  Rightarrow: '⇒',
  Leftarrow: '⇐',
  Leftrightarrow: '⇔',
  implies: '⇒',
  iff: '⇔',
  mapsto: '↦',
  uparrow: '↑',
  downarrow: '↓',
  therefore: '∴',
  because: '∵',
  forall: '∀',
  exists: '∃',
  neg: '¬',
  lnot: '¬',
  land: '∧',
  lor: '∨',
  wedge: '∧',
  vee: '∨',
  cap: '∩',
  cup: '∪',
  emptyset: '∅',
  varnothing: '∅',
  in: '∈',
  ni: '∋',
  notin: '∉',
  subset: '⊂',
  subseteq: '⊆',
  supset: '⊃',
  supseteq: '⊇',
  setminus: '∖',
  ldots: '…',
  dots: '…',
  cdots: '⋯',
  vdots: '⋮',
  ddots: '⋱',
  dagger: '†',
  ddagger: '‡',
  langle: '⟨',
  rangle: '⟩',
  lbrace: '{',
  rbrace: '}',
  lbrack: '[',
  rbrack: ']',
  vert: '|',
  lvert: '|',
  rvert: '|',
  Vert: '‖',
  lVert: '‖',
  rVert: '‖',
  lfloor: '⌊',
  rfloor: '⌋',
  lceil: '⌈',
  rceil: '⌉',
  mid: '|',
}
const functions = new Set(
  'sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth log ln lg exp lim limsup liminf max min sup inf det dim gcd mod bmod arg ker Pr hom deg sgn'.split(
    ' ',
  ),
)
const decor = new Set(
  'vec overrightarrow overleftarrow widehat hat bar overline underline dot ddot tilde widetilde overleftrightarrow'.split(
    ' ',
  ),
)
const styles = new Set(
  'text mathop mathbin mathrel mathord mathinner mathrm mathbf mathit mathsf mathnormal operatorname textrm textbf textit mbox boldsymbol mathcal mathbb mathfrak mathscr mathbf symbf unit'.split(
    ' ',
  ),
)
const spaces: Record<string, number> = {
  ',': 0.17,
  ':': 0.22,
  ';': 0.27,
  '!': -0.09,
  ' ': 0.3,
  quad: 0.85,
  qquad: 1.7,
  enspace: 0.45,
  thinspace: 0.17,
  medspace: 0.22,
}
const envs = new Set(
  'matrix pmatrix bmatrix Bmatrix vmatrix Vmatrix cases aligned alignedat gathered array smallmatrix split align align*'.split(
    ' ',
  ),
)
const superChars = '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ',
  subChars = '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜₓ'
const glyph = (char: string, upright = false): Node => ({
  kind: 'glyph',
  char: char === '-' ? '−' : char,
  upright,
})
function row(items: Node[]): Node {
  return items.length === 1 ? items[0] : { kind: 'row', items }
}
export const largeSymbol = (c: string) => '∫∬∭∮∯∑∏∐⋂⋃'.includes(c)
export function normalizeMath(input: string) {
  return input
    .replace(/[𝑀-𝟿𝐀-𝑿ℎ]/gu, (c) => c.normalize('NFKC'))
    .replace(/[\u2061\u2062\u2063\u200b\ufeff]/g, '')
    .replace(new RegExp('[' + superChars + ']+', 'gu'), (x) => '^{' + x.normalize('NFKC') + '}')
    .replace(new RegExp('[' + subChars + ']+', 'gu'), (x) => '_{' + x.normalize('NFKC') + '}')
    .replace(/\\(?:rm|bf|it|cal|sf|normalfont)\b/g, ' ')
    .replace(/\u2212/g, '-')
    .replace(/[＝＋／（），]/g, (c) => c.normalize('NFKC'))
    .replace(
      /\\(?:big|Big|bigg|Bigg)[lrm]?\b|\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|mathrmstyle)\b/g,
      ' ',
    )
}
// A recursive-descent reader uses one pass over a bounded token stream.
export function parseMath(input: string): Node {
  if (input.length > 2400) throw Error('单条公式过长，请拆成几行。')
  const tokens = normalizeMath(input).match(/\\[a-zA-Z]+|\\[^]|\s+|./gu) ?? []
  let i = 0,
    depth = 0,
    upright = false,
    spacesMatter = false
  function peek() {
    while (!spacesMatter && /^\s+$/.test(tokens[i] ?? '')) i++
    return tokens[i] || ''
  }
  function take() {
    const token = peek()
    if (!token) throw Error('公式还没有写完。')
    i++
    return token
  }
  function expect(c: string) {
    if (take() !== c) throw Error('缺少「' + c + '」。')
  }
  function nest<T>(fn: () => T) {
    if (++depth > 30) throw Error('公式嵌套太深，请拆开书写。')
    const out = fn()
    depth--
    return out
  }
  function group(end: string) {
    const node = seq([end])
    expect(end)
    return node
  }
  function name() {
    expect('{')
    let s = ''
    while (peek() !== '}') s += take()
    expect('}')
    return s
  }
  function arg(): Node {
    return nest(() => atom(take()))
  }
  function fence() {
    const c = take()
    const ch =
      c === '.'
        ? ''
        : c.startsWith('\\')
          ? Object.hasOwn(commands, c.slice(1))
            ? commands[c.slice(1)]
            : c.slice(1)
          : c
    if (!'()[]{}⟨⟩||‖⌈⌉⌊⌋'.includes(ch) || ch.length > 1) throw Error('不支持的定界符 ' + c)
    return ch
  }
  function matrix(env: string): Node {
    if (!envs.has(env)) throw Error('暂不支持 ' + env + ' 环境。')
    if (env === 'array' || env === 'alignedat') name()
    const rows: Node[][] = [[]]
    let cells = 0
    while (true) {
      if (++cells > 144 || rows.length > 24) throw Error('矩阵太大，请拆开书写。')
      rows.at(-1)!.push(seq(['&', '\\\\', '\\end']))
      const t = take()
      if (t === '&') continue
      if (t === '\\\\') {
        if (peek() === '[') {
          i++
          group(']')
        }
        if (peek() !== '\\end') {
          rows.push([])
          continue
        }
        i++
      }
      if (name() !== env) throw Error('公式环境的开始和结束标记不一致。')
      break
    }
    return { kind: 'matrix', env, rows }
  }
  function atom(c: string): Node {
    if (c === '{') return group('}')
    if (['}', '_', '^', '&', '\\\\', '$', '\\right', '\\end'].includes(c))
      throw Error('请检查「' + c + '」附近的写法。')
    if (/^\s+$/.test(c) || c === '~') return { kind: 'space', em: 0.3 }
    if (c === '√' || c === '\\sqrt') {
      let order: Node | undefined
      if (peek() === '[') {
        i++
        order = group(']')
      }
      let radicand: Node
      if (c === '√' && peek() === '(') {
        i++
        radicand = group(')')
      } else radicand = arg()
      return { kind: 'root', order, radicand }
    }
    if (!c.startsWith('\\')) return glyph(c, upright)
    const cmd = c.slice(1)
    if (cmd === 'left') {
      const left = fence()
      const base = group('\\right')
      return { kind: 'fence', left, right: fence(), base }
    }
    if (cmd === 'begin') return matrix(name())
    if (['frac', 'dfrac', 'tfrac', 'cfrac', 'binom', 'dbinom', 'tbinom'].includes(cmd))
      return { kind: 'fraction', num: arg(), den: arg(), binom: cmd.endsWith('binom') }
    if (decor.has(cmd)) return { kind: 'accent', mark: cmd, base: arg() }
    if (['overset', 'underset', 'stackrel'].includes(cmd)) {
      const script = arg()
      return {
        kind: 'scripts',
        base: arg(),
        limits: true,
        ...(cmd === 'underset' ? { sub: script } : { sup: script }),
      }
    }
    if (styles.has(cmd)) {
      if (cmd === 'operatorname' && peek() === '*') i++
      const prev = upright,
        oldSpace = spacesMatter
      upright = !['mathit', 'mathnormal', 'boldsymbol'].includes(cmd)
      peek()
      spacesMatter = cmd.startsWith('text') || cmd === 'mbox'
      const base = arg()
      upright = prev
      spacesMatter = oldSpace
      if (cmd === 'mathbb' && base.kind === 'glyph' && 'RCQZNHP'.includes(base.char))
        return glyph('ℝℂℚℤℕℍℙ'['RCQZNHP'.indexOf(base.char)])
      if (cmd === 'mathcal' && base.kind === 'glyph' && 'EFHLR'.includes(base.char))
        return glyph('ℰℱℋℒℛ'['EFHLR'.indexOf(base.char)])
      return base
    }
    if (functions.has(cmd))
      return row(Array.from(cmd === 'bmod' ? 'mod' : cmd, (ch) => glyph(ch, true)))
    if (Object.hasOwn(commands, cmd)) return glyph(commands[cmd], upright)
    if (Object.hasOwn(spaces, cmd)) return { kind: 'space', em: spaces[cmd] }
    if (['{', '}', '%', '&', '#', '$', '_', '|'].includes(cmd))
      return glyph(cmd === '|' ? '‖' : cmd)
    throw Error('暂不认识 ' + c + '，可改用对应符号。')
  }
  function seq(stop: string[]): Node {
    const items: Node[] = []
    while (peek() && !stop.includes(peek())) {
      const token = take(),
        base = nest(() => atom(token))
      let limits =
        ['\\lim', '\\max', '\\min', '\\sup', '\\inf', '\\limsup', '\\liminf'].includes(token) ||
        (base.kind === 'glyph' && '∑∏∐⋃⋂'.includes(base.char))
      let sub: Node | undefined, sup: Node | undefined
      if (['\\limits', '\\nolimits'].includes(peek())) limits = take() === '\\limits'
      while (['_', '^', "'", '′', '″'].includes(peek())) {
        const op = take()
        if (op === '_' || op === '^') {
          if (op === '_' ? sub : sup) throw Error('同一位置有多个上下标，请用花括号分组。')
          if (op === '_') sub = arg()
          else sup = arg()
        } else {
          const p = glyph(op === '″' ? '″' : '′')
          sup = sup ? row([sup, p]) : p
        }
      }
      items.push(sub || sup ? { kind: 'scripts', base, sub, sup, limits } : base)
    }
    return row(items)
  }
  if (!tokens.length) throw Error('请输入公式。')
  const out = seq([])
  if (out.kind === 'row' && !out.items.length) throw Error('请输入公式。')
  return out
}
