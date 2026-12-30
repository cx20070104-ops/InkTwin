import test from 'node:test'
import assert from 'node:assert/strict'
import { defaults, pageHeight, pageWidth } from '../src/core.ts'
import { paginate } from '../src/layout.ts'
import { analyzeMath, formulaLetters, placeholders, readable } from '../src/math/document.ts'
import { mathBox } from '../src/math/box.ts'
import { cleanPrediction } from '../src/math/recognize.ts'
import { mathSplit } from '../src/math/fit.ts'
import { sheetA, sheetB, symbolSet } from '../src/math/symbols.ts'
import { paths } from '../src/math/paths.ts'
import { templates, science } from '../src/math/examples.ts'

test('Math delimiters, Unicode superscripts and conservative automatic detection', () => {
  const t = String.raw`温度 $T=273\,\mathrm K$，速度 \(v_0\)
\[x=\sqrt{a^2+b^2}\]
$$\sum_{k=1}^n k=\frac{n(n+1)}{2}$$
v_0=t
E=mc²`
  const m = analyzeMath(t)
  assert.deepEqual(m.issues, [])
  assert.deepEqual(
    m.formulas.map((f) => f.display),
    [false, false, true, true, true, true],
  )
  assert.equal(m.formulas.at(-1).box.marks.at(-1).em, 0.68)
  assert.doesNotMatch(readable(t, m), /mathrm|sqrt|frac|sum|[$]/)
  assert.equal(formulaLetters(analyzeMath('$\\frac{a}{b}$')).join(''), 'ab')
  assert.equal(analyzeMath('$x$$y$').formulas.length, 2)
  assert.equal(analyzeMath('$ a=1 $').formulas.length, 1)
  const money = String.raw`预算 $25，实际 $30。留出 $ 15。
例子 \$x\$，$5 和 $10
https://example.org/a?q=1
2024/1/3
abc=def
[图1]
# 标题
x==2`
  assert.deepEqual(analyzeMath(money), { formulas: [], issues: [] })
})
test('Invalid or oversized markup is preserved and can be corrected', () => {
  for (const v of [
    '$$\\sqrt{x}',
    '\\(x^2',
    '\\[x',
    '$E=mc^2',
    '$$\\frac{1}{}$$',
    '$$\\unknown{x}$$',
    '$$x__1$$',
    '$$\\begin{matrix}a\\end{pmatrix}$$',
  ]) {
    const m = analyzeMath(v)
    assert.equal(m.issues.length, 1, v)
    assert.equal(m.formulas.length, 0, v)
    assert.equal(placeholders(v, m).text, v)
  }
  for (const v of [
    'x^{}',
    'x^2^3',
    '\\hat{}',
    '\\sqrt{}',
    '\\frac{}{y}',
    '\\input{/etc/hosts}',
    '\\begin{matrix}' + 'a&'.repeat(162) + 'a\\end{matrix}',
    '{'.repeat(80) + 'x' + '}'.repeat(80),
    'x'.repeat(2401),
  ]) {
    assert.throws(() => mathBox(v))
  }
})
test('The expression layout preserves non-linear structures and never merges private-use characters', () => {
  const t = String.fromCodePoint(0xf0000) + '$\\frac{x^2}{\\sqrt{y}}$'
  const m = analyzeMath(t),
    { text, slots } = placeholders(t, m)
  assert.equal(Array.from(text).length, 2)
  assert.equal(slots.has(String.fromCodePoint(0xf0000)), false)
  const marks = m.formulas[0].box.marks
  assert.deepEqual(
    marks.map((m) => m.type),
    ['glyph', 'glyph', 'root', 'glyph', 'rule'],
  )
  assert.ok(marks[0].y + marks[0].h < 0 && marks[3].y > 0)
  assert.ok(marks[1].y < marks[0].y)
  const sum = mathBox('\\sum_{i=0}^n i').marks
  assert.ok(sum.find((m) => m.char === 'n').y < sum.find((m) => m.char === '∑').y)
  for (const [, template] of templates) {
    const f = mathBox(template)
    assert.ok(f.top + f.bottom > 0 && f.w > 0 && Number.isFinite(f.w))
    assert.ok(f.marks.every((m) => m.x > -0.2 && m.x + m.w <= f.w + 0.0001 && m.h > 0 && m.w > 0))
  }
})
test('A4 flow accounts for tall matrices, inline fractions and wrapping on narrow pages', () => {
  for (const s of [defaults, { ...defaults, size: 48, rhythm: 1.32, margin: 134 }]) {
    const text = (
      science +
      '\n$$\\begin{bmatrix}a&b\\\\c&d\\\\-1&2\\end{bmatrix}$$\n' +
      '复杂 $\\frac{\\sum_i^n x_i}{\\sqrt[3]{x}}$ 结果。\n' +
      '$$' +
      'a+'.repeat(95) +
      'b$$\n'
    ).repeat(6)
    const math = analyzeMath(text)
    assert.equal(math.issues.length, 0)
    const pages = paginate({ text, name: '', figures: [] }, s)
    assert.ok(pages.length >= 5)
    let seen = 0
    for (const page of pages) {
      assert.ok(page.length)
      for (const r of page) {
        assert.equal(Array.from(r.text).length, r.advances.length)
        assert.ok(r.x + r.width <= pageWidth - s.margin + 1e-5)
        for (const [i, f] of r.formulas || []) {
          assert.ok(f.box.w * f.em <= r.advances[i])
          assert.ok(r.y - f.box.top * f.em >= s.margin - 4)
          assert.ok(r.y + f.box.bottom * f.em <= pageHeight - s.margin)
          if (f.display) assert.ok(Math.abs(r.x + r.width * 0.5 - pageWidth * 0.5) < 1e-4)
          seen++
        }
      }
    }
    assert.equal(seen, math.formulas.length)
  }
})
test('Formula transcription preserves names and structure after token cleanup', () => {
  assert.equal(
    cleanPrediction('T = 2 \\pi \\sqrt { \\frac { l } { g } }'),
    'T=2\\pi\\sqrt{\\frac{l}{g}}',
  )
  assert.equal(
    cleanPrediction('\\operatorname* { l i m } _ { x \\to 0 } \\operatorname { s i n } x'),
    '\\lim_{x\\to0}\\sin x',
  )
  assert.equal(cleanPrediction('\\pi r ^ 2'), '\\pi r^2')
  assert.equal(cleanPrediction('\\mathop { = } { \\bf 1 }'), '=1')
})
test('Reference sheets cover 96 distinct glyphs including digits, variables and Greek letters', () => {
  const keys = new Set(sheetA + sheetB)
  assert.equal(keys.size, 96)
  for (const c of keys) {
    assert.ok(paths[c], c)
    assert.ok(symbolSet.includes(c))
  }
  assert.throws(() => mathSplit(7))
  for (let n = 8; n <= symbolSet.length; n++) {
    const { train, valid, audit } = mathSplit(n)
    assert.equal(new Set([...train, ...valid, ...audit]).size, n)
    assert.equal(train.length + valid.length + audit.length, n)
    assert.ok(train.length >= 4 && valid.length >= 2 && audit.length >= 2)
  }
  assert.equal(mathSplit(96).train.length, 72)
})
