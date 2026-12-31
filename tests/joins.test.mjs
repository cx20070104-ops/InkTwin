import test from 'node:test'
import assert from 'node:assert/strict'
import { joinType, vectorSample, joinIndex, textMatch, mathMatch, joinCoverage } from '../src/joins.ts'
import { mathBox } from '../src/math/box.ts'
import { paginate } from '../src/layout.ts'
import { defaults } from '../src/core.ts'
const strokes = [
  [
    [15, 9, 4234, 0.4],
    [130, 56, 4320, 0.8],
  ],
  [
    [140, 17, 4444, 0.3],
    [254, 25, 4589, 0.7],
  ],
]
const labels = ['时间', '时间差', '差值', 'dx', 'dt', 'sin', 'Δt', '∂x', 'ab', 'xy', 'xx', 'yθ']
const style = { joins: labels.map((s) => vectorSample(s, strokes)) }
const dict = joinIndex(style)
function extract(s) {
  const { marks } = mathBox(s)
  const result = []
  for (let i = 0; i < marks.length; i++) {
    const hit = mathMatch(dict, marks, i)
    if (hit) {
      result.push(hit.sample.text)
      i += hit.length - 1
    }
  }
  return result
}
test('Preserve pressure, time from first contact, and the actual pen lift', () => {
  const glyph = vectorSample('dx', strokes)
  assert.equal(glyph.strokes.length, 2)
  assert.deepEqual(
    glyph.strokes.map((s) => s.map((p) => p.slice(2))),
    [
      [
        [0, 0.4],
        [86, 0.8],
      ],
      [
        [210, 0.3],
        [355, 0.7],
      ],
    ],
  )
  assert.equal(strokes[0][0][2], 4234)
  assert.throws(() => vectorSample('dx', []))
  assert.throws(() => vectorSample('x+y', strokes))
  for (const label of [
    'd',
    '3x',
    'x y',
    'a=b',
    'x+y',
    'x_1',
    'a$b',
    'x中',
    '甲乙丙丁戊',
    '甲。',
    '∫x',
    '∑x',
    '<b>',
  ])
    assert.equal(joinType(label), undefined)
})
test('Longest seen phrase stays on a single output line and counts only matched positions', () => {
  assert.equal(textMatch(dict, Array.from('时间差值'), 0).sample.text, '时间差')
  assert.equal(textMatch(dict, Array.from('时，间'), 0), undefined)
  const a = [
    [
      { type: 'line', text: '时间差时间时' },
      { type: 'line', text: '间' },
    ],
  ]
  assert.deepEqual(joinCoverage(a, style), { rest: '时\n间\n', units: 2, direct: 5 })
  assert.equal(joinCoverage(a, { ...style, joinsDisabled: true }), undefined)
  assert.equal(joinCoverage(a, structuredClone(style)).units, 2)
})
test('Math fragments are direct same-row siblings, never geometric nearest neighbors', () => {
  for (const [s, result] of [
    ['dx+dt', ['dx', 'dt']],
    ['xx+xy', ['xx', 'xy']],
    ['\\frac{dx}{dt}', ['dx', 'dt']],
    ['\\sin(x)+\\Delta t', ['sin', 'Δt']],
    ['\\partial x', ['∂x']],
    ['\\sqrt{dx}', ['dx']],
    ['\\frac{d}{x}', []],
    ['d^{x}', []],
    ['d_{x}', []],
    ['d\\,x', []],
    ['d+x', []],
    ['d=x', []],
    ['d\\sqrt{x}', []],
    ['\\vec{d}x', []],
    ['d\\vec{x}', []],
    ['d\\mathrm{x}', []],
    ['\\begin{matrix}d&x\\\\x&y\\end{matrix}', []],
    ['q^{dx}_{dt}', ['dx', 'dt']],
  ])
    assert.deepEqual(extract(s), result, s)
  const doc = { text: '时间差，时间。\n$$\\frac{dx}{dt}=v$$\n$$\\frac{d}{x}$$', figures: [] }
  const { units, direct } = joinCoverage(paginate(doc, defaults), style)
  assert.deepEqual([units, direct], [4, 9])
})
