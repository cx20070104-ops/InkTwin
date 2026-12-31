import test from 'node:test'
import assert from 'node:assert/strict'
import { inferSpacing, suggestedSpacing } from '../src/hand-spacing.ts'

function row(pitch, side = 80, text = '春风吹过山间小路') {
  const row = {}
  return Array.from(text, (char, index) => ({
    char,
    position: { row, index, side, center: (index + 0.5) * pitch * side },
  }))
}

test('Use the same normalized spacing at different scan resolutions', () => {
  const samples = [...row(1.25), ...row(1.25, 24)].reverse()
  const p = inferSpacing(samples)
  assert.deepEqual(p, { pitch: 1.25, lines: 2, pairs: 14 })
  assert.equal(suggestedSpacing(p, 40), 2)
  assert.equal(suggestedSpacing(p, 60), 3)
  assert.equal(suggestedSpacing({ pitch: 2 }, 60), 9)
  assert.equal(suggestedSpacing({ pitch: 0.7 }, 60), -2)
})
test('Do not learn spacing across omitted characters, equations or isolated samples', () => {
  const a = row(1.25),
    b = row(1.25, 80, '春风吹x山间小路')
  a.splice(2, 1)
  assert.equal(inferSpacing([...a, ...b, { char: '天' }]).pairs, 10)
  assert.equal(inferSpacing(a), undefined)
  assert.equal(inferSpacing([...row(1.9), ...row(0.8)]), undefined)
  assert.equal(inferSpacing(row(1.2, 80, 'x2y3z4AB')), undefined)
  assert.equal(inferSpacing([...row(1.25), ...row(1.25, 3)]), undefined)
})
