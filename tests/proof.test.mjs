import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  topClasses,
  decodeGreedy,
  eligible,
  profileKey,
  selectedPlan,
  recommendation,
} from '../src/proof.ts'

test('OCR collapses adjacent duplicates and respects a CTC blank between repeats', () => {
  const logits = new Float32Array([0, 0.9, 0.1, 0, 0.8, 0.2, 1, 0, 0, 0, 0.7, 0.3, 0, 0.1, 0.9, 1, 0, 0])
  const text = decodeGreedy(topClasses(logits, 3), ['', '山', '水'])
  assert.equal(text.word, '山山水')
  assert.ok(Math.abs(text.score - (0.9 + 0.7 + 0.9) / 3) < 1e-6)
  assert.throws(() => topClasses(logits, 5))
  assert.throws(() => topClasses(logits, 0))
})
test('review preserves original specimens and scopes corrections to the document and profile', () => {
  const style = { id: 'demo', variants: { 水: [{}] }, refinement: { engine: 'student' } }
  const choices = { 山: 'base' }
  const doc = { review: { profile: profileKey(style), choices } }
  assert.deepEqual(eligible('山水山川水2a!水', style), [
    { char: '山', count: 2 },
    { char: '川', count: 1 },
  ])
  assert.deepEqual(selectedPlan(doc, style), choices)
  assert.deepEqual(selectedPlan({}, style), {})
  for (const other of [
    { ...style, id: 'different' },
    { ...style, refinement: { engine: 'student', disabled: true } },
    { ...style, refinement: undefined },
  ])
    assert.deepEqual(selectedPlan(doc, other), {})
})
test('a fallback needs consistent readings, and an already readable form is preserved', () => {
  const input = (kind, words) => ({
    kind,
    readings: Array.from(words, (word) => ({ word, score: 0.9 })),
  })
  const good = input('transfer', '山山'),
    base = input('base', '山山'),
    wrong = input('current', '川出')
  assert.equal(recommendation([wrong, base, good], '山'), 'transfer')
  assert.equal(recommendation([wrong, base, input('transfer', '山川')], '山'), 'base')
  assert.equal(recommendation([input('current', '川山'), good, base], '山'), undefined)
  assert.equal(recommendation([wrong, input('base', '山')], '山'), undefined)
  assert.equal(recommendation([good, base], '山'), undefined)
})
