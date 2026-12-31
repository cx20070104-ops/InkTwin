import test from 'node:test'
import assert from 'node:assert/strict'
import {
  initSymbols,
  loadSymbols,
  predictSymbols,
  alphabet,
  representatives,
} from '../src/math/predict.ts'

const floats = 31575 + 62 * 144
function buffer() {
  const a = new Float32Array(floats)
  a.fill(0.15, 31575)
  return a.buffer
}
const sample = Array.from(alphabet.slice(0, 16), (char) => ({
  char,
  alpha: new Float32Array(2304).fill(0.4),
}))

test('Reject truncated, nonfinite and empty-template models before inference', () => {
  assert.throws(() => initSymbols(new ArrayBuffer(100)))
  assert.throws(() => initSymbols(new Float32Array(floats).buffer))
  const a = new Float32Array(buffer())
  a[5] = NaN
  assert.throws(() => initSymbols(a.buffer))
  a[5] = 0
  a[31575] = 1.01
  assert.throws(() => initSymbols(a.buffer))
  assert.throws(() => predictSymbols(sample))
})
test('Retry a failed model once, share concurrent requests, validate observations and bounds', async (t) => {
  let requests = 0
  t.mock.method(globalThis, 'fetch', async (file, options) => {
    assert.equal(file, './math-pen-v1.bin')
    assert.ok(options.signal)
    return ++requests === 1 ? new Response('', { status: 503 }) : new Response(buffer())
  })
  await assert.rejects(loadSymbols())
  await Promise.all([loadSymbols(), loadSymbols()])
  assert.equal(requests, 2)
  const out = predictSymbols(sample)
  assert.equal(Object.keys(out).length, 62)
  assert.equal(out.x.length, 7)
  assert.ok(out.x.every(Number.isFinite))
  assert.throws(() => predictSymbols(sample.slice(1)))
  assert.throws(() => predictSymbols([sample[1], ...sample.slice(1)]))
  assert.throws(() => predictSymbols([{ ...sample[0], char: 'β' }, ...sample.slice(1)]))
  assert.throws(() =>
    predictSymbols([{ ...sample[0], alpha: new Float32Array(2304) }, ...sample.slice(1)]),
  )
  assert.throws(() =>
    predictSymbols([{ ...sample[0], alpha: new Float32Array(20) }, ...sample.slice(1)]),
  )
  assert.deepEqual(representatives(sample), sample)
  assert.equal(new Set(representatives(Array.from(alphabet))).size, 16)
})
