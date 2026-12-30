import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { initTransfer, encodeWriter, decodeWriter } from '../src/transfer.ts'
import { initRefine, distill, refine } from '../src/refine.ts'

async function weights(name) {
  const b = await readFile('public/' + name + '-v1.bin')
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)
}

test('Refinement checks the incoming weights before use', () => {
  assert.throws(() => initRefine(new ArrayBuffer(16)))
  const b = new Float32Array(126899)
  b[7] = NaN
  assert.throws(() => initRefine(b.buffer))
})

test('Browser student, local displacement and pen match PyTorch', async () => {
  initTransfer(await weights('transfer'))
  const bytes = await weights('refine')
  initRefine(bytes)
  const fixture = JSON.parse(await readFile('tests/refine-reference.json', 'utf8'))
  assert.equal(bytes.byteLength, fixture.parameters * 4)
  const vector = (n, w, j, offset = 0) =>
    Float32Array.from({ length: n }, (_, i) => (((i + offset) * w + j) % 251) / 250)
  const group = (n, w, j) => Array.from({ length: 16 }, (_, i) => vector(n, w, j, n * i))
  const a = group(2304, 13, 3),
    b = group(2304, 7, 5),
    f = group(72, 11, 2).map((row) => Array.from(row, (v) => v * 2 - 1)),
    w = Array.from(vector(16, 19, 21), (v) => v + 0.25)
  const query = vector(2304, 19, 1)
  const code = encodeWriter(a, b, f, w)
  const style = distill(a, b, f, w, code, 'j8', -0.077)
  const { field, pen } = refine(query, decodeWriter(query, code), code, style, 'j8', -0.077)
  for (const [key, values] of Object.entries({ style, field, pen: [pen] })) {
    const expected = key === 'pen' ? [fixture.pen] : fixture[key]
    const error = Math.max(...values.map((v, i) => Math.abs(v - expected[i])))
    assert.ok(error < 1e-5, key + ' absolute error ' + error)
  }
})
