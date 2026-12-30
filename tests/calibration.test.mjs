import test from 'node:test'
import assert from 'node:assert/strict'
import { calibrate, adjust } from '../src/calibrate.ts'
import { shapeDistance, distinctHan } from '../src/style.ts'
import { mapping } from '../src/practice.ts'
import { nativeStyle, tuneSplit } from '../src/refine.ts'

test('Separate four groups, deduplicate Han and exclude numerals and operators', () => {
  assert.equal(
    distinctHan(Array.from('式2力÷式学3Ω', (char) => ({ char })))
      .map((g) => g.char)
      .join(''),
    '式力学',
  )
  assert.throws(() => tuneSplit(31))
  assert.deepEqual(tuneSplit(32), { train: 8, validation: 4, audit: 4 })
  assert.deepEqual(tuneSplit(48), { train: 16, validation: 8, audit: 8 })
  for (let n = 32; n <= 600; n++) {
    const { train, validation, audit } = tuneSplit(n)
    assert.ok(
      train <= 32 && validation <= 12 && audit === validation && 16 + train + validation + audit <= n,
    )
  }
})

test('Projection maps all fiducials and rejects a degenerate scan', () => {
  const quad = [
    { x: 87, y: 16 },
    { x: 700, y: 40 },
    { x: 846, y: 1001 },
    { x: 63, y: 996 },
  ]
  const map = mapping(quad)
  for (const [i, [u, v]] of [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ].entries()) {
    const p = map(u, v)
    assert.ok(Math.hypot(p.x - quad[i].x, p.y - quad[i].y) < 1e-5)
  }
  assert.throws(() => mapping(quad.map(() => quad[0])))
})
const line = (dx = 0) =>
  Float32Array.from(
    { length: 2304 },
    (_, i) => +(i % 48 >= 15 + dx && i % 48 < 22 + dx && i > 240 && i < 1900),
  )
test('Normalized stroke distance penalizes an empty prediction even if the reference is faint', () => {
  const target = line().map((v) => v * 0.1)
  assert.ok(shapeDistance(line(), target) < 1e-6)
  assert.ok(shapeDistance(line(6), target) > 0.2)
  assert.equal(shapeDistance(new Float32Array(2304), target), 2)
})
test('An already correct validation set rejects training movement and restores the original writer', async () => {
  const pair = (dx) => ({ source: line(), target: line(dx), field: Array(72).fill(0), pen: 0 })
  const batch = (n, dx) => Array.from({ length: n }, () => pair(dx))
  const { params, tuning } = await calibrate(batch(8, 1), batch(4, 0), () => {})
  assert.deepEqual(params, Array(7).fill(0))
  assert.equal(tuning.selected, 0)
  assert.deepEqual(
    tuning.history.map((h) => h.accepted),
    [false, false],
  )
  const aligned = await calibrate(batch(8, 1), batch(4, 1), () => {})
  assert.ok(aligned.tuning.selected > 0)
  assert.ok(
    aligned.tuning.history[aligned.tuning.selected - 1].density < aligned.tuning.baseline.density,
  )
  const bound = adjust(Array(72).fill(100), -2, params)
  assert.equal(bound.pen, -0.72)
  assert.ok(bound.field.every((x) => x === 5))
  await assert.rejects(
    calibrate(batch(8, 1), batch(4, 1), () => {}, AbortSignal.abort()),
    { name: 'AbortError' },
  )
})
test('A public origin cannot invoke loopback Qwen, even with an injected opt-in marker', async (t) => {
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'location')
  Object.defineProperty(globalThis, 'location', {
    value: { hostname: 'example.org' },
    configurable: true,
  })
  t.after(() => {
    if (saved) Object.defineProperty(globalThis, 'location', saved)
    else delete globalThis.location
  })
  const request = t.mock.method(globalThis, 'fetch', async () => {
    throw Error('unexpected request')
  })
  await assert.rejects(nativeStyle(Array.from({ length: 16 }, () => line())), /本机 Qwen/)
  assert.equal(request.mock.callCount(), 0)
})
