import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { initTransfer, encodeWriter, decodeWriter } from '../src/transfer.ts'
import assert from 'node:assert/strict'
import { wrap, paginate } from '../src/layout.ts'
import { defaults, pageWidth, pageHeight, random } from '../src/core.ts'
import { partition } from '../src/vision.ts'
import { fit } from '../src/style.ts'
import { readOrder, decodeText } from '../src/import.ts'
import { components } from '../src/detection.ts'
test('Chinese, Latin and wide Unicode wrap without character loss or overflow', () => {
  const text = '欢迎试用InkTwin。😀你觉得如何？' + 'NOTE'.repeat(44)
  for (const width of [155, 350, 640]) {
    const lines = wrap(text, width, 32, 2)
    assert.equal(lines.map((l) => l.text).join(''), text)
    for (const row of lines) assert.ok(row.width <= width + 0.01)
  }
})
test('Mixed figures and body stay on A4, even at maximum layout dimensions', () => {
  const doc = {
    text: '标题\n一、正文\n' + '试试这行文字。\n'.repeat(40) + '[图1]\n[图2]\n最后一行',
    figures: [
      { id: 1, width: 100, image: { width: 900, height: 200 } },
      { id: 2, width: 100, image: { width: 300, height: 1500 } },
    ],
  }
  for (const size of [21, 34, 48])
    for (const rhythm of [1.45, 1.75, 2.45]) {
      const pages = paginate(doc, { ...defaults, size, rhythm, margin: 140 })
      assert.ok(pages.length > 1)
      const runs = pages.flat()
      assert.equal(runs.filter((r) => r.type === 'image').length, 2)
      for (const r of runs) {
        assert.ok(r.x >= 0 && r.y >= 0)
        assert.ok(r.x + (r.w ?? r.width) <= pageWidth)
        assert.ok(r.y + (r.h ?? r.size * 0.6) <= pageHeight)
      }
    }
})
test('Blank pages do not trail the result', () => {
  assert.equal(paginate({ text: '第一段\n\n\n', figures: [] }, defaults).length, 1)
  assert.equal(paginate({ text: '', figures: [] }, defaults).length, 1)
})
test('Character partition respects valleys and keeps cuts ordered', () => {
  const profile = Array.from({ length: 180 }, (_, i) => (i % 60 < 50 ? 100 : 0))
  const cuts = partition(profile, Array.from('日月光'))
  assert.equal(cuts.length, 4)
  assert.equal(cuts[0], 0)
  assert.equal(cuts.at(-1), 180)
  for (const i of cuts.slice(1, -1)) assert.equal(profile[i], 0)
})
test('The style adapter learns content-conditioned offsets, not a random font', () => {
  const data = Array.from({ length: 12 }, (_, i) => [i % 2 ? 1 : -1, 0, 0, 0, 0, 0, 0, 0, 0])
  const fields = data.map((v) => Array(72).fill(v[0] * 0.5 + 1))
  const trained = fit(data, fields, Array(data.length).fill(1))
  assert.equal(trained.field.length, 72)
  assert.ok(trained.adapter[0][0] > 0.35)
  assert.ok(Math.abs(trained.field[0] - 1) < 0.01)
})
test('PDF text order, BOM decoding, deterministic stroke noise', () => {
  assert.equal(
    readOrder([
      { x: 45, y: 11, h: 15, w: 15, text: '字' },
      { x: 30, y: 10, h: 15, w: 15, text: '文' },
    ])[0].text,
    '文字',
  )
  assert.equal(decodeText(new Uint8Array([255, 254, 65, 0])), 'A')
  const a = random(42),
    b = random(42)
  for (let i = 0; i < 60; i++) assert.equal(a(), b())
})
test('Text box extraction ignores isolated low-confidence islands', () => {
  const data = new Float32Array(128 * 96)
  for (let y = 12; y < 28; y++) for (let x = 25; x < 90; x++) data[y * 128 + x] = 0.9
  data[1] = 0.92
  const boxes = components(data, 128, 96)
  assert.equal(boxes.length, 1)
  assert.ok(boxes[0].w > 65)
  assert.ok(boxes[0].h > 16)
})

test('Browser Transfer decoder matches the exported PyTorch checkpoint', async () => {
  const params = await readFile('public/transfer-v1.bin')
  initTransfer(params.buffer.slice(params.byteOffset, params.byteOffset + params.byteLength))
  const vector = (n, w, j) => Float32Array.from({ length: n }, (_, i) => ((w * i + j) % 251) / 250)
  const a = vector(2304, 13, 3),
    b = vector(2304, 7, 5),
    c = vector(2304, 19, 1)
  const f = Array.from(vector(72, 11, 2), (v) => v * 2 - 1)
  const code = encodeWriter([a], [b], [f], [1])
  const pred = decodeWriter(c, code)
  const reference = JSON.parse(await readFile('tests/transfer-reference.json', 'utf8'))
  assert.equal(code.length, 48)
  assert.equal(pred.length, 72)
  const error = Math.max(...pred.map((v, i) => Math.abs(v - reference[i])))
  assert.ok(error < 1e-5, 'maximum absolute difference ' + error)
})
