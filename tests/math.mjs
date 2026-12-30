// Generate fixtures with python3 tests/formulas.py first.
import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import { PDFDocument } from 'pdf-lib'
import assert from 'node:assert/strict'
import { analyzeMath } from '../src/math/document.ts'
import { mathBox } from '../src/math/box.ts'
import { science, templates } from '../src/math/examples.ts'
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const out = resolve('.local/qa/formulas')
const labels = JSON.parse(await readFile(resolve(out, 'labels.json'), 'utf8'))
const context = await chromium.launchPersistentContext(resolve(out, 'chrome-tests'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: out,
  viewport: { width: 1366, height: 950 },
  args: ['--disable-sync', '--disable-background-networking', '--no-first-run'],
})
const p = context.pages()[0] || (await context.newPage()),
  errors = [],
  files = new Set()
const el = (s) => p.locator(s),
  click = (name) => p.getByRole('button', { name, exact: true }).click()
const shot = (name) => p.screenshot({ path: resolve(out, name + '.png') })
const waitPaper = async () => {
  await el('#paper canvas').waitFor()
  await p.waitForLoadState('networkidle')
}
const savePage = async (name) => {
  const img = await el('#paper canvas').evaluate((c) => c.toDataURL())
  await writeFile(resolve(out, name + '.png'), Buffer.from(img.split(',')[1], 'base64'))
}
p.setDefaultTimeout(60000)
p.on('pageerror', (e) => errors.push(e.message))
p.on('request', (r) => {
  if (!r.url().startsWith('http')) return
  if (r.method() !== 'GET' || !r.url().startsWith(url)) errors.push(r.url())
  if (r.url().includes('assets/mfr')) files.add(r.url())
})
const text = () => el('#text').inputValue()
const idle = () => el('#progress').waitFor({ state: 'hidden' })
const close = () => el('#close').click()
const pick = async (file) => {
  await el('#document-file').setInputFiles(resolve(out, file))
  if (
    (await el('#dialog-title').innerText()) === '替换当前文稿？' &&
    (await el('#modal').isVisible())
  )
    await click('替换文稿')
  await idle()
  await waitPaper()
  return await text()
}
const output = async (name) => {
  const download = p.waitForEvent('download')
  await el('#save').click()
  const path = resolve(out, name + '.pdf')
  await (await download).saveAs(path)
  await idle()
  const pdf = await PDFDocument.load(await readFile(path))
  assert.equal(pdf.getPageCount(), Number((await el('#page-number').innerText()).split('/')[1]))
  assert.ok(Math.abs(pdf.getPage(0).getHeight() - 841.89) < 0.2)
}
const inside = async () =>
  assert.ok(await el('#content').evaluate((d) => d.scrollWidth <= d.clientWidth + 1))
const scan = async () => {
  await el('#m-run').click()
  await p.waitForFunction(() => !document.querySelector('#m-run').disabled, null, {
    timeout: 190000,
  })
  const log = await el('#m-log').textContent()
  assert.equal(log, '')
  assert.ok(await el('#m-preview').isVisible(), await el('#m-prompt').innerText())
  return await el('#m-code').inputValue()
}
const signature = (s) =>
  mathBox(s).marks.map((m) => [m.type, m.char, +m.y.toFixed(2), +m.h.toFixed(2)])
try {
  await p.goto(url)
  await waitPaper()
  await el('#science').click()
  await waitPaper()
  assert.equal(await text(), science)
  assert.equal(await el('#math-status').innerText(), '7 条公式')
  assert.equal(await el('#page-number').innerText(), '1 / 1')
  await shot('science')
  await savePage('physics')
  await output('physics')
  await el('#math-status').click()
  for (const [i, [name]] of templates.entries()) {
    await el('#m-template').selectOption(String(i))
    assert.ok(await el('#m-preview').isVisible(), name)
  }
  await el('#m-template').selectOption('0')
  await p.waitForTimeout(200)
  await shot('live')
  await p.setViewportSize({ width: 320, height: 740 })
  await inside()
  await shot('editor-small')
  await p.setViewportSize({ width: 1366, height: 950 })
  await el('#m-code').fill('\\sqrt{')
  assert.ok(await el('#actions .primary').isDisabled())
  await el('#m-code').fill('\\(\\alpha=3\\)')
  await click('保存修改')
  assert.ok((await text()).includes('$\\alpha=3$'))
  await el('#undo').click()
  assert.equal(await text(), science)
  await el('#redo').click()
  assert.ok((await text()).includes('$\\alpha=3$'))
  await el('#math-status').click()
  await click('删除公式')
  assert.equal(analyzeMath(await text()).formulas.length, 6)
  await el('#text').fill('$$\\frac{1}{}$$')
  await el('#save').click()
  assert.match(await el('#dialog-title').innerText(), /待核对/)
  await click('检查公式')
  await el('#m-code').fill('\\frac{1}{2}')
  await el('#m-code').press('Control+Enter')
  assert.equal(await text(), '$$\\frac{1}{2}$$')
  await el('#paper canvas').dblclick({
    position: { x: (await el('#paper canvas').boundingBox()).width / 2, y: 82 },
  })
  await el('#m-code').waitFor({ timeout: 3500 })
  assert.equal(await el('#m-code').inputValue(), '\\frac{1}{2}')
  await close()
  console.log('PASS templates, 320px, edit, preview, undo, redo, syntax, keyboard and export')
  const word = await pick('equations.docx')
  console.log('DOCX', word.slice(0, 440))
  assert.equal(analyzeMath(word).formulas.length, 7)
  assert.doesNotMatch(word, /待核对/)
  for (const key of ['\\sqrt{\\frac', '\\vec{F}', '\\limits', '\\begin{matrix}', '\\lim', '\\sin'])
    assert.ok(word.includes(key), key)
  await savePage('word')
  await output('word')
  const bad = await pick('unsupported.docx')
  assert.equal(bad.match(/待核对/g)?.length, 2)
  assert.ok(bad.includes('保留这段内容。$F=ma$'))
  console.log('PASS Word OMML and unsupported structures')
  assert.equal(files.size, 0)
  const pdf = await pick('two-pages.pdf')
  console.log('PDF', pdf.slice(0, 220))
  assert.ok(pdf.includes('Quadratic equations'))
  const marker = pdf.match(/\[图(\d+)\]/g)?.[2] || 'Quadratic equations'
  await el('#text').evaluate((area, marker) => {
    const i = area.value.indexOf(marker)
    area.setSelectionRange(i, i + marker.length)
  }, marker)
  await el('#formula').click()
  if (!(await el('#m-scan').evaluate((d) => d.open))) await el('#m-scan summary').click()
  await el('#m-origin').selectOption('pdf')
  await el('#m-pages').waitFor()
  assert.equal(await el('#m-page').getAttribute('max'), '2')
  await el('#m-page').fill('2')
  await el('#m-page').press('Enter')
  await p.waitForFunction(
    () =>
      document.querySelector('#m-page').value === '2' && !document.querySelector('#m-area').hidden,
  )
  const canvas = el('#m-crop')
  await canvas.evaluate((c) => c.scrollIntoView({ block: 'start' }))
  const r = await canvas.boundingBox()
  await p.mouse.move(r.x + r.width * 0.13, r.y + r.height * 0.27)
  await p.mouse.down()
  await p.mouse.move(r.x + r.width * 0.87, r.y + r.height * 0.46, { steps: 7 })
  await p.mouse.up()
  await shot('pdf-crop')
  const recognized = await scan()
  console.log('Crop result', recognized)
  assert.deepEqual(signature(recognized), signature(labels[2]))
  await click('替换选区')
  assert.ok((await text()).includes(recognized))
  assert.ok(!(await text()).includes(marker))
  await el('#undo').click()
  assert.equal(await text(), pdf)
  assert.equal(files.size, 4)
  console.log('PASS picked and replaced a single formula from page 2 of a PDF')
  await el('#text').fill('')
  await el('#formula').click()
  const inputs = []
  for (const [n, source] of labels.entries()) {
    if (!(await el('#m-scan').evaluate((d) => d.open))) await el('#m-scan summary').click()
    await el('#m-file').setInputFiles(
      resolve(out, 'formula-' + String(n).padStart(2, '0') + '.png'),
    )
    await canvas.waitFor()
    const start = Date.now(),
      tex = await scan()
    const match = JSON.stringify(signature(tex)) === JSON.stringify(signature(source))
    inputs.push({ source, tex, match, ms: Date.now() - start })
    console.log(n, tex, match)
  }
  await writeFile(resolve(out, 'ocr.json'), JSON.stringify(inputs, null, 2))
  assert.ok(inputs.every((s) => s.match))
  await el('#m-scan summary').click()
  await el('#m-file').setInputFiles(resolve(out, 'empty.png'))
  await canvas.waitFor()
  await el('#m-run').click()
  await p.waitForFunction(() => document.querySelector('#m-log').textContent.includes('白底'))
  await el('#m-scan summary').click()
  await click('插入文稿')
  assert.deepEqual(
    signature(analyzeMath(await text()).formulas[0].source),
    signature(labels.at(-1)),
  )
  await el('#formula').click()
  await el('#m-scan summary').click()
  await el('#m-file').setInputFiles(resolve(out, 'formula-09.png'))
  await canvas.waitFor()
  await el('#m-run').click()
  await close()
  await el('#formula').click()
  await el('#m-code').fill('x+y=0')
  await p.waitForTimeout(800)
  assert.equal(await el('#m-code').inputValue(), 'x+y=0')
  await close()
  assert.deepEqual(errors, [])
  console.log('PASS 12 synthetic formulas, blank input, cancellation, lazy loading and no uploads')
} catch (e) {
  await shot('problem')
  console.error(e.stack?.slice(0, 1000))
  process.exitCode = 1
} finally {
  await context.close()
}
