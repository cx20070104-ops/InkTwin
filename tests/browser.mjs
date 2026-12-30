import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { readFile, mkdir } from 'node:fs/promises'
import { PDFDocument } from 'pdf-lib'
import assert from 'node:assert/strict'
const dir = resolve('.local/qa')
await mkdir(dir, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const ctx = await chromium.launchPersistentContext(resolve('.local/qa/chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  acceptDownloads: true,
  downloadsPath: dir,
  viewport: { width: 1440, height: 900 },
  args: [
    '--no-first-run',
    '--disable-background-networking',
    '--no-default-browser-check',
    '--disable-sync',
  ],
})
const page = ctx.pages()[0] || (await ctx.newPage())
const errors = [],
  failures = [],
  external = []
page.on('pageerror', (e) => {
  errors.push(e)
  console.error('PAGE', e)
})
page.on('console', (m) => {
  if (['error', 'warning'].includes(m.type())) console.log('console', m.type(), m.text().slice(0, 260))
})
page.on('request', (req) => {
  if (req.url().startsWith('http') && (!req.url().startsWith(url) || req.method() !== 'GET'))
    external.push(req.method() + ' ' + req.url())
})
page.on('response', (r) => {
  if (!r.ok() && r.status() !== 304) console.log('HTTP', r.status(), r.url())
})
const loc = (sel) => page.locator(sel),
  shot = (name) => page.screenshot({ path: resolve(dir, name + '.png'), animations: 'disabled' })
const click = (sel) => loc(sel).click(),
  btn = (label) => page.getByRole('button', { name: label, exact: true }).click()
const wait = async () => {
  await loc('#progress').waitFor({ state: 'hidden' })
  await page.waitForTimeout(220)
}
const test = async (name, fn) => {
  try {
    console.time(name)
    await fn()
    console.timeEnd(name)
    console.log('PASS', name)
  } catch (e) {
    failures.push(name)
    console.log(
      'FAIL',
      name,
      e.message.slice(0, 540),
      await loc('#toast').textContent(),
      await loc('#feedback').textContent(),
    )
    await shot('fail-' + name)
    await page.keyboard.press('Escape')
    await page.reload()
    await loc('#paper canvas').waitFor()
  }
}
async function selection(file) {
  await loc('#document-file').setInputFiles(resolve(dir, file))
  if (await loc('#modal').isVisible()) await btn('替换文稿')
  await wait()
  return await loc('#text').inputValue()
}
async function download(id, name) {
  const saved = page.waitForEvent('download', { timeout: 90000 })
  await click(id)
  const d = await saved
  await d.saveAs(resolve(dir, name))
  await wait()
}
page.setDefaultTimeout(process.env.TEST_URL ? 120000 : 24000)
try {
  await page.goto(url, { timeout: 60000 })
  await loc('#paper canvas').waitFor({ timeout: 90000 })
  await page.waitForLoadState('networkidle')
  await test('layout', async () => {
    for (const [width, height] of [
      [1440, 900],
      [1024, 768],
      [910, 620],
      [820, 1180],
      [768, 1024],
      [390, 844],
      [320, 670],
    ]) {
      await page.setViewportSize({ width, height })
      await page.waitForTimeout(160)
      for (const view of width <= 900 ? ['settings', 'editor', 'preview'] : ['preview']) {
        if (width <= 900) await click('button[data-view=' + view + ']')
        if ([1440, 1024, 390, 320].includes(width)) await shot(view + width)
        const spills = await page.evaluate(() =>
          Array.from(document.querySelectorAll('body,.nav,aside,.work,.mobile'))
            .filter((n) => n.clientWidth > 0 && n.scrollWidth > n.clientWidth + 2)
            .map((n) => n.className),
        )
        assert.deepEqual(spills, [])
      }
    }
    await page.setViewportSize({ width: 1440, height: 900 })
  })
  await page.setViewportSize({ width: 1440, height: 900 })
  await test('PDF-export', async () => {
    await download('#save', 'output.pdf')
    const pdf = await PDFDocument.load(await readFile(resolve(dir, 'output.pdf')))
    assert.equal(pdf.getPageCount(), 1)
    assert.ok(Math.abs(pdf.getPage(0).getWidth() - 595.28) < 0.1)
    await click('#more')
    await download('[data-save=png]', 'output.png')
  })
  await test('DOCX', async () => {
    const text = await selection('note.docx')
    console.log(text)
    assert.match(text, /系统示意图/)
    assert.match(text, /\[图1\]/)
    await shot('docx')
  })
  await test('PDF', async () => {
    const text = await selection('note.pdf')
    console.log(text)
    assert.match(text, /第二页/)
    assert.match(text, /\[图1\]/)
    await shot('pdf')
  })
  await test('OCR', async () => {
    const text = await selection('scan.pdf')
    console.log(text)
    assert.match(text, /春天/)
    assert.match(text, /山水/)
  })
  await test('profile', async () => {
    await loc('#text').fill(
      '我的日记\n春天的风从哪里来\n我在纸上写下今天\n山水之间日月星光\n这行文字来自字形模型，学习让它发生改变。',
    )
    await click('#learn')
    await loc('#sample-file').setInputFiles(resolve(dir, 'j7.png'))
    await loc('#lines .text-input').first().waitFor({ timeout: 90000 })
    await page.waitForFunction(
      () =>
        !document.querySelector('#lines')?.inert &&
        document.querySelector('#ocr') &&
        !document.querySelector('#ocr').disabled,
      null,
      { timeout: 90000 },
    )
    await shot('sample')
    const rows = await loc('#lines .text-input').evaluateAll((ls) => ls.map((l) => l.value))
    console.log('Recognized', rows)
    assert.equal(rows.length, 3)
    const text = ['春天的风从哪里来', '我在纸上写下今天', '山水之间日月星光']
    for (const [i, line] of text.entries()) await loc('#lines .text-input').nth(i).fill(line)
    await btn('提取字形')
    await shot('review')
    assert.equal(await loc('.sample-grid button').count(), 24)
    if (!process.env.SKIP_DEEP) await loc('#deep').check()
    await loc('#remember').check()
    await btn('学习并应用')
    await page.waitForFunction(
      () => !document.querySelector('#modal').open || !document.querySelector('#feedback').hidden,
      null,
      { timeout: 180000 },
    )
    assert.equal(await loc('#feedback').textContent(), '')
    await wait()
    await shot('personalized')
    console.log('coverage', await loc('#coverage').textContent())
    assert.match(await loc('#coverage').textContent(), /原笔迹 2[4-9]/)
    await click('#more')
    await download('[data-save=png]', 'handwriting.png')
    await page.reload()
    await loc('#manage').waitFor({ timeout: 90000 })
    await click('#manage')
    const n = await loc('.manage-line').count()
    assert.ok(n > 0)
    for (let i = n; i > 0; --i) {
      await loc('.manage-line .danger').first().click()
      await btn('确认删除')
      await page.waitForFunction((n) => document.querySelectorAll('.manage-line').length === n, i - 1)
    }
    await page.reload()
    await loc('#paper canvas').waitFor()
    await page.waitForLoadState('networkidle')
    assert.equal(await loc('#manage').isVisible(), false)
  })
  await test('pages', async () => {
    await selection('note.txt')
    assert.match(await loc('#page-number').textContent(), /^1 \/ [2-9]/)
    await click('#next')
    assert.match(await loc('#page-number').textContent(), /^2/)
    await download('#save', 'many.pdf')
    const pdf = await PDFDocument.load(await readFile(resolve(dir, 'many.pdf')))
    assert.equal(pdf.getPageCount(), Number((await loc('#page-number').textContent()).split('/')[1]))
  })
  await test('figure', async () => {
    await click('#new-doc')
    if (await loc('#modal').isVisible()) await btn('替换文稿')
    await loc('#image-file').setInputFiles(resolve(dir, 'figure.png'))
    await wait()
    assert.equal(await loc('#text').inputValue(), '[图1]')
    await click('.figure-row button:first-child')
    await click('#detect')
    await page.waitForFunction(() => !document.querySelector('#detect').disabled, null, {
      timeout: 60000,
    })
    const labels = await loc('#annotations .text-input').evaluateAll((ls) => ls.map((l) => l.value))
    console.log('Labels', labels)
    await shot('labels')
    assert.deepEqual(labels, ['输入', '处理', '输出'])
    await loc('#as-sketch').uncheck()
    await btn('应用到文稿')
    await wait()
    await click('.figure-row .icon')
    await click('#undo')
    assert.equal(await loc('#text').inputValue(), '[图1]')
  })
  console.log({ failures, external: external.slice(0, 10), errors: errors.length })
  assert.deepEqual(failures, [])
  assert.equal(errors.length, 0)
  if (!process.env.TEST_URL) assert.deepEqual(external, [])
} finally {
  await ctx.close()
}
