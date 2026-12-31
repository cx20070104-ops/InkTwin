import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { readFile, mkdir } from 'node:fs/promises'
import { unzipSync } from 'fflate'
import { PDFDocument } from 'pdf-lib'
import assert from 'node:assert/strict'
const dir = resolve('.local/qa')
await mkdir(dir, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const engine = process.env.INKTWIN_ENGINE || 'student'
const localRequests = []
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
  if (
    req.method() === 'POST' &&
    engine === 'native' &&
    new URL(url).hostname === '127.0.0.1' &&
    req.url() === new URL('/qwen/style', url).href
  ) {
    localRequests.push(req.postDataBuffer()?.length)
    return
  }
  if (req.url().startsWith('http') && (!req.url().startsWith(url) || req.method() !== 'GET'))
    external.push(req.method() + ' ' + req.url())
})
page.on('response', (r) => {
  if (!r.ok() && r.status() !== 304) console.log('HTTP', r.status(), r.url())
})
const loc = (sel) => page.locator(sel),
  shot = (name) =>
    page.screenshot({
      path: resolve(dir, name + '.png'),
      animations: 'disabled',
    })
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
    await btn('按当前文稿推荐常用字')
    await btn('切换到通用抄写句')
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
    const line = loc('.cut-strip button').first()
    const before = (await line.boundingBox()).x
    await line.press('ArrowRight')
    assert.ok((await line.boundingBox()).x > before)
    await line.press('ArrowLeft')
    await btn('提取字形')
    await btn('返回')
    assert.equal(await loc('#lines .text-input').first().inputValue(), text[0])
    assert.ok(Math.abs((await line.boundingBox()).x - before) < 1)
    await btn('提取字形')
    assert.equal(await loc('.sample-grid button').count(), 24)
    assert.equal(await loc('#refinement').inputValue(), 'off')
    assert.equal(await loc('#refinement option[value=native]').count(), engine === 'native' ? 1 : 0)
    for (let i = 0; i < 10; i++) await loc('.sample-grid button').nth(i).click()
    assert.equal(await loc('#refinement option[value=student]').isDisabled(), true)
    for (let i = 0; i < 10; i++) await loc('.sample-grid button').nth(i).click()
    await loc('#refinement').selectOption(engine)
    await shot('review')
    await page.setViewportSize({ width: 390, height: 844 })
    await shot('review-mobile')
    assert.equal(await loc('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2), true)
    await page.setViewportSize({ width: 1440, height: 900 })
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
    await loc('#advanced summary').click()
    assert.ok(await loc('#hand-spacing').isVisible())
    const originalSpacing = await loc('#spacing').inputValue()
    await click('#hand-spacing')
    assert.match(await loc('#hand-spacing').innerText(), /撤销/)
    const proposed = Number(await loc('#spacing').inputValue())
    assert.ok(proposed >= -2 && proposed <= 9)
    await click('#hand-spacing')
    assert.equal(await loc('#spacing').inputValue(), originalSpacing)
    await loc('#advanced summary').click()
    await click('#compare')
    assert.match(await loc('#compare-info').textContent(), /InkTwin FlowNet.*Transfer/)
    if (engine !== 'off') {
      assert.match(
        await loc('#compare-info').textContent(),
        engine === 'native' ? /本机 Qwen3-VL-4B/ : /Qwen 蒸馏版/,
      )
      const check = await loc('#sample-check').textContent()
      console.log('Self-check', check)
      assert.match(check, /另外 7 个字/)
      assert.doesNotMatch(check, /NaN|Infinity/)
      await btn('查看逐字自测')
      const body = loc('#audit-detail tbody')
      assert.equal(await body.locator('tr').count(), 7)
      assert.equal(await body.locator('canvas').count(), 7)
      assert.equal(await body.locator('img').count(), 14)
      await body.evaluate((el) => Promise.all([...el.querySelectorAll('img')].map((im) => im.decode())))
      assert.deepEqual(
        await body.locator('th').allTextContents(),
        Array.from(new Set(text.join(''))).slice(16),
      )
      await shot('audit')
      await page.setViewportSize({ width: 320, height: 670 })
      await shot('audit-mobile')
      assert.equal(await loc('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2), true)
      await btn('收起逐字自测')
      await page.setViewportSize({ width: 1440, height: 900 })
    }
    if (!process.env.SKIP_DEEP) assert.match(await loc('#compare-info').textContent(), /DINOv2 Base/)
    await loc('#compare-input').fill('春天的风吹过田野')
    assert.deepEqual(await loc('.compare-list span').allTextContents(), [
      '原笔迹',
      '原笔迹',
      '原笔迹',
      '原笔迹',
      '推断',
      '推断',
      '推断',
      '推断',
    ])
    await shot('compare')
    await page.setViewportSize({ width: 390, height: 844 })
    await shot('compare-mobile')
    await btn('补写常用字')
    assert.ok(!text.join('').includes(await loc('#prompt').textContent()))
    await btn('完成采集')
    assert.equal(await loc('.sample-grid button').count(), 24)
    await page.keyboard.press('Escape')
    await page.setViewportSize({ width: 1440, height: 900 })
    console.log('coverage', await loc('#coverage').textContent())
    assert.match(await loc('#coverage').textContent(), /原笔迹 2[4-9]/)
    await click('#more')
    await download('[data-save=png]', 'handwriting.png')
    if (engine !== 'off') {
      await click('#compare')
      await btn('改用标准推断')
      await loc('#modal').waitFor({ state: 'hidden' })
    }
    await page.reload()
    await loc('#manage').waitFor({ timeout: 90000 })
    await click('#manage')
    await loc('.manage-line .link').last().click()
    await loc('#modal').waitFor({ state: 'hidden' })
    await click('#compare')
    assert.match(await loc('#compare-info').textContent(), /Transfer/)
    if (engine !== 'off') {
      assert.match(await loc('#sample-check').textContent(), /另外 7 个字/)
      assert.match(await loc('#compare-info').textContent(), /标准推断/)
      await btn('查看逐字自测')
      assert.equal(await loc('#audit-detail tbody tr').count(), 7)
      await btn('恢复笔画增强')
      await loc('#modal').waitFor({ state: 'hidden' })
      await click('#compare')
      assert.match(await loc('#compare-info').textContent(), /Qwen/)
    }
    await click('#close')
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
    await click('#more')
    await download('[data-save=zip]', 'pages.zip')
    const files = unzipSync(new Uint8Array(await readFile(resolve(dir, 'pages.zip'))))
    assert.equal(Object.keys(files).length, pdf.getPageCount())
    for (const [name, b] of Object.entries(files)) {
      assert.match(name, /^[0-9]{3}\.png$/)
      assert.deepEqual(Array.from(b.slice(0, 4)), [137, 80, 78, 71])
    }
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
    await loc('#as-sketch').check()
    await loc('#annotations .text-input').nth(1).fill('计算')
    await btn('应用到文稿')
    await wait()
    await shot('sketch')
    await click('.figure-row button:first-child')
    assert.equal(await loc('#annotations .text-input').nth(1).inputValue(), '计算')
    await loc('#as-sketch').uncheck()
    await btn('应用到文稿')
    await wait()
    await click('.figure-row .icon')
    await click('#undo')
    assert.equal(await loc('#text').inputValue(), '[图1]')
  })
  await test('pad', async () => {
    await loc('#text').fill('十十十\n我的练习')
    await click('#learn')
    await click('#pad-tab')
    assert.equal(await loc('#prompt').textContent(), '十')
    const rect = await loc('.pad canvas').boundingBox()
    const pen = (x, y, steps = 1) =>
      page.mouse.move(rect.x + x * rect.width, rect.y + y * rect.height, {
        steps,
      })
    for (const [x, y, a, b] of [
      [0.1, 0.42, 0.87, 0.4],
      [0.45, 0.12, 0.45, 0.9],
    ]) {
      await pen(x, y)
      await page.mouse.down()
      await pen(a, b, 18)
      await page.mouse.up()
    }
    await shot('pad')
    await btn('完成采集')
    assert.equal(await loc('.sample-grid button').count(), 1)
    await btn('学习并应用')
    await loc('#modal').waitFor({ state: 'hidden', timeout: 60000 })
    await wait()
    assert.match(await loc('#coverage').textContent(), /原笔迹 3/)
    await page.reload()
    await loc('#paper canvas').waitFor()
    await page.waitForLoadState('networkidle')
    assert.equal(await loc('#manage').isVisible(), false)
  })
  console.log({
    failures,
    external: external.slice(0, 10),
    errors: errors.length,
  })
  assert.deepEqual(failures, [])
  assert.equal(errors.length, 0)
  if (engine === 'native') assert.deepEqual(localRequests, [36864, 36864])
  assert.deepEqual(
    external.filter((item) => !item.startsWith('GET ')),
    [],
  )
  if (!process.env.TEST_URL || engine === 'native') assert.deepEqual(external, [])
} finally {
  await ctx.close()
}
