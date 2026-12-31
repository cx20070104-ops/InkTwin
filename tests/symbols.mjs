import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { sheetA, sheetB } from '../src/math/symbols.ts'
const out = resolve('.local/qa/symbols')
await mkdir(out, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const ctx = await chromium.launchPersistentContext(resolve(out, 'chrome-check'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: out,
  viewport: { width: 1340, height: 930 },
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
const p = ctx.pages()[0] || (await ctx.newPage()),
  errors = []
p.setDefaultTimeout(50000)
p.on('pageerror', (e) => errors.push(e.message))
p.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
const el = (s) => p.locator(s),
  click = (s) => p.getByRole('button', { name: s, exact: true }).click(),
  shot = (s) => p.screenshot({ path: resolve(out, s + '.png') })
const inside = async () =>
  assert.ok(await el('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2))
const check = async (kind, file, expect) => {
  const base = (await el('#symbol-file').count()) ? '#symbol-file' : '#practice-file'
  await el(base).setInputFiles(resolve(file))
  await p.waitForFunction(
    () => document.querySelector('.sample-grid') || !document.querySelector('#feedback').hidden,
  )
  const problem = await el('#feedback').textContent()
  const labels = (await el('.sample-grid button').allTextContents()).join('')
  console.log(kind, labels, problem)
  if (expect) {
    assert.equal(problem, '')
    assert.equal(labels, expect)
  } else assert.match(problem, /没有检测到笔迹/)
}
const example = String.raw`# 数学与物理
单摆周期为 $T=2\pi\sqrt{\frac{l}{g}}$。
$$x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}$$
$$\vec{F}=q(\vec{E}+\vec{v}\times\vec{B})$$
$$\int_0^1 x^2\,dx=\frac{1}{3}\quad\sum_{k=1}^n k=\frac{n(n+1)}2$$`
try {
  await p.goto(url)
  await el('#paper canvas').waitFor()
  await el('#text').fill(example)
  await p.waitForLoadState('networkidle')
  const sampleName = '测试符号 ' + Date.now()
  const before = await el('#paper canvas').evaluate((c) => c.toDataURL())
  await el('#learn').click()
  await el('#symbol-tab').click()
  assert.equal(await el('#prompt').textContent(), 'T')
  await shot('symbols')
  await p.setViewportSize({ width: 320, height: 735 })
  await inside()
  await shot('mobile')
  await p.setViewportSize({ width: 1340, height: 930 })
  for (const [key, letters] of [
    ['A', sheetA],
    ['B', sheetB],
  ]) {
    if (!(await el('#symbol-file').count())) await el('#symbol-tab').click()
    const dl = p.waitForEvent('download')
    await el('a[href="./symbols-' + key + '.pdf"]').click()
    const saved = resolve(out, key + '.pdf')
    await (await dl).saveAs(saved)
    assert.ok((await readFile(saved)).equals(await readFile('public/symbols-' + key + '.pdf')))
    await check('blank', saved, null)
    for (const suffix of ['-rotated.jpg', '-filled.pdf']) {
      await check(key + suffix, '.local/qa/practice-' + key + suffix, letters)
      await shot(key + suffix)
      await click('返回')
    }
  }
  await check('A', '.local/qa/practice-A-rotated.jpg', sheetA)
  await el('#add-more').click()
  await check('B', '.local/qa/practice-B-filled.pdf', sheetA + sheetB)
  assert.match(await el('#symbol-info').innerText(), /72 种符号学习/)
  await el('#style-name').fill(sampleName)
  await el('#remember').check()
  console.time('fit')
  await click('学习并应用')
  await el('#modal').waitFor({ state: 'hidden' })
  console.timeEnd('fit')
  await p.waitForLoadState('networkidle')
  await shot('personal')
  const after = await el('#paper canvas').evaluate((c) => c.toDataURL())
  assert.notEqual(after, before)
  await el('#compare').click()
  await el('#symbol-audit summary').click()
  const n = await el('#symbol-audit tbody').nth(0).locator('tr').count()
  assert.ok(n >= 2 && n <= 6)
  assert.equal(await el('#symbol-audit tbody').nth(1).locator('tr').count(), 12)
  const summary = await el('#symbol-audit').innerText()
  console.log(summary.slice(0, 250))
  assert.doesNotMatch(summary, /undefined|NaN/)
  assert.match(summary, /16 个数字或字母预测笔形/)
  if (summary.includes('逐字预测通过验证')) {
    await click('暂停逐字预测')
    await el('#compare').click()
    assert.match(await el('#symbol-audit').innerText(), /已暂停逐字预测/)
    await click('恢复逐字预测')
    await el('#compare').click()
    await el('#symbol-audit summary').click()
  }
  await writeFile(resolve(out, 'summary.txt'), summary)
  await shot('audit')
  await p.setViewportSize({ width: 320, height: 733 })
  await inside()
  await shot('audit-mobile')
  await p.setViewportSize({ width: 1340, height: 930 })
  if (await el('#symbol-audit button').count()) {
    await click('恢复公式校准前')
    await el('#compare').click()
    assert.match(await el('#symbol-audit').innerText(), /当前使用校准前/)
    await click('应用公式校准结果')
    await el('#compare').click()
  }
  await el('#close').click()
  await p.reload()
  await el('#manage').click()
  await el('.manage-line')
    .filter({ hasText: sampleName })
    .getByRole('button', { name: '使用' })
    .last()
    .click()
  await el('#modal').waitFor({ state: 'hidden' })
  await el('#text').fill(example)
  await p.waitForLoadState('networkidle')
  await p.waitForTimeout(150)
  const reload = await el('#paper canvas').evaluate((c) => c.toDataURL())
  for (const [label, data] of Object.entries({ after, reload }))
    await writeFile(resolve(out, label + '.png'), Buffer.from(data.split(',')[1], 'base64'))
  await shot('reopened')
  assert.equal(reload === after, true)
  await el('#compare').click()
  await click('补写符号')
  await el('#symbol-select').selectOption('Ω')
  assert.equal(await el('#prompt').textContent(), 'Ω')
  const rect = await el('.pad canvas').boundingBox()
  await p.mouse.move(rect.x + 60, rect.y + 80)
  await p.mouse.down()
  await p.mouse.move(rect.x + 110, rect.y + 130, { steps: 6 })
  await p.mouse.up()
  await click('完成采集')
  assert.equal(await el('.sample-grid button').count(), 97)
  await el('#close').click()
  await el('#manage').click()
  const sample = el('.manage-line').filter({ hasText: sampleName })
  await sample.getByRole('button', { name: '删除', exact: true }).click()
  await click('确认删除')
  await sample.waitFor({ state: 'detached' })
  assert.deepEqual(errors, [])
  console.log('PASS 2 sheets, 96 symbols, tuning, holdouts, storage, pad, deletion, no uploads')
} catch (e) {
  await shot('failure')
  console.log(errors, await el('#feedback').textContent())
  throw e
} finally {
  await ctx.close()
}
