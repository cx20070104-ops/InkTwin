import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir, readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const dir = resolve('.local/qa/proof')
await mkdir(dir, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const ctx = await chromium.launchPersistentContext(resolve(dir, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: dir,
  viewport: { width: 1320, height: 920 },
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
const p = ctx.pages()[0] || (await ctx.newPage()),
  errors = []
p.setDefaultTimeout(70000)
p.on('pageerror', (e) => errors.push(e.message))
p.on('console', (m) => {
  if (m.type() === 'error') console.log(m.text().slice(0, 150))
})
p.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
const el = (s) => p.locator(s),
  click = (name) => p.getByRole('button', { name, exact: true }).click()
const shot = (s) => p.screenshot({ path: resolve(dir, s + '.png') })
const scan = async () => {
  await el('#proof').click()
  await el('#proof-run').click()
  await p.waitForFunction(() => !document.querySelector('#proof-run').disabled)
  assert.equal(await el('#feedback').textContent(), '')
  console.log(await el('#proof-status').innerText())
}
const png = async (name) => {
  await el('#more').click()
  const dl = p.waitForEvent('download')
  await el('[data-save="png"]').click()
  const path = resolve(dir, name + '.png')
  await (await dl).saveAs(path)
  return await readFile(path)
}
const original = (await readFile('.local/qa/personal.txt', 'utf8')).replace(/\s/g, '')
const chars = JSON.parse(await readFile('ml/qwen/results/splits.json', 'utf8')).dev
const content = '手写字形核对\n' + original + '\n' + chars + '\n$$T=2\\pi\\sqrt{\\frac{l}{g}}$$'
try {
  await p.goto(url)
  await el('#paper canvas').waitFor()
  await el('#text').fill(content)
  await el('#learn').click()
  await el('#practice-file').setInputFiles(resolve('.local/qa/practice-filled.pdf'))
  await el('#refinement').selectOption('calibrated')
  await click('学习并应用')
  await el('#modal').waitFor({ state: 'hidden' })
  await p.waitForLoadState('networkidle')
  const before = await png('before')
  await scan()
  await p.waitForTimeout(230)
  await shot('inspect')
  const labels = await el('.proof-char strong').allTextContents()
  console.log('Review queue', labels.join(''))
  assert.ok(labels.length)
  for (const c of labels) assert.ok(!original.includes(c))
  await p.setViewportSize({ width: 320, height: 735 })
  assert.ok(await el('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2))
  await shot('mobile')
  await p.setViewportSize({ width: 1320, height: 920 })
  if (await el('#proof-suggest').isVisible()) await el('#proof-suggest').click()
  await el('[data-choice="base"]').first().click()
  await click('应用所选写法')
  assert.equal(await el('#text').inputValue(), content)
  const after = await png('after')
  assert.ok(!after.equals(before))
  await el('#undo').click()
  assert.ok((await png('undo')).equals(before))
  await el('#redo').click()
  assert.ok((await png('redo')).equals(after))
  await scan()
  assert.equal(await el('[data-choice="base"]').first().getAttribute('aria-pressed'), 'true')
  await el('#proof-reset').click()
  await click('应用所选写法')
  assert.ok((await png('reset')).equals(before))
  await scan()
  await el('.proof-char button').first().click()
  assert.equal(await el('#prompt').textContent(), labels[0])
  await el('#close').click()
  await el('#proof').click()
  await el('#proof-run').click()
  await el('#close').click()
  await el('#compare').click()
  await p.waitForTimeout(120)
  assert.equal(await el('#feedback').textContent(), '')
  await el('#close').click()
  await el('#text').fill(original)
  await el('#proof').click()
  assert.ok(!(await el('#proof-run').isVisible()))
  assert.match(await el('#proof-overview').innerText(), /没有需要检查/)
  assert.deepEqual(errors, [])
  console.log(
    'PASS local OCR, original protection, mobile, manual selection, byte-identical PNG undo/redo/reset, rewrite, cancel, privacy',
  )
} catch (e) {
  console.error(e.stack?.slice(0, 520))
  await shot('problem')
  process.exitCode = 1
} finally {
  await ctx.close()
}
