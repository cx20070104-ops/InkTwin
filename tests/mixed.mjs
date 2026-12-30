// Adding symbols must preserve the chosen Han calibration without training it again.
import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { science } from '../src/math/examples.ts'
const out = resolve('.local/qa/mixed')
await mkdir(out, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const ctx = await chromium.launchPersistentContext(resolve(out, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: out,
  viewport: { width: 1340, height: 940 },
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
const p = ctx.pages()[0] || (await ctx.newPage()),
  errors = []
p.setDefaultTimeout(90000)
p.on('pageerror', (e) => errors.push(e.message))
p.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
const el = (s) => p.locator(s),
  click = (name) => p.getByRole('button', { name, exact: true }).click()
const apply = async (name) => {
  await el('#style-name').fill(name)
  await el('#remember').check()
  await click('学习并应用')
  await p.waitForFunction(
    () => !document.querySelector('#modal').open || !document.querySelector('#feedback').hidden,
  )
  assert.equal(await el('#feedback').textContent(), '')
  await p.waitForLoadState('networkidle')
}
const read = async (name) =>
  p.evaluate(
    (name) =>
      new Promise((ok, fail) => {
        const req = indexedDB.open('inktwin-profiles', 1)
        req.onsuccess = () => {
          const db = req.result,
            query = db.transaction('styles', 'readonly').objectStore('styles').getAll()
          query.onsuccess = () => {
            const profile = query.result.find((v) => v.name === name)
            db.close()
            if (!profile) return fail('missing profile')
            const { base, weight, adapter, refinement, field, code, check } = profile
            ok({
              han: { base, weight, adapter, refinement, field, code, check },
              symbols: profile.math?.tuning,
              coverage: Object.keys(profile.variants).length,
            })
          }
          query.onerror = () => fail(query.error)
        }
        req.onerror = () => fail(req.error)
      }),
    name,
  )
try {
  const a = '中文' + Date.now(),
    b = '中数' + Date.now()
  await p.goto(url)
  await el('#paper canvas').waitFor()
  await el('#text').fill(science)
  await el('#learn').click()
  await el('#practice-file').setInputFiles(resolve('.local/qa/practice-filled.pdf'))
  await el('#refinement').selectOption('calibrated')
  await apply(a)
  const first = await read(a)
  assert.equal(first.coverage, 48)
  assert.equal(first.han.refinement.engine, 'calibrated')
  await el('#compare').click()
  await click('补写符号')
  await el('#symbol-file').setInputFiles(resolve('.local/qa/practice-A-filled.pdf'))
  await el('.sample-grid button').last().waitFor()
  assert.equal(await el('#refinement').inputValue(), 'calibrated')
  await apply(b)
  const second = await read(b)
  assert.equal(second.coverage, 96)
  assert.deepEqual(first.han, second.han)
  assert.ok(second.symbols.history.length >= 2)
  await el('#compare').click()
  await el('#symbol-audit summary').click()
  assert.ok(await el('#sample-check').isVisible())
  await p.screenshot({ path: resolve(out, 'audit.png') })
  await el('#close').click()
  await p.screenshot({ path: resolve(out, 'mixed.png') })
  assert.deepEqual(errors, [])
  console.log(
    'PASS preserved Han calibration, vectors, masks, comparisons and parameters when adding 48 math symbols. No uploads.',
  )
} catch (e) {
  await p.screenshot({ path: resolve(out, 'problem.png') })
  console.error(e.stack?.slice(0, 450))
  process.exitCode = 1
} finally {
  await ctx.close()
}
