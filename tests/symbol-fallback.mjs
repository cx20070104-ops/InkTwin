import { strict as assert } from 'node:assert'
import { mkdir, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { chromium } from 'playwright-core'
import { sheetA } from '../src/math/symbols.ts'

const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const dir = resolve('.local/qa/symbol-fallback')
await mkdir(dir, { recursive: true })
const ctx = await chromium.launchPersistentContext(resolve(dir, 'browser'), {
  headless: true,
  channel: process.env.TEST_CHANNEL || 'chrome',
  downloadsPath: dir,
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
const p = ctx.pages()[0] || (await ctx.newPage())
p.setDefaultTimeout(45000)
const errors = []
const el = (s) => p.locator(s)
let requests = 0
p.on('pageerror', (err) => errors.push(err.message))
p.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
try {
  await p.route('**/math-pen-v1.bin', async (r) => {
    requests++
    if (requests === 1) return r.fulfill({ status: 503, body: 'unavailable' })
    if (requests === 2) return r.abort('internetdisconnected')
    if (requests === 3)
      return r.fulfill({ status: 200, body: Buffer.alloc(64), contentType: 'application/octet-stream' })
    if (process.env.TEST_CANDIDATE)
      return r.fulfill({
        status: 200,
        body: await readFile(process.env.TEST_CANDIDATE),
        contentType: 'application/octet-stream',
      })
    return r.continue()
  })
  await p.goto(url)
  await el('#paper canvas').waitFor()
  await el('#text').fill('求导与积分\n$$v=\\frac{dx}{dt}\\qquad X=\\int_0^T v(t)\\,dt$$')
  let baseline
  for (let i = 1; i <= 5; i++) {
    await el('#learn').click()
    await el('#symbol-tab').click()
    await el('#symbol-file').setInputFiles(resolve('.local/qa/practice-A-rotated.jpg'))
    await el('.sample-grid').waitFor()
    assert.equal((await el('.sample-grid button').allTextContents()).join(''), sheetA)
    await el('#remember').uncheck()
    await p.getByRole('button', { name: '学习并应用', exact: true }).click()
    await el('#modal').waitFor({ state: 'hidden' })
    await p.waitForLoadState('networkidle')
    await el('#compare').click()
    const note = await el('#symbol-audit').innerText()
    assert.doesNotMatch(note, /undefined|NaN/)
    assert.match(note, /独立自测/)
    if (i <= 3) {
      assert.match(note, /逐字预测模型未能加载，已保留基础校准/)
      if (i === 1) baseline = note
      assert.equal(note, baseline)
    } else {
      assert.match(note, /16 个数字或字母预测笔形/)
      assert.doesNotMatch(note, /未能加载/)
    }
    assert.equal(requests, Math.min(i, 4))
    console.log(i, requests, note.slice(0, 135))
    await el('#close').click()
    if (i === 1) {
      await el('#more').click()
      const dl = p.waitForEvent('download')
      await el('[data-save="pdf"]').click()
      const path = resolve(dir, 'fallback.pdf')
      await (await dl).saveAs(path)
      assert.equal((await readFile(path)).subarray(0, 5).toString(), '%PDF-')
    }
  }
  assert.deepEqual(errors, [])
  console.log(
    'PASS 503, offline and corrupt replies preserve calibration and PDF export. Recovery and cache verified.',
  )
} catch (e) {
  await p.screenshot({ path: resolve(dir, 'failure.png') })
  console.error('UI errors', errors, await el('#feedback').textContent())
  throw e
} finally {
  await ctx.close()
}
