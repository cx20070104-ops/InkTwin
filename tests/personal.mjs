// End-to-end test of the optional, loopback-only personal adaptation service.
import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const calibration = process.env.INKTWIN_ENGINE === 'calibrated'
const dir = resolve(calibration ? '.local/qa/calibrated' : '.local/qa/personal')
await mkdir(dir, { recursive: true })
const url = calibration ? process.env.TEST_URL || 'http://127.0.0.1:5173/' : 'http://127.0.0.1:18129/'
const ctx = await chromium.launchPersistentContext(resolve(dir, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: dir,
  viewport: { width: 1280, height: 920 },
  args: [
    '--no-first-run',
    '--disable-background-networking',
    '--disable-sync',
    '--no-default-browser-check',
  ],
})
const page = ctx.pages()[0] || (await ctx.newPage())
const requests = [],
  errors = [],
  results = []
page.setDefaultTimeout(120000)
page.on('pageerror', (e) => errors.push(e.message))
page.on('request', (r) => {
  if (!calibration && r.url() === url + 'qwen/tune' && r.method() === 'POST')
    requests.push(r.postDataBuffer())
  else if (r.url().startsWith('http') && (r.method() !== 'GET' || !r.url().startsWith(url)))
    errors.push(r.url())
})
page.on('response', async (r) => {
  if (r.url() === url + 'qwen/tune' && r.ok()) results.push(await r.json())
})
const el = (selector) => page.locator(selector)
const click = (label) => page.getByRole('button', { name: label, exact: true }).click()
const shot = (name) => page.screenshot({ path: resolve(dir, name + '.png') })
const lines = (await readFile('.local/qa/personal.txt', 'utf8')).trim().split(/\r?\n/)
const histories = []
const file = resolve('.local/qa/personal.png')
try {
  await page.goto(url)
  await el('#paper canvas').waitFor()
  for (let pass = 0; pass < 2; pass++) {
    // Rotate the labels of only the eight final evaluation glyphs. Their data
    // must not change any request byte, the training results or the selected round.
    const truth = lines.slice()
    if (pass) truth[5] = Array.from(truth[5]).reverse().join('')
    await el('#learn').click()
    assert.equal((await el('.reference').innerText()).split(/\s/).join(''), lines.join(''))
    await el('#sample-file').setInputFiles(file)
    await page.waitForFunction(
      () =>
        document.querySelectorAll('#lines .text-input').length === 6 &&
        !document.querySelector('#lines').inert,
    )
    for (const [i, line] of truth.entries()) await el('#lines .text-input').nth(i).fill(line)
    await click('提取字形')
    assert.equal(await el('.sample-grid button').count(), 48)
    const engine = el('#refinement')
    assert.equal(await engine.inputValue(), 'off')
    if (calibration) assert.equal(await el('#refinement option[value=personal]').count(), 0)
    await engine.selectOption(calibration ? 'calibrated' : 'personal')
    assert.match(await el('#refine-note').textContent(), /16 个字训练，8 个字逐轮验证/)
    if (!pass) await shot('before')
    await click('学习并应用')
    await page.waitForFunction(
      () => !document.querySelector('#modal').open || !document.querySelector('#feedback').hidden,
    )
    assert.equal(await el('#feedback').textContent(), '')
    await el('#compare').click()
    assert.match(
      await el('#compare-info').textContent(),
      calibration ? /Qwen 蒸馏版 · 个人校准/ : /Qwen3-VL-4B 个人微调/,
    )
    const note = await el('#sample-check').textContent()
    assert.match(note, /独立自测 8 字/)
    assert.match(note, /笔形误差/)
    assert.doesNotMatch(note, /NaN|Infinity/)
    await el('#tune-history summary').click()
    const rows = await el('#tune-history tbody tr').count()
    histories.push(await el('#tune-history').textContent())
    assert.ok(rows >= 2 && rows <= 6)
    console.log('pass', pass, note, await el('#tune-history summary').textContent())
    await click('查看逐字自测')
    assert.deepEqual(await el('#audit-detail tbody th').allTextContents(), Array.from(truth[5]))
    assert.equal(await el('#audit-detail img').count(), 24)
    await el('#audit-detail').evaluate((n) =>
      Promise.all([...n.querySelectorAll('img')].map((im) => im.decode())),
    )
    if (!pass) {
      await shot('history')
      await page.setViewportSize({ width: 320, height: 680 })
      assert.ok(await el('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2))
      await shot('history-mobile')
      await el('#audit-detail tbody tr').nth(3).scrollIntoViewIfNeeded()
      await shot('compare-mobile')
      await page.setViewportSize({ width: 1280, height: 920 })
      await el('#audit-detail tbody tr').last().scrollIntoViewIfNeeded()
      await shot('compare')
    }
    if (await el('#tune-history .selected').count()) {
      const action = calibration ? '校准' : '微调'
      await click('恢复' + action + '前')
      await el('#compare').click()
      assert.match(await el('#compare-info').textContent(), /已恢复调整前/)
      await click('应用' + action + '结果')
      await el('#compare').click()
      assert.match(await el('#compare-info').textContent(), /Qwen/)
    }
    await el('#close').click()
    await page.reload()
    await el('#paper canvas').waitFor()
    await page.waitForLoadState('networkidle')
    assert.equal(await el('#manage').isVisible(), false)
  }
  assert.deepEqual(errors, [])
  assert.equal(histories[0], histories[1])
  if (calibration) {
    assert.equal(requests.length, 0)
    console.log('PASS browser calibration, disjoint audit, no uploads, no unrequested storage')
  } else {
    assert.equal(requests.length, 2)
    assert.equal(requests[0].length, 200 + 64 * 2304)
    assert.deepEqual([...requests[0].subarray(0, 4)], [1, requests[0][1], 16, 8])
    assert.equal(requests[0].equals(requests[1]), true)
    assert.equal(results.length, 2)
    assert.equal(results[0].selected, results[1].selected)
    assert.ok(results[0].vector.every((val, i) => Math.abs(val - results[1].vector[i]) < 1e-5))
    assert.ok(results[0].history.every((h) => Number.isFinite(h.gradient) && h.gradient > 0))
    await writeFile(resolve(dir, 'personal.json'), JSON.stringify(results[0], null, 2))
    console.log(
      'PASS per-writer LoRA, hidden labels, per-round decisions, repeatability, no unrequested storage',
    )
  }
} catch (error) {
  console.error(errors, await el('#feedback').textContent())
  await shot('fail')
  throw error
} finally {
  await ctx.close()
}
