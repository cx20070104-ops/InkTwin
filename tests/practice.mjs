import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir, readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const dir = resolve('.local/qa/practice')
await mkdir(dir, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const browser = await chromium.launchPersistentContext(resolve(dir, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: dir,
  viewport: { width: 1280, height: 900 },
  args: [
    '--no-first-run',
    '--disable-background-networking',
    '--disable-sync',
    '--no-default-browser-check',
  ],
})
const page = browser.pages()[0] || (await browser.newPage())
const errors = []
page.setDefaultTimeout(40000)
page.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
page.on('pageerror', (e) => errors.push(e.message))
const el = (s) => page.locator(s)
const shot = (name) => page.screenshot({ path: resolve(dir, name + '.png') })
const letters = (await readFile('.local/qa/personal.txt', 'utf8')).split(/\s/).join('')
const samples = []
try {
  await page.goto(url)
  await el('#paper canvas').waitFor({ timeout: 90000 })
  await el('#learn').click()
  await shot('learn')
  await page.setViewportSize({ width: 320, height: 680 })
  await shot('learn-mobile')
  assert.ok(await el('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 1))
  await page.setViewportSize({ width: 1280, height: 900 })
  const dl = page.waitForEvent('download')
  await el('a[download]').click()
  const saved = resolve(dir, 'blank.pdf')
  await (await dl).saveAs(saved)
  assert.ok((await readFile(saved)).equals(await readFile('public/practice.pdf')))
  for (const [name, src, valid] of [
    ['empty', saved, false],
    ['cropped', '.local/qa/practice-cropped.png', false],
    ['straight', '.local/qa/practice.jpg', true],
    ['camera', '.local/qa/practice-rotated.jpg', true],
    ['pdf', '.local/qa/practice-filled.pdf', true],
  ]) {
    await el('#practice-file').setInputFiles(resolve(src))
    await page.waitForFunction(
      () => document.querySelector('.sample-grid') || !document.querySelector('#feedback').hidden,
    )
    const problem = await el('#feedback').textContent()
    console.log(name, problem, await el('.sample-grid button').count())
    await shot(name)
    if (!valid) {
      assert.match(problem, name === 'empty' ? /没有检测到笔迹/ : /方标/)
      continue
    }
    assert.equal(problem, '')
    assert.equal((await el('.sample-grid button').allTextContents()).join(''), letters)
    const images = await el('.sample-grid canvas').evaluateAll((tiles) =>
      tiles.map((im) => {
        const z = document.createElement('canvas')
        z.width = z.height = 24
        const g = z.getContext('2d')
        g.drawImage(im, 0, 0, 24, 24)
        return Array.from(g.getImageData(0, 0, 24, 24).data).filter((_, i) => i % 4 === 3)
      }),
    )
    samples.push(images)
    await page.getByRole('button', { name: '返回', exact: true }).click()
  }
  for (const group of samples.slice(1)) {
    let matched = 0
    for (const [i, image] of group.entries()) {
      const distances = samples[0].map((a) => a.reduce((s, x, k) => s + Math.abs(x - image[k]), 0))
      if (distances[i] === Math.min(...distances)) matched++
    }
    console.log('Nearest reference', matched, 'of', letters.length)
    assert.ok(matched >= 46)
  }
  assert.deepEqual(errors, [])
  console.log('PASS blank, missing marker, filled PDF, camera perspective, rotation and shadow')
} finally {
  await browser.close()
}
