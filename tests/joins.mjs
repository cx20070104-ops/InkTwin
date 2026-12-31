import { chromium } from 'playwright-core'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { strict as assert } from 'node:assert'
const dir = resolve('.local/qa/joins')
await mkdir(dir, { recursive: true })
const url = process.env.TEST_URL || 'http://127.0.0.1:5173/'
const ctx = await chromium.launchPersistentContext(resolve(dir, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: dir,
  viewport: { width: 1340, height: 920 },
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
const p = ctx.pages()[0] || (await ctx.newPage()),
  errors = []
p.on('pageerror', (e) => errors.push(e.message))
p.on('request', (r) => {
  if (r.url().startsWith('http') && (!r.url().startsWith(url) || r.method() !== 'GET'))
    errors.push(r.url())
})
p.setDefaultTimeout(24000)
const el = (s) => p.locator(s),
  click = (s) => p.getByRole('button', { name: s, exact: true }).click()
const shot = (s) => p.screenshot({ path: resolve(dir, s + '.png') })
const inside = async () =>
  assert.ok(await el('#content').evaluate((n) => n.scrollWidth <= n.clientWidth + 2))
const name = '分笔-' + Date.now()
const doc =
  '连续书写与微积分\n因为位移随时间变化，所以平均速度取决于所选区间。\n$$v=\\frac{dx}{dt}$$\n$$s=\\int_0^T v(t)\\,dt$$\n$$\\frac{d}{x} + d^{x} + d_x$$'
const output = async (name, kind = 'png') => {
  await el('#more').click()
  const event = p.waitForEvent('download')
  await el('[data-save="' + kind + '"]').click()
  const path = resolve(dir, name + '.' + kind)
  await (await event).saveAs(path)
  return readFile(path)
}
async function stroke(segments, selector = '#join-pad') {
  const canvas = el(selector)
  await canvas.scrollIntoViewIfNeeded()
  const r = await canvas.boundingBox()
  for (const path of segments) {
    for (const [k, [x, y]] of path.entries()) {
      await p.mouse.move(r.x + (x * r.width) / 100, r.y + (y * r.height) / 100, { steps: k ? 3 : 1 })
      if (!k) await p.mouse.down()
    }
    await p.mouse.up()
  }
}
const d = [
  [42, 44],
  [39, 38],
  [33, 37],
  [28, 43],
  [25, 56],
  [24, 66],
  [25, 75],
  [28, 78],
  [34, 75],
  [39, 62],
  [42, 47],
  [47, 13],
  [46, 22],
  [42, 50],
  [40, 70],
  [42, 76],
  [47, 74],
]
const dx = [
  [...d, [53, 57], [58, 41], [61, 39], [64, 44], [67, 61], [71, 76], [75, 78], [78, 73]],
  [
    [77, 36],
    [73, 40],
    [67, 54],
    [60, 69],
    [57, 79],
  ],
]
const dt = [
  [...d, [54, 57], [59, 41], [64, 23], [60, 41], [55, 67], [56, 76], [60, 77], [67, 68]],
  [
    [50, 41],
    [60, 39],
    [74, 38],
  ],
]
try {
  await p.goto(url)
  await el('#paper canvas').waitFor()
  await el('#text').fill(doc)
  await el('#learn').click()
  await el('#join-tab').click()
  await inside()
  await el('#join-label').fill('x+y')
  await click('收录并继续')
  assert.match(await el('#feedback').innerText(), /公式/)
  await el('#join-label').fill('dx')
  await stroke(dx)
  await shot('dx')
  await click('撤一笔')
  assert.match(await el('#join-progress').innerText(), /^1 笔/)
  await stroke([dx[1]])
  await click('回放')
  await p.waitForFunction(() => !document.querySelector('#join-play').disabled)
  await p.setViewportSize({ width: 320, height: 740 })
  await inside()
  await shot('phone')
  await p.setViewportSize({ width: 1340, height: 920 })
  await click('收录并继续')
  await el('#join-label').fill('dt')
  await stroke(dt)
  await click('收录并继续')
  await el('#join-label').fill('因为')
  await el('#m-scan summary').click()
  // Use OFL glyphs as a scan fixture. No personal, test or training traces.
  const b64 = (await readFile('.local/fonts/mao.ttf')).toString('base64')
  const photo = await p.evaluate(async (encoded) => {
    const font = new FontFace('InkFixture', 'url(data:font/ttf;base64,' + encoded + ')')
    document.fonts.add(await font.load())
    const c = document.createElement('canvas')
    c.width = 900
    c.height = 320
    const g = c.getContext('2d')
    g.fillStyle = 'white'
    g.fillRect(0, 0, c.width, c.height)
    g.font = '230px InkFixture'
    g.fillStyle = '#20252c'
    g.fillText('因为', 120, 245)
    g.fillText('真', 670, 245)
    return c.toDataURL().split(',')[1]
  }, b64)
  await el('#m-file').setInputFiles({
    name: 'sample.png',
    mimeType: 'image/png',
    buffer: Buffer.from(photo, 'base64'),
  })
  await el('#m-crop').waitFor()
  await stroke(
    [
      [
        [4, 4],
        [69, 96],
      ],
    ],
    '#m-crop',
  )
  await click('提取连笔')
  assert.match(await el('#join-progress').innerText(), /照片墨迹/)
  await shot('photo')
  await click('完成连笔采集')
  assert.equal(await el('.join-list button').count(), 3)
  await el('.join-list button').first().click()
  assert.match(await el('#selected').innerText(), /2 段/)
  await el('.join-list button').first().click()
  await el('#style-name').fill(name)
  await el('#remember').check()
  await click('学习并应用')
  await el('#modal').waitFor({ state: 'hidden' })
  await p.waitForLoadState('networkidle')
  assert.match(await el('#coverage').innerText(), /连笔 4 处/)
  assert.equal(await el('#text').inputValue(), doc)
  const on = await output('active')
  await output('active', 'pdf')
  await shot('applied')
  await el('#proof').click()
  await el('#proof-run').click()
  await p.waitForFunction(() => !document.querySelector('#proof-run').disabled)
  assert.ok(!(await el('.proof-char strong').allTextContents()).includes('因'))
  await el('#close').click()
  await el('#compare').click()
  await click('暂停连笔')
  await el('#modal').waitFor({ state: 'hidden' })
  const off = await output('disabled')
  assert.ok(!on.equals(off))
  await el('#compare').click()
  await click('启用连笔')
  assert.ok(on.equals(await output('again')))
  await p.reload()
  await el('#manage').click()
  await el('.manage-line').filter({ hasText: name }).getByRole('button', { name: '使用' }).click()
  await el('#modal').waitFor({ state: 'hidden' })
  await el('#text').fill(doc)
  await p.waitForLoadState('networkidle')
  await p.waitForFunction(() => document.querySelector('#coverage').textContent.includes('连笔 4 处'))
  assert.ok(on.equals(await output('restored')))
  await el('#compare').click()
  await shot('compare')
  await click('补写常用字')
  await stroke(
    [
      [
        [24, 32],
        [65, 40],
      ],
      [
        [40, 22],
        [48, 76],
      ],
    ],
    '.pad canvas',
  )
  await click('完成采集')
  assert.equal(await el('.join-list button').count(), 3)
  await click('学习并应用')
  await el('#modal').waitFor({ state: 'hidden' })
  await el('#compare').click()
  assert.match(await el('.join-info').innerText(), /1 个字形有分笔轨迹/)
  await el('#close').click()
  await el('#manage').click()
  const profile = el('.manage-line').filter({ hasText: name }).filter({ hasText: '已保存' })
  await profile.getByRole('button', { name: '删除', exact: true }).click()
  await click('确认删除')
  await profile.waitFor({ state: 'detached' })
  assert.deepEqual(errors, [])
  console.log(
    'PASS vector + raster, mobile, replay, structural boundaries, PDF export, reversible, persistent, deletion, no upload',
  )
} catch (e) {
  await shot('failure')
  console.log('errors', errors, 'feedback', await el('#feedback').textContent())
  console.error(e.stack?.slice(0, 720))
  process.exitCode = 1
} finally {
  await ctx.close()
}
