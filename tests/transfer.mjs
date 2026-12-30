// Compare inferred glyphs against two held-out typefaces. Run the local dev server first.
import { chromium } from 'playwright-core'
import { build } from 'esbuild'
import { resolve } from 'node:path'
import { mkdir, writeFile, readFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const dir = resolve('.local/qa')
await mkdir(dir, { recursive: true })
const host = 'http://127.0.0.1:5173/'
const chrome = await chromium.launchPersistentContext(resolve(dir, 'transfer-browser'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: dir,
  args: [
    '--no-first-run',
    '--disable-background-networking',
    '--disable-sync',
    '--no-default-browser-check',
  ],
})
try {
  const page = chrome.pages()[0] || (await chrome.newPage())
  page.on('pageerror', console.error)
  page.on('requestfailed', (r) => console.error('Request failed', r.url(), r.failure()))
  if (process.env.VERBOSE) page.on('response', (r) => console.log(r.status(), r.url()))
  page.on('console', (m) => {
    if (m.type() === 'error') console.error(m.text())
  })
  const js = await build({
    stdin: {
      contents:
        "import * as s from './src/style.ts';import * as c from './src/core.ts';import {stopInference} from './src/inference.ts';Object.assign(window,{s,c,stopInference})",
      resolveDir: process.cwd(),
    },
    bundle: true,
    write: false,
    format: 'esm',
    target: 'es2022',
  })
  await page.route(host + 'probe.html', (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="./app.css"><script type="module" src="./probe.js"></script>',
    }),
  )
  await page.route(host + 'probe.js', (route) =>
    route.fulfill({
      contentType: 'text/javascript',
      body: js.outputFiles[0].text,
    }),
  )
  for (const face of ['j7', 'j9'])
    await page.route(host + face + '.ttf', (route) =>
      route.fulfill({
        contentType: 'font/ttf',
        path: resolve('.local/fonts/' + face + '.ttf'),
      }),
    )
  await page.goto(host + 'probe.html', { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => !!window.s && !!window.c)
  const results = []
  const [support, test] = (await readFile('ml/characters.txt', 'utf8')).trim().split(/\r?\n/)
  for (const face of ['j7', 'j9']) {
    for (const mode of process.env.SKIP_DEEP ? ['quick'] : ['quick', 'deep']) {
      const result = await page.evaluate(
        async ({ face, mode, support, test }) => {
          const { s, c } = window
          const font = new FontFace(face, 'url("./' + face + '.ttf")')
          document.fonts.add(await font.load())
          const letters = Array.from(support)
          const novel = Array.from(test)
          const samples = letters.map((char) => ({
            char,
            bitmap: s.glyph(char, face),
          }))
          const style = await s.personalize(samples, face, mode, () => {})
          const refined = await s.personalize(samples, face, mode, () => {}, 'student')
          const values = { base: [], first: [], adapted: [], student: [] }
          const legacy = {
            ...style,
            code: undefined,
            id: 'linear-' + style.id,
          }
          const ink = (bitmap) => {
            const alpha = bitmap.getContext('2d').getImageData(0, 0, 112, 112).data
            const bins = new Float32Array(14 * 14)
            for (let y = 0; y < 112; ++y)
              for (let x = 0; x < 112; ++x)
                bins[(y >> 3) * 14 + (x >> 3)] += alpha[4 * (112 * y + x) + 3] / (255 * 64)
            return bins
          }
          for (const ch of novel) {
            if (style.variants[ch]) throw Error('support overlap: ' + ch)
            const target = ink(s.square(s.glyph(ch, face), 112))
            const base = ink(s.square(s.glyph(ch, style.base), 112))
            const first = ink(s.adapt(ch, legacy, '#000', 0))
            const adapted = ink(s.adapt(ch, style, '#000', 0))
            const student = ink(s.adapt(ch, refined, '#000', 0))
            for (const [key, value] of Object.entries({
              base,
              first,
              adapted,
              student,
            })) {
              const diff = Array.from(value, (v, i) => Math.abs(v - target[i]))
              const mass = c.mean(Array.from(value)) - c.mean(Array.from(target))
              values[key].push([c.mean(diff), Math.abs(mass)])
            }
          }
          const summarize = (items) => ({
            density_mae: c.mean(items.map((a) => a[0])),
            ink_mae: c.mean(items.map((a) => a[1])),
          })
          const improved = values.base.filter((v, i) => v[0] > values.adapted[i][0]).length
          return {
            face,
            mode,
            base: style.base,
            examples: samples.length,
            novel: novel.length,
            improved,
            baseline: summarize(values.base),
            linear: summarize(values.first),
            adapted: summarize(values.adapted),
            studentBase: refined.base,
            student: summarize(values.student),
            studentWins: values.adapted.filter((v, i) => v[0] > values.student[i][0]).length,
            selfCheck: {
              transfer: refined.check.transfer,
              student: refined.check.refined,
              count: refined.check.count,
              improved: refined.check.improved,
            },
          }
        },
        { face, mode, support, test },
      )
      assert.ok(Number.isFinite(result.adapted.density_mae))
      assert.ok(Number.isFinite(result.student.density_mae))
      assert.equal(result.selfCheck.count, 8)
      assert.ok(result.novel >= 90)
      console.log(JSON.stringify(result))
      results.push(result)
    }
  }
  await writeFile(resolve(dir, 'transfer.json'), JSON.stringify(results, null, 2) + '\n')
} finally {
  await chrome.close()
}
