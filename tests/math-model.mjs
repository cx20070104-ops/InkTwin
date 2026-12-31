// Run the exact UI calibration and held-out decision, without exposing the query images.
import { chromium } from 'playwright-core'
import { build } from 'esbuild'
import { resolve } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
const path = resolve(
  process.argv.includes('--research')
    ? '.local/joins/research/symbols/canvas'
    : '.local/joins/openfonts/canvas',
)
const cases = JSON.parse(await readFile(resolve(path, 'observed.json'), 'utf8'))
const bytes = await readFile(resolve(path, 'candidate.bin'))
const bundle = await build({
  stdin: {
    contents:
      "import {fitCurves,checkPrediction} from './src/math/fit.ts';import {alphabet,initSymbols} from './src/math/predict.ts';import {startingPen} from './src/math/draw.ts';globalThis.ink={fitCurves,checkPrediction,alphabet,initSymbols,startingPen}",
    resolveDir: process.cwd(),
  },
  bundle: true,
  format: 'iife',
  platform: 'browser',
  write: false,
  logLevel: 'silent',
})
const ctx = await chromium.launchPersistentContext(resolve(path, 'profile'), {
  channel: 'chrome',
  headless: true,
  downloadsPath: path,
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
try {
  await ctx.route(/^https?:/, (route) => route.abort())
  const page = ctx.pages()[0] || (await ctx.newPage())
  await page.addScriptTag({ content: bundle.outputFiles[0].text })
  await page.evaluate(
    (b) => globalThis.ink.initSymbols(Uint8Array.from(atob(b), (x) => x.charCodeAt(0)).buffer),
    bytes.toString('base64'),
  )
  const results = []
  for (const row of cases) {
    assert.equal(row.ids.length, 24)
    assert.equal(new Set(row.ids).size, 24)
    assert.equal(Buffer.from(row.observed, 'base64').length, 24 * 2304)
    const out = await page.evaluate(async ({ ids, observed }) => {
      const { fitCurves, checkPrediction, alphabet, startingPen } = globalThis.ink
      const bytes = atob(observed)
      const truth = new Map(
        ids.map((id, i) => [
          id,
          Float32Array.from({ length: 2304 }, (_, j) => bytes.charCodeAt(i * 2304 + j) / 255),
        ]),
      )
      const train = ids.slice(0, 16),
        valid = ids.slice(16),
        chars = Array.from(alphabet)
      const { params, tuning } = await fitCurves(
        chars,
        truth,
        train,
        valid,
        startingPen(),
        () => {},
        undefined,
        async () => {},
      )
      const { modelCheck, predicted } = checkPrediction(chars, truth, train, valid, params)
      return {
        params: params.concat([1, 0, 0]),
        selected: tuning.selected,
        modelCheck,
        individual: chars.map((c) => predicted[c]),
      }
    }, row)
    results.push(out)
  }
  await writeFile(resolve(path, 'decisions.json'), JSON.stringify(results))
  console.log(
    'Canvas',
    results.length,
    'profiles, selected',
    results.filter((v) => v.modelCheck.accepted).length,
  )
} finally {
  await ctx.close()
}
