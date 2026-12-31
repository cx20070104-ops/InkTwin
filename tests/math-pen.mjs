// Render the actual browser curves for the Python calibration and parity tests.
import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { build } from 'esbuild'
const out = resolve(
  process.argv.includes('--research')
    ? '.local/joins/research/symbols/canvas'
    : '.local/joins/openfonts/canvas',
)
await mkdir(out, { recursive: true })
const cases = JSON.parse(await readFile(resolve(out, 'cases.json'), 'utf8'))
const bundle = await build({
  stdin: {
    contents: "import {specimen} from './src/math/fit.ts'; globalThis.specimen=specimen",
    resolveDir: process.cwd(),
  },
  bundle: true,
  format: 'iife',
  platform: 'browser',
  write: false,
  logLevel: 'silent',
})
const ctx = await chromium.launchPersistentContext(resolve(out, 'profile'), {
  channel: 'chrome',
  headless: true,
  downloadsPath: out,
  args: ['--disable-sync', '--no-first-run', '--disable-background-networking'],
})
try {
  await ctx.route(/^https?:/, (route) => route.abort())
  const page = ctx.pages()[0] || (await ctx.newPage())
  await page.addScriptTag({ content: bundle.outputFiles[0].text })
  const output = []
  for (let i = 0; i < cases.length; i += 128) {
    const packed = await page.evaluate(
      (inputs) => {
        let bytes = ''
        for (const [c, p] of inputs) {
          const pixels = globalThis.specimen(c, p).getContext('2d').getImageData(0, 0, 48, 48).data
          for (let j = 3; j < pixels.length; j += 4) bytes += String.fromCharCode(pixels[j])
        }
        return btoa(bytes)
      },
      cases.slice(i, i + 128),
    )
    output.push(Buffer.from(packed, 'base64'))
  }
  await writeFile(resolve(out, 'alpha.bin'), Buffer.concat(output))
  console.log('Rendered', cases.length, 'symbols in', ctx.browser()?.version())
} finally {
  await ctx.close()
}
