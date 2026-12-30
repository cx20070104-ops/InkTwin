// Optional, local-only diagnostic on the 100 test expressions in the excerpt.
// The score is structural agreement, not symbolic equivalence or writer identity.
import { chromium } from 'playwright-core'
import { resolve } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import { parseMath } from '../src/math/parse.ts'
const root = resolve('.local/maths/external')
const items = JSON.parse(await readFile(resolve(root, 'items.json'), 'utf8'))
function canonical(t) {
  if (t.kind === 'glyph') return ['glyph', t.char]
  if (t.kind === 'space') return null
  if (t.kind === 'row') {
    const parts = t.items
      .map(canonical)
      .filter(Boolean)
      .flatMap((k) => (k[0] === 'row' ? k.slice(1) : [k]))
    return parts.length === 1 ? parts[0] : ['row', ...parts]
  }
  if (t.kind === 'fence')
    return canonical({
      kind: 'row',
      items: [{ kind: 'glyph', char: t.left }, t.base, { kind: 'glyph', char: t.right }],
    })
  if (t.kind === 'matrix') return [t.kind, t.env, t.rows.map((r) => r.map(canonical))]
  return [
    t.kind,
    ...Object.entries(t)
      .filter(([k, v]) => !['kind', 'limits'].includes(k) && v != null)
      .map(([k, v]) => [k, v?.kind ? canonical(v) : v]),
  ]
}
function fingerprint(s) {
  try {
    return JSON.stringify(canonical(parseMath(s)))
  } catch {
    return null
  }
}
const ctx = await chromium.launchPersistentContext(resolve(root, 'chrome'), {
  channel: process.env.TEST_CHANNEL || 'chrome',
  headless: true,
  downloadsPath: root,
  viewport: { width: 1190, height: 840 },
  args: ['--no-first-run', '--disable-background-networking', '--disable-sync'],
})
const p = ctx.pages()[0] ?? (await ctx.newPage()),
  el = (s) => p.locator(s),
  results = []
p.setDefaultTimeout(45000)
try {
  await p.goto('http://127.0.0.1:5173/')
  await el('#paper canvas').waitFor()
  await el('#text').fill('')
  await el('#formula').click()
  for (const [i, item] of items.entries()) {
    if (!(await el('#m-scan').evaluate((d) => d.open))) await el('#m-scan summary').click()
    await el('#m-file').setInputFiles(resolve(root, item.file))
    await el('#m-crop').waitFor()
    await el('#m-run').click()
    await p.waitForFunction(() => !document.querySelector('#m-run').disabled, null, {
      timeout: 190000,
    })
    const log = await el('#m-log').textContent()
    const tex = log ? '' : await el('#m-code').inputValue()
    const target = fingerprint(item.source),
      pred = fingerprint(tex)
    results.push({
      index: i,
      referenceParsed: !!target,
      rendered: (await el('#m-preview').isVisible()) && !log,
      match: !!target && target === pred,
      tex,
      log,
    })
    if (results.length % 10 === 0) {
      console.log(
        'attempts',
        results.length,
        'references parsed',
        results.filter((r) => r.referenceParsed).length,
        'predictions rendered',
        results.filter((r) => r.rendered).length,
        'matches',
        results.filter((r) => r.match).length,
      )
      await writeFile(resolve(root, 'results.json'), JSON.stringify(results, null, 2))
    }
  }
} finally {
  await ctx.close()
}
