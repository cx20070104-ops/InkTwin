import { build, context } from 'esbuild'
import subset from 'subset-font'
import { cp, mkdir, stat, rm, readFile, writeFile } from 'node:fs/promises'
import { basename } from 'node:path'
import { assets } from './assets.mjs'
const serveMode = process.argv.includes('--serve')
const dest = 'dist/'
const files = '.local/assets/ready'
const exists = async (file) => !!(await stat(file).catch(() => null))
const required = [
  'ocr-0.bin',
  'mfrenc-0.bin',
  'mfrenc-1.bin',
  'mfrdec-0.bin',
  'mfrdec-1.bin',
  'formula-tokens.json',
  'det-0.bin',
  'dict.json',
  'j2.woff2',
  'yo.woff2',
  'xiao.woff2',
  'j8.woff2',
  ...Array.from({ length: 6 }, (_, i) => 'dino-' + i + '.bin'),
]
if ((await Promise.all(required.map((f) => exists(files + '/' + f)))).includes(false))
  await assets()
const options = {
  entryPoints: { app: 'src/app.ts', worker: 'src/worker.ts' },
  target: 'es2022',
  outdir: 'dist',
  splitting: true,
  chunkNames: 'chunks/[name]-[hash]',
  format: 'esm',
  bundle: true,
  minify: true,
  legalComments: 'linked',
  logLevel: 'info',
  conditions: ['onnxruntime-web-use-extern-wasm'],
}
const copy = async (a, b) =>
  cp(a, dest + b, {
    recursive: true,
    filter: (p) => !basename(p).startsWith('._') && basename(p) !== '.DS_Store',
  })
if (process.argv.includes('--clean')) await rm(dest, { recursive: true, force: true })
await mkdir(dest + 'assets', { recursive: true })
await copy('public', '')
// Only the demonstration alphabet is required at first paint.
const prompt = (await readFile('src/demo.ts', 'utf8')) + '清松手写 2'
for (const name of ['j2', 'yo']) {
  const buffer = await readFile('.local/fonts/' + name + '.ttf')
  await writeFile(
    dest + 'assets/starter-' + name + '.woff2',
    await subset(buffer, name === 'yo' ? '气　' : prompt, { targetFormat: 'woff2' }),
  )
}
if (
  !(await exists(dest + 'licenses/fflate.txt')) ||
  (await Promise.all(required.map((f) => exists(dest + 'assets/' + f)))).includes(false) ||
  process.argv.includes('--assets')
) {
  await copy(files, 'assets')
  for (const ext of ['mjs', 'wasm']) {
    const file = 'ort-wasm-simd-threaded.' + ext
    await copy('node_modules/onnxruntime-web/dist/' + file, 'assets/' + file)
  }
  await copy(
    'node_modules/@fontsource-variable/host-grotesk/files/host-grotesk-latin-wght-normal.woff2',
    'assets/host.woff2',
  )
  for (const path of [
    'cmaps',
    'standard_fonts',
    'wasm',
    'build/pdf.worker.min.mjs',
    'build/pdf.renderer.min.mjs',
  ])
    await copy('node_modules/pdfjs-dist/' + path, basename(path))
  for (const mod of [
    '@fontsource-variable/host-grotesk',
    'lucide',
    'pdfjs-dist',
    'pdf-lib',
    'fflate',
  ])
    await copy(
      'node_modules/' + mod + '/LICENSE' + (mod === 'pdf-lib' ? '.md' : ''),
      'licenses/' + basename(mod) + '.txt',
    )
}
if (serveMode) {
  const ctx = await context(options)
  await ctx.rebuild()
  const server = await ctx.serve({ servedir: 'dist', host: '127.0.0.1', port: 5173 })
  console.log('Local http://127.0.0.1:' + server.port + '/')
} else await build(options)
