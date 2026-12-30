import {
  bases,
  ctx,
  crop,
  limit,
  mean,
  median,
  han,
  fontFamily,
  loadBase,
  chars,
  type Base,
  type InkStyle,
  type Progress,
} from './core.ts'
import { encodeWriter, decodeWriter, loadTransfer } from './transfer.ts'
import { evaluate } from './inference.ts'
import { bounds, type Glyph } from './vision.ts'
type Raster = HTMLCanvasElement
const area = 48 * 48
const basis = new Map<string, Raster>()
function opacity(c: Raster) {
  const a = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data
  const alpha = new Uint8Array(a.length / 4)
  for (let i = 0; i < alpha.length; i++) alpha[i] = a[i * 4 + 3]
  return alpha
}
export function glyph(char: string, base: Base) {
  const key = base + char,
    hit = basis.get(key)
  if (hit) return hit
  const g = ctx(144, 144)
  g.font = '108px ' + fontFamily(base)
  g.textAlign = 'center'
  g.textBaseline = 'middle'
  g.fillText(char, 72, 72)
  const box = bounds(opacity(g.canvas), 144, { x: 0, y: 0, w: 144, h: 144 })
  const cropped = box ? crop(g.canvas, box) : g.canvas
  if (basis.size >= 800) basis.clear()
  basis.set(key, cropped)
  return cropped
}
export function clearGlyphs() {
  basis.clear()
  rendered.clear()
}
export function square(im: Raster, size = 48) {
  const g = ctx(size, size)
  const ratio = (size * 0.75) / Math.max(im.width, im.height)
  const w = Math.max(1, Math.round(ratio * im.width)),
    h = Math.max(1, Math.round(ratio * im.height))
  g.imageSmoothingQuality = 'high'
  g.drawImage(im, (size - w) >> 1, (size - h) >> 1, w, h)
  return g.canvas
}
function normalized(c: Raster) {
  return Float32Array.from(opacity(square(c)), (v) => v / 255)
}
function features(im: Float32Array) {
  // Centered 3x3 ink densities encode the structure of a query character.
  const cells = Array(9).fill(0)
  for (let y = 6; y < 42; y++)
    for (let x = 6; x < 42; x++)
      cells[Math.floor((y - 6) / 12) * 3 + Math.floor((x - 6) / 12)] += im[y * 48 + x] / 144
  const m = mean(cells)
  return cells.map((v) => limit((v - m) * 3, -1, 1))
}
function distance(x: Float32Array, y: Float32Array) {
  let score = 0
  for (let j = 0; j < 48; j += 3)
    for (let i = 0; i < 48; i += 3) {
      let delta = 0
      for (let a = 0; a < 3; a++)
        for (let b = 0; b < 3; b++) {
          const k = (j + a) * 48 + i + b
          delta += x[k] - y[k]
        }
      score += Math.abs(delta)
    }
  return score / area
}
function cosine(a: Float32Array, b: Float32Array) {
  let ab = 0,
    aa = 0,
    bb = 0
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i]
    aa += a[i] * a[i]
    bb += b[i] * b[i]
  }
  return ab / Math.max(1e-6, Math.sqrt(aa * bb))
}
async function encode(ims: Raster[]) {
  // Each glyph occupies exactly 4x4 ViT patches.
  const g = ctx(224, 224, true)
  for (let i = 0; i < 16; i++)
    g.drawImage(square(ims[i % ims.length], 56), (i % 4) * 56, Math.floor(i / 4) * 56)
  const rgb = g.getImageData(0, 0, 224, 224).data
  const n = 224 * 224,
    input = new Float32Array(n * 3)
  for (let c = 0; c < 3; c++)
    for (let j = 0; j < n; j++) {
      input[c * n + j] = (rgb[4 * j + c] / 255 - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c]
    }
  const tokens = await evaluate('dino', input, [1, 3, 224, 224])
  if (tokens.length !== 257 * 768) throw Error('视觉特征维度异常。')
  return tokens
}
function compareTokens(reference: Float32Array, target: Float32Array) {
  const block = (a: Float32Array, i: number) => a.subarray(i * 768, (i + 1) * 768)
  const global = cosine(block(reference, 0), block(target, 0))
  const local = Array(16).fill(0)
  for (let i = 0; i < 256; i++) {
    const cell = Math.floor(i / 64) * 4 + Math.floor((i % 16) / 4)
    local[cell] += cosine(block(reference, i + 1), block(target, i + 1)) / 16
  }
  return { local, loss: (1 - global) * 0.4 + (1 - mean(local)) * 0.6 }
}
// Fit a separate regularized linear predictor for each node of the warp grid.
// Targets are deviations from the robust population flow of this writer.
export function fit(inputs: number[][], fields: number[][], confidence: number[]) {
  const field = Array.from({ length: 72 }, (_, k) => {
    const values = fields.map((f) => f[k]),
      center = median(values)
    return limit(
      values.reduce((sum, v, i) => sum + limit(v, center - 1.5, center + 1.5) * confidence[i], 0) /
        (mean(confidence) * confidence.length),
      -4.3,
      4.3,
    )
  })
  const adapter = Array.from({ length: 9 }, () => Array(72).fill(0))
  if (inputs.length >= 4)
    for (let pass = 0; pass < 20; pass++) {
      for (let k = 0; k < 72; k++) {
        const gradient = Array(9).fill(0)
        for (let i = 0; i < inputs.length; i++) {
          const row = inputs[i]
          let error = field[k] - fields[i][k]
          for (let j = 0; j < 9; j++) error += row[j] * adapter[j][k]
          for (let j = 0; j < 9; j++) gradient[j] += row[j] * limit(error, -2, 2) * confidence[i]
        }
        for (let j = 0; j < 9; j++)
          adapter[j][k] -= 0.35 * (gradient[j] / inputs.length + 0.15 * adapter[j][k])
      }
    }
  return { field, adapter }
}
export async function personalize(
  samples: Glyph[],
  name: string,
  mode: InkStyle['mode'],
  report: Progress,
): Promise<InkStyle> {
  if (!samples.length) throw Error('尚未找到有效字形，请核对文字或换一张图片。')
  const variants: InkStyle['variants'] = {}
  for (const { char, bitmap } of samples.slice(0, 600)) {
    const group = (variants[char] ??= [])
    if (group.length < 5) group.push(bitmap)
  }
  const chinese = samples.filter((s) => han(s.char))
  const pool = chinese.length ? chinese : samples
  const train = Array.from(
    { length: Math.min(64, pool.length) },
    (_, i) => pool[Math.floor((pool.length * i) / Math.min(64, pool.length))],
  )
  const targets = train.map((g) => normalized(g.bitmap))
  report('正在载入手写字形')
  const keys = Object.keys(bases) as Base[]
  await Promise.all(keys.map(loadBase))
  clearGlyphs()
  const selection = train.slice(0, 16)
  let ref: Float32Array | undefined
  if (mode === 'deep') {
    report('正在提取 DINOv2 视觉特征')
    ref = await encode(selection.map((s) => s.bitmap))
  }
  const scores = []
  for (const [idx, key] of keys.entries()) {
    const tiles = train.map((g) => glyph(g.char, key)),
      norms = tiles.map(normalized)
    const losses = norms.map((r, i) => distance(r, targets[i]))
    let deepScore = 0,
      local: number[] = []
    if (ref) {
      report('正在比对字形结构 ' + (idx + 1) + ' / ' + keys.length)
      const d = compareTokens(ref, await encode(tiles.slice(0, 16)))
      deepScore = d.loss
      local = d.local
    }
    scores.push({ key, norms, losses, local, score: mean(losses) + 0.42 * deepScore })
  }
  const best = scores.sort((a, b) => a.score - b.score)[0]
  report('正在学习笔画方向与重心')
  const fields: number[][] = []
  for (let start = 0; start < train.length; start += 16) {
    const count = Math.min(16, train.length - start)
    const pairs = new Float32Array(area * 2 * count)
    for (let i = 0; i < count; i++) {
      pairs.set(best.norms[start + i], 2 * i * area)
      pairs.set(targets[start + i], (2 * i + 1) * area)
    }
    const pred = await evaluate('flow', pairs, [count, 2, 48, 48])
    for (let i = 0; i < count; i++) fields.push(Array.from(pred.subarray(72 * i, 72 * (i + 1))))
  }
  const confidence = best.losses.map(
    (loss, i) => limit((best.local[i] ?? 0.65) ** 2 * 2.1, 0.25, 1.5) * limit(1.45 - 3 * loss, 0.25, 1),
  )
  const weights = targets.map((a, i) =>
    Math.log((a.reduce((s, v) => s + v, 0) + 1) / (best.norms[i].reduce((s, v) => s + v, 0) + 1)),
  )
  const weight = limit(median(weights) * 1.2, -0.52, 0.85)
  const latent = fit(best.norms.map(features), fields, confidence)
  let code: number[] | undefined
  if (chinese.length >= 4) {
    report('正在学习不同汉字的结构变化')
    await loadTransfer()
    code = encodeWriter(best.norms, targets, fields, confidence)
  }
  return {
    ...latent,
    code,
    base: best.key,
    variants,
    name,
    weight,
    mode,
    date: Date.now(),
    id: crypto.randomUUID(),
  }
}
function bilinear(data: ArrayLike<number>, stride: number, x: number, y: number, offset = 0) {
  const ix = Math.floor(x),
    iy = Math.floor(y),
    i = iy * stride + ix + offset
  const u = x - ix,
    v = y - iy
  return (
    (1 - v) * ((1 - u) * data[i] + u * data[i + 1]) +
    v * ((1 - u) * data[i + stride] + u * data[i + stride + 1])
  )
}
export function warp(source: Raster, style: InkStyle) {
  const query = normalized(source)
  const x = features(query)
  const delta = style.code
    ? decodeWriter(query, style.code)
    : style.field.map((base, k) => {
        const residual = x.reduce((sum, v, i) => sum + v * style.adapter[i][k], 0)
        return base + limit(residual, -1.4, 1.4)
      })
  const size = 112
  const alpha = opacity(square(source, size))
  const g = ctx(size, size),
    pixels = g.createImageData(size, size)
  const r = size / 48
  for (let j = 0; j < size; j++)
    for (let i = 0; i < size; i++) {
      const u = (i * 4.999) / (size - 1),
        v = (j * 4.999) / (size - 1)
      const sx = i + r * bilinear(delta, 6, u, v),
        sy = j + r * bilinear(delta, 6, u, v, 36)
      if (sx < 1 || sy < 1 || sx >= size - 2 || sy >= size - 2) continue
      let a = bilinear(alpha, size, sx, sy)
      if (Math.abs(style.weight) > 0.02) {
        const sample = (x: number, y: number) => bilinear(alpha, size, x, y)
        const val = (style.weight > 0 ? Math.max : Math.min)(
          a,
          sample(sx - 1, sy),
          sample(sx + 1, sy),
          sample(sx, sy - 1),
          sample(sx, sy + 1),
        )
        a += (val - a) * Math.abs(style.weight)
      }
      pixels.data[(j * size + i) * 4 + 3] = a
    }
  g.putImageData(pixels, 0, 0)
  return g.canvas
}
const rendered = new Map<string, Raster>()
export function adapt(char: string, style: InkStyle, color: string, variant: number) {
  const originals = style.variants[char]
  const index = originals ? variant % originals.length : -1
  const key = style.id + color + char + index
  const hit = rendered.get(key)
  if (hit) return hit
  const im = originals ? square(originals[index], 112) : warp(glyph(char, style.base), style)
  const g = ctx(im.width, im.height)
  g.drawImage(im, 0, 0)
  g.globalCompositeOperation = 'source-in'
  g.fillStyle = color
  g.fillRect(0, 0, im.width, im.height)
  if (rendered.size >= 1100) rendered.clear()
  rendered.set(key, g.canvas)
  return g.canvas
}
export function coverage(text: string, style: InkStyle) {
  const list = chars(text).filter((c) => han(c) || /[a-zA-Z0-9]/.test(c))
  const direct = list.filter((c) => style.variants[c]).length
  return { direct, inferred: list.length - direct }
}
