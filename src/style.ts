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
  type ComparisonGlyph,
  type InkStyle,
  type Progress,
} from './core.ts'
import { symbolSet } from './math/symbols.ts'
import { encodeWriter, decodeWriter, loadTransfer } from './transfer.ts'
import { bilinear, distill, loadRefine, nativeStyle, nativeTune, refine, tuneSplit } from './refine.ts'
import { evaluate } from './inference.ts'
import { adjust, calibrate } from './calibrate.ts'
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
export type Refinement = 'off' | NonNullable<InkStyle['refinement']>['engine']
export function distinctHan(samples: Glyph[]) {
  const first = new Map<string, Glyph>()
  for (const s of samples) if (han(s.char) && !first.has(s.char)) first.set(s.char, s)
  return [...first.values()]
}
export async function personalize(
  samples: Glyph[],
  name: string,
  mode: InkStyle['mode'],
  report: Progress,
  engine: Refinement = 'off',
  signal?: AbortSignal,
  audit = true,
  pairedMedian = engine !== 'off',
): Promise<InkStyle> {
  if (!samples.length) throw Error('尚未找到有效字形，请核对文字或换一张图片。')
  const variants: InkStyle['variants'] = {}
  for (const { char, bitmap } of samples.slice(0, 600)) {
    const group = (variants[char] ??= [])
    if (group.length < 5) group.push(bitmap)
  }
  const chinese = samples.filter((s) => han(s.char))
  const unique = distinctHan(chinese)
  if (engine !== 'off' && unique.length < 16) throw Error('增强需要至少 16 个不同汉字，请继续采集。')
  if (engine === 'personal' || engine === 'calibrated') {
    // Compute the base, writer code and ink ratio from 16 references only.
    // The audit targets are never sent to the loopback training process.
    const { train, validation, audit: count } = tuneSplit(unique.length)
    const refs = unique.slice(0, 16)
    const profile = await personalize(
      refs,
      name,
      mode,
      report,
      engine === 'personal' ? 'off' : 'student',
      signal,
      false,
      true,
    )
    const end = 16 + train + validation
    if (engine === 'calibrated') {
      const vector = profile.refinement!.vector,
        code = profile.code!
      const pairs = unique.slice(16, end).map((g) => {
        const source = normalized(glyph(g.char, profile.base))
        const estimate = refine(
          source,
          decodeWriter(source, code),
          code,
          vector,
          profile.base,
          profile.weight,
        )
        return { source, target: normalized(g.bitmap), ...estimate }
      })
      const { params, tuning } = await calibrate(
        pairs.slice(0, train),
        pairs.slice(train),
        report,
        signal,
      )
      profile.refinement = { engine, vector, params, tuning, initial: vector }
      report('正在自测未参与校准的字')
      const check = compareHeldOut(profile, unique.slice(end, end + count), vector)
      return { ...profile, check, variants }
    }
    const input = refs.map((g) => normalized(g.bitmap))
    for (const g of unique.slice(16, end))
      input.push(normalized(glyph(g.char, profile.base)), normalized(g.bitmap))
    await loadRefine()
    report('正在本机微调 Qwen，每轮用 ' + validation + ' 个验证字检查效果。首次运行可能需要几分钟。')
    const { initial, vector, tuning } = await nativeTune(input, profile, train, validation, signal)
    report('正在检查未参与微调和选轮次的 ' + count + ' 个字')
    profile.refinement = { engine, vector, tuning, initial }
    const check = compareHeldOut(profile, unique.slice(end, end + count), initial)
    return { ...profile, check, variants }
  }
  let check: InkStyle['check']
  if (audit && engine !== 'off' && unique.length >= 20) {
    // This temporary fit never sees the held-out characters, even during base selection.
    const trial = await personalize(unique.slice(0, 16), name, mode, report, engine, signal, false)
    report('正在用留出的手写字自测')
    check = compareHeldOut(trial, unique.slice(16, 28))
  }
  const pool = engine !== 'off' ? unique : chinese.length ? chinese : samples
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
  const ordered = weights.slice().sort((a, b) => a - b)
  const middle = ordered.length >> 1
  const ratio =
    pairedMedian && ordered.length % 2 === 0
      ? (ordered[middle] + ordered[middle - 1]) / 2
      : ordered[middle]
  const weight = limit(ratio * 1.2, -0.52, 0.85)
  const latent = fit(best.norms.map(features), fields, confidence)
  let code: number[] | undefined
  let refinement: InkStyle['refinement']
  if (chinese.length >= 4) {
    report('正在学习不同汉字的结构变化')
    await loadTransfer()
    code = encodeWriter(best.norms, targets, fields, confidence)
    if (engine !== 'off') {
      report(engine === 'native' ? '本机 Qwen3-VL 正在分析参考字' : '正在用蒸馏模型细化字形')
      await loadRefine()
      if (signal?.aborted) throw Error('已取消')
      const vector =
        engine === 'native'
          ? await nativeStyle(
              Array.from({ length: 16 }, (_, i) => targets[Math.floor((i * targets.length) / 16)]),
              signal,
            )
          : distill(best.norms, targets, fields, confidence, code, best.key, weight)
      refinement = { engine, vector }
    }
  }
  return {
    ...latent,
    code,
    refinement,
    check,
    base: best.key,
    variants,
    name,
    weight,
    mode,
    date: Date.now(),
    id: crypto.randomUUID(),
  }
}
export function warp(source: Raster, style: InkStyle) {
  const query = normalized(source)
  const x = features(query)
  let delta = style.code
    ? decodeWriter(query, style.code)
    : style.field.map((base, k) => {
        const residual = x.reduce((sum, v, i) => sum + v * style.adapter[i][k], 0)
        return base + limit(residual, -1.4, 1.4)
      })
  let weight = style.weight
  if (style.code && style.refinement && !style.refinement.disabled) {
    const { params, initial, vector, useInitial } = style.refinement
    const original = refine(
      query,
      delta,
      style.code,
      useInitial && initial ? initial : vector,
      style.base,
      weight,
    )
    const result = params && !useInitial ? adjust(original.field, original.pen, params) : original
    delta = result.field
    weight = result.pen
  }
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
      if (Math.abs(weight) > 0.02) {
        const sample = (x: number, y: number) => bilinear(alpha, size, x, y)
        const val = (weight > 0 ? Math.max : Math.min)(
          a,
          sample(sx - 1, sy),
          sample(sx + 1, sy),
          sample(sx, sy - 1),
          sample(sx, sy + 1),
        )
        a += (val - a) * Math.abs(weight)
      }
      pixels.data[(j * size + i) * 4 + 3] = a
    }
  g.putImageData(pixels, 0, 0)
  return g.canvas
}
const rendered = new Map<string, Raster>()
// Centered cosine distance discounts different amounts of ink. An empty
// image has no useful orientation, so it receives the worst possible error.
export function shapeDistance(x: Float32Array, y: Float32Array) {
  let a = 0,
    b = 0,
    aa = 0,
    bb = 0,
    ab = 0
  for (let i = 0; i < 48; i += 4)
    for (let j = 0; j < 48; j += 4) {
      let u = 0,
        v = 0
      for (let r = i; r < i + 4; r++)
        for (let c = j; c < j + 4; c++) {
          u += x[r * 48 + c]
          v += y[r * 48 + c]
        }
      a += u
      b += v
      aa += u * u
      bb += v * v
      ab += u * v
    }
  const norm = Math.sqrt(Math.max(0, (aa - (a * a) / 144) * (bb - (b * b) / 144)))
  return norm > 1e-6 ? limit(1 - (ab - (a * b) / 144) / norm, 0, 2) : 2
}
function compareHeldOut(trial: InkStyle, holdout: Glyph[], initialVector?: number[]) {
  const transfer = { ...trial, refinement: undefined }
  const glyphs: ComparisonGlyph[] = []
  const shape: NonNullable<NonNullable<InkStyle['check']>['shape']> = { transfer: 0, refined: 0 }
  const stats: NonNullable<InkStyle['check']> = {
    count: holdout.length,
    improved: 0,
    transfer: 0,
    refined: 0,
    glyphs,
    shape,
  }
  for (const { char, bitmap } of holdout) {
    if (trial.variants[char]) throw Error('自测字与参考字重叠，请重新选择。')
    const target = normalized(bitmap),
      base = glyph(char, trial.base)
    const error = (image: Raster, kind: keyof typeof shape) => {
      const g = ctx(48, 48)
      g.imageSmoothingQuality = 'high'
      g.drawImage(image, 0, 0, 48, 48)
      const normalizedImage = Float32Array.from(opacity(g.canvas), (a) => a / 255)
      shape[kind] = (shape[kind] ?? 0) + shapeDistance(normalizedImage, target) / holdout.length
      return distance(normalizedImage, target)
    }
    const before = warp(base, transfer),
      after = warp(base, trial)
    const old = error(before, 'transfer'),
      current = error(after, 'refined')
    // Retain the actual predictions from the disjoint fit. A later render
    // of these characters would simply reuse the user's own originals.
    let initial: ComparisonGlyph['initial']
    if (initialVector) {
      const engine = trial.refinement?.engine === 'calibrated' ? 'student' : 'native'
      const im = warp(base, { ...trial, refinement: { engine, vector: initialVector } })
      initial = { image: im.toDataURL(), error: error(im, 'initial') }
      stats.initial = (stats.initial ?? 0) + initial.error / holdout.length
    }
    glyphs.push({
      char,
      before: before.toDataURL(),
      after: after.toDataURL(),
      transfer: old,
      refined: current,
      initial,
    })
    stats.transfer += old / holdout.length
    stats.refined += current / holdout.length
    if (current < old) stats.improved++
  }
  return stats
}
export function prediction(
  char: string,
  style: InkStyle,
  choice: 'current' | 'transfer' | 'base' = 'current',
) {
  const basis = glyph(char, style.base)
  if (choice === 'base') return square(basis, 112)
  return warp(basis, choice === 'transfer' ? { ...style, refinement: undefined } : style)
}
export function adapt(char: string, style: InkStyle, color: string, variant: number) {
  const originals = style.variants[char]
  const index = originals ? variant % originals.length : -1
  const preference = originals ? undefined : style.printChoices?.[char]
  const key = style.id + color + char + index + (preference || '')
  const hit = rendered.get(key)
  if (hit) return hit
  const im = originals ? square(originals[index], 112) : prediction(char, style, preference)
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
  const list = chars(text).filter((c) => han(c) || symbolSet.includes(c))
  const direct = list.filter((c) => style.variants[c]).length
  return { direct, inferred: list.length - direct }
}
