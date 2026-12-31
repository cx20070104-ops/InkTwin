import { ctx, limit, tick, type InkStyle, type Progress, type TuneReport } from '../core.ts'
import { square, shapeDistance } from '../style.ts'
import { metrics } from './box.ts'
import { letter, startingPen } from './draw.ts'
import { paths } from './paths.ts'
import { alphabet, loadSymbols, predictSymbols, representatives } from './predict.ts'

export function mathSplit(n: number) {
  if (!Number.isInteger(n) || n < 8) throw Error('至少需要 8 个不同的符号。')
  const m = Math.min(12, Math.max(2, Math.floor(n / 5)))
  // Distributed sampling avoids validating exclusively on Greek or capitals
  // for a sorted sheet. The labels and images never determine the split.
  const valid: number[] = [],
    audit: number[] = [],
    train: number[] = []
  for (let i = 0; i < m; i++) {
    valid.push(Math.floor(((i + 0.25) * n) / m))
    audit.push(Math.floor(((i + 0.75) * n) / m))
  }
  for (let i = 0; i < n; i++) if (!valid.includes(i) && !audit.includes(i)) train.push(i)
  return { valid, audit, train }
}
export function specimen(c: string, params: number[], n = 48) {
  const g = ctx(n, n)
  paintGlyph(g, c, params, n, 0)
  return g.canvas
}
function paintGlyph(
  g: CanvasRenderingContext2D,
  c: string,
  params: number[],
  n: number,
  offset: number,
) {
  const box = metrics(c),
    em = (n * 0.75) / Math.max(box.w, box.h)
  g.save()
  g.strokeStyle = g.fillStyle = '#142d63'
  g.translate((n - box.w * em) / 2, (n - box.h * em) / 2 + offset)
  letter(g, c, box.w * em, box.h * em, em, params)
  g.restore()
}
export function alpha(c: HTMLCanvasElement) {
  const pixels = c.getContext('2d')!.getImageData(0, 0, 48, 48).data
  return Float32Array.from({ length: 2304 }, (_, i) => pixels[i * 4 + 3] / 255)
}
export function errors(a: Float32Array, b: Float32Array) {
  let density = 0,
    ink = 0
  for (let y = 0; y < 48; y += 4)
    for (let x = 0; x < 48; x += 4) {
      let mass = 0
      for (let j = y; j < y + 4; j++)
        for (let i = x; i < x + 4; i++) mass += a[j * 48 + i] - b[j * 48 + i]
      density += Math.abs(mass) / 2304
      ink += mass / 2304
    }
  const shape = shapeDistance(a, b)
  return { density, shape, score: 0.52 * shape + 0.4 * density + 0.08 * Math.abs(ink) }
}
// Only the reference and validation partitions are visible while fitting.
export async function fitCurves(
  chars: string[],
  truth: Map<number, Float32Array>,
  train: number[],
  valid: number[],
  initial: number[],
  report: Progress,
  signal?: AbortSignal,
  yieldFrame = tick,
) {
  // Do one canvas readback per candidate. Per-symbol readbacks forced thousands
  // of browser graphics synchronizations on a 96-symbol profile.
  const strip = ctx(48, 48 * Math.max(train.length, valid.length))
  const sample = new Float32Array(2304)
  const evaluate = (set: number[], p: number[]) => {
    let score = 0,
      density = 0,
      shape = 0
    strip.clearRect(0, 0, 48, 48 * set.length)
    set.forEach((i, k) => paintGlyph(strip, chars[i], p, 48, 48 * k))
    const data = strip.getImageData(0, 0, 48, 48 * set.length).data
    let offset = 3
    for (const i of set) {
      for (let k = 0; k < 2304; k++, offset += 4) sample[k] = data[offset] / 255
      const e = errors(sample, truth.get(i)!)
      score += e.score
      density += e.density
      shape += e.shape
    }
    return { score: score / set.length, density: density / set.length, shape: shape / set.length }
  }
  const baseline = evaluate(valid, initial)
  const tuning: TuneReport = {
    train: train.length,
    validation: valid.length,
    selected: 0,
    steps: 4,
    baseline,
    history: [],
  }
  const change = [0.013, 0.085, 0.076, 0.044],
    min = [0.028, -0.19, 0.8, -0.115],
    max = [0.107, 0.32, 1.16, 0.115]
  let params = initial,
    scale = 1,
    stale = 0,
    best = baseline.score
  for (let round = 1; round <= 6; round++) {
    report('正在校准公式笔形，第 ' + round + ' 轮 · 用 ' + valid.length + ' 个符号验证')
    let candidate = params.slice(),
      cost = evaluate(train, candidate).score
    for (let j = 0; j < 4; j++) {
      await yieldFrame()
      signal?.throwIfAborted()
      const base = candidate.slice()
      for (const sign of [-1, 1]) {
        const trial = base.slice()
        trial[j] = limit(base[j] + change[j] * scale * sign, min[j], max[j])
        const s = evaluate(train, trial).score
        if (s < cost - 0.00001) {
          candidate = trial
          cost = s
        }
      }
    }
    const current = evaluate(valid, candidate)
    const accepted =
      current.score < best - 0.0001 &&
      current.density <= baseline.density + 0.001 &&
      current.shape <= baseline.shape + 0.003
    const reason = accepted
      ? null
      : current.density > baseline.density + 0.001
        ? 'density'
        : current.shape > baseline.shape + 0.003
          ? 'shape'
          : 'no-gain'
    tuning.history.push({ round, ...current, accepted, reason })
    if (accepted) {
      params = candidate
      best = current.score
      tuning.selected = round
      stale = 0
      scale *= 0.76
    } else {
      scale *= 0.5
      if (++stale >= 2) break
    }
  }
  return { params, tuning }
}

export function checkPrediction(
  chars: string[],
  truth: Map<number, Float32Array>,
  train: number[],
  valid: number[],
  params: number[],
) {
  const eligible = (i: number) => chars[i].length === 1 && alphabet.includes(chars[i])
  const refs = representatives(train.filter(eligible)),
    holdout = valid.filter(eligible)
  if (!refs.length || holdout.length < 4) return
  if (new Set([...refs, ...holdout].map((i) => chars[i])).size !== refs.length + holdout.length)
    throw Error('参考和验证符号重叠。')
  const predicted = predictSymbols(refs.map((i) => ({ char: chars[i], alpha: truth.get(i)! })))
  const evaluate = (pen: (c: string) => number[]) => {
    let score = 0,
      density = 0,
      shape = 0
    for (const i of holdout) {
      const c = chars[i],
        e = errors(alpha(specimen(c, pen(c))), truth.get(i)!)
      score += e.score / holdout.length
      density += e.density / holdout.length
      shape += e.shape / holdout.length
    }
    return { score, density, shape }
  }
  const a = evaluate(() => params),
    b = evaluate((c) => predicted[c])
  const accepted =
    b.score < a.score - 0.0001 && b.density <= a.density + 0.001 && b.shape <= a.shape + 0.003
  return {
    predicted,
    modelCheck: { train: refs.length, valid: holdout.length, before: a.score, after: b.score, accepted },
  }
}

export async function fitSymbols(style: InkStyle, report: Progress, signal?: AbortSignal) {
  const chars = Object.keys(style.variants).filter((c) => paths[c] && style.variants[c]?.length)
  if (chars.length < 8) return undefined
  const { train, valid, audit } = mathSplit(chars.length)
  const target = (i: number) => alpha(square(style.variants[chars[i]][0]))
  const truth = new Map([...train, ...valid].map((i) => [i, target(i)]))
  const initial = startingPen(style)
  const { params, tuning } = await fitCurves(chars, truth, train, valid, initial, report, signal)
  const eligible = (i: number) => chars[i].length === 1 && alphabet.includes(chars[i])
  let check: ReturnType<typeof checkPrediction>
  let predictionUnavailable = false
  if (train.filter(eligible).length >= 16 && valid.filter(eligible).length >= 4) {
    report('正在用留出的数字和字母检查逐字预测')
    const loaded = await loadSymbols().then(
      () => true,
      () => false,
    )
    signal?.throwIfAborted()
    if (loaded) check = checkPrediction(chars, truth, train, valid, params)
    else predictionUnavailable = true
  }
  const learned = check?.modelCheck.accepted ? check.predicted : undefined
  const result = audit.map((i) => {
    const char = chars[i],
      input = target(i),
      a = specimen(char, initial),
      b = specimen(char, learned?.[char] ?? params)
    return {
      char,
      before: errors(alpha(a), input).score,
      after: errors(alpha(b), input).score,
      initial: specimen(char, initial, 108).toDataURL(),
      prediction: specimen(char, learned?.[char] ?? params, 108).toDataURL(),
    }
  })
  return { params, tuning, audit: result, learned, modelCheck: check?.modelCheck, predictionUnavailable }
}
