// On-device fitting of seven bounded, writer-specific corrections to the frozen
// student's displacement and pen. All coordinates are in the 48 px model space.
import { limit, tick, type Progress, type TuneReport } from './core.ts'
import { bilinear } from './refine.ts'
export type CalibrationPair = {
  source: Float32Array
  target: Float32Array
  field: number[]
  pen: number
}
const side = 48
export function adjust(field: number[], pen: number, params: number[]) {
  const [width, sx, sy, shear, tilt, xOffset, yOffset] = params
  const delta = Array<number>(72)
  for (let k = 0; k < 36; k++) {
    const u = (k % 6) * 0.4 - 1,
      v = Math.floor(k / 6) * 0.4 - 1
    delta[k] = limit(field[k] + sx * u + shear * v + xOffset, -5, 5)
    delta[k + 36] = limit(field[k + 36] + sy * v + tilt * u + yOffset, -5, 5)
  }
  return { field: delta, pen: limit(pen + width, -0.72, 0.98) }
}

// A bounded 48px approximation to the production renderer. The blind audit
// always uses the full 112px renderer, independently of this training proxy.
function draw(pair: CalibrationPair, params: number[], image: Float32Array) {
  const { field, pen } = adjust(pair.field, pair.pen, params)
  const alpha = pair.source
  const sample = (x: number, y: number) => bilinear(alpha, side, x, y)
  const op = pen > 0 ? Math.max : Math.min
  for (let j = 0; j < side; j++)
    for (let i = 0; i < side; i++) {
      const u = (i * 4.999) / 47,
        v = (j * 4.999) / 47
      const x = i + bilinear(field, 6, u, v),
        y = j + bilinear(field, 6, u, v, 36)
      const k = j * side + i
      if (x < 1 || y < 1 || x >= 46 || y >= 46) {
        image[k] = 0
        continue
      }
      const a = sample(x, y)
      const near = op(a, sample(x - 1, y), sample(x + 1, y), sample(x, y - 1), sample(x, y + 1))
      image[k] = a + ((near - a) * Math.abs(pen) * 48) / 112
    }
}

type ErrorTerms = { density: number; ink: number; shape: number }
function measure(pairs: CalibrationPair[], params: number[]): ErrorTerms {
  const image = new Float32Array(side * side)
  let density = 0,
    ink = 0,
    shape = 0
  for (const pair of pairs) {
    draw(pair, params, image)
    let a = 0,
      b = 0,
      aa = 0,
      bb = 0,
      ab = 0
    for (let j = 0; j < 48; j += 4)
      for (let i = 0; i < 48; i += 4) {
        let x = 0,
          y = 0
        for (let v = j; v < j + 4; v++)
          for (let u = i; u < i + 4; u++) {
            const k = v * 48 + u
            x += image[k]
            y += pair.target[k]
          }
        a += x
        b += y
        aa += x * x
        bb += y * y
        ab += x * y
        density += Math.abs(x - y) / (side * side)
      }
    ink += Math.abs(a - b) / (side * side)
    const norm = Math.sqrt(Math.max(0, (aa - (a * a) / 144) * (bb - (b * b) / 144)))
    shape += 1 - (ab - (a * b) / 144) / Math.max(1e-6, norm)
  }
  const n = pairs.length
  return { density: density / n, ink: ink / n, shape: shape / n }
}
function cost(value: ErrorTerms, base: ErrorTerms) {
  const ratio = (k: keyof ErrorTerms) => (value[k] + 0.001) / (base[k] + 0.001)
  return 0.5 * ratio('density') + 0.4 * ratio('shape') + 0.1 * ratio('ink')
}
const step = [0.14, 0.74, 0.74, 0.95, 0.6, 0.32, 0.32]
const bound = [0.28, 2.4, 2.4, 3.6, 2.2, 0.8, 0.8]
export async function calibrate(
  train: CalibrationPair[],
  valid: CalibrationPair[],
  report: Progress,
  signal?: AbortSignal,
) {
  if (train.length < 8 || valid.length < 4) throw Error('用于校准的汉字不足。')
  let params = Array<number>(step.length).fill(0)
  const anchor = measure(train, params),
    baseline = measure(valid, params)
  const tuning: TuneReport = {
    train: train.length,
    validation: valid.length,
    baseline,
    selected: 0,
    steps: step.length,
    history: [],
  }
  let best = 1,
    scale = 1,
    stale = 0
  const loss = (p: number[]) =>
    cost(measure(train, p), anchor) + 0.002 * p.reduce((s, x, i) => s + (x / bound[i]) ** 2, 0)
  for (let round = 1; round <= 6; round++) {
    report('正在浏览器校准第 ' + round + ' 轮 · 用 ' + valid.length + ' 个字验证笔画')
    await tick()
    signal?.throwIfAborted()
    let candidate = params.slice(),
      score = loss(candidate)
    for (let k = 0; k < step.length; k++) {
      const start = candidate.slice()
      for (const direction of [-1, 1]) {
        const next = start.slice()
        next[k] = limit(next[k] + direction * step[k] * scale, -bound[k], bound[k])
        const value = loss(next)
        if (value < score - 1e-7) {
          candidate = next
          score = value
        }
      }
      if (k % 3 === 2) {
        await tick()
        signal?.throwIfAborted()
      }
    }
    const metrics = measure(valid, candidate),
      result = cost(metrics, baseline)
    const accepted =
      result < best - 0.0005 &&
      metrics.density <= baseline.density &&
      metrics.shape <= baseline.shape + 0.004
    tuning.history.push({
      round,
      score: result,
      density: metrics.density,
      shape: metrics.shape,
      reason: accepted
        ? null
        : metrics.density > baseline.density
          ? 'density'
          : metrics.shape > baseline.shape + 0.004
            ? 'shape'
            : 'no-gain',
      accepted,
    })
    if (accepted) {
      best = result
      params = candidate
      tuning.selected = round
      stale = 0
      scale *= 0.8
    } else {
      // candidate is discarded, so even the next search starts at the last accepted round.
      scale *= 0.5
      if (++stale === 2) break
    }
  }
  return { params, tuning }
}
