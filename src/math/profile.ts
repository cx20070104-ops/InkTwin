import { han, type InkStyle, type Base, type Progress } from '../core.ts'
import { personalize, type Refinement } from '../style.ts'
import type { Glyph } from '../vision.ts'
import { fitSymbols } from './fit.ts'

export async function buildProfile(
  samples: Glyph[],
  name: string,
  mode: InkStyle['mode'],
  report: Progress,
  engine: Refinement,
  signal: AbortSignal,
  previous?: InkStyle,
  base: Base = 'j2',
) {
  const chinese = samples.filter((g) => han(g.char))
  const original =
    previous &&
    Object.entries(previous.variants)
      .filter(([c]) => han(c))
      .flatMap(([char, group]) => group.map((bitmap) => ({ char, bitmap })))
  const same =
    previous &&
    original &&
    chinese.length === original.length &&
    chinese.every((g, i) => g.char === original[i].char && g.bitmap === original[i].bitmap)
  const id = crypto.randomUUID(),
    date = Date.now()
  let style: InkStyle
  if (
    same &&
    mode === previous.mode &&
    (previous.refinement?.disabled ? 'off' : (previous.refinement?.engine ?? 'off')) === engine
  ) {
    // Adding symbols should neither retrain Qwen nor discard a chosen checkpoint.
    const { variants, math, ...saved } = previous
    style = { ...structuredClone(saved), id, date, name, variants: {} }
  } else if (chinese.length) {
    style = await personalize(chinese, name, mode, report, engine, signal)
  } else {
    // Do not use Latin strokes to drive the Chinese displacement network.
    style = {
      id,
      date,
      name,
      base,
      variants: {},
      field: Array(72).fill(0),
      adapter: Array.from({ length: 9 }, () => Array(72).fill(0)),
      weight: 0,
      mode: 'quick',
    }
  }
  const variants: InkStyle['variants'] = {}
  const traces: NonNullable<InkStyle['traces']> = {}
  for (const { char, bitmap, trace } of samples) {
    const group = (variants[char] ??= [])
    if (group.length < 5) {
      if (trace) {
        const shots = (traces[char] ??= [])
        while (shots.length < group.length) shots.push(null)
        shots.push(trace)
      }
      group.push(bitmap)
    }
  }
  style.traces = Object.keys(traces).length ? traces : undefined
  style.variants = variants
  style.math = await fitSymbols(style, report, signal)
  return style
}
