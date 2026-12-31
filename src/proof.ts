import { han, type InkStyle, type Sheet } from './core.ts'

export type Fallback = 'transfer' | 'base'
export type WritingChoice = 'current' | Fallback
export type ReviewPlan = { profile: string; choices: Record<string, Fallback> }

// Decisions belong to this document and this rendering mode only.
// No edits are applied to the writer's model, glyph samples or document text.
export function profileKey(s: InkStyle) {
  const mode = s.refinement
  return [s.id, mode?.engine || 'off', mode?.disabled ? 1 : 0, mode?.useInitial ? 1 : 0].join('/')
}
export function selectedPlan(doc: Sheet, style: InkStyle) {
  return doc.review?.profile === profileKey(style) ? doc.review.choices : {}
}
export function eligible(text: string, style: InkStyle) {
  const counts = new Map<string, number>()
  for (const c of text) {
    if (han(c) && !style.variants[c]?.length) counts.set(c, (counts.get(c) || 0) + 1)
  }
  return [...counts].sort((a, b) => b[1] - a[1]).map(([char, count]) => ({ char, count }))
}

export type Reading = { word: string; score: number }
export function decodeGreedy(data: Float32Array, words: string[]) {
  let word = '',
    last = 0,
    sum = 0,
    k = 0
  for (let i = 0; i < data.length; i += 2) {
    const id = data[i]
    if (id > 0 && id !== last && words[id]?.trim()) {
      word += words[id]
      sum += data[i + 1]
      k++
    }
    last = id
  }
  return { word, score: k ? sum / k : 0 }
}
// Make repeated labels collapse only when they are adjacent, as required by CTC.
export function topClasses(logits: Float32Array, classes: number) {
  if (!Number.isInteger(classes) || classes < 2 || logits.length % classes)
    throw Error('识字模型返回了不完整的结果。')
  const out = new Float32Array((logits.length / classes) * 2)
  for (let j = 0, i = 0; j < logits.length; j += classes, i += 2) {
    let best = j
    for (let t = j + 1; t < j + classes; t++) if (logits[t] > logits[best]) best = t
    out[i] = best - j
    out[i + 1] = logits[best]
  }
  return out
}
export type Trial = { kind: WritingChoice; readings: Reading[] }
export function consistent(t: Trial, expected: string) {
  return t.readings.length >= 2 && t.readings.every((r) => r.word === expected)
}
export function recommendation(trials: Trial[], expected: string) {
  const original = trials.find((t) => t.kind === 'current')
  if (!original || original.readings.some((r) => r.word === expected)) return
  // Always prefer the same writer's standard prediction over the base typeface.
  for (const kind of ['transfer', 'base'] as const) {
    const candidate = trials.find((t) => t.kind === kind)
    if (candidate && consistent(candidate, expected)) return kind
  }
}
