import { han, limit, median } from './core.ts'

// These boxes are only held during sample review. They are never stored with a profile.
export type Position = { row: object; index: number; center: number; side: number }
export type HandSpacing = { pitch: number; lines: number; pairs: number }

export function inferSpacing(kept: { char: string; position?: Position }[]): HandSpacing | undefined {
  const lines = new Map<object, Position[]>()
  for (const { char, position: p } of kept) {
    if (!p || !han(char) || !Number.isFinite(p.center) || !Number.isFinite(p.side) || p.side < 6)
      continue
    const items = lines.get(p.row) ?? []
    items.push(p)
    lines.set(p.row, items)
  }
  const estimates: number[] = []
  let pairs = 0
  for (const row of lines.values()) {
    if (row.length < 6) continue
    row.sort((a, b) => a.index - b.index)
    const typical = median(row.map((x) => x.side))
    const steps: number[] = []
    for (let i = 1; i < row.length; i++) {
      const left = row[i - 1],
        right = row[i]
      // An unchecked character, punctuation or formula breaks adjacency.
      if (right.index !== left.index + 1) continue
      if ([left, right].some((p) => p.side < 0.5 * typical || p.side > 1.65 * typical)) continue
      const pitch = (right.center - left.center) / typical
      if (pitch >= 0.62 && pitch <= 2.1) steps.push(pitch)
    }
    if (steps.length < 4) continue
    const pitch = median(steps)
    if (median(steps.map((x) => Math.abs(x - pitch))) > 0.23 * pitch) continue
    estimates.push(pitch)
    pairs += steps.length
  }
  if (estimates.length < 2 || pairs < 10) return
  const pitch = median(estimates)
  if (estimates.filter((v) => Math.abs(v - pitch) < 0.22 * pitch).length <= estimates.length / 2) return
  return { pitch, lines: estimates.length, pairs }
}

export function suggestedSpacing(profile: HandSpacing, size: number) {
  // square() fits the largest dimension to 75%, then paint() draws Han at 1.12 em.
  return limit(Math.round((profile.pitch * 0.75 * 1.12 - 1) * size), -2, 9)
}
