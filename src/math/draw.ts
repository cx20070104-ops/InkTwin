import { fontFamily, han, limit, random, type InkStyle, type Settings } from '../core.ts'
import { adapt } from '../style.ts'
import { paths } from './paths.ts'
import { joinIndex, mathMatch, paintJoin } from '../joins.ts'
import { type FormulaBox, type Mark } from './box.ts'

const pathCache = new Map<string, Path2D>()
const basePens = {
  j2: [0.056, 0.107, 1, -0.02],
  j8: [0.069, 0.043, 0.95, 0.006],
  yo: [0.061, 0.032, 1.01, 0],
  xiao: [0.049, 0.127, 0.96, -0.03],
}
export function startingPen(style?: InkStyle, base: Settings['base'] = 'j2') {
  const pen = basePens[style?.base ?? base].slice()
  if (style) {
    pen[0] = limit(pen[0] * (1 + style.weight * 0.3), 0.034, 0.092)
    if (style.code && style.field.length === 72) {
      let shear = 0
      for (let j = 0; j < 6; j++) shear += style.field[30 + j] - style.field[j]
      pen[1] += limit(shear / 180, -0.06, 0.06)
    }
  }
  return pen
}
function stroke(g: CanvasRenderingContext2D, commands: string, w: number, h: number) {
  let p = pathCache.get(commands)
  if (!p) {
    p = new Path2D(commands)
    pathCache.set(commands, p)
  }
  const q = new Path2D()
  q.addPath(p, new DOMMatrix().scale(w / 100, h / 100))
  g.stroke(q)
}
// Draw a single centerline glyph inside the current local coordinate system.
// This function is shared with the browser's fitting and validation routine.
export function letter(
  g: CanvasRenderingContext2D,
  c: string,
  w: number,
  h: number,
  em: number,
  params: number[],
  upright = false,
) {
  const [weight, shear, aspect, angle, sy = 1, tx = 0, ty = 0] = params
  const variable = /^[A-Za-z0-9\p{Script=Greek}ℏℓ]$/u.test(c)
  const k = variable ? aspect : 1
  const m = variable ? (upright ? shear * 0.4 : shear) : 0
  g.save()
  g.translate(w / 2 + tx * em, h / 2 + ty * em)
  g.rotate(angle)
  g.transform(k, 0, -m, sy, 0, 0)
  g.translate(-w / 2, -h / 2)
  g.lineCap = 'round'
  g.lineJoin = 'round'
  g.lineWidth = weight * em
  if (paths[c]) stroke(g, paths[c], w, h)
  else if ('.·:;'.includes(c)) {
    const dot = (y: number) => {
      g.beginPath()
      g.arc(w / 2, y, em * weight * 0.86, 0, 2 * Math.PI)
      g.fill()
    }
    if (c === ':' || c === ';') {
      dot(0)
      if (c === ':') dot(h)
      else {
        g.translate(0, h * 0.64)
        stroke(g, paths[','], w, h * 0.36)
      }
    } else dot(h / 2)
  } else if ('⋯…'.includes(c)) {
    for (const x of [0.1, 0.5, 0.9]) {
      g.beginPath()
      g.arc(x * w, h / 2, em * weight * 0.8, 0, Math.PI * 2)
      g.fill()
    }
  } else {
    g.textAlign = 'left'
    g.textBaseline = 'alphabetic'
    const bounds = g.measureText(c),
      a = bounds.actualBoundingBoxLeft + bounds.actualBoundingBoxRight,
      b = bounds.actualBoundingBoxAscent + bounds.actualBoundingBoxDescent
    if (a > 0 && b > 0) {
      g.scale(w / a, h / b)
      g.fillText(c, bounds.actualBoundingBoxLeft, bounds.actualBoundingBoxAscent)
    }
  }
  g.restore()
}
function structural(
  g: CanvasRenderingContext2D,
  t: Mark['type'],
  w: number,
  h: number,
  em: number,
  deflection: number,
) {
  const q = (x: number, y: number) => g.lineTo(x, y)
  if (t === 'dot' || t === 'ddot') {
    for (const x of t === 'dot' ? [0.5] : [0.33, 0.67]) {
      g.beginPath()
      g.arc(x * w, h / 2, Math.max(0.048 * em, g.lineWidth * 0.8), 0, 2 * Math.PI)
      g.fill()
    }
    return
  }
  g.beginPath()
  if (t === 'root') {
    g.moveTo(0, h * 0.68)
    q(0.113 * em, h * 0.63)
    q(0.247 * em, h)
    q(0.535 * em, 0)
    g.quadraticCurveTo(w * 0.54, deflection, w, 0)
  } else if (t === 'wave') {
    g.moveTo(0.05 * w, 0.72 * h)
    g.bezierCurveTo(0.38 * w, -h, 0.62 * w, 2 * h, 0.95 * w, 0.28 * h)
  } else if (t === 'hat') {
    g.moveTo(w * 0.08, h)
    q(w * 0.5, 0)
    q(w * 0.92, h)
  } else {
    const y = h * 0.5
    g.moveTo(0, y)
    g.quadraticCurveTo(w * 0.46, y + deflection, w, y - 0.23 * deflection)
    const dx = Math.min(w * 0.4, em * 0.171)
    if (t === 'vec' || t === 'both') {
      g.moveTo(w - dx, 0)
      q(w, y)
      q(w - dx, h)
    }
    if (t === 'left' || t === 'both') {
      g.moveTo(dx, 0)
      q(0, y)
      q(dx, h)
    }
  }
  g.stroke()
}
export function drawMath(
  g: CanvasRenderingContext2D,
  b: FormulaBox,
  x: number,
  axis: number,
  em: number,
  s: Settings,
  seed: number,
  color = s.color,
) {
  const rand = random(seed >>> 0),
    a = s.natural / 100,
    jitter = () => (rand() - 0.5) * a
  const p = s.style?.math && !s.style.math.disabled ? s.style.math.params : startingPen(s.style, s.base)
  const style = s.style
  g.save()
  g.fillStyle = color
  g.strokeStyle = color
  g.lineCap = 'round'
  g.lineJoin = 'round'
  g.font = '100px ' + fontFamily(style?.base ?? s.base)
  g.translate(x, axis)
  const joined = joinIndex(style)
  let next = 0
  for (const [i, m] of b.marks.entries()) {
    if (joined) {
      const hit = i >= next ? mathMatch(joined, b.marks, i, seed + i) : undefined
      if (hit) {
        next = i + hit.length
        const block = b.marks.slice(i, next)
        const last = block[block.length - 1]
        const top = Math.min(...block.map((v) => v.y)),
          bottom = Math.max(...block.map((v) => v.y + v.h))
        paintJoin(
          g,
          hit.sample,
          { x: m.x * em, y: top * em, w: (last.x + last.w - m.x) * em, h: (bottom - top) * em },
          color,
          m.em * em * p[0] * 0.9,
        )
      }
      if (i < next) {
        for (let k = 0; k < (style?.variants[m.char]?.length ? 6 : 7); k++) rand()
        continue
      }
    }
    const u = m.em * em,
      w = m.w * em,
      h = m.h * em,
      c = m.char
    g.save()
    g.translate(m.x * em, m.y * em)
    if (m.type === 'glyph') {
      const stretch = h > 1.2 * u && '(){}[]|‖⟨⟩'.includes(c)
      const variation = stretch ? 0 : 1
      g.translate(w / 2 + jitter() * 0.049 * u * variation, h / 2 + jitter() * 0.058 * u * variation)
      g.rotate(jitter() * 0.108 * variation)
      const k = 1 + jitter() * 0.086 * variation
      g.scale(k, k)
      g.globalAlpha = 1 - rand() * 0.088 * a
      const originals = style?.variants[c]
      if (style && originals?.length) {
        const slot = Math.floor(rand() * originals.length),
          source = originals[slot]
        // The square contains 75% ink extent. Crop back to the exact aspect
        // before fitting the real sample. Thin minus signs stay horizontal.
        const im = adapt(c, style, color, slot),
          f = 84 / Math.max(source.width, source.height)
        const sw = Math.max(1, Math.round(source.width * f)),
          sh = Math.max(1, Math.round(source.height * f))
        const scale = Math.min((w + 0.084 * u) / sw, (h + 0.052 * u) / sh)
        const dw = stretch ? w : sw * scale,
          dh = stretch ? h : sh * scale
        g.drawImage(im, (112 - sw) >> 1, (112 - sh) >> 1, sw, sh, -dw / 2, -dh / 2, dw, dh)
      } else if (style && han(c)) {
        g.drawImage(adapt(c, style, color, 0), -0.57 * u, -0.57 * u, 1.14 * u, 1.14 * u)
      } else {
        g.translate(-w / 2, -h / 2)
        const pen =
          (!style?.math?.disabled && !style?.math?.predictionPaused && style?.math?.learned?.[c]) || p
        letter(
          g,
          c,
          w,
          h,
          u,
          [
            pen[0] * (1 + jitter() * 0.105),
            pen[1] + jitter() * 0.055,
            pen[2],
            stretch ? 0 : pen[3],
            ...pen.slice(4),
          ],
          m.upright,
        )
      }
    } else {
      g.lineWidth = u * p[0] * 0.94
      structural(g, m.type, w, h, u, jitter() * 0.078 * u)
    }
    g.restore()
  }
  g.restore()
}
