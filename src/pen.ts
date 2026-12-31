import { limit } from './core.ts'
import { plotStroke, maxPoints, type Point, type Strokes } from './joins.ts'

// A cancelled stroke is discarded. A second finger never ends the first pen.
export function penBoard(canvas: HTMLCanvasElement, thickness: number, update = () => {}) {
  const g = canvas.getContext('2d', { willReadFrequently: true })!
  let strokes: Strokes = []
  let active: number | undefined
  let count = 0,
    overflow = false
  const clear = () => g.clearRect(0, 0, canvas.width, canvas.height)
  const redraw = () => {
    clear()
    for (const path of strokes) plotStroke(g, path, thickness)
    update()
  }
  g.strokeStyle = '#193c84'
  const sample = (e: PointerEvent, initial = false) => {
    if (count >= maxPoints) {
      overflow = true
      return
    }
    const rect = canvas.getBoundingClientRect()
    const path = strokes[strokes.length - 1],
      prev = path.at(-1)
    const start = strokes[0]?.[0]?.[2]
    const x = limit(((e.clientX - rect.left) / rect.width) * canvas.width, 0, canvas.width)
    const y = limit(((e.clientY - rect.top) / rect.height) * canvas.height, 0, canvas.height)
    if (!initial && prev && Math.hypot(x - prev[0], y - prev[1]) < 0.34) return
    const p = e.pointerType === 'pen' ? limit(e.pressure || prev?.[3] || 0.5, 0.04, 1) : 0.5
    const point: Point = [
      Math.round(x * 10) / 10,
      Math.round(y * 10) / 10,
      Math.max(start ?? 0, prev?.[2] ?? 0, Math.round(e.timeStamp)),
      Math.round(p * 100) / 100,
    ]
    path.push(point)
    count++
    plotStroke(g, prev ? [prev, point] : [point], thickness)
  }
  canvas.onpointerdown = (e) => {
    if (active !== undefined || e.button !== 0 || canvas.getAttribute('aria-disabled') === 'true') return
    e.preventDefault()
    canvas.setPointerCapture(e.pointerId)
    active = e.pointerId
    strokes.push([])
    sample(e, true)
    update()
  }
  canvas.onpointermove = (e) => {
    if (e.pointerId !== active) return
    for (const evt of e.getCoalescedEvents?.() ?? []) sample(evt)
    sample(e)
  }
  canvas.onpointerup = (e) => {
    if (e.pointerId !== active) return
    sample(e)
    active = undefined
    update()
  }
  function undo() {
    active = undefined
    count -= strokes.pop()?.length ?? 0
    overflow = false
    redraw()
  }
  canvas.onpointercancel = canvas.onlostpointercapture = (e) => {
    if (e.pointerId === active) undo()
  }
  return {
    get lines() {
      return strokes.length
    },
    get active() {
      return active !== undefined
    },
    get limitReached() {
      return overflow
    },
    read() {
      const time = strokes[0]?.[0]?.[2] ?? 0
      return strokes.map((path) => path.map(([x, y, t, p]): Point => [x, y, t - time, p]))
    },
    reset() {
      active = undefined
      strokes = []
      count = 0
      overflow = false
      redraw()
    },
    undo,
  }
}
