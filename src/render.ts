import {
  pageWidth as W,
  pageHeight as H,
  ctx,
  random,
  han,
  fontFamily,
  canvasBlob,
  tick,
  download,
  type Settings,
  type Figure,
  type Sheet,
  type Progress,
} from './core.ts'
import { paperLines, type Page } from './layout.ts'
import { adapt } from './style.ts'
import { sketch } from './vision.ts'
import { drawMath } from './math/draw.ts'
import { joinIndex, textMatch, paintJoin } from './joins.ts'

const sketches = new WeakMap<HTMLCanvasElement, { key: string; bitmap: HTMLCanvasElement }>()
function paper(g: CanvasRenderingContext2D, s: Settings) {
  g.fillStyle = '#fff'
  g.fillRect(0, 0, W, H)
  const { first, line, edge } = paperLines(s)
  const end = H - edge
  if (s.paper === 'plain') return
  g.lineWidth = 1.15
  g.strokeStyle = '#d8e1ee'
  g.fillStyle = '#c5cede'
  g.beginPath()
  if (s.paper === 'rule') {
    for (let y = first; y <= end; y += line) {
      g.moveTo(edge, y)
      g.lineTo(W - edge, y)
    }
  } else if (s.paper === 'dot') {
    for (let x = edge; x <= W - edge; x += line / 2)
      for (let y = first - line; y <= end; y += line / 2) g.fillRect(x, y, 2.8, 2.8)
  } else {
    for (let y = first - line; y <= end; y += line / 2) {
      g.moveTo(edge, y)
      g.lineTo(W - edge, y)
    }
    for (let x = edge; x <= W - edge; x += line / 2) {
      g.moveTo(x, edge)
      g.lineTo(x, end)
    }
  }
  g.stroke()
}
export function paint(page: Page, s: Settings, scale = 1.5) {
  const g = ctx(W * scale, H * scale)
  g.scale(scale, scale)
  g.imageSmoothingQuality = 'high'
  paper(g, s)
  const base = s.style?.base ?? s.base
  const natural = s.natural / 100
  const joined = joinIndex(s.style)
  const rand = random(s.seed * 1327 + (page.find((r) => r.type !== 'image')?.index || 0))
  for (const r of page) {
    if (r.type === 'image') {
      let image = r.image.image
      if (r.image.mode === 'sketch') {
        const key = s.color + (s.style?.id ?? '')
        let cached = sketches.get(image)
        if (!cached || cached.key !== key) {
          cached = { key, bitmap: sketch(image, s.color, s.style?.weight) }
          sketches.set(image, cached)
        }
        image = r.image.labels?.length ? labelSketch(r.image, s, cached.bitmap) : cached.bitmap
      }
      g.drawImage(image, r.x, r.y, r.w, r.h)
      continue
    }
    const { text, size, y } = r
    let x = r.x
    const emphasis = r.type === 'title' || r.type === 'heading'
    if (emphasis) {
      const start = x - size * 0.09,
        stop = x + r.width + size * 0.06
      g.save()
      g.lineCap = 'round'
      g.lineWidth = size * (r.type === 'title' ? 0.29 : 0.22)
      g.strokeStyle = r.type === 'title' ? '#ffe696' : '#bde9d8'
      g.beginPath()
      g.moveTo(start, y + size * 0.28)
      g.quadraticCurveTo((start + stop) / 2, y + size * 0.36, stop, y + size * 0.26)
      g.stroke()
      if (r.type === 'title') {
        g.strokeStyle = s.color
        g.lineWidth = 2.4
        g.beginPath()
        g.moveTo(start - size * 0.12, y + size * 0.65)
        g.quadraticCurveTo(x + r.width * 0.55, y + size * 0.53, stop + size * 0.3, y + size * 0.61)
        g.stroke()
      }
      g.restore()
    }
    const color = r.type === 'question' ? '#a14933' : s.color
    g.fillStyle = color
    g.strokeStyle = color
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.font = size + 'px ' + fontFamily(base)
    const slope = (rand() - 0.5) * size * 0.12 * natural
    const row = Array.from(text)
    let next = 0
    for (const [i, ch] of row.entries()) {
      const step = r.advances[i]
      const formula = r.formulas?.get(i)
      if (formula) {
        drawMath(
          g,
          formula.box,
          x + (step - formula.em * formula.box.w) / 2,
          y,
          formula.em,
          s,
          s.seed * 1327 + formula.start * 37,
          color,
        )
        x += step
        continue
      }
      const dx = natural * (rand() - 0.5) * size * 0.13
      const dy = natural * (rand() - 0.5) * size * 0.2 + (slope * (x - r.x)) / W
      const ratio = 1 + natural * (rand() - 0.5) * 0.19
      if (joined && han(ch)) {
        const hit = i >= next ? textMatch(joined, row, i, s.seed * 1327 + r.index + i) : undefined
        if (hit) {
          next = i + hit.length
          const width = r.advances.slice(i, next).reduce((a, b) => a + b, 0)
          paintJoin(
            g,
            hit.sample,
            {
              x: x + size * 0.026,
              y: y - 0.45 * size + dy * 0.45,
              w: width - size * 0.052,
              h: size * 0.9,
            },
            color,
          )
        }
        if (i < next) {
          // Keep every later character's seeded jitter stable when one unit changes.
          rand()
          rand()
          rand()
          x += step
          continue
        }
      }
      g.save()
      g.translate(x + step / 2 + dx, y + dy)
      g.rotate(natural * (rand() - 0.5) * 0.22)
      g.scale(ratio, ratio)
      g.globalAlpha = 1 - natural * rand() * 0.15
      if (s.style && (han(ch) || s.style.variants[ch])) {
        const im = adapt(ch, s.style, color, Math.floor(rand() * 500))
        const dim = size * (han(ch) ? 1.12 : 0.91)
        g.drawImage(im, -dim / 2, -dim / 2, dim, dim)
      } else {
        const max = step * 1.26
        g.fillText(ch, 0, 0, max)
        if (emphasis) {
          g.lineWidth = size * 0.018
          g.strokeText(ch, 0, 0, max)
        }
      }
      g.restore()
      x += step
    }
  }
  return g.canvas
}
export async function saveDocument(
  pages: Page[],
  settings: Settings,
  doc: Sheet,
  index: number,
  format: 'png' | 'pdf' | 'zip',
  progress: Progress,
) {
  const name = doc.name.trim() || '手写文稿'
  if (!pages.some((p) => p.length)) throw Error('请先填写文稿或添加图片。')
  if (format === 'png') {
    download(await canvasBlob(paint(pages[index], settings, 2)), name + '-' + (index + 1) + '.png')
    return
  }
  if (format === 'zip') {
    const { zipSync } = await import('fflate')
    const images: Record<string, Uint8Array> = {}
    for (const [i, page] of pages.entries()) {
      progress('正在生成图片 ' + (i + 1) + ' / ' + pages.length)
      const bitmap = paint(page, settings, 2)
      images[String(i + 1).padStart(3, '0') + '.png'] = new Uint8Array(
        await (await canvasBlob(bitmap)).arrayBuffer(),
      )
      bitmap.width = 1
      await tick()
    }
    download(
      new Blob([zipSync(images, { level: 0 }) as BlobPart], { type: 'application/zip' }),
      name + '.zip',
    )
    return
  }
  const { PDFDocument } = await import('pdf-lib')
  const pdf = await PDFDocument.create()
  pdf.setTitle(name)
  pdf.setCreator('InkTwin')
  pdf.setProducer('InkTwin')
  for (const [i, page] of pages.entries()) {
    progress('正在生成 PDF ' + (i + 1) + ' / ' + pages.length)
    const bitmap = paint(page, settings, 2)
    const image = await pdf.embedJpg(await (await canvasBlob(bitmap, 'image/jpeg', 0.951)).arrayBuffer())
    bitmap.width = 1
    const p = pdf.addPage([595.28, 841.89])
    p.drawImage(image, { x: 0, y: 0, width: p.getWidth(), height: p.getHeight() })
    await tick()
  }
  download(new Blob([(await pdf.save()) as BlobPart], { type: 'application/pdf' }), name + '.pdf')
}

export function labelSketch(fig: Figure, s: Settings, source: HTMLCanvasElement) {
  const g = ctx(source.width, source.height)
  g.drawImage(source, 0, 0)
  const base = s.style?.base || s.base
  for (const box of fig.labels || []) {
    if (!box.enabled || !box.text.trim()) continue
    const { x, y, w, h } = box,
      text = Array.from(box.text.trim())
    const size = Math.min(h * 0.88, w / text.length)
    const center = x + w / 2 - (size * (text.length - 1)) / 2
    g.clearRect(x, y, w, h)
    g.fillStyle = s.color
    g.font = size + 'px ' + fontFamily(base)
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    for (const [i, c] of text.entries()) {
      g.save()
      g.translate(center + i * size, y + h / 2)
      g.rotate((Math.sin(i + s.seed) * 0.06 * s.natural) / 100)
      if (s.style && (han(c) || s.style.variants[c])) {
        const dim = size * 1.08
        g.drawImage(adapt(c, s.style, s.color, i), -dim / 2, -dim / 2, dim, dim)
      } else g.fillText(c, 0, 0, size)
      g.restore()
    }
  }
  return g.canvas
}
