import {
  decode,
  ctx,
  basename,
  fileBudget,
  crop,
  limit,
  MAX_CHARS,
  MAX_FIGURES,
  type Sheet,
  type Figure,
  type Progress,
} from './core.ts'
import { officeMath } from './math/office.ts'
import { scan } from './vision.ts'
import { recognize } from './inference.ts'
import type { PDFPageProxy } from 'pdfjs-dist'
export const imageTypes = /\.(?:jpe?g|png|webp|bmp)$/i
export const isPicture = (file: File) =>
  imageTypes.test(file.name) || /^image\/(jpeg|png|webp|bmp)$/.test(file.type)
function addFigure(figures: Figure[], image: HTMLCanvasElement, name: string, width = 70) {
  if (figures.length >= MAX_FIGURES) throw Error('图太多了，请把文档拆到每份 20 张以内。')
  const id = Math.max(0, ...figures.map((f) => f.id)) + 1
  figures.push({ image, name, width, mode: 'sketch', id })
  return '[图' + id + ']'
}
export async function insertPicture(file: File, figures: Figure[]) {
  fileBudget(file)
  if (!isPicture(file)) throw Error('请添加 PNG、JPG、WebP 或 BMP 格式的线稿。')
  return addFigure(figures, await decode(file, 1600), file.name)
}
export function decodeText(bytes: Uint8Array) {
  if (bytes[0] === 255 && bytes[1] === 254) return new TextDecoder('utf-16le').decode(bytes)
  if (bytes[0] === 254 && bytes[1] === 255) return new TextDecoder('utf-16be').decode(bytes)
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return new TextDecoder('gb18030').decode(bytes)
  }
}
async function docx(bytes: Uint8Array, figures: Figure[], notes: Set<string>) {
  const { unzipSync } = await import('fflate')
  let size = 0
  const files = unzipSync(bytes, {
    filter(f) {
      if (
        !/^word\/(document\.xml|_rels\/document\.xml\.rels|media\/[^/]+\.(png|jpe?g|webp|bmp))$/i.test(
          f.name,
        )
      )
        return false
      size += f.originalSize
      if (size > 64 * 1024 * 1024) throw Error('解压后的文档太大，请先拆分。')
      return true
    },
  })
  function xml(path: string) {
    if (!files[path]) throw Error('文件缺少 Word 正文，请重新另存为 .docx。')
    const source = decodeText(files[path])
    if (/<!DOCTYPE/i.test(source)) throw Error('不支持带自定义实体的文档。')
    const doc = new DOMParser().parseFromString(source, 'application/xml')
    if (doc.querySelector('parsererror')) throw Error('Word 文件格式有误。')
    return doc
  }
  const doc = xml('word/document.xml')
  const refs = new Map<string, string>()
  if (files['word/_rels/document.xml.rels']) {
    for (const rel of xml('word/_rels/document.xml.rels').getElementsByTagNameNS(
      '*',
      'Relationship',
    )) {
      const value = rel.getAttribute('Target') || ''
      if (rel.getAttribute('TargetMode') !== 'External' && /^(\/word\/)?media\/[^/]+$/.test(value))
        refs.set(rel.getAttribute('Id')!, value.startsWith('/') ? value.slice(1) : 'word/' + value)
    }
  }
  const entries = new Map<string, string>()
  async function visit(node: Element, depth = 0): Promise<string> {
    if (depth > 100) throw Error('文档嵌套过深。')
    const tag = node.localName
    if (tag === 'oMathPara' || tag === 'oMath') return officeMath(node, notes)
    if (tag === 't') return node.textContent || ''
    if (tag === 'tab') return '　'
    if (tag === 'br' || tag === 'cr') return '\n'
    if (['del', 'pPr', 'rPr', 'Fallback', 'instrText', 'delText'].includes(tag)) return ''
    if (tag === 'blip' || tag === 'imagedata') {
      const ref = [...node.attributes].find((a) => a.localName === 'embed' || a.localName === 'id')
      const path = refs.get(ref?.value ?? '')
      if (!path || !files[path]) return '〔图片格式不支持〕'
      if (!entries.has(path)) {
        const image = await decode(new Blob([files[path] as BlobPart]), 1600)
        entries.set(path, addFigure(figures, image, path.split('/').pop()!))
      }
      return '\n' + entries.get(path) + '\n'
    }
    let value = ''
    for (const child of node.children) value += await visit(child, depth + 1)
    if (tag === 'tc') return value.trim() + '　'
    if (tag === 'tr' || tag === 'p') return value.trimEnd() + '\n'
    return value
  }
  const body = doc.getElementsByTagNameNS('*', 'body')[0]
  if (!body) throw Error('未发现 Word 正文。')
  return (await visit(body)).trim()
}

async function openPdf(bytes: Uint8Array) {
  const pdf = await import('pdfjs-dist')
  pdf.GlobalWorkerOptions.workerSrc = new URL('./pdf.worker.min.mjs', import.meta.url).href
  const path = (dir: string) => new URL('./' + dir + '/', import.meta.url).href
  const task = pdf.getDocument({
    data: bytes,
    cMapUrl: path('cmaps'),
    standardFontDataUrl: path('standard_fonts'),
    wasmUrl: path('wasm'),
    cMapPacked: true,
    useWorkerFetch: true,
    maxImageSize: 24e6,
    verbosity: 0,
  })
  try {
    return await task.promise
  } catch (e) {
    await task.destroy()
    throw Error(
      e instanceof Error && e.name === 'PasswordException'
        ? '请先用密码打开 PDF，另存未加密副本再导入。'
        : 'PDF 读取失败，请检查文件是否完整。',
    )
  }
}
async function raster(page: PDFPageProxy) {
  const initial = page.getViewport({ scale: 1 })
  const viewport = page.getViewport({
    scale: Math.min(4, 2000 / Math.max(initial.width, initial.height)),
  })
  const g = ctx(viewport.width, viewport.height, true)
  const render = page.render({ canvas: g.canvas, viewport, recordImages: true })
  await render.promise
  return { canvas: g.canvas, images: (page.imageCoordinates ?? []) as ArrayLike<number>, viewport }
}
export async function sampleImage(file: File, pageNumber = 1) {
  fileBudget(file)
  if (!/\.pdf$/i.test(file.name)) return { canvas: await decode(file), count: 1 }
  const pdf = await openPdf(new Uint8Array(await file.arrayBuffer()))
  try {
    const page = await pdf.getPage(pageNumber)
    const { canvas } = await raster(page)
    return { canvas, count: pdf.numPages }
  } finally {
    await pdf.loadingTask.destroy()
  }
}

type Component = { x: number; y: number; w: number; h: number; text: string }
export function readOrder(parts: Component[]) {
  const lines: Component[] = []
  for (const part of parts.sort((a, b) => a.y - b.y || a.x - b.x)) {
    const line = lines.at(-1)
    if (line && Math.abs(part.y - line.y) < Math.min(part.h, line.h) * 0.43) {
      const gap = part.x - line.x - line.w
      if (part.x < line.x) line.text = part.text + line.text
      else line.text += (gap > line.h * 0.3 ? ' ' : '') + part.text
      line.w = Math.max(line.x + line.w, part.x + part.w) - Math.min(line.x, part.x)
      line.x = Math.min(line.x, part.x)
    } else lines.push({ ...part })
  }
  return lines
}
async function pdfText(bytes: Uint8Array, figures: Figure[], report: Progress, notes: Set<string>) {
  const pdf = await openPdf(bytes),
    result: string[] = []
  try {
    if (pdf.numPages > 60) throw Error('请先把 PDF 拆分为每份不超过 60 页。')
    for (let i = 1; i <= pdf.numPages; i++) {
      report('正在读取 PDF 第 ' + i + ' / ' + pdf.numPages + ' 页')
      const page = await pdf.getPage(i)
      const { items } = await page.getTextContent()
      const { canvas, images, viewport } = await raster(page)
      const parts: Component[] = []
      for (const item of items) {
        if (!('str' in item) || !item.str.trim()) continue
        const [x, y] = viewport.convertToViewportPoint(item.transform[4], item.transform[5])
        parts.push({
          x,
          y,
          w: item.width * viewport.scale,
          h: Math.max(3, item.height * viewport.scale),
          text: item.str,
        })
      }
      const lines = readOrder(parts)
      if (!lines.length) {
        const data = scan(canvas)
        if (data.lines.length) {
          notes.add('扫描页已按行识别，请核对错字和图形。')
          if (data.lines.length > 100)
            throw Error('第 ' + i + ' 页内容过密，请拆分为单页图片后重试。')
          const text = await recognize(
            data,
            (label) => report('PDF 第 ' + i + ' 页 · ' + label),
            100,
          )
          if (text.trim()) result.push(text)
        }
      } else {
        for (let j = 0; j + 5 < images.length; j += 6) {
          const pts = Array.from({ length: 6 }, (_, k) => images[j + k])
          const xs = [pts[0], pts[2], pts[4], pts[2] + pts[4] - pts[0]],
            ys = [pts[1], pts[3], pts[5], pts[3] + pts[5] - pts[1]]
          const x = Math.max(0, Math.min(...xs)),
            y = Math.max(0, Math.min(...ys))
          const w = Math.min(1, Math.max(...xs)) - x,
            h = Math.min(1, Math.max(...ys)) - y
          if (w < 0.075 || h < 0.025 || w * h > 0.78) continue
          const img = crop(canvas, {
            x: x * canvas.width,
            y: y * canvas.height,
            w: w * canvas.width,
            h: h * canvas.height,
          })
          const marker = addFigure(
            figures,
            img,
            '第 ' + i + ' 页插图',
            limit(Math.round(w * 120), 30, 100),
          )
          lines.push({ x: 0, y: y * canvas.height, w: 0, h: 0, text: marker })
        }
        result.push(
          lines
            .sort((a, b) => a.y - b.y)
            .map((l) => l.text.trim())
            .join('\n'),
        )
      }
      page.cleanup()
      canvas.width = 1
    }
  } finally {
    await pdf.loadingTask.destroy()
  }
  return result.join('\n')
}
export async function importFile(file: File, report: Progress) {
  fileBudget(file)
  const name = basename(file.name),
    figures: Figure[] = [],
    notes = new Set<string>()
  const bytes = new Uint8Array(await file.arrayBuffer())
  let text = ''
  if (/\.docx$/i.test(file.name)) text = await docx(bytes, figures, notes)
  else if (/\.pdf$/i.test(file.name)) {
    text = await pdfText(bytes, figures, report, notes)
    notes.add('请核对公式。选中文稿中的原文，点「公式」可从原 PDF 框选识别。')
  } else if (/\.(txt|md)$/i.test(file.name)) text = decodeText(bytes)
  else if (/\.doc$/i.test(file.name)) throw Error('旧版 Word 文件请先另存为 DOCX。')
  else throw Error('仅支持 PDF、DOCX、TXT、Markdown 和常见图片。')
  if (!text.trim()) throw Error('没有读到正文。线稿可用“插入图片”加入。')
  if (text.length > MAX_CHARS) throw Error('文稿超过 4 万字符，请拆成几份再导入。')
  if (text.includes('〔图片格式不支持〕')) notes.add('部分图片需要转为 PNG 后重新插入。')
  return {
    doc: {
      name,
      text: text.replace(/\r\n?/g, '\n'),
      figures,
      sourcePDF: /\.pdf$/i.test(file.name) ? file : undefined,
    } as Sheet,
    note: [...notes].join(' '),
  }
}
