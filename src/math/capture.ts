import { elm, errorText, limit, type Box, type Sheet } from '../core.ts'
import { sampleImage } from '../import.ts'
import { stopInference } from '../inference.ts'
import { recognizeFormula } from './recognize.ts'

export const captureMarkup =
  '<details id="m-scan"><summary><i data-lucide="scan"></i>从图片或 PDF 识别</summary>' +
  '<p class="hint">请只框选一条印刷公式，避开题号和正文。手写原稿容易误识别。首次加载约 53 MB 模型，文件留在浏览器中。</p>' +
  '<div class="m-row"><button class="outline" id="m-upload">选择文件</button><input type="file" id="m-file" accept=".png,.jpg,.jpeg,.webp,.bmp,.pdf" hidden>' +
  '<select aria-label="公式来源" id="m-origin" hidden></select>' +
  '<label id="m-pages" hidden>第 <input type="number" id="m-page" min="1" value="1" aria-label="PDF 页码"> / <span></span> 页</label></div>' +
  '<div id="m-area" hidden><canvas id="m-crop" aria-label="拖动框选单条公式"></canvas>' +
  '<div class="m-row"><button class="link small" id="m-all">选择全图</button><small id="m-size"></small><div class="flex"></div><button id="m-run" class="tint">识别选区</button></div></div>' +
  '<p id="m-log" class="hint" role="status"></p></details>'

export function captureFormula(
  doc: Sheet,
  figure: number | undefined,
  onRead: (v: string) => void,
  onBusy: (busy: boolean) => void,
  onCrop?: (source: HTMLCanvasElement, rect: Box) => void,
) {
  const node = elm<HTMLDetailsElement>('#m-scan'),
    file = elm<HTMLInputElement>('#m-file'),
    origin = elm<HTMLSelectElement>('#m-origin')
  const page = elm<HTMLInputElement>('#m-page'),
    pages = elm('#m-pages'),
    crop = elm<HTMLCanvasElement>('#m-crop')
  const area = elm('#m-area'),
    run = elm<HTMLButtonElement>('#m-run'),
    log = elm('#m-log')
  const items = new Map<string, File | HTMLCanvasElement>()
  if (onCrop) {
    elm('summary', node).textContent = '从照片或 PDF 框选连笔'
    elm('p', node).textContent =
      '选择自己写的样本，拖动框住一个完整片段，避开相邻文字。只提取墨迹，不推测笔顺。'
    crop.setAttribute('aria-label', '框选完整连笔')
    run.textContent = '提取连笔'
  }
  let source: HTMLCanvasElement | undefined,
    rect: Box = { x: 0, y: 0, w: 0, h: 0 },
    version = 0,
    working = false,
    custom = ''
  function add(key: string, label: string, value: File | HTMLCanvasElement) {
    items.set(key, value)
    origin.add(new Option(label, key))
    origin.hidden = false
  }
  origin.add(new Option('选择文稿中的图片', ''))
  if (doc.sourcePDF) add('pdf', '原 PDF · ' + doc.sourcePDF.name, doc.sourcePDF)
  for (const f of doc.figures) if (!f.demo) add('img' + f.id, '图' + f.id + ' · ' + f.name, f.image)
  if (items.has('pdf')) origin.options[0].text = '选择文稿中的 PDF 或图片'
  function draw() {
    if (!source) return
    const g = crop.getContext('2d')!
    const { x, y, w, h } = rect,
      W = crop.width,
      H = crop.height
    g.fillStyle = 'white'
    g.fillRect(0, 0, W, H)
    g.drawImage(source, 0, 0)
    if (w !== W || h !== H) {
      g.fillStyle = 'rgba(25,45,86,.24)'
      g.beginPath()
      g.rect(0, 0, W, H)
      g.rect(x, y, w, h)
      g.fill('evenodd')
      g.lineWidth = Math.max(1, W / 345)
      g.strokeStyle = '#2654e7'
      g.strokeRect(x, y, w, h)
    }
    elm('#m-size').textContent = Math.round(w) + ' × ' + Math.round(h)
    run.disabled = w < 5 || h < 5
  }
  function full() {
    rect = { x: 0, y: 0, w: crop.width, h: crop.height }
    draw()
  }
  async function open(key: string, number = 1) {
    const token = ++version,
      item = items.get(key)
    area.hidden = pages.hidden = true
    source = undefined
    log.textContent = ''
    if (!item) return
    try {
      log.textContent = '正在读取…'
      const { canvas, count } =
        item instanceof File ? await sampleImage(item, number) : { canvas: item, count: 1 }
      if (token !== version) return
      source = canvas
      page.value = String(number)
      page.max = String(count)
      pages.hidden = count <= 1
      elm('span', pages).textContent = String(count)
      crop.width = canvas.width
      crop.height = canvas.height
      full()
      area.hidden = false
      log.textContent = ''
    } catch (e) {
      if (token === version) log.textContent = errorText(e)
    }
  }
  const point = (e: PointerEvent) => {
    const d = crop.getBoundingClientRect()
    return {
      x: limit((e.clientX - d.x) / d.width, 0, 1) * crop.width,
      y: limit((e.clientY - d.y) / d.height, 0, 1) * crop.height,
    }
  }
  let begin: { x: number; y: number; id: number } | undefined
  crop.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0 || working) return
    e.preventDefault()
    crop.setPointerCapture(e.pointerId)
    begin = { ...point(e), id: e.pointerId }
  }
  crop.onpointermove = (e) => {
    if (working || e.pointerId !== begin?.id) return
    const end = point(e)
    rect = {
      x: Math.min(begin.x, end.x),
      y: Math.min(begin.y, end.y),
      w: Math.abs(begin.x - end.x),
      h: Math.abs(begin.y - end.y),
    }
    draw()
  }
  crop.onpointerup =
    crop.onpointercancel =
    crop.onlostpointercapture =
      () => {
        begin = undefined
      }
  elm('#m-all').onclick = full
  elm('#m-upload').onclick = () => file.click()
  file.onchange = () => {
    const f = file.files?.[0]
    file.value = ''
    if (!f) return
    if (custom) {
      items.delete(custom)
      origin.options[origin.options.length - 1].remove()
    }
    custom = 'upload'
    add(custom, f.name, f)
    origin.value = custom
    void open(custom)
  }
  origin.onchange = () => {
    void open(origin.value)
  }
  page.onchange = () => {
    void open(origin.value, limit(Math.floor(page.valueAsNumber || 1), 1, Number(page.max)))
  }
  run.onclick = async () => {
    if (!source || working) return
    if (onCrop) {
      try {
        onCrop(source, rect)
        node.open = false
        log.textContent = ''
      } catch (e) {
        log.textContent = errorText(e)
      }
      return
    }
    const token = version
    working = true
    onBusy(true)
    for (const b of node.querySelectorAll('button,select,input'))
      (b as HTMLButtonElement).disabled = true
    log.textContent = '正在本机识别，关闭窗口即可停止。'
    try {
      const result = await recognizeFormula(source, rect)
      if (token !== version) return
      onRead(result)
      node.open = false
      log.textContent = ''
    } catch (e) {
      if (token === version) log.textContent = errorText(e)
    } finally {
      if (token === version) {
        working = false
        onBusy(false)
        for (const b of node.querySelectorAll('button,select,input'))
          (b as HTMLButtonElement).disabled = false
      }
    }
  }
  if (figure != null && items.has('img' + figure)) {
    node.open = true
    origin.value = 'img' + figure
    void open(origin.value)
  } else if (doc.sourcePDF) {
    node.ontoggle = () => {
      if (node.open && !origin.value) {
        origin.value = 'pdf'
        void open('pdf')
      }
    }
  }
  return () => {
    version++
    if (working) stopInference()
    crop.width = 1
    source = undefined
    items.clear()
  }
}
