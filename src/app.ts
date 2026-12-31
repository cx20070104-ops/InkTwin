import {
  elm,
  all,
  bases,
  defaults,
  ctx,
  tick,
  wordCount,
  loadBase,
  fontFamily,
  MAX_CHARS,
  limit,
  pageWidth,
  pageHeight,
  type InkStyle,
  type Base,
  type Settings,
  type Sheet,
  type Figure,
} from './core.ts'
import { analyzeMath, readable } from './math/document.ts'
import { editMath, type TextSelection } from './math/editor.ts'
import { science } from './math/examples.ts'
import { selectedPlan, profileKey } from './proof.ts'
import { review } from './review.ts'
import { paginate, type Page } from './layout.ts'
import { paint, saveDocument } from './render.ts'
import { joinCoverage } from './joins.ts'
import { suggestedSpacing } from './hand-spacing.ts'
import { loadProfileModels } from './refine.ts'
import { coverage, clearGlyphs } from './style.ts'
import { imageOptions } from './figure.ts'
import { demo, demoText } from './demo.ts'
import { importFile, isPicture, insertPicture } from './import.ts'
import { learn, loadStyles, manageStyles, compareStyle } from './learn.ts'
import { toast, progress, busy, dialog, button, content, icons, help, close, confirm } from './ui.ts'

const input = (id: string) => elm<HTMLInputElement>('#' + id)
const text = elm<HTMLTextAreaElement>('#text'),
  nameBox = input('doc-name'),
  font = elm<HTMLSelectElement>('#font')
const paper = elm('#paper'),
  viewport = elm('.viewport')
let doc: Sheet = { name: '', text: '', figures: [] },
  settings: Settings = { ...defaults },
  styles: InkStyle[] = []
let pages: Page[] = [[]],
  page = 0,
  zoom = 1,
  fit = false,
  changed = false,
  ready = false
let undo: Sheet[] = [],
  redo: Sheet[] = [],
  lastEdit = 0
const rangeKeys = ['size', 'rhythm', 'natural', 'spacing', 'margin'] as const
const colors = ['#222936', '#193c84', '#285ddb', '#ab3542', '#12644c']
function view(key: string) {
  document.body.dataset.view = key
  for (const b of all('.mobile button')) {
    b.classList.toggle('active', b.dataset.view === key)
    b.setAttribute('aria-current', b.dataset.view === key ? 'page' : 'false')
  }
  resize()
}
for (const b of all('.mobile button')) b.onclick = () => view(b.dataset.view!)
function resize() {
  if (!viewport.clientWidth) return
  const max = viewport.clientWidth - (innerWidth <= 540 ? 24 : innerWidth <= 1150 ? 36 : 48)
  const size = Math.min(max, Math.max(360, Math.min(825, viewport.clientHeight * 0.9)))
  const full = Math.min(max, ((viewport.clientHeight - 38) * 1120) / 1584)
  const width = fit ? full : size * zoom
  paper.style.width = Math.max(120, width) + 'px'
  elm('#zoom-value').textContent = Math.round((width / size) * 100) + '%'
}
new ResizeObserver(resize).observe(viewport)
function changeZoom(next: number) {
  fit = false
  zoom = limit(next, 0.45, 2.5)
  resize()
}
elm('#minus').onclick = () => changeZoom(parseInt(elm('#zoom-value').textContent!) / 100 - 0.1)
elm('#plus').onclick = () => changeZoom(parseInt(elm('#zoom-value').textContent!) / 100 + 0.1)
elm('#zoom-value').onclick = () => changeZoom(1)
elm('#fit').onclick = () => {
  fit = !fit
  zoom = 1
  resize()
}
function expand() {
  const focus = document.body.classList.toggle('focus')
  const btn = elm('#expand')
  btn.innerHTML = focus ? '<i data-lucide="minimize-2"></i>' : '<i data-lucide="maximize-2"></i>'
  btn.title = focus ? '退出专注预览' : '专注预览'
  btn.setAttribute('aria-label', btn.title)
  icons()
}
elm('#expand').onclick = expand
function printSettings(): Settings {
  const style = settings.style
  if (!style || !doc.review || doc.review.profile !== profileKey(style)) return settings
  return { ...settings, style: { ...style, printChoices: selectedPlan(doc, style) } }
}
function showPage(idx: number, top = false) {
  page = limit(idx, 0, pages.length - 1)
  if (!ready) return
  const c = paint(pages[page], printSettings())
  paper.replaceChildren(c)
  paper.setAttribute('aria-label', '第 ' + (page + 1) + ' 页手写稿预览')
  elm('#page-number').textContent = page + 1 + ' / ' + pages.length
  elm<HTMLButtonElement>('#prev').disabled = page === 0
  elm<HTMLButtonElement>('#next').disabled = page === pages.length - 1
  if (top) viewport.scrollTo(0, 0)
  resize()
}
elm('#prev').onclick = () => showPage(page - 1, true)
elm('#next').onclick = () => showPage(page + 1, true)
let frame = 0
let complete: Promise<void> | undefined
function ensureFonts() {
  if (!complete)
    complete = Promise.all([loadBase('j2'), loadBase('yo')])
      .then(() => {
        clearGlyphs()
        font.style.fontFamily = fontFamily(settings.style?.base || settings.base)
        schedule()
      })
      .catch(() => {
        complete = undefined
        toast('部分字库加载失败，尝试使用系统字体。')
      })
  return complete
}
function manuscript() {
  const images = new Map(doc.figures.map((i) => [i.id, i]))
  return doc.text.replace(/\[图(\d+)\]/g, (_, id) => {
    const image = images.get(Number(id))
    if (!image || image.mode !== 'sketch') return ''
    return (
      image.labels
        ?.filter((l) => l.enabled)
        .map((l) => l.text)
        .join(' ') || ''
    )
  })
}
function refresh() {
  if (ready && doc.text && doc.text !== demoText) void ensureFonts()
  cancelAnimationFrame(frame)
  const math = analyzeMath(doc.text)
  pages = paginate(doc, settings, math)
  elm('#count').textContent = wordCount(readable(doc.text, math)) + ' 字'
  const status = elm('#math-status')
  status.hidden = !(math.formulas.length || math.issues.length)
  status.classList.toggle('issue', !!math.issues.length)
  status.textContent = math.issues.length
    ? math.issues.length + ' 条待核对'
    : math.formulas.length + ' 条公式'
  elm<HTMLButtonElement>('#undo').disabled = !undo.length
  elm<HTMLButtonElement>('#redo').disabled = !redo.length
  const display = elm('#coverage')
  display.hidden = !settings.style
  if (settings.style) {
    const draft = manuscript()
    const joined = joinCoverage(pages, settings.style)
    const n = coverage(
      joined?.rest ?? readable(draft, draft === doc.text ? math : analyzeMath(draft)),
      settings.style,
    )
    display.textContent =
      (joined?.units ? '连笔 ' + joined.units + ' 处 · ' : '') +
      '原笔迹 ' +
      (n.direct + (joined?.direct ?? 0)) +
      ' 字 · 其余 ' +
      n.inferred +
      ' 字'
  }
  showPage(page)
}
function schedule() {
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(refresh)
}
function resizeTitle() {
  nameBox.style.width =
    Math.min(
      innerWidth * 0.29,
      Math.max(
        80,
        Array.from(nameBox.value).reduce((n, c) => n + (/[\x00-\xff]/.test(c) ? 8 : 15), 16),
      ),
    ) + 'px'
}
nameBox.oninput = () => {
  doc.name = nameBox.value
  resizeTitle()
}
nameBox.onblur = () => {
  if (!nameBox.value.trim()) {
    doc.name = nameBox.value = '未命名文稿'
    resizeTitle()
  }
}
nameBox.onkeydown = (e) => {
  if (e.key === 'Enter') nameBox.blur()
}
function snapshot() {
  undo.push({ ...doc, figures: doc.figures.map((f) => ({ ...f })) })
  if (undo.length > 36) undo.shift()
  redo = []
  lastEdit = 0
}
function load(sheet: Sheet) {
  doc = sheet
  nameBox.value = doc.name
  text.value = doc.text
  resizeTitle()
  page = 0
  lastEdit = 0
  refresh()
  figures()
  viewport.scrollTo(0, 0)
}
function history(back = true) {
  const stack = back ? undo : redo
  if (stack.length) {
    ;(back ? redo : undo).push(doc)
    load(stack.pop()!)
    changed = true
  }
}
elm('#undo').onclick = () => history()
elm('#redo').onclick = () => history(false)
text.oninput = () => {
  const time = Date.now()
  if (time - lastEdit > 650) snapshot()
  lastEdit = time
  changed = true
  doc.text = text.value
  schedule()
}
text.onkeydown = (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault()
    history(!e.shiftKey)
  }
}
function replace(next: Sheet, edit = true) {
  snapshot()
  load(next)
  changed = edit
}
function withReplace(action: () => void) {
  if (changed && doc.text.trim())
    confirm('替换当前文稿？', '新的内容将替换当前文稿。可以用撤销恢复上一次编辑。', '替换文稿', action)
  else action()
}
elm('#new-doc').onclick = () =>
  withReplace(() => {
    replace({ name: '未命名文稿', text: '', figures: [] }, false)
    view('editor')
    text.focus()
  })
elm('#example').onclick = () =>
  withReplace(() => {
    replace(demo(), false)
    view('preview')
  })
elm('#science').onclick = () =>
  withReplace(() => {
    replace({ name: '力学与电磁学随记', text: science, figures: [] }, false)
    view('preview')
  })
function formulaDialog(
  manage = false,
  selection: TextSelection = { start: text.selectionStart, end: text.selectionEnd },
) {
  void ensureFonts()
  editMath(doc, settings, selection, manage, (value, pos) => {
    if (value === doc.text) return
    snapshot()
    changed = true
    doc.text = text.value = value
    text.setSelectionRange(pos, pos)
    refresh()
    const idx = pages.findIndex((p) =>
      p.some(
        (r) => r.type !== 'image' && r.formulas && [...r.formulas.values()].some((f) => f.end === pos),
      ),
    )
    if (idx >= 0) showPage(idx, idx !== page)
    if (innerWidth <= 1150) view('preview')
  })
}
elm('#formula').onclick = () => formulaDialog()
elm('#math-status').onclick = () => formulaDialog(true)
paper.ondblclick = (e) => {
  const rect = elm('canvas', paper)?.getBoundingClientRect()
  if (!rect) return
  const x = ((e.clientX - rect.left) * pageWidth) / rect.width,
    y = ((e.clientY - rect.top) * pageHeight) / rect.height
  for (const row of pages[page]) {
    if (row.type === 'image' || !row.formulas) continue
    for (const [i, f] of row.formulas) {
      const left = row.x + row.advances.slice(0, i).reduce((a, b) => a + b, 0)
      if (
        x >= left &&
        x <= left + row.advances[i] &&
        y >= row.y - f.box.top * f.em - 6 &&
        y <= row.y + f.box.bottom * f.em + 6
      ) {
        formulaDialog(false, { start: f.start, end: f.end })
        return
      }
    }
  }
}
function editFigure(item: Figure) {
  imageOptions(item, settings, (updated) => {
    snapshot()
    doc.figures = doc.figures.map((f) => (f === item ? updated : f))
    if (!doc.text.includes('[图' + item.id + ']')) {
      doc.text += '\n[图' + item.id + ']'
      text.value = doc.text
    }
    changed = true
    refresh()
    figures()
  })
}
function figures() {
  const box = elm('#figures')
  box.replaceChildren()
  for (const item of doc.figures) {
    const row = document.createElement('div')
    row.className = 'figure-row'
    const title = button('', () => editFigure(item), '', row)
    const mini = ctx(120, limit((120 * item.image.height) / item.image.width, 1, 480))
    mini.drawImage(item.image, 0, 0, mini.canvas.width, mini.canvas.height)
    const label = document.createElement('span')
    label.textContent = '图' + item.id + ' · ' + item.name
    title.title = '调整 ' + item.name
    title.append(mini.canvas, label)
    const remove = button(
      '',
      () => {
        snapshot()
        doc.figures = doc.figures.filter((f) => f.id !== item.id)
        doc.text = doc.text.replaceAll('[图' + item.id + ']', '')
        text.value = doc.text
        changed = true
        refresh()
        figures()
      },
      'icon',
      row,
    )
    remove.setAttribute('aria-label', '删除图' + item.id)
    remove.innerHTML = '<i data-lucide="trash-2"></i>'
    box.append(row)
  }
  icons()
}
async function pictures(files: File[]) {
  await busy(async () => {
    progress('正在处理插图')
    const fresh = !changed && doc.name === '植物的光合作用'
    const next = fresh
      ? { name: files[0].name.replace(/\.[^.]+$/, ''), text: '', figures: [] as Figure[] }
      : { ...doc, figures: [...doc.figures] }
    const markers: string[] = []
    for (const f of files) markers.push(await insertPicture(f, next.figures))
    const before = next.text.slice(0, text.selectionStart),
      after = next.text.slice(text.selectionEnd)
    next.text = [before, markers.join('\n'), after].filter(Boolean).join('\n')
    if (next.text.length > MAX_CHARS) throw Error('文稿过长，请删减后再插图。')
    replace(next)
    view('preview')
    const idx = pages.findIndex((p) =>
      p.some((r) => r.type === 'image' && r.image.id === next.figures.at(-1)?.id),
    )
    showPage(Math.max(0, idx), true)
    toast('图片已插入，点击缩略图可调整样式。')
  })
}
function openFiles(files: File[]) {
  if (!files.length) return
  if (files.every(isPicture)) {
    void pictures(files)
    return
  }
  if (files.length !== 1) {
    toast('请一次导入一份文稿，图片可以多选。')
    return
  }
  withReplace(
    () =>
      void busy(async () => {
        const { doc: next, note } = await importFile(files[0], progress)
        replace(next)
        view('preview')
        toast(note || '已导入 ' + next.name + '，请核对文稿与插图。')
      }),
  )
}
for (const [id, trigger] of [
  ['document-file', 'import'],
  ['image-file', 'insert'],
]) {
  const target = input(id)
  elm('#' + trigger).onclick = () => target.click()
  target.onchange = () => {
    openFiles([...(target.files || [])])
    target.value = ''
  }
}
let drag = 0
window.addEventListener('dragenter', (e) => {
  if (e.dataTransfer?.types.includes('Files') && !elm<HTMLDialogElement>('#modal').open) {
    drag++
    elm('#drag').hidden = false
  }
})
window.addEventListener('dragleave', () => {
  if (--drag <= 0) {
    drag = 0
    elm('#drag').hidden = true
  }
})
window.addEventListener('dragover', (e) => {
  if (e.dataTransfer?.types.includes('Files')) e.preventDefault()
})
window.addEventListener('drop', (e) => {
  if (!e.dataTransfer?.types.includes('Files')) return
  e.preventDefault()
  drag = 0
  elm('#drag').hidden = true
  if (!elm<HTMLDialogElement>('#modal').open) openFiles([...e.dataTransfer.files])
})
document.addEventListener('paste', (e) => {
  if (elm<HTMLDialogElement>('#modal').open) return
  const files = [...(e.clipboardData?.files || [])].filter(isPicture)
  if (files.length) {
    e.preventDefault()
    void pictures(files)
  }
})
let undoSpacing: { style: InkStyle; previous: number } | undefined
const handSpacing = elm<HTMLButtonElement>('#hand-spacing')
handSpacing.onclick = () => {
  const style = settings.style
  if (!style?.handSpacing) return
  if (undoSpacing?.style === style) {
    settings.spacing = undoSpacing.previous
    undoSpacing = undefined
  } else {
    undoSpacing = { style, previous: settings.spacing }
    settings.spacing = suggestedSpacing(style.handSpacing, settings.size)
  }
  sync()
}
function sync() {
  const rhythm = settings.style?.handSpacing
  if (undoSpacing && undoSpacing.style !== settings.style) {
    settings.spacing = undoSpacing.previous
    undoSpacing = undefined
  }
  handSpacing.hidden = !rhythm
  if (rhythm) {
    const estimate = suggestedSpacing(rhythm, settings.size)
    if (undoSpacing) settings.spacing = estimate
    handSpacing.textContent = undoSpacing ? '撤销我的字距' : '采用我的字距 · ' + estimate + ' px'
    handSpacing.title = '依据 ' + rhythm.lines + ' 行、' + rhythm.pairs + ' 对相邻汉字估计，随字号变化'
  }
  font.replaceChildren()
  for (const [key, value] of Object.entries(bases)) font.add(new Option(value, key))
  for (const style of styles) font.add(new Option(style.name, style.id))
  font.value = settings.style?.id ?? settings.base
  font.style.fontFamily = fontFamily(settings.style?.base || settings.base)
  elm('#profile-links').hidden = !styles.length
  elm('#compare').hidden = !settings.style
  elm('#proof').hidden = !settings.style
  elm('#manage').hidden = !styles.length
  for (const b of all('[data-paper]'))
    b.setAttribute('aria-pressed', String(b.dataset.paper === settings.paper))
  for (const c of all('[data-ink]'))
    c.setAttribute('aria-pressed', String(c.dataset.ink === settings.color))
  elm('.custom').classList.toggle('chosen', !colors.includes(settings.color))
  elm('.custom').style.setProperty('--swatch', settings.color)
  input('color').value = settings.color
  input('align').checked = settings.direction === 'center'
  for (const key of rangeKeys) {
    const slider = input(key),
      value = settings[key]
    slider.value = String(value)
    slider.style.setProperty(
      '--percent',
      ((value - Number(slider.min)) / (Number(slider.max) - Number(slider.min))) * 100 + '%',
    )
    elm('output[for="' + key + '"]').textContent =
      key === 'natural'
        ? value + '%'
        : key === 'rhythm'
          ? value.toFixed(2).replace(/0$/, '') + ' 倍'
          : key === 'size'
            ? ((value * 595.28) / 1120).toFixed(1) + ' pt'
            : key === 'margin'
              ? Math.round((value / 1120) * 210) + ' mm'
              : value + ' px'
  }
  schedule()
}
const ink = elm('#ink')
for (const [i, c] of colors.entries()) {
  const b = button(
    '',
    () => {
      settings.color = c
      sync()
    },
    '',
    ink,
  )
  b.style.setProperty('--swatch', c)
  b.dataset.ink = c
  b.title = ['墨黑', '蓝黑', '亮蓝', '朱红', '松绿'][i]
  b.setAttribute('aria-label', b.title)
}
ink.insertAdjacentHTML(
  'beforeend',
  '<input id="color" class="custom" aria-label="自定义墨水颜色" title="自定义墨水颜色" type="color">',
)
input('color').onchange = () => {
  const [r, g, b] = input('color')
    .value.slice(1)
    .match(/../g)!
    .map((s) => parseInt(s, 16))
  if (0.2126 * r + 0.7152 * g + 0.0722 * b > 188) toast('这种墨水在白纸上比较浅，导出前请检查预览。')
}
input('color').oninput = () => {
  settings.color = input('color').value
  sync()
}
for (const key of rangeKeys)
  input(key).oninput = () => {
    if (key === 'spacing') undoSpacing = undefined
    settings[key] = Number(input(key).value)
    sync()
  }
for (const b of all('[data-paper]'))
  b.onclick = () => {
    settings.paper = b.dataset.paper as Settings['paper']
    sync()
  }
input('align').onchange = () => {
  settings.direction = input('align').checked ? 'center' : 'left'
  refresh()
}
elm('#shuffle').onclick = () => {
  settings.seed++
  if (!settings.natural) settings.natural = 40
  sync()
  view('preview')
}
elm('#reset').onclick = () => {
  undoSpacing = undefined
  settings = { ...defaults }
  clearGlyphs()
  sync()
}
font.onchange = () =>
  void busy(async () => {
    const style = styles.find((s) => s.id === font.value)
    const base = style?.base ?? (font.value as Base)
    progress('加载字迹中…')
    try {
      await Promise.all([ensureFonts(), loadBase(base), style && loadProfileModels(style)])
    } catch (e) {
      font.value = settings.style?.id ?? settings.base
      throw e
    }
    clearGlyphs()
    settings.style = style
    settings.base = base
    sync()
  })
function useStyle(style: InkStyle) {
  void ensureFonts()
  if (!styles.includes(style)) styles.push(style)
  settings.style = style
  settings.base = style.base
  clearGlyphs()
  sync()
  view('preview')
}
elm('#learn').onclick = () => {
  void ensureFonts()
  learn(useStyle, manuscript(), undefined, false, settings.base)
}
elm('#proof').onclick = () => {
  const style = settings.style
  if (!style) return
  const raw = manuscript()
  const body = joinCoverage(pages, style)?.rest ?? readable(raw, analyzeMath(raw))
  review(
    doc,
    body,
    style,
    (plan) => {
      snapshot()
      changed = true
      doc.review = plan
      refresh()
      view('preview')
      toast('已应用到当前文稿，可撤销。')
    },
    (char) => learn(useStyle, char, style),
  )
}
elm('#compare').onclick = () => {
  if (settings.style) compareStyle(settings.style, manuscript(), settings.color, useStyle)
}
elm('#manage').onclick = () =>
  manageStyles(styles, useStyle, (id) => {
    styles = styles.filter((s) => s.id !== id)
    if (settings.style?.id === id) {
      settings.style = undefined
      settings.base = defaults.base
    }
    clearGlyphs()
    sync()
  })
elm('#privacy').onclick = () => {
  dialog(
    '仅在本机处理',
    '<p>文稿、图片和笔迹不会发送到互联网。公开版在浏览器内处理，页面从本站获取代码、字体和模型。本机版选用 Qwen 时，只向当前电脑的本地服务发送归一化单字图和必要的数值参数。刷新会清空当前文稿。</p><h3>我的字迹会保留吗？</h3><p>可选择把单字、风格参数和自测对照保存在当前浏览器。默认只在本次页面使用。共用电脑上请不要勾选保存，已保存的字迹可在「管理字迹」里删除。</p>',
  )
  button('知道了', close, 'primary')
}
elm('#help').onclick = help
function formats(open: boolean) {
  elm('#formats').hidden = !open
  elm('#more').setAttribute('aria-expanded', String(open))
}
function save(format: 'pdf' | 'png' | 'zip', acknowledged = false) {
  formats(false)
  if (!acknowledged) {
    const issues = analyzeMath(doc.text).issues
    if (issues.length) {
      dialog('有 ' + issues.length + ' 条公式待核对', '<p></p>')
      elm('p', content).textContent = issues[0].message + ' 未能排版的公式会按原文导出。'
      button('按原文导出', () => {
        close()
        save(format, true)
      })
      button('检查公式', () => formulaDialog(true), 'primary')
      return
    }
  }
  void busy(async () => {
    if (!ready) throw Error('正在加载字体，请稍候。')
    if (doc.text !== demoText || settings.base !== 'j2' || complete) {
      progress('正在准备完整字库')
      await ensureFonts()
    }
    refresh()
    await tick()
    await saveDocument(pages, printSettings(), doc, page, format, progress)
    toast('已生成 ' + format.toUpperCase() + '，请查看浏览器下载。')
  })
}
elm('#save').onclick = () => save('pdf')
elm('#more').onclick = () => formats(elm('#formats').hidden)
for (const b of all('[data-save]')) b.onclick = () => save(b.dataset.save as 'pdf' | 'png' | 'zip')
document.addEventListener('click', (e) => {
  if (!(e.target as HTMLElement).closest('.export')) formats(false)
})
document.addEventListener('keydown', (e) => {
  if (elm<HTMLDialogElement>('#modal').open) return
  if (e.key === 'Escape') {
    if (!elm('#formats').hidden) formats(false)
    else if (document.body.classList.contains('focus')) expand()
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
    e.preventDefault()
    save('pdf')
  }
})
async function init() {
  icons()
  view('preview')
  sync()
  elm('#preview-busy').hidden = false
  try {
    await Promise.all([
      document.fonts.load('40px Intro', '植物'),
      document.fonts.load('40px Extra', '气'),
    ])
  } catch {
    toast('默认字迹未加载，暂时使用系统字体。')
  }
  ready = true
  elm('#preview-busy').hidden = true
  if (!doc.name && !doc.text && !changed) load(demo())
  else refresh()
  loadStyles()
    .then((items) => {
      styles.push(...items)
      sync()
    })
    .catch(() => {})
}
void init()
