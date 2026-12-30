import { MAX_CHARS, elm, errorText, type Sheet, type Settings } from '../core.ts'
import { dialog, button, close, feedback } from '../ui.ts'
import { analyzeMath, type Formula, type FormulaIssue } from './document.ts'
import { mathBox } from './box.ts'
import { drawMath } from './draw.ts'
import { captureFormula, captureMarkup } from './capture.ts'
import { templates } from './examples.ts'

export type TextSelection = { start: number; end: number }
type Equation = Formula | FormulaIssue
const quick = [
  ['分式', '\\frac{a}{b}'],
  ['根号', '\\sqrt{x}'],
  ['上标', '^{2}'],
  ['下标', '_{1}'],
  ['向量', '\\vec{v}'],
  ['积分', '\\int_{a}^{b} '],
  ['求和', '\\sum_{i=1}^{n} '],
  ['矩阵', '\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}'],
]
export function stripDelimiters(s: string) {
  const v = s.trim()
  for (const [left, right] of [
    ['$$', '$$'],
    ['\\[', '\\]'],
    ['\\(', '\\)'],
    ['$', '$'],
  ]) {
    if (v.startsWith(left) && v.endsWith(right) && v.length >= left.length + right.length)
      return v.slice(left.length, -right.length).trim()
  }
  return v
}
export function editMath(
  doc: Sheet,
  s: Settings,
  selection: TextSelection,
  manage: boolean,
  commit: (next: string, pos: number) => void,
) {
  const parsed = analyzeMath(doc.text)
  const equations: Equation[] = [...parsed.formulas, ...parsed.issues].sort(
    (a, b) => a.start - b.start,
  )
  const selected = doc.text.slice(selection.start, selection.end)
  const marker = selected.match(/^\[图(\d+)\]$/)
  const inside = equations.find(
    (f) => selection.start >= f.start && selection.start < f.end && selection.end <= f.end,
  )
  const first = manage ? (parsed.issues[0] ?? inside ?? equations[0]) : inside
  let range: TextSelection,
    valid = false,
    pending = false,
    dispose: (() => void) | undefined
  dialog(
    '插入公式',
    `<div class="m-editor">
    <div class="m-row m-selector">
    <select aria-label="选择要编辑的公式" id="m-list"></select>
    <select aria-label="公式位置" id="m-display"><option value="block">独立居中</option><option value="inline">随文排列</option></select>
    </div>
    <div id="m-paper"><canvas id="m-preview" role="img" aria-label="手写公式预览"></canvas><span id="m-prompt">在下方输入公式，或从图片中识别</span></div>
    <div class="m-row m-toolbar"><label for="m-code">公式内容</label><div class="flex"></div>
     <select id="m-template" aria-label="填入示例公式"><option value="">填入示例</option></select></div>
    <textarea id="m-code" class="text-input" rows="3" placeholder="例如 E=mc^2，或粘贴 LaTeX" spellcheck="false" autocorrect="off" autocapitalize="off" maxlength="2404"></textarea>
    <div id="m-quick" class="m-row"></div>
    <p id="m-note" class="hint" role="status"></p>` +
      captureMarkup +
      '</div>',
    true,
    () => dispose?.(),
  )
  const code = elm<HTMLTextAreaElement>('#m-code'),
    list = elm<HTMLSelectElement>('#m-list'),
    display = elm<HTMLSelectElement>('#m-display')
  const preview = elm<HTMLCanvasElement>('#m-preview'),
    prompt = elm('#m-prompt'),
    note = elm('#m-note'),
    examples = elm<HTMLSelectElement>('#m-template')
  const remove = button('删除公式', () => finish(true), 'danger small')
  button('取消', close)
  const submit = button('插入文稿', () => finish(false), 'primary')
  list.add(
    new Option(selection.start === selection.end ? '在光标处插入' : '将所选内容转为公式', ''),
  )
  for (const [i, f] of equations.entries()) {
    const prefix = 'message' in f ? '待核对 · ' : ''
    list.add(new Option(prefix + (i + 1) + '　' + f.source.slice(0, 46), String(i)))
  }
  for (const [i, t] of templates.entries()) examples.add(new Option(t[0], String(i)))
  function show() {
    valid = false
    feedback()
    preview.hidden = true
    prompt.hidden = false
    prompt.textContent = '在下方输入公式，或从图片中识别'
    const source = stripDelimiters(code.value)
    if (code.value.trim()) {
      try {
        const box = mathBox(source),
          w = box.w,
          h = box.top + box.bottom
        const em = Math.min(100, 1230 / w, 335 / h),
          pad = 25
        preview.width = Math.ceil(w * em + 2 * pad)
        preview.height = Math.ceil(h * em + 2 * pad)
        const g = preview.getContext('2d')!
        drawMath(g, box, pad, pad + box.top * em, em, s, s.seed * 1327 + range.start * 37)
        preview.style.width = preview.width / 2 + 'px'
        preview.hidden = false
        prompt.hidden = true
        valid = true
      } catch (e) {
        prompt.textContent = errorText(e)
      }
    }
    code.setAttribute('aria-invalid', String(!!code.value.trim() && !valid))
    submit.disabled = !valid || pending
  }
  function set(f?: Equation) {
    range = f ?? selection
    list.value = f ? String(equations.indexOf(f)) : ''
    list.options[0].disabled = !!inside
    list.disabled = !!inside && equations.length === 1
    display.value = f
      ? f.display
        ? 'block'
        : 'inline'
      : (range.start && doc.text[range.start - 1] !== '\n') ||
          (doc.text[range.end] && doc.text[range.end] !== '\n')
        ? 'inline'
        : 'block'
    code.value = f?.source ?? (marker ? '' : stripDelimiters(selected))
    elm('#dialog-title').textContent = f ? '编辑公式' : '插入公式'
    submit.textContent = f ? '保存修改' : range.end > range.start ? '替换选区' : '插入文稿'
    remove.hidden = !f
    note.textContent =
      f && 'message' in f
        ? f.message + ' 保存时会补全公式标记。'
        : marker && !f
          ? '识别后可把选中的图片标记替换为公式。'
          : '支持 LaTeX 和常用数学符号。可用 ⌘ / Ctrl + Enter 确认。'
    show()
  }
  function finish(deleted: boolean) {
    if (pending || (!deleted && !valid)) return
    const block = display.value === 'block',
      tag = block ? '$$' : '$'
    let source = stripDelimiters(code.value)
    if (!block) source = source.replace(/\s*\n\s*/g, ' ')
    let before = doc.text.slice(0, range.start),
      after = doc.text.slice(range.end)
    let value = deleted ? '' : tag + source + tag
    if (!deleted && block) {
      if (before && !before.endsWith('\n')) before += '\n'
      if (after && !after.startsWith('\n')) after = '\n' + after
    }
    if (!deleted && !block) {
      if (before.endsWith('$')) before += ' '
      if (after.startsWith('$') || /^\d/.test(after)) after = ' ' + after
    }
    if (deleted && (before.endsWith('\n') || !before) && after.startsWith('\n'))
      after = after.slice(1)
    const next = before + value + after
    if (next.length > MAX_CHARS) {
      feedback('插入后文稿将超过 4 万字符，请先拆分文稿。')
      return
    }
    if (
      !deleted &&
      !analyzeMath(next).formulas.some(
        (f) => f.start === before.length && f.end === before.length + value.length,
      )
    ) {
      feedback('公式标记与相邻文字冲突，请选择独立居中，或检查附近的 $ 标记。')
      return
    }
    close()
    commit(next, before.length + value.length)
  }
  function fill(v: string) {
    code.value = v
    code.focus()
    code.select()
    show()
  }
  list.onchange = () => set(list.value === '' ? undefined : equations[Number(list.value)])
  examples.onchange = () => {
    if (examples.value !== '') {
      fill(templates[Number(examples.value)][1])
      examples.value = ''
    }
  }
  for (const [label, insert] of quick) {
    const key = button(
      label,
      () => {
        const pick = code.value.slice(code.selectionStart, code.selectionEnd)
        const replacement = pick ? insert.replace(/\{[axv]\}/, () => '{' + pick + '}') : insert
        code.setRangeText(replacement, code.selectionStart, code.selectionEnd, 'end')
        code.focus()
        show()
      },
      'small',
      elm('#m-quick'),
    )
    key.title = insert
  }
  code.oninput = show
  code.onkeydown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault()
      finish(false)
    }
  }
  dispose = captureFormula(
    doc,
    marker ? Number(marker[1]) : undefined,
    (v) => {
      fill(v)
      note.textContent = '已识别。请对照原图核对数字、符号、上下标和分式。'
      elm('#content').scrollTop = 0
    },
    (busy) => {
      pending = busy
      for (const field of [code, list, display, examples, remove]) field.disabled = busy
      if (!busy) list.disabled = !!inside && equations.length === 1
      elm('#m-quick').inert = busy
      submit.disabled = busy || !valid
    },
  )
  set(first)
}
