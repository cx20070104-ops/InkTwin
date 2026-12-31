import { crop, ctx, elm, errorText, type Box } from './core.ts'
import { button, dialog, feedback } from './ui.ts'
import { isolate, bounds } from './vision.ts'
import { penBoard } from './pen.ts'
import { maxJoins, vectorSample, paintJoin, joinType, type JoinSample, type Point } from './joins.ts'
import { captureFormula, captureMarkup } from './math/capture.ts'
import { analyzeMath, placeholders } from './math/document.ts'

export function suggestions(text: string) {
  const parts = analyzeMath(text)
  const phrases = new Map<string, number>()
  function add(s: string) {
    phrases.set(s, (phrases.get(s) ?? 0) + 1)
  }
  if (typeof Intl.Segmenter === 'function') {
    const segmenter = new Intl.Segmenter('zh', { granularity: 'word' })
    for (const { segment } of segmenter.segment(placeholders(text, parts).text)) {
      if (joinType(segment) === 'han') add(segment)
    }
  }
  const math = new Set<string>()
  for (const { box } of parts.formulas) {
    let word = ''
    for (const mark of box.marks) {
      if (!mark.sameRow || !joinType(mark.char + mark.char)) word = ''
      if (mark.type !== 'glyph' || joinType(mark.char + mark.char) !== 'math') continue
      word += mark.char
      for (let j = 2; j <= Math.min(4, word.length); j++) math.add(word.slice(-j))
    }
  }
  const popular = [...phrases]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([s]) => s)
  const symbols = [...math].sort((a, b) => b.length - a.length).slice(0, 4)
  const h = [...new Set([...popular, '因为', '所以', '物理', '时间'])].slice(0, 4)
  const m = [...new Set([...symbols, 'dx', 'dt', 'sin', 'Δt'])].slice(0, 4)
  return popular.length || !symbols.length ? [...h, ...m] : [...m, ...h]
}
function photoSample(source: HTMLCanvasElement, area: Box, text: string): JoinSample {
  const raw = crop(source, area)
  const { ink, mask } = isolate(raw, 24, false)
  const box = bounds(mask, ink.width, { x: 0, y: 0, w: ink.width, h: ink.height })
  if (!box || box.w < 16 || box.h < 6) throw Error('没有找到完整墨迹，请重新框选。')
  if (box.h > box.w * 1.5 || box.w > box.h * 9) throw Error('请只框选横排的一个片段。')
  const stamp = crop(ink, box, Math.min(1, 600 / box.w, 210 / box.h))
  const { width, height } = stamp
  const data = stamp.getContext('2d')!.getImageData(0, 0, width, height).data
  return {
    text,
    width,
    height,
    pixels: Uint8ClampedArray.from({ length: width * height }, (_, i) => data[i * 4 + 3]),
  }
}
export function joinThumbnail(sample: JoinSample) {
  const g = ctx(184, 80)
  paintJoin(g, sample, { x: 6, y: 6, w: 172, h: 68 }, '#193c84')
  return g.canvas
}
export function joinDescription(s: JoinSample) {
  return 'strokes' in s
    ? s.strokes.length + ' 笔 · ' + ((s.strokes.at(-1)?.at(-1)?.[2] ?? 0) / 1000).toFixed(1) + ' 秒'
    : '照片墨迹'
}
export function collectJoins(
  tabs: string,
  tab: (s: string) => void,
  items: JoinSample[],
  text: string,
  review: () => void,
) {
  let cleanup = () => {},
    frame = 0
  dialog(
    '学习我的字迹',
    tabs +
      '<div class="join-form"><label for="join-label">要连写的内容</label><input class="text-input" id="join-label" maxlength="8" spellcheck="false" autocomplete="off" placeholder="例如 因为 或 dx"></div>' +
      '<div class="join-chips"></div><p class="hint" id="join-tip">请照平时习惯写 2 到 4 个汉字或公式字母。片段会在同一行或公式同一层原样使用。</p>' +
      '<div class="join-board"><canvas id="join-pad" width="960" height="336" aria-label="连笔采集区域"></canvas></div>' +
      '<div class="join-tools"><span id="join-progress" role="status"></span><button class="link small" id="join-play">回放</button><button class="link small" id="join-undo">撤一笔</button><button class="link small" id="join-clear">重写</button></div>' +
      captureMarkup +
      '<div id="join-list" class="join-list"></div>',
    true,
    () => {
      cancelAnimationFrame(frame)
      cleanup()
    },
  )
  tab('join')
  const field = elm<HTMLInputElement>('#join-label'),
    canvas = elm<HTMLCanvasElement>('#join-pad'),
    list = elm('#join-list')
  const g = canvas.getContext('2d', { willReadFrequently: true })!
  const play = elm<HTMLButtonElement>('#join-play'),
    undo = elm<HTMLButtonElement>('#join-undo'),
    clear = elm<HTMLButtonElement>('#join-clear')
  const options = suggestions(text)
  let stamp: JoinSample | undefined,
    playing = false
  let selection = options.findIndex((s) => !items.some((x) => x.text === s))
  if (selection < 0) selection = 0
  const board = penBoard(canvas, 10, update)
  const chips = elm('.join-chips')
  const buttons = options.map((s, i) => button(s, () => select(i), 'small', chips))
  function select(idx: number) {
    selection = idx
    field.value = options[idx]
    update()
  }
  function update() {
    const label = field.value.trim()
    canvas.setAttribute('aria-disabled', String(!!stamp || playing))
    for (const b of buttons) b.setAttribute('aria-pressed', String(b.textContent === label))
    const status = stamp
      ? '照片墨迹'
      : board.limitReached
        ? '采样已满，请撤一笔'
        : playing
          ? '正在回放'
          : board.lines + ' 笔'
    elm('#join-progress').textContent = status + ' · 已收录 ' + items.length + ' 段'
    undo.disabled = !!stamp || !board.lines || playing || board.active
    play.disabled = !!stamp || !board.lines || board.active || playing || board.limitReached
    clear.disabled = (!stamp && !board.lines) || board.active
  }
  function reset() {
    cancelAnimationFrame(frame)
    playing = false
    stamp = undefined
    board.reset()
    feedback()
  }
  clear.onclick = reset
  undo.onclick = () => {
    board.undo()
    feedback()
  }
  field.oninput = update
  play.onclick = () => {
    const s = vectorSampleForPreview()
    if (!s || !('strokes' in s)) return
    playing = true
    update()
    const start = performance.now(),
      end = s.strokes.at(-1)!.at(-1)![2]
    const draw = (now: number) => {
      const t = (now - start) * Math.max(1, end / 4500)
      g.clearRect(0, 0, canvas.width, canvas.height)
      const partial: Point[][] = s.strokes
        .map((line) => line.filter((pt) => pt[2] <= t))
        .filter((line) => line.length)
      paintJoin(
        g,
        { ...s, strokes: partial },
        { x: 0, y: 0, w: canvas.width, h: canvas.height },
        '#193c84',
      )
      if (t < end) frame = requestAnimationFrame(draw)
      else {
        playing = false
        update()
      }
    }
    frame = requestAnimationFrame(draw)
  }
  function vectorSampleForPreview(): JoinSample | undefined {
    if (!board.lines || board.active) return
    return {
      text: field.value.trim(),
      width: canvas.width,
      height: canvas.height,
      strokes: board.read(),
      thickness: 10,
    }
  }
  cleanup = captureFormula(
    { text: '', name: '', figures: [] },
    undefined,
    () => {},
    () => {},
    (source, box) => {
      if (board.lines) throw Error('请先收录或清空手写板上的笔迹。')
      if (!joinType(field.value.trim())) throw Error('请先填入 2 到 4 个汉字或公式字母。')
      stamp = photoSample(source, box, field.value.trim())
      g.clearRect(0, 0, canvas.width, canvas.height)
      paintJoin(g, stamp, { x: 18, y: 18, w: canvas.width - 36, h: canvas.height - 36 }, '#193c84')
      update()
      feedback()
    },
  )
  function refresh() {
    list.replaceChildren()
    items.forEach((sample, i) => {
      const tile = button(
        '',
        () => {
          items.splice(i, 1)
          refresh()
          update()
        },
        '',
        list,
      )
      tile.append(joinThumbnail(sample), document.createTextNode(sample.text + ' ×'))
      tile.title = joinDescription(sample) + ' · 移除这个片段'
      tile.setAttribute('aria-label', '移除连笔 ' + sample.text)
    })
    update()
  }
  function add() {
    const label = field.value.trim()
    if (!joinType(label))
      throw Error('请填入 2 到 4 个汉字，或公式里连续的字母，不能带空格、数字和运算符。')
    if (items.length >= maxJoins) throw Error('每份字迹最多收录 ' + maxJoins + ' 段连笔。')
    if (board.active || playing || board.limitReached)
      throw Error('请结束书写或回放，采样满时请撤一笔。')
    items.push(stamp ? { ...stamp, text: label } : vectorSample(label, board.read(), 10))
    reset()
    refresh()
    select((selection + 1) % options.length)
  }
  const invoke = (finish: boolean) => {
    try {
      if (!finish || board.lines || stamp) add()
      if (finish) {
        if (!items.length) throw Error('请先写一个片段，或框选照片里的连笔。')
        review()
      }
    } catch (e) {
      feedback(errorText(e))
    }
  }
  button('收录并继续', () => invoke(false), 'outline')
  button('完成连笔采集', () => invoke(true), 'primary')
  select(selection)
  refresh()
}
