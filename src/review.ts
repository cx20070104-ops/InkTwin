import { elm, errorText, tick, type InkStyle, type Sheet } from './core.ts'
import { prediction } from './style.ts'
import { inspectLetters, inDictionary, stopInference } from './inference.ts'
import { button, close, dialog, feedback } from './ui.ts'
import {
  eligible,
  selectedPlan,
  profileKey,
  recommendation,
  consistent,
  type ReviewPlan,
  type Trial,
  type WritingChoice,
} from './proof.ts'

type Check = { char: string; count: number; trials: Trial[]; known: boolean }
const labels = { current: '当前推断', transfer: '标准推断', base: '基础字形' }
const chunk = 96
const pageSize = 8

// Never apply an OCR suggestion without letting the writer choose. Unwritten
// characters alone are eligible, even if OCR misreads an original sample.
export function review(
  doc: Sheet,
  text: string,
  style: InkStyle,
  save: (plan: ReviewPlan) => void,
  practice: (char: string) => void,
) {
  const plan = selectedPlan(doc, style)
  const chosen = { ...plan }
  const queue = eligible(text, style)
  const hasStandard = !!style.refinement && !style.refinement.disabled
  const knownChars = new Set(queue.map((r) => r.char))
  const results: Check[] = []
  const ctl = new AbortController()
  let page = 0,
    processed = 0,
    running = false
  dialog(
    '核对手写字形',
    `<p id="proof-overview"></p>
 <p class="hint">在本机用两种大小识别推断字。识别不一致只表示值得看一眼，原笔迹和文稿文字不会改变。方案只作用于此文稿的当前字迹，可撤销。</p>
 <div class="proof-tools"><button class="tint" id="proof-run">开始核对</button><button class="link small" id="proof-suggest" hidden>选中建议写法</button><button class="link small" id="proof-reset" hidden>恢复默认</button></div>
 <p class="hint" id="proof-status" role="status"></p>
 <div class="proof-list"></div>
 <div id="proof-nav" hidden><button class="small" id="proof-prev">上一组</button><span></span><button class="small" id="proof-next">下一组</button></div>`,
    true,
    () => {
      ctl.abort()
      if (running) stopInference()
    },
  )
  const overview = elm('#proof-overview'),
    log = elm('#proof-status'),
    list = elm('.proof-list')
  const run = elm<HTMLButtonElement>('#proof-run'),
    suggest = elm<HTMLButtonElement>('#proof-suggest'),
    reset = elm<HTMLButtonElement>('#proof-reset')
  const nav = elm('#proof-nav'),
    prev = elm<HTMLButtonElement>('#proof-prev'),
    next = elm<HTMLButtonElement>('#proof-next')
  button('取消', close)
  const submit = button(
    '应用所选写法',
    () => {
      close()
      save({ profile: profileKey(style), choices: chosen })
    },
    'primary',
  )
  const visibleCount = () => Object.keys(chosen).filter((c) => knownChars.has(c)).length
  function update() {
    const total = visibleCount()
    overview.textContent = queue.length
      ? '文稿里有 ' +
        queue.length +
        ' 种未采集的汉字。' +
        (total ? '其中 ' + total + ' 种已单独选了写法。' : '')
      : '文稿里没有需要检查的推断汉字。'
    submit.disabled = running || !queue.some(({ char }) => chosen[char] !== plan[char])
    reset.hidden = !total
    suggest.hidden = !results.some((r) => r.known && recommendation(r.trials, r.char))
    for (const b of [suggest, reset]) b.disabled = running
    run.hidden = processed >= queue.length
    run.disabled = running
    run.textContent = running ? '核对中…' : !processed ? '开始核对' : '继续核对'
  }
  function show() {
    list.replaceChildren()
    page = Math.max(0, Math.min(page, Math.ceil(results.length / pageSize) - 1))
    nav.hidden = results.length <= pageSize
    prev.disabled = !page
    next.disabled = (page + 1) * pageSize >= results.length
    elm('span', nav).textContent = page + 1 + ' / ' + Math.ceil(results.length / pageSize)
    for (const r of results.slice(page * pageSize, (page + 1) * pageSize)) {
      const row = document.createElement('div')
      row.className = 'proof-row'
      const word = document.createElement('div')
      word.className = 'proof-char'
      const title = document.createElement('strong')
      title.textContent = r.char
      const count = document.createElement('small')
      count.textContent = r.count + ' 次'
      word.append(title, count)
      const rewrite = button(
        '补写',
        () => {
          close()
          practice(r.char)
        },
        'small link',
        word,
      )
      rewrite.disabled = running
      rewrite.title = '补写「' + r.char + '」并创建新字迹，此窗口中未应用的选择会丢弃。'
      row.append(word)
      const suggested = r.known && recommendation(r.trials, r.char)
      for (const t of r.trials) {
        const select = button(
          '',
          () => {
            if (t.kind === 'current') delete chosen[r.char]
            else chosen[r.char] = t.kind
            setPressed()
            update()
          },
          'proof-variant',
          row,
        )
        select.dataset.choice = t.kind
        select.disabled = running
        const name = document.createElement('span'),
          desc = document.createElement('small')
        name.textContent = labels[t.kind]
        if (t.kind === suggested) name.textContent += ' · 建议'
        const decoded = [...new Set(t.readings.map((p) => p.word || '未读出'))].join(' / ')
        desc.textContent = !r.known ? '超出词表' : consistent(t, r.char) ? '两次均相符' : decoded
        if (r.known && consistent(t, r.char)) desc.className = 'agree'
        desc.title = desc.textContent
        select.setAttribute('aria-label', r.char + ' · ' + labels[t.kind] + ' · ' + desc.textContent)
        select.append(name, prediction(r.char, style, t.kind), desc)
      }
      function setPressed() {
        for (const choice of row.querySelectorAll<HTMLButtonElement>('[data-choice]')) {
          choice.setAttribute(
            'aria-pressed',
            String(choice.dataset.choice === (chosen[r.char] ?? 'current')),
          )
        }
      }
      setPressed()
      list.append(row)
    }
    update()
  }
  async function inspect(batch: Check[], kind: WritingChoice) {
    if (!batch.length) return
    const predictions = await inspectLetters(
      batch.map((r) => prediction(r.char, style, kind)),
      ctl.signal,
    )
    batch.forEach((r, i) => r.trials.push({ kind, readings: predictions[i] }))
  }
  async function runChecks() {
    if (running) return
    running = true
    feedback()
    show()
    const end = Math.min(queue.length, processed + chunk)
    try {
      while (processed < end) {
        ctl.signal.throwIfAborted()
        log.textContent = '已核对 ' + processed + ' / ' + queue.length + ' 种，首次运行会下载识字模型。'
        await tick()
        ctl.signal.throwIfAborted()
        const batch: Check[] = queue
          .slice(processed, Math.min(end, processed + 12))
          .map((r) => ({ ...r, trials: [], known: true }))
        await inspect(batch, 'current')
        for (const r of batch) r.known = inDictionary(r.char)
        const unclear = batch.filter(
          (r) => !r.known || !consistent(r.trials[0], r.char) || plan[r.char] || chosen[r.char],
        )
        if (hasStandard) await inspect(unclear, 'transfer')
        await inspect(unclear, 'base')
        ctl.signal.throwIfAborted()
        results.push(...unclear)
        processed += batch.length
      }
    } catch (e) {
      if (!ctl.signal.aborted) feedback(errorText(e))
    } finally {
      running = false
      if (!ctl.signal.aborted) {
        const uncertain = results.filter((r) => !r.known || !consistent(r.trials[0], r.char)).length
        log.textContent =
          '已核对 ' +
          processed +
          ' / ' +
          queue.length +
          ' 种，' +
          uncertain +
          ' 种建议核对。' +
          (results.length ? '可点选写法，或直接补写。' : '')
        show()
      }
    }
  }
  run.onclick = () => void runChecks()
  suggest.onclick = () => {
    for (const r of results) {
      const choice = r.known && recommendation(r.trials, r.char)
      if (choice) chosen[r.char] = choice
    }
    show()
  }
  reset.onclick = () => {
    for (const c of knownChars) delete chosen[c]
    show()
  }
  prev.onclick = () => {
    page--
    show()
    elm('#content').scrollTop = 0
  }
  next.onclick = () => {
    page++
    show()
    elm('#content').scrollTop = 0
  }
  if (queue.length)
    log.textContent =
      (queue.length > chunk ? '每次检查 ' + chunk + ' 种，常用字优先。' : '') +
      '识字模型来自本站，字形不会上传。'
  update()
}
