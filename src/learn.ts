import {
  elm,
  ctx,
  crop,
  canvasBlob,
  bases,
  chars,
  han,
  tick,
  limit,
  basename,
  errorText,
  loadBase,
  type InkStyle,
  type TuneReport,
  type Base,
} from './core.ts'
import { dialog, button, actions, close, content, feedback, icons, toast } from './ui.ts'
import { penBoard } from './pen.ts'
import { collectJoins, joinDescription, joinThumbnail } from './joinpad.ts'
import type { JoinSample } from './joins.ts'
import { sampleImage } from './import.ts'
import { extractPractice, practice as extendedPrompt } from './practice.ts'
import { recognize, stopInference } from './inference.ts'
import { evenRows, scan, extract, splitPositions, bounds, type Glyph, type Scan } from './vision.ts'
import { loadProfileModels, hasLocalQwen, tuneSplit } from './refine.ts'
import { adapt, glyph, square, distinctHan, type Refinement } from './style.ts'
import { buildProfile } from './math/profile.ts'
import { inferSpacing } from './hand-spacing.ts'
import { symbolSet } from './math/symbols.ts'
import { mathSplit, specimen } from './math/fit.ts'
import { startingPen } from './math/draw.ts'
import { analyzeMath, formulaLetters, readable } from './math/document.ts'

function decision(row: TuneReport['history'][number]) {
  if (row.accepted) return '保留'
  const reason = row.reason
  if (!reason) return '回退'
  return (
    '回退 · ' +
    ({
      'no-gain': '改善不足',
      density: '墨量偏差',
      shape: '笔形偏差',
      chamfer: '笔距增大',
      ssim: '结构偏差',
    }[reason] || '未达标准')
  )
}
const stored = new WeakSet<InkStyle>()
type Saved = Omit<InkStyle, 'variants'> & { variants: Record<string, Blob[]> }
function database<T>(mode: IDBTransactionMode, work: (s: IDBObjectStore) => IDBRequest<T>) {
  return new Promise<T>((ok, fail) => {
    const request = indexedDB.open('inktwin-profiles', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('styles', { keyPath: 'id' })
    request.onerror = () => fail(request.error)
    request.onsuccess = () => {
      const db = request.result,
        tx = db.transaction('styles', mode)
      const q = work(tx.objectStore('styles'))
      tx.oncomplete = () => {
        db.close()
        ok(q.result)
      }
      tx.onabort = () => {
        db.close()
        fail(tx.error)
      }
    }
  })
}
async function persist(style: InkStyle) {
  const data: Saved = { ...style, variants: {} }
  const entries = Object.entries(style.variants)
  for (let start = 0; start < entries.length; start += 18) {
    const batch = entries.slice(start, start + 18)
    const images = await Promise.all(
      batch.map(([, imgs]) => Promise.all(imgs.map((im) => canvasBlob(im)))),
    )
    batch.forEach(([c], i) => (data.variants[c] = images[i]))
  }
  await database('readwrite', (store) => store.put(data))
  stored.add(style)
}
export async function loadStyles() {
  const result: InkStyle[] = []
  const saved: Saved[] = await database('readonly', (store) => store.getAll())
  for (const profile of saved) {
    const variants: InkStyle['variants'] = {}
    for (const [c, blobs] of Object.entries(profile.variants)) {
      variants[c] = await Promise.all(
        blobs.map(async (blob) => {
          const b = await createImageBitmap(blob),
            g = ctx(b.width, b.height)
          g.drawImage(b, 0, 0)
          b.close()
          return g.canvas
        }),
      )
    }
    const style = { ...profile, variants }
    stored.add(style)
    result.push(style)
  }
  return result
}
export function manageStyles(
  styles: InkStyle[],
  use: (s: InkStyle) => void,
  remove: (id: string) => void,
) {
  dialog('管理字迹', '<p class="hint">删除会同时清除此浏览器中保存的字形和参数。</p>')
  for (const style of styles) {
    const row = document.createElement('div')
    row.className = 'manage-line'
    const span = document.createElement('span')
    span.textContent =
      style.name +
      ' · ' +
      Object.keys(style.variants).length +
      ' 字 · ' +
      (style.joins?.length ? style.joins.length + ' 段连笔 · ' : '') +
      (stored.has(style) ? '已保存' : '仅本次')
    row.append(span)
    content.append(row)
    button(
      '使用',
      async () => {
        try {
          await Promise.all([loadBase(style.base), loadProfileModels(style)])
          if (!row.isConnected) return
          use(style)
          close()
        } catch (e) {
          if (row.isConnected) feedback(errorText(e))
        }
      },
      'link',
      row,
    )
    const del = button(
      '删除',
      async () => {
        if (del.textContent === '删除') {
          del.textContent = '确认删除'
          return
        }
        del.disabled = true
        try {
          if (stored.has(style)) await database('readwrite', (s) => s.delete(style.id))
        } catch {
          del.disabled = false
          feedback('浏览器存储不可用，未能确认删除。')
          return
        }
        remove(style.id)
        const wasOpen = row.isConnected
        row.remove()
        if (wasOpen && !content.querySelector('.manage-line')) close()
      },
      'danger',
      row,
    )
  }
  button('完成', close)
}
const prompt = '春天的风从哪里来\n我在纸上写下今天\n山水之间日月星光'
type Use = (s: InkStyle) => void
function auditDetails(style: InkStyle, use: Use) {
  const refinement = style.refinement
  if (!refinement) return
  const area = document.createElement('div')
  area.className = 'audit'
  elm('#compare-info').after(area)
  const row = document.createElement('div')
  row.className = 'audit-actions'
  if (style.check) {
    const { count, improved, transfer, refined, glyphs, initial } = style.check
    const tuning = refinement.tuning
    const action = refinement.engine === 'calibrated' ? '校准' : '微调'
    const note = document.createElement('p')
    note.className = 'hint'
    note.id = 'sample-check'
    note.textContent =
      '用 16 个参考字推断另外 ' +
      count +
      ' 个字，增强后有 ' +
      improved +
      ' 个更接近原字。平均墨迹误差从 ' +
      transfer.toFixed(4) +
      ' 变为 ' +
      refined.toFixed(4) +
      '，越低越好。'
    if (tuning && initial !== undefined) {
      note.textContent =
        '独立自测 ' +
        count +
        ' 字，平均墨迹误差越低越好。标准 ' +
        transfer.toFixed(4) +
        '，' +
        action +
        '前 ' +
        initial.toFixed(4) +
        '，' +
        action +
        '后 ' +
        refined.toFixed(4) +
        '。'
    }
    const shape = style.check.shape
    if (shape) {
      note.textContent +=
        '笔形误差从 ' +
        shape.transfer.toFixed(4) +
        (shape.initial === undefined ? '' : ' 经 ' + shape.initial.toFixed(4)) +
        ' 变为 ' +
        shape.refined.toFixed(4) +
        '，越低越好。'
    }
    if (refined >= transfer && (!shape || shape.refined >= shape.transfer)) {
      area.classList.add('caution')
      note.textContent += '这组样本用标准推断更稳妥。'
    } else if (shape && (shape.refined > shape.transfer || refined > transfer)) {
      note.textContent += '两项指标有分歧，建议查看逐字对照。'
    } else if (initial !== undefined && refined > initial) {
      note.textContent += action + '后墨迹误差上升，建议对比原模型。'
    }
    area.append(note)
    if (tuning) {
      const details = document.createElement('details')
      details.id = 'tune-history'
      const summary = document.createElement('summary')
      summary.textContent =
        action +
        ' ' +
        tuning.history.length +
        ' 轮 · ' +
        (tuning.selected ? '采用第 ' + tuning.selected + ' 轮' : '已退回' + action + '前的模型')
      const hint = document.createElement('p')
      hint.className = 'hint'
      hint.textContent =
        '16 个参考字，' +
        tuning.train +
        ' 个训练字，' +
        tuning.validation +
        ' 个验证字。验证分区误差初值 ' +
        tuning.baseline.density.toFixed(5) +
        '。综合误差以' +
        action +
        '前为 1，越小越好。独立自测另用一组字和浏览器渲染。'
      const table = document.createElement('table')
      table.innerHTML =
        '<thead><tr><th>轮次</th><th>分区误差</th><th>综合误差</th><th>决策</th></tr></thead><tbody></tbody>'
      for (const r of tuning.history) {
        const tr = table.tBodies[0].insertRow()
        for (const v of [String(r.round), r.density.toFixed(5), r.score.toFixed(5), decision(r)])
          tr.insertCell().textContent = v
        if (tuning.selected === r.round) tr.className = 'selected'
      }
      details.append(summary, hint, table)
      area.append(details)
    }
    if (glyphs?.length) {
      const detail = document.createElement('div')
      detail.id = 'audit-detail'
      detail.hidden = true
      detail.innerHTML =
        '<table><thead><tr><th>字</th><th>原笔迹</th><th>标准</th><th>增强</th></tr></thead><tbody></tbody></table><p class="hint">数字为单字墨迹误差。自测时没有用这些字学习，最终建档时已纳入原笔迹。</p>'
      const body = elm<HTMLTableSectionElement>('tbody', detail)
      if (tuning)
        elm('thead tr', detail).innerHTML =
          '<th>字</th><th>原字</th><th>标准</th><th>调前</th><th>调后</th>'
      for (const { char, before, after, transfer, refined, initial } of glyphs) {
        const tr = body.insertRow()
        const label = document.createElement('th')
        label.scope = 'row'
        label.textContent = char
        tr.append(label)
        tr.insertCell().append(square(style.variants[char][0], 112))
        const prediction = (data: string, value: number, closer: boolean) => {
          const td = tr.insertCell()
          const image = new Image(112, 112)
          image.alt = ''
          if (data.startsWith('data:image/png;base64,')) image.src = data
          const score = document.createElement('span')
          score.textContent = value.toFixed(4)
          if (closer) score.className = 'closer'
          td.append(image, score)
        }
        const best = Math.min(transfer, refined, initial?.error ?? Infinity)
        prediction(before, transfer, transfer === best)
        if (initial) prediction(initial.image, initial.error, initial.error === best)
        prediction(after, refined, refined === best)
      }
      const toggle = button(
        '查看逐字自测',
        () => {
          detail.hidden = !detail.hidden
          toggle.textContent = detail.hidden ? '查看逐字自测' : '收起逐字自测'
          toggle.setAttribute('aria-expanded', String(!detail.hidden))
        },
        'link small',
        row,
      )
      toggle.setAttribute('aria-controls', detail.id)
      toggle.setAttribute('aria-expanded', 'false')
      area.append(detail)
    }
  }
  area.prepend(row)
  const select = async (disabled: boolean, useInitial: boolean) => {
    row.inert = true
    const next = { ...refinement, disabled, useInitial }
    const stage = refinement.engine === 'personal' ? '微调' : '校准'
    try {
      if (stored.has(style)) await persist({ ...style, refinement: next })
      style.refinement = next
      if (!row.isConnected) return
      close()
      use(style)
      toast(
        disabled
          ? '已改用标准推断，原笔迹保留。'
          : useInitial
            ? '已恢复' + stage + '前的模型。'
            : '已恢复笔画增强。',
      )
    } catch {
      if (row.isConnected) feedback('未能保存变更，已保留原设置。')
      row.inert = false
    }
  }
  if (refinement.initial && refinement.tuning?.selected) {
    const action = refinement.engine === 'personal' ? '微调' : '校准'
    button(
      refinement.useInitial ? '应用' + action + '结果' : '恢复' + action + '前',
      () => select(false, !refinement.useInitial),
      'link small',
      row,
    )
  }
  button(
    refinement.disabled ? '恢复笔画增强' : '改用标准推断',
    () => select(!refinement.disabled, false),
    'link small',
    row,
  )
}
function showSymbolAudit(style: InkStyle, use: Use) {
  const n = Object.keys(style.variants).filter((c) => symbolSet.includes(c)).length
  if (!n) return
  const panel = document.createElement('div')
  panel.className = 'audit'
  panel.id = 'symbol-audit'
  const label = document.createElement('p')
  label.className = 'hint'
  panel.append(label)
  label.textContent = '已采集 ' + n + ' 种公式符号。写过的符号直接使用原笔迹。'
  elm('#compare-info').after(panel)
  const math = style.math
  if (!math) return
  const { tuning, audit } = math
  const avg = (key: 'before' | 'after') => audit.reduce((v, item) => v + item[key], 0) / audit.length
  const before = avg('before'),
    after = avg('after')
  const adopted = tuning.selected ? '采用第 ' + tuning.selected + ' 轮' : '全部回退'
  label.textContent +=
    ' 公式笔形校准 ' +
    tuning.history.length +
    ' 轮，' +
    adopted +
    '。独立自测 ' +
    audit.length +
    ' 种符号，综合误差从 ' +
    before.toFixed(4) +
    ' 变为 ' +
    after.toFixed(4) +
    '，越小越好。'
  const check = math.modelCheck
  if (check)
    label.textContent +=
      ' 另用 ' +
      check.train +
      ' 个数字或字母预测笔形，在 ' +
      check.valid +
      ' 个验证符号上，误差从 ' +
      check.before.toFixed(4) +
      ' 变为 ' +
      check.after.toFixed(4) +
      (check.accepted ? '，逐字预测通过验证。' : '，保留原校准结果。')
  if (math.predictionUnavailable) label.textContent += ' 逐字预测模型未能加载，已保留基础校准。'
  if (math.predictionPaused && !math.disabled) label.textContent += ' 已暂停逐字预测，仍使用基础校准。'
  if (math.disabled) label.textContent += ' 当前使用校准前的笔形。'
  if (after > before) {
    panel.classList.add('caution')
    label.textContent += ' 自测未改善，请对照后选择。'
  }
  const detail = document.createElement('details')
  detail.innerHTML =
    '<summary>查看公式校准与逐字对照</summary><p class="hint"></p><table><thead><tr><th>轮次</th><th>墨量</th><th>笔形</th><th>综合</th><th>决策</th></tr></thead><tbody></tbody></table><table><thead><tr><th>符号</th><th>原笔迹</th><th>校准前</th><th>校准后</th></tr></thead><tbody></tbody></table>'
  const [rounds, letters] = detail.querySelectorAll('tbody')
  elm('p', detail).textContent =
    tuning.train +
    ' 种符号学习笔宽、斜度、宽度与旋转，' +
    tuning.validation +
    ' 种逐轮验证。墨量和笔形误差越低越好。任一项超限，或综合误差改善不足，就会回退。自测符号不参与学习和选轮。'
  for (const r of tuning.history) {
    const line = rounds.insertRow()
    if (r.round === tuning.selected) line.className = 'selected'
    for (const value of [
      String(r.round),
      r.density.toFixed(4),
      r.shape?.toFixed(4) ?? '—',
      r.score.toFixed(4),
      decision(r),
    ])
      line.insertCell().textContent = value
  }
  for (const a of audit) {
    const line = letters.insertRow()
    line.insertCell().textContent = a.char
    line.insertCell().append(square(style.variants[a.char][0], 108))
    for (const [src, v] of [
      [a.initial, a.before],
      [a.prediction, a.after],
    ] as const) {
      const im = document.createElement('img')
      im.alt = a.char + ' 的预测'
      im.src = src
      line.insertCell().append(im, document.createTextNode(v.toFixed(4)))
    }
  }
  panel.append(detail)
  const updateMath = async (next: NonNullable<InkStyle['math']>) => {
    panel.inert = true
    try {
      if (stored.has(style)) await persist({ ...style, math: next })
      style.math = next
      if (panel.isConnected) {
        close()
        use(style)
      }
    } catch {
      panel.inert = false
      feedback('保存变更失败，请重试。')
    }
  }
  if (math.learned && !math.disabled)
    button(
      math.predictionPaused ? '恢复逐字预测' : '暂停逐字预测',
      () => updateMath({ ...math, predictionPaused: !math.predictionPaused }),
      'link small',
      panel,
    )
  if (tuning.selected || math.learned)
    button(
      math.disabled ? '应用公式校准结果' : '恢复公式校准前',
      () => updateMath({ ...math, disabled: !math.disabled }),
      'link small',
      panel,
    )
}
export function compareStyle(style: InkStyle, text: string, ink: string, use: Use) {
  dialog(
    '对照字迹',
    '<p id="compare-info"></p><label for="compare-input">试写文字</label><input class="text-input" id="compare-input" placeholder="输入最多 8 个汉字、字母或符号" maxlength="16"><p class="hint">上排是基础字形，下排是个人字迹。写过的字直接使用原笔迹，没写过的汉字由模型推断。数字和字母显示公式里的笔形。</p><div class="compare-list"></div><p class="hint">补写会保留本次样本，生成一份新的字迹。原来的版本仍可使用。</p>',
    true,
  )
  elm('#compare-info').textContent =
    style.name +
    ' · ' +
    bases[style.base] +
    ' · ' +
    (style.mode === 'deep' ? 'DINOv2 Base + ' : '') +
    (Object.keys(style.variants).some(han) ? 'InkTwin FlowNet' : '公式笔形') +
    (style.code ? ' + Transfer' : '') +
    (style.refinement
      ? style.refinement.disabled
        ? ' · 标准推断'
        : style.refinement.useInitial
          ? ' · 已恢复调整前的模型'
          : style.refinement.engine === 'calibrated'
            ? ' · Qwen 蒸馏版 · 个人校准'
            : style.refinement.engine === 'personal'
              ? ' · Qwen3-VL-4B 个人微调'
              : style.refinement.engine === 'native'
                ? ' · 本机 Qwen3-VL-4B'
                : ' · Qwen 蒸馏版'
      : '')
  auditDetails(style, use)
  showSymbolAudit(style, use)
  const connection = document.createElement('section')
  connection.className = 'join-info'
  elm('#compare-info').after(connection)
  const label = document.createElement('p')
  label.className = 'hint'
  const motion = Object.values(style.traces ?? {})
    .flat()
    .filter(Boolean).length
  label.textContent =
    (motion ? motion + ' 个字形有分笔轨迹。' : '') +
    (style.joins?.length
      ? '已采集 ' + style.joins.length + ' 段连笔。匹配的片段会整段复用，其他文字逐字生成。'
      : '补写常用词或公式里的 dx、sin 等片段，保留自然连笔。')
  connection.append(label)
  if (style.handSpacing) {
    const sample = style.handSpacing
    const note = document.createElement('p')
    note.className = 'hint'
    note.textContent =
      '根据原稿中 ' +
      sample.lines +
      ' 行、' +
      sample.pairs +
      ' 对相邻汉字估计了字距。可在「更多排版设置」里试用并撤销。'
    connection.append(note)
  }
  if (style.joins?.length) {
    const tiles = document.createElement('div')
    tiles.className = 'join-list'
    for (const s of style.joins) {
      const tile = document.createElement('div')
      tile.append(joinThumbnail(s), document.createTextNode(s.text + ' · ' + joinDescription(s)))
      tiles.append(tile)
    }
    connection.append(tiles)
    button(
      style.joinsDisabled ? '启用连笔' : '暂停连笔',
      async () => {
        const paused = !style.joinsDisabled
        connection.inert = true
        try {
          if (stored.has(style)) await persist({ ...style, joinsDisabled: paused })
          style.joinsDisabled = paused
          if (connection.isConnected) {
            close()
            use(style)
          }
        } catch {
          feedback('保存变更失败，请重试。')
          connection.inert = false
        }
      },
      'link small',
      connection,
    )
  }
  button('补写连笔', () => learn(use, text, style, false, style.base, true), 'link small', connection)
  const field = elm<HTMLInputElement>('#compare-input')
  const list = elm('.compare-list')
  const letters = (s: string) => chars(s).filter((c) => han(c) || symbolSet.includes(c))
  const pool = [...new Set(letters(readable(text, analyzeMath(text))))]
  const written = Object.keys(style.variants)
  const novel = pool.filter((c) => han(c) && !style.variants[c])
  const seen = [...new Set([...pool.filter((c) => style.variants[c]), ...written])].slice(0, 4)
  field.value = [...new Set([...seen, ...novel, ...written, ...letters('风吹过树叶的声音')])]
    .slice(0, 8)
    .join('')
  const update = () => {
    list.replaceChildren()
    for (const ch of letters(field.value).slice(0, 8)) {
      const tile = document.createElement('div')
      const origin = document.createElement('span')
      const mathSymbol = symbolSet.includes(ch)
      const source = mathSymbol
        ? specimen(ch, startingPen(style), 112)
        : square(glyph(ch, style.base), 112)
      const g = ctx(112, 112)
      const direct = !!style.variants[ch]
      if (direct || han(ch)) g.drawImage(adapt(ch, style, ink, 0), 0, 0)
      else if (mathSymbol && style.math && !style.math.disabled) {
        g.drawImage(
          specimen(
            ch,
            (!style.math.predictionPaused && style.math.learned?.[ch]) || style.math.params,
            112,
          ),
          0,
          0,
        )
      } else {
        g.drawImage(source, 0, 0)
        g.globalCompositeOperation = 'source-in'
        g.fillStyle = ink
        g.fillRect(0, 0, 112, 112)
      }
      origin.textContent = direct
        ? '原笔迹'
        : han(ch)
          ? '推断'
          : style.math?.learned?.[ch] && !style.math.disabled && !style.math.predictionPaused
            ? '逐字预测'
            : style.math?.tuning.selected && !style.math.disabled
              ? '校准'
              : '基础'
      if (direct) origin.className = 'original'
      tile.append(document.createTextNode(ch), source, g.canvas, origin)
      list.append(tile)
    }
  }
  field.oninput = (e) => {
    if (!(e as InputEvent).isComposing) update()
  }
  field.addEventListener('compositionend', update)
  update()
  button('关闭', close)
  button('补写符号', () => learn(use, text, style, true), 'link small')
  button('补写常用字', () => learn(use, text, style), 'primary')
}
export function learn(
  use: Use,
  text: string,
  previous?: InkStyle,
  symbolsFirst = false,
  base: Base = previous?.base ?? 'j2',
  joinedFirst = false,
) {
  const joins: JoinSample[] = [...(previous?.joins ?? [])]
  let chosen: Glyph[] = previous
    ? Object.entries(previous.variants).flatMap(([char, bitmaps]) =>
        bitmaps.map((bitmap, i) => ({ char, bitmap, trace: previous.traces?.[char]?.[i] ?? undefined })),
      )
    : []
  const common = new Map<string, number>()
  for (const ch of chars(text.replace(/\[图\d+\]/g, '')).filter(han))
    common.set(ch, (common.get(ch) || 0) + 1)
  const allTargets = [
    ...new Set([
      ...Array.from(common)
        .sort((a, b) => b[1] - a[1])
        .map((p) => p[0]),
      ...chars(prompt),
      ...chars(extendedPrompt),
    ]),
  ]
  const hanTargets = previous
    ? allTargets
        .filter((c) => !previous.variants[c])
        .concat(allTargets.filter((c) => !!previous.variants[c]))
        .slice(0, 48)
    : allTargets.slice(0, 48)
  const needed = [...new Set(formulaLetters(analyzeMath(text)).filter((c) => symbolSet.includes(c)))]
  const formulaTargets = [...new Set([...needed, ...symbolSet])]
  let example = previous ? previous.name.slice(0, 19) + ' · 补写' : '我的字迹'
  let backToLines: (() => void) | undefined
  const tabs =
    '<div class="learn-tabs"><button id="upload-tab"><i data-lucide="upload"></i>上传样本</button><button id="pad-tab"><i data-lucide="pen-line"></i>直接手写</button><button id="symbol-tab">公式符号</button><button id="join-tab">连笔</button></div>'
  function tab(active: string) {
    elm('#upload-tab').onclick = start
    elm('#pad-tab').onclick = () => pad()
    elm('#symbol-tab').onclick = () => pad(true)
    elm('#join-tab').onclick = () => joinPad()
    elm('#' + active + '-tab').classList.add('active')
    if ((chosen.length || joins.length) && active !== 'join')
      button(joins.length ? '查看已采集的字迹' : '查看已采集的 ' + chosen.length + ' 个字', review)
  }
  function joinPad() {
    backToLines = joinPad
    collectJoins(tabs, tab, joins, text, review)
  }
  function start() {
    backToLines = undefined
    dialog(
      '学习我的字迹',
      tabs +
        '<p>把写过的笔记拍下来，或照着下面的文字写几行。建议用深色笔和白纸，横向书写，字与字之间稍微留空。</p><button class="drop" id="choose-sample"><i data-lucide="file-up"></i><span><strong>选择字迹样本</strong> 或拖到这里</span><small>JPG、PNG、WebP 或 PDF · 最大 32 MB</small></button><input type="file" id="sample-file" accept=".jpg,.jpeg,.png,.webp,.pdf,.bmp" hidden><h3>推荐抄写</h3><p class="reference"></p><p class="hint">请使用自己或已获授权的字迹。原文件留在本机，选用本机 Qwen 时会由本机服务处理单字。</p>',
    )
    tab('upload')
    const sheet = document.createElement('div')
    sheet.className = 'practice'
    sheet.innerHTML =
      '<div><a href="./practice.pdf" download="InkTwin-48字采集纸.pdf">下载 48 字采集纸</a><button class="link small" id="practice-import">导入采集纸</button></div><p class="hint">按格书写，拍全四个黑色方标，可自动切字。</p><input id="practice-file" type="file" accept=".jpg,.jpeg,.png,.webp,.pdf,.bmp" hidden>'
    elm('#choose-sample').after(sheet)
    const formFile = elm<HTMLInputElement>('#practice-file')
    elm('#practice-import').onclick = () => formFile.click()
    formFile.onchange = () => {
      if (formFile.files?.[0]) void load(formFile.files[0], 1, true)
    }
    const reference = elm('.reference')
    const suggested = extendedPrompt
    reference.innerText = suggested
    if (common.size >= 4) {
      const toggle = button(
        '按当前文稿推荐常用字',
        () => {
          const recommended = reference.innerText !== suggested
          reference.innerText = recommended
            ? suggested
            : hanTargets
                .join('')
                .match(/.{1,8}/gu)!
                .join('\n')
          toggle.textContent = recommended ? '按当前文稿推荐常用字' : '切换到通用抄写句'
        },
        'link small',
      )
      reference.before(toggle)
    }
    const file = elm<HTMLInputElement>('#sample-file')
    const btn = elm('#choose-sample')
    btn.onclick = () => file.click()
    file.onchange = () => {
      if (file.files?.[0]) void load(file.files[0])
    }
    btn.ondrop = (e) => {
      e.preventDefault()
      e.stopPropagation()
      if (e.dataTransfer?.files[0]) void load(e.dataTransfer.files[0])
    }
  }
  async function load(file: File, num = 1, practice = false) {
    const ctl = new AbortController()
    dialog('读取样本', '<p>正在读取字迹样本…</p>', false, () => ctl.abort())
    try {
      const { canvas, count } = await sampleImage(file, num)
      if (ctl.signal.aborted) return
      if (!previous) example = basename(file.name).slice(0, 22) || '我的字迹'
      if (practice) {
        const more = extractPractice(canvas)
        if (chosen.length + more.length > 600) throw Error('本次采集超过 600 个字，请分开建档。')
        const prior = chosen.slice()
        backToLines = () => {
          chosen = prior
          start()
        }
        chosen.push(...more)
        review()
        elm('#content p').textContent =
          '按采集纸位置提取了 ' +
          more.length +
          ' / 48 个字。请核对字形和下方文字，点击可排除写错或残缺的字。'
        return
      }
      editor(canvas, file, num, count)
    } catch (e) {
      if (!ctl.signal.aborted) {
        start()
        feedback(errorText(e))
      }
    }
  }
  function editor(
    src: HTMLCanvasElement,
    file: File,
    num: number,
    count: number,
    recovered?: Scan,
    strength = 24,
  ) {
    const ctl = new AbortController()
    dialog(
      '核对样本',
      '<p class="hint">逐行核对识别结果，保持文字与笔迹一一对应。可取消勾选模糊或切分错误的行。</p><div class="scan" id="scanned"></div><div class="controls" id="tools"><button class="outline" id="rotate"><i data-lucide="rotate-cw"></i>旋转</button><label>去底强度<input aria-label="去底强度" type="range" style="--percent:30%" min="5" max="92" value="24" id="threshold"></label><label>行数<input type="number" min="1" max="50" id="row-count"></label><button class="outline" id="split">均分</button><button class="link" id="ocr">重新识别</button></div><div id="log" role="status"></div><div id="lines"></div>',
      true,
      () => {
        ctl.abort()
        stopInference()
      },
    )
    const tools = elm('#tools'),
      log = elm('#log'),
      lineBox = elm('#lines')
    const splitN = elm<HTMLInputElement>('#row-count'),
      threshold = elm<HTMLInputElement>('#threshold')
    let data: Scan,
      epoch = 0
    const status = (msg: string) => {
      if (!ctl.signal.aborted) {
        log.textContent = msg
        log.hidden = !msg
      }
    }
    if (count > 1) {
      const select = document.createElement('select')
      select.setAttribute('aria-label', '样本页码')
      for (let i = 1; i <= count; i++)
        select.add(new Option('第 ' + i + ' / ' + count + ' 页', String(i)))
      select.value = String(num)
      select.onchange = () => void load(file, Number(select.value))
      tools.prepend(select)
    }
    button('换一张', start)
    const next = button(
      '提取字形',
      () => {
        const selected = data.lines.filter((l) => l.active && l.text.trim())
        const more = selected.flatMap((line) => extract(data, line))
        if (!more.length) {
          feedback('请在笔迹下方填写对应的汉字、字母或数字。')
          return
        }
        if (chosen.length + more.length > 600) {
          feedback('一次最多采集 600 个字，请取消部分行后重试。')
          return
        }
        const prior = [...chosen]
        backToLines = () => {
          chosen = prior
          editor(src, file, num, count, data, Number(threshold.value))
        }
        chosen.push(...more)
        review()
      },
      'primary',
    )
    function rows() {
      feedback()
      lineBox.replaceChildren()
      splitN.value = String(data.lines.length)
      next.disabled = !data.lines.length
      for (const [i, line] of data.lines.entries()) {
        const row = document.createElement('div')
        row.className = 'check-row'
        const check = document.createElement('input')
        check.type = 'checkbox'
        check.checked = line.active
        check.setAttribute('aria-label', '使用第 ' + (i + 1) + ' 行')
        const field = document.createElement('input')
        field.className = 'text-input'
        field.setAttribute('aria-label', '第 ' + (i + 1) + ' 行文字')
        field.placeholder = '请在此输入这一行文字'
        field.value = line.text
        field.disabled = !line.active
        field.maxLength = 130
        field.oninput = () => {
          line.text = field.value
          if (line.cuts?.length !== chars(field.value).length + 1) line.cuts = undefined
          updateCuts()
        }
        check.onchange = () => {
          line.active = check.checked
          field.disabled = !check.checked
        }
        const image = crop(data.ink, line, Math.min(1, 1300 / line.w, 125 / line.h))
        const splitter = document.createElement('div')
        splitter.className = 'cut-strip'
        splitter.style.width = Math.min(1300, Math.round((62 * line.w) / line.h)) + 'px'
        splitter.append(image)
        function updateCuts() {
          const letters = chars(line.text)
          const cuts = line.cuts ?? splitPositions(data, line)
          splitter.querySelectorAll('button').forEach((b) => b.remove())
          if (!cuts.length || letters.length < 2) return
          for (let n = 1; n < cuts.length - 1; n++) {
            const handle = document.createElement('button')
            handle.type = 'button'
            handle.setAttribute(
              'aria-label',
              '调整「' + letters[n - 1] + '」和「' + letters[n] + '」的分界',
            )
            handle.title = '拖移或使用方向键调整分界'
            handle.style.left = (cuts[n] / line.w) * 100 + '%'
            const move = (v: number) => {
              const k = limit(Math.round(v), cuts[n - 1] + 1, cuts[n + 1] - 1)
              cuts[n] = k
              line.cuts = cuts
              handle.style.left = (k / line.w) * 100 + '%'
            }
            handle.onpointerdown = (e) => {
              e.preventDefault()
              handle.setPointerCapture(e.pointerId)
            }
            handle.onpointermove = (e) => {
              if (!handle.hasPointerCapture(e.pointerId)) return
              const rect = image.getBoundingClientRect()
              move(((e.clientX - rect.left) * line.w) / rect.width)
            }
            handle.onkeydown = (e) => {
              if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
                e.preventDefault()
                move(cuts[n] + (e.key === 'ArrowRight' ? 1 : -1) * Math.max(1, line.w / 300))
              }
            }
            splitter.append(handle)
          }
        }
        updateCuts()
        row.append(check, splitter, field)
        if (line.confidence != null && line.confidence < 0.8) {
          const warn = document.createElement('small')
          warn.textContent = '这行的识别结果可能有误，请核对。'
          row.append(warn)
        }
        lineBox.append(row)
      }
      if (!data.lines.length) status('没有检测到字迹，请调整去底强度或换一张图片。')
    }
    async function ocr() {
      const current = ++epoch
      if (!data.lines.length) return
      lineBox.inert = true
      next.disabled = true
      const run = elm<HTMLButtonElement>('#ocr')
      run.disabled = true
      try {
        data.lines.forEach((line) => {
          line.cuts = undefined
        })
        await recognize(
          data,
          (msg) => {
            if (epoch === current) status(msg)
          },
          50,
          ctl.signal,
        )
        if (epoch !== current || ctl.signal.aborted) return
        rows()
        status('已识别 ' + data.lines.length + ' 行。先核对文字，再拖动蓝色分界线调整切字。')
      } catch {
        if (epoch === current && !ctl.signal.aborted) {
          rows()
          status('自动识别未完成，仍可手动填写上方图片对应的文字。')
        }
      } finally {
        if (epoch === current) {
          lineBox.inert = false
          next.disabled = !data.lines.length
          run.disabled = false
        }
      }
    }
    function rescan() {
      ++epoch
      stopInference()
      lineBox.inert = false
      elm<HTMLButtonElement>('#ocr').disabled = false
      data = scan(src, Number(threshold.value))
      if (data.lines.length > 50) data.lines.length = 50
      elm('#scanned').replaceChildren(data.ink)
      status('已重新分行，点击“重新识别”或手动填写文字。')
      rows()
    }
    elm('#rotate').onclick = () => {
      const r = ctx(src.height, src.width, true)
      r.translate(src.height, 0)
      r.rotate(Math.PI / 2)
      r.drawImage(src, 0, 0)
      src = r.canvas
      rescan()
    }
    threshold.oninput = () =>
      threshold.style.setProperty('--percent', (Number(threshold.value) - 5) / 0.87 + '%')
    threshold.onchange = rescan
    elm('#split').onclick = () => {
      const n = Math.round(limit(Number(splitN.value), 1, 50))
      rescan()
      data.lines = evenRows(data, n)
      rows()
    }
    elm('#ocr').onclick = () => void ocr()
    if (recovered) {
      data = recovered
      threshold.value = String(strength)
      threshold.style.setProperty('--percent', (strength - 5) / 0.87 + '%')
      elm('#scanned').replaceChildren(data.ink)
      rows()
      status('拖动分界线或修改文字后重新提取。')
    } else {
      rescan()
      void ocr()
    }
  }
  function pad(symbols = false) {
    const targets = symbols ? formulaTargets : hanTargets
    backToLines = undefined
    dialog(
      '学习我的字迹',
      tabs +
        '<p>按照提示写字。优先采集文稿中常用的字，也可以点「跳过」换字。</p><div class="pad"><canvas width="440" height="440" aria-label="手写采集区域"></canvas><div><b id="prompt"></b><span class="hint" id="step"></span><button class="outline" id="erase">重写</button><button id="skip">跳过</button></div></div><p class="hint" id="pad-count"></p>',
    )
    tab(symbols ? 'symbol' : 'pad')
    if (symbols) {
      const intro = elm('#content p')
      intro.textContent = '按提示写数字、字母和运算符，或选一个符号直接写。写满 8 种就能逐轮校准。'
      const block = document.createElement('div')
      block.className = 'symbol-collection'
      block.innerHTML =
        '<div class="sheet-actions"><a download="InkTwin-公式A.pdf" href="./symbols-A.pdf">A 数字与字母</a><a download="InkTwin-公式B.pdf" href="./symbols-B.pdf">B 希腊字母与符号</a><button class="link small" id="symbol-import">导入采集纸</button><input type="file" accept=".jpg,.jpeg,.png,.webp,.pdf,.bmp" id="symbol-file" hidden></div><label for="symbol-select">选择要写的符号</label><select class="text-input" id="symbol-select"></select>'
      intro.after(block)
      const upload = elm<HTMLInputElement>('#symbol-file')
      elm('#symbol-import').onclick = () => upload.click()
      upload.onchange = () => {
        if (upload.files?.[0]) void load(upload.files[0], 1, true)
      }
      const select = elm<HTMLSelectElement>('#symbol-select')
      for (const c of targets)
        select.add(
          new Option(
            c +
              (needed.includes(c) ? '　文稿用到' : '') +
              (chosen.some((g) => g.char === c) ? '　已写' : ''),
            c,
          ),
        )
      select.onchange = () => {
        i = select.selectedIndex
        reset()
      }
    }
    let i = targets.findIndex((c) => !chosen.some((t) => t.char === c))
    if (i < 0) i = 0
    const pad = elm<HTMLCanvasElement>('.pad canvas'),
      g = pad.getContext('2d', { willReadFrequently: true })!
    const board = penBoard(pad, 9)
    function reset() {
      board.reset()
      elm('#prompt').textContent = targets[i]
      if (symbols) elm<HTMLSelectElement>('#symbol-select').selectedIndex = i
      elm('#step').textContent = i + 1 + ' / ' + targets.length
      elm('#pad-count').textContent = '已采集 ' + chosen.length + ' 个字，建议写 8 个或更多。'
      if (symbols) {
        const n = new Set(chosen.filter((g) => symbolSet.includes(g.char)).map((g) => g.char))
        elm('#pad-count').textContent =
          '已采集 ' +
          n.size +
          ' 种符号' +
          (needed.length
            ? ' · 文稿中 ' +
              needed.filter((c) => n.has(c)).length +
              ' / ' +
              needed.length +
              ' 种已有原笔迹'
            : '')
      }
    }
    function next() {
      i = (i + 1) % targets.length
      reset()
    }
    elm('#erase').onclick = reset
    elm('#skip').onclick = next
    reset()
    const add = () => {
      const pixels = g.getImageData(0, 0, 440, 440).data
      const mask = new Uint8Array(440 * 440)
      for (let j = 0; j < mask.length; j++) mask[j] = pixels[j * 4 + 3]
      const box = bounds(mask, 440, { x: 0, y: 0, w: 440, h: 440 })
      if (!box || Math.max(box.w, box.h) < 18) return false
      if (chosen.length >= 600) {
        feedback('已达到 600 字上限。')
        return false
      }
      if (board.limitReached || board.active) return false
      chosen.push({
        char: targets[i],
        bitmap: crop(pad, box, 120 / Math.max(box.w, box.h)),
        trace: board.read(),
      })
      feedback()
      next()
      return true
    }
    actions.replaceChildren()
    button('完成采集', () => {
      add()
      if (!chosen.length) {
        feedback('请先写一个字。')
        return
      }
      review()
    })
    button(
      '保存并写下一个',
      () => {
        if (!add()) feedback('请先在方框里写字。')
      },
      'primary',
    )
  }
  function review() {
    const ctl = new AbortController()
    dialog(
      '学习字迹',
      '<p>点击下方字形可排除错字或残缺的笔画。</p><div class="sample-grid"></div><div class="hrow"><span id="selected" class="hint"></span><button id="add-more" class="link">继续采集</button></div><label for="style-name">字迹名称</label><input id="style-name" maxlength="24" class="text-input"><label class="check"><input type="checkbox" id="deep">使用 DINOv2 视觉大模型对比字形结构（额外下载约 91 MB，推荐电脑使用）</label><label class="check"><input type="checkbox" id="remember">把字形、分笔轨迹和风格参数保存在此浏览器中</label><p class="hint">未采集的汉字将根据样本推断笔形。样本越少，结果越接近基础字体。</p><div role="status" id="log" hidden></div>',
      true,
      () => {
        ctl.abort()
        stopInference()
      },
    )
    const name = elm<HTMLInputElement>('#style-name')
    name.value = example
    const controls = document.createElement('div')
    controls.className = 'refine-choice'
    controls.innerHTML =
      '<label for="refinement">未采集汉字</label><div class="select-wrap"><select id="refinement" aria-describedby="refine-note"><option value="off">标准推断</option><option value="student">笔画增强 · Qwen 蒸馏版</option></select><i data-lucide="chevron-down"></i></div><p class="hint" id="refine-note"></p>'
    name.after(controls)
    const symbolInfo = document.createElement('p')
    symbolInfo.className = 'hint'
    symbolInfo.id = 'symbol-info'
    controls.after(symbolInfo)
    icons()
    const engine = elm<HTMLSelectElement>('#refinement')
    engine.add(new Option('个人校准 · Qwen 蒸馏版', 'calibrated'))
    if (hasLocalQwen()) {
      engine.add(new Option('本机增强 · Qwen3-VL-4B', 'native'))
      engine.add(new Option('个人微调 · Qwen LoRA', 'personal'))
    }
    if (
      previous?.refinement &&
      !previous.refinement.disabled &&
      (['student', 'calibrated'].includes(previous.refinement.engine) || hasLocalQwen())
    )
      engine.value = previous.refinement.engine
    if (previous?.mode === 'deep') elm<HTMLInputElement>('#deep').checked = true
    const active = new Set(chosen)
    const included = new Set(joins)
    if (joins.length) {
      const extra = document.createElement('div')
      extra.className = 'join-list'
      elm('.sample-grid').after(extra)
      for (const sample of joins) {
        const tile = button(
          '',
          () => {
            if (included.has(sample)) included.delete(sample)
            else included.add(sample)
            tile.setAttribute('aria-pressed', String(included.has(sample)))
            count()
          },
          '',
          extra,
        )
        tile.setAttribute('aria-pressed', 'true')
        tile.append(
          joinThumbnail(sample),
          document.createTextNode(sample.text + ' · ' + joinDescription(sample)),
        )
      }
      if (!chosen.length) {
        elm('.sample-grid').hidden = true
        elm('#content p').textContent = '点击可排除片段。只要文稿中出现相同内容，就会复用原笔迹。'
        elm('#remember').closest('label')!.nextElementSibling!.textContent =
          '这些片段单独保存，不会剪开成单字参与训练。'
      }
    }
    function count() {
      elm('#selected').textContent = '已选 ' + active.size + ' / ' + chosen.length + ' 个字'
      if (joins.length)
        elm('#selected').textContent =
          (chosen.length ? active.size + ' 个字 · ' : '') + included.size + ' 段连笔'
      const n = distinctHan([...active]).length
      controls.hidden = n === 0
      const deep = elm<HTMLInputElement>('#deep')
      deep.closest('label')!.hidden = n === 0
      if (!n) deep.checked = false
      const symbols = new Set([...active].map((x) => x.char).filter((c) => symbolSet.includes(c))).size
      symbolInfo.hidden = symbols === 0
      if (symbols >= 8) {
        const groups = mathSplit(symbols)
        symbolInfo.textContent =
          '公式笔形将在浏览器里校准。' +
          groups.train.length +
          ' 种符号学习，' +
          groups.valid.length +
          ' 种逐轮验证，另留 ' +
          groups.audit.length +
          ' 种自测。'
      } else
        symbolInfo.textContent =
          '已采集 ' +
          symbols +
          ' 种公式符号，写过的直接复用。再写 ' +
          (8 - symbols) +
          ' 种可以校准笔宽和倾斜。'
      const enough = n >= 16
      for (const option of Array.from(engine.options))
        if (option.value !== 'off')
          option.disabled = ['personal', 'calibrated'].includes(option.value) ? n < 32 : !enough
      if (engine.selectedOptions[0]?.disabled || !engine.value) engine.value = 'off'
      if (engine.value === 'personal' || engine.value === 'calibrated') {
        const split = tuneSplit(n)
        elm('#refine-note').textContent =
          '用 16 个字提取风格，' +
          split.train +
          ' 个字训练，' +
          split.validation +
          ' 个字逐轮验证，另外 ' +
          split.audit +
          ' 个字留在浏览器自测。' +
          (engine.value === 'personal'
            ? '只发送归一化单字和参数到本机，服务不保存笔迹。'
            : '在浏览器里校准笔宽、倾斜和重心，最多 6 轮。')
        return
      }
      const tip =
        engine.value === 'native'
          ? '仅将归一化单字图交给本机 Qwen 处理，不会发送到互联网。'
          : engine.value === 'student'
            ? '使用约 496 KiB 的浏览器模型细化笔画。复杂字可能更难辨认。'
            : '可选笔画增强会调整未采集汉字的位置和粗细。'
      elm('#refine-note').textContent = !enough
        ? '再采集 ' + (16 - n) + ' 个不同汉字即可选择笔画增强。'
        : tip +
          (engine.value === 'off'
            ? n < 32
              ? '再采集 ' + (32 - n) + ' 个不同汉字可逐轮校准。'
              : '可选择个人校准，用留出的字逐轮验证。'
            : n >= 20
              ? '学习后可在「对照字迹」查看自测结果。'
              : '再采集 ' + (20 - n) + ' 个不同汉字即可自测。')
    }
    engine.onchange = count
    const grid = elm('.sample-grid')
    for (const s of chosen) {
      const btn = button(
        '',
        () => {
          if (active.has(s)) active.delete(s)
          else active.add(s)
          btn.setAttribute('aria-pressed', String(active.has(s)))
          count()
        },
        '',
        grid,
      )
      btn.setAttribute('aria-pressed', 'true')
      btn.append(s.bitmap, document.createTextNode(s.char))
    }
    count()
    elm('#add-more').onclick = () => {
      chosen = chosen.filter((item) => active.has(item))
      joins.splice(0, joins.length, ...joins.filter((s) => included.has(s)))
      example = name.value
      start()
    }
    const log = elm('#log')
    const report = (msg: string) => {
      log.hidden = false
      log.textContent = msg
      log.scrollIntoView({ block: 'nearest' })
    }
    button('返回', backToLines ?? start)
    const apply = button(
      '学习并应用',
      async () => {
        if (!active.size && !included.size) {
          feedback('请至少选择一个字或一个连笔片段。')
          return
        }
        const deep = elm<HTMLInputElement>('#deep').checked,
          remember = elm<HTMLInputElement>('#remember').checked
        feedback()
        actions.inert = true
        content.inert = true
        apply.disabled = true
        report('准备字形中…')
        try {
          await tick()
          const style = await buildProfile(
            chosen.filter((g) => active.has(g)),
            name.value.trim() || '我的字迹',
            deep ? 'deep' : 'quick',
            (msg) => {
              if (ctl.signal.aborted) throw Error('已取消')
              report(msg)
            },
            engine.value as Refinement,
            ctl.signal,
            previous,
            base,
          )
          if (ctl.signal.aborted) return
          style.handSpacing = inferSpacing([...active]) ?? previous?.handSpacing
          style.joins = joins.filter((sample) => included.has(sample))
          style.joinsDisabled = previous?.joinsDisabled ?? false
          let note =
            '已应用「' + style.name + '」，共 ' + Object.keys(style.variants).length + ' 种字形。'
          if (included.size) note = '已应用「' + style.name + '」，包含 ' + included.size + ' 段连笔。'
          if (style.math) note += '点「对照字迹」查看公式自测。'
          if (style.check)
            note +=
              style.check.refined >= style.check.transfer
                ? '墨迹误差未降低，可在「对照字迹」比较或切回标准推断。'
                : '点「对照字迹」查看自测。'
          if (remember) {
            try {
              await persist(style)
            } catch {
              note = '字迹已应用，但此浏览器未能保存数据。'
            }
          }
          if (ctl.signal.aborted) return
          close()
          use(style)
          toast(note)
        } catch (e) {
          if (!ctl.signal.aborted) {
            feedback(errorText(e))
            log.hidden = true
          }
        } finally {
          actions.inert = false
          content.inert = false
          apply.disabled = false
        }
      },
      'primary',
    )
  }
  if (joinedFirst) joinPad()
  else if (symbolsFirst) pad(true)
  else if (previous) pad()
  else start()
}
