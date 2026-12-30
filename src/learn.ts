import {
  elm,
  all,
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
} from './core.ts'
import { dialog, button, actions, close, content, feedback, toast, icons } from './ui.ts'
import { sampleImage } from './import.ts'
import { recognize, stopInference } from './inference.ts'
import { evenRows, scan, extract, bounds, type Glyph, type Scan } from './vision.ts'
import { personalize } from './style.ts'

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
  for (const [c, imgs] of Object.entries(style.variants))
    data.variants[c] = await Promise.all(imgs.map((im) => canvasBlob(im)))
  await database('readwrite', (store) => store.put(data))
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
    result.push({ ...profile, variants })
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
    span.textContent = style.name + ' · ' + Object.keys(style.variants).length + ' 字'
    row.append(span)
    content.append(row)
    button(
      '使用',
      async () => {
        await loadBase(style.base)
        use(style)
        close()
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
        del.disabled=true
        try {
          await database('readwrite', (s) => s.delete(style.id))
        } catch {
          del.disabled=false;feedback('浏览器存储不可用，未能确认删除。')
          return
        }
        remove(style.id)
        row.remove()
        if (!content.querySelector('.manage-line')) close()
      },
      'danger',
      row,
    )
  }
  button('完成', close)
}
const prompt = '春天的风从哪里来\n我在纸上写下今天\n山水之间日月星光'
type Use = (s: InkStyle) => void
export function learn(use: Use, text: string) {
  let chosen: Glyph[] = []
  const common = new Map<string, number>()
  for (const ch of chars(text).filter(han)) common.set(ch, (common.get(ch) || 0) + 1)
  const targets = [
    ...new Set([
      ...Array.from(common)
        .sort((a, b) => b[1] - a[1])
        .map((p) => p[0]),
      ...chars(prompt),
    ]),
  ].slice(0, 24)
  let example = '我的字迹'
  const tabs =
    '<div class="learn-tabs"><button id="upload-tab"><i data-lucide="upload"></i>上传样本</button><button id="pad-tab"><i data-lucide="pen-line"></i>直接手写</button></div>'
  function tab(active: string) {
    elm('#upload-tab').onclick = start
    elm('#pad-tab').onclick = pad
    elm('#' + active + '-tab').classList.add('active')
    if (chosen.length) button('查看已采集的 ' + chosen.length + ' 个字', review)
  }
  function start() {
    dialog(
      '学习我的字迹',
      tabs +
        '<p>把写过的笔记拍下来，或照着下面的文字写几行。建议用深色笔和白纸，横向书写，字与字之间稍微留空。</p><button class="drop" id="choose-sample"><i data-lucide="file-up"></i><span><strong>选择字迹样本</strong> 或拖到这里</span><small>JPG、PNG、WebP 或 PDF · 最大 32 MB</small></button><input type="file" id="sample-file" accept=".jpg,.jpeg,.png,.webp,.pdf,.bmp" hidden><h3>推荐抄写</h3><p class="reference"></p><p class="hint">请使用自己或已获授权的字迹。学习在当前浏览器里完成，原文件不会上传。</p>',
    )
    tab('upload')
    elm('.reference').innerText = prompt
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
  async function load(file: File, num = 1) {
    const ctl = new AbortController()
    dialog('读取样本', '<p>正在读取字迹样本…</p>', false, () => ctl.abort())
    try {
      const { canvas, count } = await sampleImage(file, num)
      if (ctl.signal.aborted) return
      example = basename(file.name).slice(0, 22) || '我的字迹'
      editor(canvas, file, num, count)
    } catch (e) {
      if (!ctl.signal.aborted) {
        start()
        feedback(errorText(e))
      }
    }
  }
  function editor(src: HTMLCanvasElement, file: File, num: number, count: number) {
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
        field.maxLength = 130
        field.oninput = () => {
          line.text = field.value
        }
        check.onchange = () => {
          line.active = check.checked
          field.disabled = !check.checked
        }
        const image = crop(data.ink, line, Math.min(1, 1300 / line.w, 125 / line.h))
        row.append(check, image, field)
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
        status('已识别 ' + data.lines.length + ' 行。请检查漏字、重复字和标点。')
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
    rescan()
    void ocr()
  }
  function pad() {
    dialog(
      '学习我的字迹',
      tabs +
        '<p>按照提示写字。优先采集文稿中常用的字，也可以点「跳过」换字。</p><div class="pad"><canvas width="440" height="440" aria-label="手写采集区域"></canvas><div><b id="prompt"></b><span class="hint" id="step"></span><button class="outline" id="erase">重写</button><button id="skip">跳过</button></div></div><p class="hint" id="pad-count"></p>',
    )
    tab('pad')
    let i = targets.findIndex((c) => !chosen.some((t) => t.char === c))
    if (i < 0) i = 0
    const pad = elm<HTMLCanvasElement>('.pad canvas'),
      g = pad.getContext('2d', { willReadFrequently: true })!
    let active = false
    function reset() {
      active = false
      g.clearRect(0, 0, 440, 440)
      elm('#prompt').textContent = targets[i]
      elm('#step').textContent = i + 1 + ' / ' + targets.length
      elm('#pad-count').textContent = '已采集 ' + chosen.length + ' 个字，建议写 8 个或更多。'
    }
    function next() {
      i = (i + 1) % targets.length
      reset()
    }
    function xy(e: PointerEvent) {
      const r = pad.getBoundingClientRect()
      return [((e.clientX - r.left) / r.width) * 440, ((e.clientY - r.top) / r.height) * 440] as const
    }
    pad.onpointerdown = (e) => {
      if (active) return
      active = true
      pad.setPointerCapture(e.pointerId)
      g.strokeStyle = '#15243b'
      g.lineWidth = 9
      g.lineCap = g.lineJoin = 'round'
      g.beginPath()
      const [x, y] = xy(e)
      g.moveTo(x, y)
      g.lineTo(x + 0.1, y)
      g.stroke()
    }
    pad.onpointermove = (e) => {
      if (active && pad.hasPointerCapture(e.pointerId)) {
        g.lineTo(...xy(e))
        g.stroke()
      }
    }
    pad.onpointerup = pad.onpointercancel = () => {
      active = false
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
      chosen.push({ char: targets[i], bitmap: crop(pad, box, 120 / Math.max(box.w, box.h)) })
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
      '<p>点击下方字形可排除错字或残缺的笔画。标点不单独采集。</p><div class="sample-grid"></div><div class="hrow"><span id="selected" class="hint"></span><button id="add-more" class="link">继续采集</button></div><label for="style-name">字迹名称</label><input id="style-name" maxlength="24" class="text-input"><label class="check"><input type="checkbox" id="deep">使用 DINOv2 视觉大模型对比字形结构（额外下载约 91 MB，推荐电脑使用）</label><label class="check"><input type="checkbox" id="remember">把字形和风格参数保存在此浏览器中</label><p class="hint">未采集的汉字将根据样本推断笔形。样本越少，结果越接近基础字体。</p><div role="status" id="log" hidden></div>',
      true,
      () => {
        ctl.abort()
        stopInference()
      },
    )
    const name = elm<HTMLInputElement>('#style-name')
    name.value = example
    const active = new Set(chosen)
    function count() {
      elm('#selected').textContent = '已选 ' + active.size + ' / ' + chosen.length + ' 个字'
    }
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
      example = name.value
      start()
    }
    const log = elm('#log')
    const report = (msg: string) => {
      log.hidden = false
      log.textContent = msg
      log.scrollIntoView({ block: 'nearest' })
    }
    button('返回', start)
    const apply = button(
      '学习并应用',
      async () => {
        if (!active.size) {
          feedback('请至少选择一个字。')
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
          const style = await personalize(
            chosen.filter((g) => active.has(g)),
            name.value.trim() || '我的字迹',
            deep ? 'deep' : 'quick',
            (msg) => {
              if (ctl.signal.aborted) throw Error('已取消')
              report(msg)
            },
          )
          if (ctl.signal.aborted) return
          let note =
            '已应用「' + style.name + '」，共 ' + Object.keys(style.variants).length + ' 种字形。'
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
  start()
}
