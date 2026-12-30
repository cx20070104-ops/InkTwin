import { ctx, crop, elm, errorText, type Figure, type Settings, type DiagramText } from './core.ts'
import { dialog, button, content, close, feedback } from './ui.ts'
import { sketch } from './vision.ts'
import { labelSketch } from './render.ts'
import { stopInference } from './inference.ts'
import { labelImage } from './detection.ts'

export function imageOptions(item: Figure, settings: Settings, apply: (f: Figure) => void) {
  const controller = new AbortController()
  dialog(
    '调整图片',
    '<div class="scan"></div><div class="range" style="margin:18px 0"><label for="image-size">图片宽度</label><output id="image-out" for="image-size"></output><input type="range" min="20" max="100" step="5" id="image-size"></div><label class="check"><input type="checkbox" id="as-sketch">转换为手绘线稿</label><p class="hint">适合浅色背景上的简单线条。保留原图可呈现彩色标注。</p><div id="diagram"><div class="hrow"><button class="outline" id="detect">识别并手写图中文字</button><span id="detect-status" class="hint"></span></div><div id="annotations"></div></div>',
    true,
    () => {
      controller.abort()
      stopInference()
    },
  )
  const size = elm<HTMLInputElement>('#image-size'),
    check = elm<HTMLInputElement>('#as-sketch')
  const detect = elm<HTMLButtonElement>('#detect')
  let labels = item.labels?.map((l) => ({ ...l })) ?? [],
    previous: HTMLCanvasElement | undefined
  check.checked = item.mode === 'sketch'
  size.value = String(item.width)
  function status(t: string) {
    if (!controller.signal.aborted) elm('#detect-status').textContent = t
  }
  function draw() {
    elm('#image-out').textContent = size.value + '%'
    size.style.setProperty('--percent', (Number(size.value) - 20) * 1.25 + '%')
    let canvas = item.image
    if (check.checked) {
      previous ??= sketch(item.image, settings.color, settings.style?.weight)
      canvas = labelSketch({ ...item, labels }, settings, previous)
    }
    const r = Math.min(1, 1200 / canvas.width, 500 / canvas.height)
    const g = ctx(canvas.width * r, canvas.height * r, true)
    g.drawImage(canvas, 0, 0, g.canvas.width, g.canvas.height)
    elm('.scan', content).replaceChildren(g.canvas)
    elm('#diagram').hidden = !check.checked
  }
  function list() {
    const root = elm('#annotations')
    root.replaceChildren()
    if (labels.length) status('核对标注，取消勾选可保留原线稿。')
    for (const [i, b] of labels.entries()) {
      const row = document.createElement('div')
      row.className = 'tag-row'
      const on = document.createElement('input')
      on.type = 'checkbox'
      on.checked = b.enabled
      on.setAttribute('aria-label', '手写图注 ' + (i + 1))
      on.onchange = () => {
        b.enabled = on.checked
        draw()
      }
      const thumb = crop(item.image, b, Math.min(1, 140 / b.w, 80 / b.h))
      const input = document.createElement('input')
      input.className = 'text-input'
      input.value = b.text
      input.setAttribute('aria-label', '图注 ' + (i + 1))
      input.maxLength = 80
      input.oninput = () => {
        b.text = input.value
        on.checked = b.enabled = true
        draw()
      }
      row.append(on, thumb, input)
      root.append(row)
    }
  }
  check.onchange = draw
  size.oninput = draw
  draw()
  list()
  button('取消', close)
  const save = button(
    '应用到文稿',
    () => {
      const updated: Figure = {
        ...item,
        labels,
        width: Number(size.value),
        mode: check.checked ? 'sketch' : 'original',
      }
      close()
      apply(updated)
    },
    'primary',
  )
  detect.onclick = async () => {
    save.disabled = detect.disabled = true
    feedback()
    try {
      labels = await labelImage(item.image, status, controller.signal)
      if (controller.signal.aborted) return
      list()
      draw()
      if (!labels.length) status('没有找到清晰的横排文字，可保留原线稿。')
    } catch (e) {
      if (!controller.signal.aborted) feedback(errorText(e))
    } finally {
      save.disabled = detect.disabled = false
    }
  }
}
