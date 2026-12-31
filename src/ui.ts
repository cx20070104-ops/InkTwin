import { elm, errorText } from './core.ts'
import {
  createIcons,
  Pencil,
  ShieldCheck,
  CircleQuestionMark,
  Download,
  ChevronDown,
  Image,
  Archive,
  FileDown,
  FileText,
  FilePlus2,
  CloudUpload,
  ImagePlus,
  Undo2,
  Redo2,
  BookOpenText,
  Minus,
  Plus,
  Scan,
  Sigma,
  Maximize2,
  Minimize2,
  ChevronLeft,
  ChevronRight,
  SlidersHorizontal,
  RotateCcw,
  Signature,
  Shuffle,
  FilePenLine,
  Eye,
  X,
  Trash2,
  PenLine,
  FileUp,
  Check,
  RotateCw,
  Settings2,
  Upload,
} from 'lucide'
export const icons = () =>
  createIcons({
    icons: {
      Pencil,
      ShieldCheck,
      CircleQuestionMark,
      Download,
      ChevronDown,
      Image,
      Archive,
      FileDown,
      FileText,
      FilePlus2,
      CloudUpload,
      ImagePlus,
      Undo2,
      Redo2,
      BookOpenText,
      Minus,
      Plus,
      Scan,
      Sigma,
      Maximize2,
      Minimize2,
      ChevronLeft,
      ChevronRight,
      SlidersHorizontal,
      RotateCcw,
      Signature,
      Shuffle,
      FilePenLine,
      Eye,
      X,
      Trash2,
      PenLine,
      FileUp,
      Check,
      RotateCw,
      Settings2,
      Upload,
    },
  })
const modal = elm<HTMLDialogElement>('#modal')
export const content = elm('#content'),
  actions = elm('#actions')
let toastTimer = 0
export function toast(text: string) {
  const box = elm('#toast')
  box.hidden = false
  box.textContent = text
  clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => (box.hidden = true), 4800)
}
export function feedback(text = '') {
  const box = elm('#feedback')
  box.textContent = text
  box.hidden = !text
}
let cleanup: (() => void) | undefined
export function close() {
  modal.close()
  content.inert = false
  actions.inert = false
  cleanup?.()
  cleanup = undefined
  content.replaceChildren()
  actions.replaceChildren()
  feedback()
}
export function dialog(title: string, html: string, large = false, reset?: () => void) {
  if (cleanup) cleanup()
  cleanup = reset
  elm('#dialog-title').textContent = title
  content.innerHTML = html
  actions.replaceChildren()
  feedback()
  modal.classList.toggle('large', large)
  if (!modal.open) modal.showModal()
  content.scrollTop = 0
  icons()
}
export function button(
  text: string,
  action: () => void,
  cls = 'outline',
  parent: HTMLElement = actions,
) {
  const b = document.createElement('button')
  b.textContent = text
  b.className = cls
  b.onclick = action
  parent.append(b)
  return b
}
export function confirm(title: string, body: string, label: string, action: () => void) {
  dialog(title, '<p></p>')
  elm('p', content).textContent = body
  button('取消', close)
  button(
    label,
    () => {
      close()
      action()
    },
    'primary',
  )
}
export function progress(text: string) {
  elm('#progress-label').textContent = text
}
export async function busy(fn: () => Promise<void>) {
  const p = elm('#progress')
  if (!p.hidden) return
  p.hidden = false
  progress('正在处理…')
  elm<HTMLElement>('#top').inert = true
  elm<HTMLElement>('.nav').inert = true
  try {
    await fn()
  } catch (e) {
    toast(errorText(e))
  } finally {
    p.hidden = true
    elm<HTMLElement>('#top').inert = false
    elm<HTMLElement>('.nav').inert = false
  }
}
elm('#close').onclick = close
modal.oncancel = (e) => {
  e.preventDefault()
  close()
}
modal.onclick = (e) => {
  if (e.target === modal) {
    const r = modal.getBoundingClientRect()
    if (e.clientX < r.x || e.clientX > r.right || e.clientY < r.y || e.clientY > r.bottom) close()
  }
}
export function help() {
  dialog(
    '使用指南',
    `<h3>导入文稿</h3>
 <p>选择 PDF、Word（.docx）、TXT 或 Markdown，也可以直接粘贴文字。首行短句自动作为标题，行首的「# 」和「## 」可指定标题和小标题。PDF 扫描页会逐行识别，建议检查分栏、公式和表格。</p>
 <h3>数学与物理公式</h3>
 <p>点击「理科示例」查看整页效果。点「公式」输入或粘贴 LaTeX，也可以在正文中用 $E=mc^2$ 表示行内公式，用两个美元符号包住独立公式。双击预览中的公式，或点编辑框底部的公式计数，就能修改。分式、根式、向量、积分、求和、矩阵和常用希腊字母都可以手写。部分 LaTeX 命令暂不支持，错误会标出并保留原文。</p>
 <p>DOCX 会读取常见的 Word 原生公式。PDF 的文字层可能打乱结构，可先选中文稿中要替换的文字，点「公式」→「从图片或 PDF 识别」，在原页框选单条印刷公式。也可以直接选取图片文件。Pix2Text-MFR 在本机运行，首次使用下载约 53 MB 模型。优先使用清晰印刷公式，手写原稿识别率较低，插入前请逐项核对。</p>
 <p>点「学习我的字迹」中的「公式符号」可手写单个符号，也可下载 A、B 两张采集纸，按格填写并上传。点「对照字迹」→「补写符号」可保留已有汉字。已采集的符号优先使用本人笔迹，其他符号和结构笔画按样本风格绘制。</p>
 <p>收集 8 种不同符号后，可逐轮校准笔宽、斜度、宽度和转角。建议先写满 A 纸。学习组中有 16 种数字或英文字母、验证组中另有至少 4 种时，会尝试预测每个字的笔形。只有验证通过才采用，加载失败仍可使用基础校准。点「对照字迹」查看独立自测和每轮结果，或暂停逐字预测。</p>
 <h3>怎样保留连笔？</h3>
 <p>在「学习我的字迹」里选「连笔」。输入 2 到 4 个汉字或公式字母，例如「因为」「所以」「dx」或「sin」。在手写板上自然书写，点「回放」看抬笔位置，也可以在照片中框选完整片段。照片只保留墨迹。</p>
 <p>同一行、同一公式层级内完全匹配时才整段复用。分子和分母、上下标、矩阵单元格彼此独立。换行或遇到陌生组合时，仍按单字处理。在「对照字迹」中可以补写、暂停或启用连笔。</p>
 <h3>怎样采集字迹？</h3>
 <p>在「书写设置」里点「学习我的字迹」。用深色笔在白纸上横向写几行，行间留白，拍正后上传。也可以直接在屏幕上写。请只使用自己的字迹或经授权的样本。</p>
 <p>用自然行距书写，核对识别结果后再提取字形。如果至少有两行、共 10 对有效的相邻汉字，可在「更多排版设置」点「采用我的字距」。变更随字号调整，也可以撤销。分格采集纸无法反映平常的字距。</p>
 <h3>哪些字来自我的样本？</h3>
 <p>核对通过的单字会直接复用。没写过的汉字由模型估算字形变化，再应用到相近的手写字体。公式里的数字和字母可以按验证结果调整，普通正文缺少的拉丁字母和数字沿用基础字体。点「对照字迹」可以逐字比较和补写常用字。小样本无法保证每个字都像本人。</p>
 <h3>用了哪些模型？</h3>
 <p>PP-OCRv5 Mobile 识别文字。InkTwin FlowNet 从样本中估计笔画的局部位移。采集至少 4 个汉字后，InkTwin Transfer 结合你的样本和新字的结构，预测笔形变化。可选的 Meta DINOv2 Base 负责比对字形结构，帮助选择基础字体和分配样本权重。首次开启需额外加载约 91 MB。</p>
 <h3>怎样比较增强效果？</h3>
 <p>选中至少 16 个不同汉字，可以在「未采集汉字」选择笔画增强。公开版使用从 Qwen3-VL-4B 微调模型蒸馏的轻量模型，直接在浏览器运行。本机增强版另需启动电脑上的 Qwen 服务。</p>
 <p>选中至少 20 个不同汉字并开启增强后，系统会先用 16 个字推断另外 4 至 12 个字，再比较分区墨迹误差。点「对照字迹」中的「查看逐字自测」，可对比原笔迹、标准和增强三列。可随时切换标准和增强，不用重新采集。自测只反映本次样本，复杂字请核对后再导出。</p>
 <p>有至少 32 个不同汉字时，可以选「个人校准」。浏览器会在蒸馏模型的基础上逐轮调整笔宽、倾斜、比例及重心，用留出的字选轮次，再用另一组字自测。点「对照字迹」展开每轮结果。</p>
 <p>墨迹误差比较各区域的墨量。笔形误差把浓淡影响减小，再比较笔画分布。两者都越低越好，均不能代替人工判断或保证每字正确。已采用新轮次时可以恢复调整前的模型。</p>
 <p>仅本机版另有「个人微调」，需要至少 32 个不同汉字。系统把归一化的参考字、训练字、验证字及参数交给同一台电脑上的 Qwen 服务，最多训练 6 轮，按验证结果保留或回退。另一组字只用于最终自测。可在「对照字迹」展开逐轮记录。个人权重在请求结束后丢弃，建档时保留推断所需的风格向量。</p>
 <h3>怎样检查难认的字？</h3>
 <p>选好个人字迹后，点「核对字形」→「开始核对」。识字模型会按两种大小读取文稿中未采集的汉字，列出需要看一眼的字。两次都读错，且另一种写法两次都相符时，才推荐替代写法。OCR 可能误读，请自己核对。点「补写」可直接写这个字并新建字迹。点「应用所选写法」只在当前文稿和当前字迹模式生效，不会替换原文字或保存进个人字迹。</p>
 <h3>图片和导出</h3>
 <p>点击「插入图片」添加线稿。文稿中的 [图1] 决定它的位置。点击缩略图可识别并手写图中文字、调整大小或还原彩色图。导出为 A4 图像型 PDF，或点导出按钮旁的菜单下载 PNG。</p>
 <h3>数据与使用范围</h3>
 <p>文稿、图片和样本在本机处理。刷新会清空当前文稿。勾选保存后，字形、连笔、分笔轨迹和风格参数保存在此浏览器，可在「管理字迹」中删除。请在离开前导出，勿用于冒签、伪造凭证或冒充他人。</p>
 <div class="hrow"><a href="https://github.com/cx20070104-ops/InkTwin" target="_blank" rel="noopener noreferrer">GitHub 项目</a> <a href="./licenses/index.txt" target="_blank" rel="noopener">模型与字体许可</a></div>`,
    true,
  )
  button('知道了', close, 'primary')
}
