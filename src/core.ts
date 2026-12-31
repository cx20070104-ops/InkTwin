import type { Fallback, ReviewPlan } from './proof.ts'
import type { JoinSample, Strokes } from './joins.ts'
export const bases = {
  j2: '清松手写 2',
  yo: '悠哉体',
  j8: '清松手写 8',
  xiao: '小濑字体',
}
export type Base = keyof typeof bases
export type TuneReport = {
  train: number
  validation: number
  selected: number
  steps: number
  baseline: { density: number; shape?: number; score?: number }
  history: {
    round: number
    density: number
    score: number
    shape?: number
    accepted: boolean
    reason?: 'density' | 'shape' | 'chamfer' | 'ssim' | 'no-gain' | null
  }[]
}
export type ComparisonGlyph = {
  char: string
  before: string
  after: string
  transfer: number
  refined: number
  initial?: { image: string; error: number }
}
export type InkStyle = {
  base: Base
  handSpacing?: import('./hand-spacing.ts').HandSpacing
  joins?: JoinSample[]
  joinsDisabled?: boolean
  traces?: Record<string, (Strokes | null)[]>
  printChoices?: Record<string, Fallback>
  math?: {
    params: number[]
    learned?: Record<string, number[]>
    predictionPaused?: boolean
    predictionUnavailable?: boolean
    modelCheck?: { train: number; valid: number; before: number; after: number; accepted: boolean }
    disabled?: boolean
    tuning: TuneReport
    audit: { char: string; before: number; after: number; initial: string; prediction: string }[]
  }
  code?: number[]
  refinement?: {
    engine: 'student' | 'native' | 'personal' | 'calibrated'
    vector: number[]
    disabled?: boolean
    tuning?: TuneReport
    params?: number[]
    initial?: number[]
    useInitial?: boolean
  }
  check?: {
    count: number
    improved: number
    transfer: number
    refined: number
    glyphs?: ComparisonGlyph[]
    initial?: number
    shape?: { transfer: number; refined: number; initial?: number }
  }
  field: number[]
  adapter: number[][]
  weight: number
  variants: Record<string, HTMLCanvasElement[]>
  name: string
  mode: 'quick' | 'deep'
  date: number
  id: string
}
export type Settings = {
  paper: 'plain' | 'rule' | 'grid' | 'dot'
  color: string
  size: number
  spacing: number
  rhythm: number
  margin: number
  natural: number
  seed: number
  base: Base
  style?: InkStyle
  direction: 'left' | 'center'
}
export const defaults: Settings = {
  paper: 'rule',
  color: '#193c84',
  size: 34,
  spacing: 1,
  rhythm: 1.75,
  margin: 78,
  natural: 46,
  seed: 23,
  base: 'j2',
  direction: 'left',
}
export type DiagramText = Box & { text: string; enabled: boolean }
export type Figure = {
  labels?: DiagramText[]
  id: number
  name: string
  image: HTMLCanvasElement
  width: number
  mode: 'sketch' | 'original'
  demo?: boolean
}
export type Sheet = {
  name: string
  text: string
  figures: Figure[]
  sourcePDF?: File
  review?: ReviewPlan
}
export type Box = { x: number; y: number; w: number; h: number }
export type Progress = (label: string) => void
export const limit = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
export const mean = (ns: number[]) => ns.reduce((a, b) => a + b, 0) / Math.max(1, ns.length)
export const median = (ns: number[]) =>
  ns.length ? ns.slice().sort((a, b) => a - b)[Math.floor(ns.length / 2)] : 0
export const han = (s: string) => /\p{Script=Han}/u.test(s)
export const chars = (s: string) => Array.from(s.replace(/\s/gu, ''))
export const wordCount = (s: string) => chars(s.replace(/\[图\d+\]|^#{1,3} |[*]{2}/gm, '')).length
export const basename = (s: string) => s.replace(/\.[^.]+$/, '').slice(0, 80)
export function random(seed: number) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
}
export const tick = () => new Promise<void>((ok) => setTimeout(ok, 0))
export function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}
export const elm = <T extends HTMLElement = HTMLElement>(
  selector: string,
  scope: ParentNode = document,
) => scope.querySelector<T>(selector)!
export const all = <T extends HTMLElement = HTMLElement>(
  selector: string,
  scope: ParentNode = document,
) => [...scope.querySelectorAll<T>(selector)]
export function ctx(w: number, h: number, white = false) {
  const c = document.createElement('canvas')
  c.width = Math.max(1, Math.round(w))
  c.height = Math.max(1, Math.round(h))
  const context = c.getContext('2d', { willReadFrequently: true })
  if (!context) throw Error('浏览器无法创建画布，请关闭其他标签页后重试。')
  if (white) {
    context.fillStyle = 'white'
    context.fillRect(0, 0, c.width, c.height)
  }
  return context
}
export function crop(src: HTMLCanvasElement, { x, y, w, h }: Box, scale = 1) {
  const g = ctx(w * scale, h * scale)
  g.drawImage(src, x, y, w, h, 0, 0, g.canvas.width, g.canvas.height)
  return g.canvas
}
export async function decode(file: Blob, max = 2200) {
  const bitmap = await createImageBitmap(file).catch(() => {
    throw Error('无法读取这张图片，请使用 PNG、JPG 或 WebP。')
  })
  const k = Math.min(1, max / Math.max(bitmap.width, bitmap.height))
  const g = ctx(bitmap.width * k, bitmap.height * k, true)
  g.drawImage(bitmap, 0, 0, g.canvas.width, g.canvas.height)
  bitmap.close()
  return g.canvas
}
export function canvasBlob(c: HTMLCanvasElement, mime = 'image/png', quality?: number) {
  return new Promise<Blob>((ok, fail) =>
    c.toBlob((b) => (b ? ok(b) : fail(Error('图像编码失败'))), mime, quality),
  )
}
export function download(data: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(data)
  a.download = name.replace(/[/\\?%*:|"<>]/g, '-')
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 60000)
}
let starters = true
export function useCompleteFonts() {
  starters = false
}
export const fontFamily = (base: Base) =>
  starters && base === 'j2' ? 'Intro,Extra,serif' : '"' + base + '", "yo", "KaiTi", "STKaiti", serif'
export async function loadBase(base: Base) {
  useCompleteFonts()
  if ((await document.fonts.load('48px "' + base + '"', '写')).length === 0)
    throw Error('手写字体加载失败，请检查网络后重试。')
}
export const pageWidth = 1120,
  pageHeight = 1584
export const MAX_CHARS = 40000
export const MAX_FIGURES = 20
export const fileBudget = (file: Blob) => {
  if (file.size > 32 * 1024 * 1024) throw Error('单个文件不能超过 32 MB。')
}
