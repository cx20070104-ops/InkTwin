import { ctx, random, fontFamily, type Sheet } from './core.ts'

// An editable lesson note and original sample illustration. All art is rendered locally.
export const lesson = '植物的光合作用'
export const demoText = [
  lesson,
  '一、什么是光合作用？',
  '　　绿色植物利用光能，把二氧化碳和水转化为有机物，同时释放氧气。',
  '[图1]',
  '二、光合作用的条件',
  '　　光照提供能量，叶绿体是主要场所。叶绿素能吸收光能，尤其是红光和蓝紫光。',
  '三、光合作用的意义',
  '　　把光能转化为化学能，储存在有机物中。它也为其他生物提供食物和氧气。',
  '思考：夜晚没有光，植物还会呼吸吗？',
].join('\n')
export function drawing() {
  const g = ctx(1440, 620, true),
    rand = random(73)
  g.scale(2, 2)
  g.lineCap = 'round'
  g.lineJoin = 'round'
  const green = '#256346',
    navy = '#183665',
    orange = '#dc8219',
    teal = '#187960'
  function line(d: string, c = navy, w = 1.8, fill = '') {
    const path = new Path2D(d)
    if (fill) {
      g.fillStyle = fill
      g.fill(path)
    }
    g.strokeStyle = c
    g.lineWidth = w
    g.stroke(path)
    g.save()
    g.globalAlpha = 0.44
    g.lineWidth = w * 0.62
    g.translate(rand() * 1.9 - 1, rand() * 2 - 1)
    g.stroke(path)
    g.restore()
  }
  function arrow(d: string, x: number, y: number, dir: number, col = navy) {
    line(d, col, 1.7)
    g.save()
    g.translate(x, y)
    g.rotate(dir)
    line('M -11 -5 Q -5 -1 0 0 L -10 6', col)
    g.restore()
  }
  function label(t: string, x: number, y: number, c = navy, rot = 0) {
    g.save()
    g.translate(x, y)
    g.rotate(rot)
    g.fillStyle = c
    g.font = '24px ' + fontFamily('j2')
    for (const ch of t) {
      g.fillText(ch, 0, rand() * 1.6)
      g.translate(g.measureText(ch).width + 1, 0)
    }
    g.restore()
  }
  function leaf(x: number, y: number, scale: number, angle: number, flip = 1) {
    g.save()
    g.translate(x, y)
    g.rotate(angle)
    g.scale(scale, scale * flip)
    const d = 'M 0 0 C 21 -65 73 -72 139 -62 Q 156 -60 171 -69 Q 154 -46 141 -22 C 102 38 40 33 0 0 Z'
    line(d, green, 2.4, '#c2e6ac')
    g.save()
    g.clip(new Path2D(d))
    for (let i = -12; i < 190; i += 1.7 + rand() * 2) {
      g.globalAlpha = 0.1 + rand() * 0.38
      line(
        'M ' + i + ' 24 q ' + (rand() * 10 - 5) + ' -35 32 -100',
        rand() > 0.5 ? '#79bc56' : '#fbffd3',
        1 + rand() * 3,
      )
    }
    g.restore()
    line('M -8 6 Q 20 -9 71 -18 T 164 -64', green, 2.3)
    for (let i = 1; i <= 5; i++) {
      const a = 19 * i + 5,
        b = -4 - i * 3.8 - i * i * 0.38
      line('M ' + a + ' ' + b + ' q 4 -16 ' + (18 + rand() * 6) + ' ' + (-32 + rand() * 10), green, 1.3)
      line('M ' + a + ' ' + b + ' q 17 9 37 ' + (-1 - i * 1.6), green, 1.3)
    }
    g.restore()
  }
  // Sun and short pencil strokes.
  g.save()
  g.translate(136, 65)
  line('M -31 1 C -34 -39 27 -46 33 -5 C 38 37 -26 43 -31 1 Z', orange, 2, '#ffe297')
  for (let i = 0; i < 13; i++) {
    g.rotate((Math.PI * 2) / 13)
    line('M 41 0 l ' + (9 + rand() * 10) + ' ' + (rand() * 4 - 2), orange, 2.2)
  }
  g.restore()
  label('光能', 197, 44, orange, -0.045)
  arrow('M 186 75 Q 218 83 248 107', 248, 107, 0.74, orange)
  arrow('M 207 64 Q 251 75 272 104', 272, 104, 0.91, orange)
  // Soil, roots, stem and venation.
  line(
    'M 228 246 Q 266 239 289 242 T 373 240 T 493 246 L 470 276 Q 388 292 264 275 Z',
    '#fff',
    0.1,
    '#efdfc4',
  )
  line('M 207 245 Q 250 241 287 242 T 366 240 Q 403 242 436 241 T 509 246', '#705438', 2)
  for (let i = 0; i < 60; i++) {
    const x = 252 + rand() * 223
    line(
      'M ' + x + ' ' + (248 + rand() * 24) + ' l ' + (rand() * 6 + 1) + ' ' + (rand() * 3 - 1),
      '#b98854',
      1.4,
    )
  }
  line(
    'M 355 232 Q 355 270 335 291 M355 243 Q336 251 322 271 L303 279 M346 266 L365 289 M358 246 Q378 250 398 276 L417 280 M369 251 Q388 255 409 250 M356 240 Q316 241 301 258',
    '#835633',
    1.55,
  )
  line(
    'M 351 242 Q 365 184 348 118 Q340 76 368 44 L374 47 Q 345 89 358 124 Q 375 179 359 242Z',
    green,
    2,
    '#a2cf71',
  )
  leaf(352, 140, 0.88, Math.PI + 0.5, -1)
  leaf(359, 127, 1.06, -0.11)
  leaf(362, 200, 0.81, 0.18)
  leaf(356, 198, 0.66, Math.PI + 0.48, -1)
  leaf(361, 66, 0.32, Math.PI + 0.82, -1)
  label('二氧化碳', 61, 149, navy, -0.04)
  arrow('M 102 162 Q 161 184 215 150', 215, 150, -0.4)
  label('氧气', 572, 84, teal, -0.06)
  arrow('M 513 105 Q 561 128 606 102', 606, 102, -0.41, teal)
  label('有机物', 566, 201, navy, 0.03)
  arrow('M 559 186 Q 530 176 496 194', 496, 194, 2.79)
  label('水', 171, 277, '#2878b9', -0.05)
  arrow('M 207 267 Q 251 288 302 268', 302, 268, -0.35, '#2878b9')
  line('M 151 268 Q 153 263 157 254 Q 169 273 161 277 Q 150 280 151 268Z', '#2878b9', 1.3, '#b9dff0')
  return g.canvas
}
export const demo = (): Sheet => ({
  name: lesson,
  text: demoText,
  figures: [
    { id: 1, name: '光合作用示意图', image: drawing(), width: 95, mode: 'original', demo: true },
  ],
})
