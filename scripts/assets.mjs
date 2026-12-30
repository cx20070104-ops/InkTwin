import { mkdir, readFile, writeFile, rename, rm, stat } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import subset from 'subset-font'
import { parse } from 'yaml'
const cache = '.local/assets/'
const fonts = '.local/fonts/'
const source =
  'https://raw.githubusercontent.com/jasonhandwriting/JasonHandwriting/e488583c07077850aa4a2a6280baa20374cccde2/JasonHandwriting'
const ocr =
  'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/'
const mathOCR =
  'https://huggingface.co/breezedeus/pix2text-mfr/resolve/bea257edb2653f2ae413b084f2ac0e8299d08df0/'
const resources = [
  [
    cache + 'mfrenc.onnx',
    'https://huggingface.co/Brian314/pix2text-mfr-quantized/resolve/4b1c45ae364c5e97c644281b89c25987ee1bce8c/encoder_model.onnx',
    '5e5141ed5f6e05851b1a38b6df85fe17c1dcb779358729fa707f9ee36b7b9dd9',
  ],
  [
    cache + 'mfrdec.onnx',
    mathOCR + 'decoder_model.onnx',
    'fd0f92d7a012f3dae41e1ac79421aea0ea888b5a66cb3f9a004e424f82f3daed',
  ],
  [
    cache + 'mfr-tokens.json',
    mathOCR + 'tokenizer.json',
    '3e2ab757277d22639bec28c9d7972e352d3d1dba223051fa674002dc5ab64df3',
  ],
  [
    cache + 'det.onnx',
    'https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx',
    'a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d',
  ],
  [
    fonts + 'j2.ttf',
    source + '2.ttf',
    'b67dce349d32e92e4ee7befeb0339d04ca69551bb523e60cfb5ea8f5fbd5d669',
  ],
  [
    fonts + 'j8.ttf',
    source + '8.ttf',
    '1437de4a5fee29a5c6b43450df56e734af9cddb5b3a68d236cf5f42be178c93f',
  ],
  [
    fonts + 'yo.ttf',
    'https://github.com/lxgw/yozai-font/releases/download/v0.868/Yozai-Regular.ttf',
    '25071998a0fe6a72f54c235e714986d259633e5ff670b1a2b5e264387f3316ac',
  ],
  [
    fonts + 'xiao.ttf',
    'https://github.com/lxgw/kose-font/releases/download/v3.126/Xiaolai-Regular.ttf',
    'e2f68daf0e72777a8cf58bc83de1b98634b251e537ddbfca24b0ae50d1802da2',
  ],
  [
    cache + 'inference.yml',
    ocr + 'inference.yml',
    '5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e',
  ],
  [
    cache + 'inference.onnx',
    ocr + 'inference.onnx',
    'da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092',
  ],
  [
    cache + 'dino.onnx',
    'https://huggingface.co/Xenova/dinov2-base/resolve/d623d125a29e343851bcedff293fdc8b6bda292b/onnx/model_quantized.onnx',
    '1a1210212e3d8c2924d2ad985e46207bb407ac9a9763a240cacdeb94cd0bbf9c',
  ],
]
// Keep the complete Yozai fallback. Subset the large supplementary Xiaolai face.
const decoder = new TextDecoder('gb18030')
let common = Array.from({ length: 256 }, (_, i) => String.fromCharCode(i)).join('')
for (let a = 0xa1; a <= 0xf7; a++)
  for (let b = 0xa1; b <= 0xfe; b++) common += decoder.decode(new Uint8Array([a, b]))
export async function assets() {
  for (const dir of [fonts, cache, cache + 'ready']) await mkdir(dir, { recursive: true })
  const out = cache + 'ready/'
  for (const [path, url, hash] of resources) {
    const valid = async (p) =>
      createHash('sha256')
        .update(await readFile(p))
        .digest('hex') === hash
    if (!(await valid(path).catch(() => false))) {
      console.log('Downloading', path)
      execFileSync(
        'curl',
        [
          '-fLsS',
          '--retry',
          '4',
          '--retry-all-errors',
          '--max-time',
          '480',
          url,
          '-o',
          path + '.part',
        ],
        { stdio: 'inherit' },
      )
      if (!(await valid(path + '.part'))) throw Error('Integrity check failed: ' + path)
      await rename(path + '.part', path)
    }
    if (path.endsWith('.ttf')) {
      const file = out + path.split('/').pop().replace('.ttf', '.woff2')
      if (!(await stat(file).catch(() => false))) {
        console.log('Compressing', file)
        await writeFile(
          file + '.tmp',
          await subset(await readFile(path), file.endsWith('xiao.woff2') ? common : undefined, {
            targetFormat: 'woff2',
            keepAllGlyphs: !file.endsWith('xiao.woff2'),
          }),
        )
        await rename(file + '.tmp', file)
      }
    }
  }
  // Byte-level BPE is reversible without shipping a tokenizer runtime.
  const vocab = JSON.parse(await readFile(cache + 'mfr-tokens.json', 'utf8')).model.vocab
  const decoder = new Map()
  let special = 256
  for (let b = 0; b < 256; b++) {
    const direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174
    decoder.set(String.fromCodePoint(direct ? b : special++), b)
  }
  const pieces = []
  for (const [piece, id] of Object.entries(vocab)) {
    pieces[id] = Array.from(piece, (c) => {
      if (!decoder.has(c)) throw Error('Invalid formula token')
      return decoder.get(c)
    })
  }
  if (pieces.length !== 1200 || vocab['</s>'] !== 2) throw Error('Unexpected formula vocabulary')
  await writeFile(out + 'formula-tokens.json', JSON.stringify(pieces))
  const dict = parse(await readFile(cache + 'inference.yml', 'utf8')).PostProcess.character_dict
  if (dict.length !== 18383) throw Error('Unexpected dictionary length ' + dict.length)
  await writeFile(out + 'dict.json', JSON.stringify(['', ...dict, ' ']))
  for (const [source, id] of [
    ['inference', 'ocr'],
    ['det', 'det'],
    ['mfrenc', 'mfrenc'],
    ['mfrdec', 'mfrdec'],
    ['dino', 'dino'],
  ]) {
    const bytes = await readFile(cache + source + '.onnx'),
      size = 16 * 1024 * 1024
    for (let offset = 0; offset < bytes.length; offset += size) {
      await writeFile(
        out + id + '-' + offset / size + '.bin',
        bytes.subarray(offset, offset + size),
      )
    }
  }
  console.log('Verified', resources.length, 'upstream files')
}
if (process.argv[1]?.endsWith('assets.mjs')) await assets()
