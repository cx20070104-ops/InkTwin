import * as ort from 'onnxruntime-web/wasm'
import { topClasses } from './proof.ts'
import type { Job } from './inference.ts'
ort.env.wasm.numThreads = 1
ort.env.wasm.proxy = false
ort.env.wasm.wasmPaths = new URL('./assets/', import.meta.url).href
ort.env.logLevel = 'error'
type Model = Exclude<Job, 'formula' | 'tiles'> | 'mfrenc' | 'mfrdec'
const sessions = new Map<Model, ort.InferenceSession>()
async function getSession(name: Model) {
  const hit = sessions.get(name)
  if (hit) return hit
  const names =
    name === 'flow'
      ? ['./flow.onnx']
      : Array.from(
          { length: name === 'dino' ? 6 : name.startsWith('mfr') ? 2 : 1 },
          (_, i) => './assets/' + name + '-' + i + '.bin',
        )
  const buffers = await Promise.all(
    names.map(async (file) => {
      const response = await fetch(file)
      if (!response.ok) throw Error('模型文件下载失败')
      return new Uint8Array(await response.arrayBuffer())
    }),
  )
  const bytes = new Uint8Array(buffers.reduce((n, b) => n + b.length, 0))
  let offset = 0
  for (const buffer of buffers) {
    bytes.set(buffer, offset)
    offset += buffer.length
  }
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  })
  sessions.set(name, session)
  return session
}
// Decode a single cropped formula entirely on the worker. No user data is sent.
async function formula(data: Float32Array, dims: number[]) {
  const encoder = await getSession('mfrenc')
  const decoder = await getSession('mfrdec')
  const hidden = (await encoder.run({ pixel_values: new ort.Tensor('float32', data, dims) }))
    .last_hidden_state
  const ids = [2]
  try {
    for (let step = 0; step < 196; step++) {
      const inputs = new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length])
      const { logits } = await decoder.run({ input_ids: inputs, encoder_hidden_states: hidden })
      const scores = logits.data as Float32Array
      const count = logits.dims.at(-1)!,
        start = scores.length - count
      let best = 0
      for (let i = 1; i < count; i++) if (scores[start + i] > scores[start + best]) best = i
      inputs.dispose()
      logits.dispose()
      if (best === 2) return Float32Array.from(ids.slice(1))
      if (best < 5) throw Error('识别出未知符号，请手动核对或重新框选。')
      ids.push(best)
    }
    throw Error('公式过长或识别不完整，请缩小选区，只选一条公式。')
  } finally {
    hidden.dispose()
  }
}
let chain = Promise.resolve()
self.onmessage = ({
  data: { id, name, data, dims },
}: MessageEvent<{ id: number; name: Job; data: Float32Array; dims: number[] }>) => {
  chain = chain.then(async () => {
    try {
      if (name === 'formula') {
        const output = await formula(data, dims)
        self.postMessage({ id, output }, { transfer: [output.buffer] })
        return
      }
      const session = await getSession(name === 'tiles' ? 'ocr' : name)
      const inputs = { [session.inputNames[0]]: new ort.Tensor('float32', data, dims) }
      const result = await session.run(inputs)
      const tensor = result[session.outputNames[0]]
      const raw = tensor.data as Float32Array
      const output = name === 'tiles' ? topClasses(raw, tensor.dims.at(-1)!) : raw
      if (name === 'tiles') tensor.dispose()
      self.postMessage({ id, output }, { transfer: [output.buffer] })
    } catch (e) {
      console.error(e)
      self.postMessage({
        id,
        error:
          name === 'formula' && e instanceof Error && /^(公式|识别出)/.test(e.message)
            ? e.message
            : '模型运行失败，请检查网络并使用较新的浏览器。',
      })
    }
  })
}
