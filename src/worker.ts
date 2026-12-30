import * as ort from 'onnxruntime-web/wasm'
import type { Job } from './inference.ts'
ort.env.wasm.numThreads = 1
ort.env.wasm.proxy = false
ort.env.wasm.wasmPaths = new URL('./assets/', import.meta.url).href
ort.env.logLevel = 'error'
const sessions = new Map<Job, ort.InferenceSession>()
async function getSession(name: Job) {
  const hit = sessions.get(name)
  if (hit) return hit
  const names =
    name === 'flow'
      ? ['./flow.onnx']
      : Array.from({ length: name === 'dino' ? 6 : 1 }, (_, i) => './assets/' + name + '-' + i + '.bin')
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
let chain = Promise.resolve()
self.onmessage = ({
  data: { id, name, data, dims },
}: MessageEvent<{ id: number; name: Job; data: Float32Array; dims: number[] }>) => {
  chain = chain.then(async () => {
    try {
      const session = await getSession(name)
      const inputs = { [session.inputNames[0]]: new ort.Tensor('float32', data, dims) }
      const result = await session.run(inputs)
      const output = result[session.outputNames[0]].data as Float32Array
      self.postMessage({ id, output }, { transfer: [output.buffer] })
    } catch (e) {
      console.error(e)
      self.postMessage({ id, error: '模型运行失败，请检查网络并使用较新的浏览器。' })
    }
  })
}
