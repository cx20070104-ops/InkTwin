import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { rename, rm } from 'node:fs/promises'
import { pipeline } from 'node:stream/promises'
import { setTimeout as delay } from 'node:timers/promises'

async function matches(file, sha256) {
  const hash = createHash('sha256')
  try {
    for await (const chunk of createReadStream(file)) hash.update(chunk)
  } catch (e) {
    if (e.code === 'ENOENT') return false
    throw e
  }
  return hash.digest('hex') === sha256
}

// Runs on Node, including hosted builders with no stand-alone curl binary.
// Stream into a private partial file, verify it, then publish atomically.
export async function fetchAsset(path, url, sha256, request = fetch) {
  if (await matches(path, sha256)) return false
  if (new URL(url).protocol !== 'https:') throw Error('Expected HTTPS for ' + path)
  const part = path + '.' + process.pid + '.part'
  console.log('Downloading', path)
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const response = await request(url, { signal: AbortSignal.timeout(240_000) })
      if (!response.ok || !response.body) {
        await response.body?.cancel()
        throw Error('HTTP ' + response.status)
      }
      await pipeline(response.body, createWriteStream(part))
    } catch (e) {
      await rm(part, { force: true })
      if (attempt === 3) throw Error('Download failed: ' + path + ' (' + e.message + ')')
      await delay(750 * 2 ** attempt)
      continue
    }
    try {
      if (!(await matches(part, sha256))) throw Error('Integrity check failed: ' + path)
      await rename(part, path)
      return true
    } finally {
      await rm(part, { force: true })
    }
  }
}
