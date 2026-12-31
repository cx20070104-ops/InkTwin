import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { fetchAsset } from '../scripts/download.mjs'

test('Downloads stream into a verified cache without relying on curl', async (t) => {
  await mkdir('.local/qa', { recursive: true })
  const dir = await mkdtemp('.local/qa/download-')
  t.after(() => rm(dir, { recursive: true, force: true }))
  const file = join(dir, 'sample.bin')
  const url = 'https://assets.example/ink.bin'
  const bytes = Buffer.from([2, 128, 24, 0, 1, 254])
  const sha = createHash('sha256').update(bytes).digest('hex')
  let count = 0
  const asset = async () => {
    count++
    return new Response(bytes)
  }
  const visible = async () => (await readdir(dir)).filter((p) => !p.startsWith('._'))
  await assert.rejects(fetchAsset(file, 'http://assets.example/ink.bin', sha, asset), /HTTPS/)
  await assert.rejects(fetchAsset(file, url, sha, async () => new Response('broken')), /Integrity/)
  assert.deepEqual(await visible(), [])
  assert.equal(await fetchAsset(file, url, sha, asset), true)
  assert.deepEqual(await readFile(file), bytes)
  assert.equal(await fetchAsset(file, url, sha, asset), false)
  assert.equal(count, 1)
  await writeFile(file, 'stale cache')
  await assert.rejects(fetchAsset(file, url, sha, async () => new Response('wrong')), /Integrity/)
  assert.equal(await readFile(file, 'utf8'), 'stale cache')
  assert.equal(await fetchAsset(file, url, sha, asset), true)
  assert.equal(count, 2)
  assert.deepEqual(await readFile(file), bytes)
  assert.deepEqual(await visible(), ['sample.bin'])
})
