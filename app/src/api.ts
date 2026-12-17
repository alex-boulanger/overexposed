// The worker's API (core/server.py). Same shapes as the Python side.

export const BASE: string = import.meta.env.VITE_WORKER ?? 'http://127.0.0.1:8765'  // VITE_WORKER: another worker, for tests

export type Param = {
  type: 'choice' | 'boolean' | 'integer' | 'number' | 'text'
  default: unknown
  min?: number
  max?: number
  choices?: unknown[]
  help: string
}
export type NodeDef = {
  key: string; pack: string; id: string; kind: 'frame' | 'clip'; version: number; look: boolean; doc: string
  params: Record<string, Param>
}
export type Step = { node: string; params: Record<string, unknown>; seed: number; on: boolean }
export type Recipe = { clip: string; steps: Step[]; seed: number; ratio: string; start: number; length: number | null }
export type Take = {
  id: string; recipe: Recipe; chain: string; why: string; parent: string | null
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  kept: boolean; created: number; seconds: number | null; error: string | null
  progress: { step?: number; of?: number; fraction?: number; label?: string; final?: boolean; peek?: number; peek_src?: boolean }
  final: string | null; final_status: string | null; video: string | null; peek: string | null
}
export type Source = { name: string; path: string; clips: string[] }
export type Job = { id: string; source: string; status: string; message: string; clips: string[]; name?: string }
export type State = {
  home: string; sources: Source[]; takes: Take[]; nodes: NodeDef[]
  presets: { key: string; about: string; chain: string[] }[]
  families: string[]; packs: Record<string, string | null>; jobs: Job[]
  running: string[] | string | null; queued: number; version?: string; cache_bytes: number; renders: number
}

export async function state(): Promise<State> {
  const r = await fetch(`${BASE}/api/state`)
  if (!r.ok) throw new Error(`worker: ${r.status}`)
  return r.json()
}

export async function act<T = unknown>(name: string, body: Record<string, unknown> = {}): Promise<T> {
  const r = await fetch(`${BASE}/api/${name}`, { method: 'POST', body: JSON.stringify(body) })
  const d = await r.json()
  if (!r.ok || d.error) throw new Error(d.error ?? `worker: ${r.status}`)
  return d.result as T
}

export const media = (path: string, bust?: unknown) =>
  `${BASE}/media?path=${encodeURIComponent(path)}${bust ? `&v=${encodeURIComponent(String(bust))}` : ''}`

/** The frame a running render is making right now (a jpg next to the take, refreshed twice a second). */
export const peek = (t: Take) => t.peek ? media(t.peek, t.progress.peek) : null

export const thumb = (path: string) => `${BASE}/thumb?path=${encodeURIComponent(path)}`

export const fileName = (p: string) => p.split('/').pop() ?? p
export const stem = (p: string) => fileName(p).replace(/\.[^.]+$/, '')
