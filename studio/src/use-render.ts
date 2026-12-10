import { useRef, useState } from 'react'
import { Channel, convertFileSrc, invoke } from '@tauri-apps/api/core'
import { save } from '@tauri-apps/plugin-dialog'
import { fileName, type Project } from './project'

export type Preview = { key: string; url: string }
export type PreviewMode = 'preview' | 'still'
export type Progress = { stage: string; fraction: number }
export type RenderMode = PreviewMode | 'export'
export const maxPreviewLength = 5

/** One render job at a time: range previews, node stills and exports. */
export function useRender(report: { error: (message: string) => void; notice: (message: string) => void }) {
  const [job, setJob] = useState<string>()
  const [progress, setProgress] = useState<Progress>()
  const [cancelling, setCancelling] = useState(false)
  const [preview, setPreview] = useState<Preview>()
  const [stills, setStills] = useState<Map<string, Preview>>(new Map())
  const busy = useRef(false)

  async function run(project: Project, key: string, mode: RenderMode, range: { start: number; length: number }, nodeId?: string) {
    if (busy.current) return
    busy.current = true
    try {
      const destination = mode === 'export' ? await save({
        filters: [{ name: 'MP4 video', extensions: ['mp4'] }], defaultPath: 'overexposed.mp4',
      }) : null
      if (mode === 'export' && !destination) return
      const id = crypto.randomUUID()
      const events = new Channel<Progress>()
      events.onmessage = setProgress
      setJob(id)
      setProgress({ stage: 'Starting render', fraction: 0 })
      report.error('')
      report.notice('')
      const result = await invoke<string>('render', {
        id, events,
        request: { project, mode, start: mode === 'export' ? 0 : range.start,
          duration: mode === 'export' ? 3 : range.length, destination, node_id: nodeId },
      })
      if (mode === 'preview') setPreview({ key, url: convertFileSrc(result) })
      else if (nodeId) setStills(previous => new Map(previous).set(nodeId, { key, url: convertFileSrc(result) }))
      else report.notice(`Exported ${fileName(result)}`)
    } catch (problem) { report.error(errorText(problem)) }
    finally {
      busy.current = false
      setJob(undefined)
      setProgress(undefined)
      setCancelling(false)
    }
  }

  async function cancel() {
    if (!job) return
    setCancelling(true)
    try { await invoke('cancel_render', { id: job }) }
    catch (problem) { report.error(errorText(problem)); setCancelling(false) }
  }

  return {
    job, progress, cancelling, preview, stills, run, cancel,
    isBusy: () => busy.current,
    clear() {
      setPreview(undefined)
      setStills(new Map())
    },
  }
}

export const errorText = (error: unknown) => error instanceof Error ? error.message : String(error)
