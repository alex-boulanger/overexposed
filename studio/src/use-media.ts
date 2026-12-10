import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'

export type Media = { duration: number; fps: number; width: number; height: number; has_audio: boolean }

/** Probes the source clip whenever its path changes or `reprobe` is called. */
export function useMediaProbe(clip: string | null | undefined, enabled: boolean, handlers: {
  onStart: () => void
  onError: (problem: unknown) => void
}) {
  const [media, setMedia] = useState<Media>()
  const [revision, setRevision] = useState(0)
  const request = useRef(0)
  const started = useEffectEvent(handlers.onStart)
  const failed = useEffectEvent(handlers.onError)

  useEffect(() => {
    const current = ++request.current
    setMedia(undefined)
    started()
    if (!clip || !enabled) return
    void invoke<Media>('probe_media', { path: clip }).then(
      result => { if (request.current === current) setMedia(result) },
      problem => { if (request.current === current) failed(problem) },
    )
  }, [clip, enabled, revision])

  return { media, revision, reprobe: () => setRevision(n => n + 1) }
}
