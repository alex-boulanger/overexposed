import { useState, type ReactNode } from 'react'
import type { Playback } from './use-playback'
import type { Preview } from './use-render'

export const formatTime = (seconds: number) => {
  const whole = Math.max(0, seconds)
  const minutes = Math.floor(whole / 60)
  return `${String(minutes).padStart(2, '0')}:${(whole - minutes * 60).toFixed(3).padStart(6, '0')}`
}

export function Monitor({ shown, still, title, stale, playback, fps, start, empty }: {
  shown?: Preview
  still: boolean
  title: string
  stale: boolean
  playback: Playback
  fps?: number
  start: number
  empty: ReactNode
}) {
  const [stillSize, setStillSize] = useState<{ url: string; width: number; height: number }>()
  const size = still ? (stillSize?.url === shown?.url ? stillSize : undefined) : playback.size
  const frame = fps && !still ? Math.floor(playback.time * fps + 1e-6) : undefined
  const frames = fps && playback.duration ? Math.max(1, Math.round(playback.duration * fps)) : undefined
  return <div className="monitor">
    <div className="monitor-label">
      <span>{title}</span>
      {stale && <span className="flag-warn">Changed since render</span>}
    </div>
    <div className="monitor-screen">
      {shown ? (still
        ? <img key={shown.url} src={shown.url} alt={`${title} still`}
          onLoad={event => setStillSize({ url: shown.url, width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })} />
        : <video key={shown.url} ref={playback.attach} src={shown.url} playsInline loop aria-label="Rendered preview"
          onClick={playback.toggle} />) :
        <div className="monitor-empty">{empty}</div>}
    </div>
    <div className="monitor-readout">
      <div className="readout-frame" aria-label="Frame">
        <span className="display">{frame === undefined ? '----' : String(frame).padStart(4, '0')}</span>
        <small className="mono">{frames ? `/ ${String(frames - 1).padStart(4, '0')}` : still ? 'Still' : ''}</small>
      </div>
      <dl className="readout-table mono">
        <div><dt>Source time</dt><dd>{shown && !still ? formatTime(start + playback.time) : '—'}</dd></div>
        <div><dt>Frame size</dt><dd>{size ? `${size.width} × ${size.height}` : '—'}</dd></div>
        <div><dt>Rate</dt><dd>{fps ? `${Number(fps.toFixed(3))} fps` : '—'}</dd></div>
        <div><dt>State</dt><dd>{!shown ? 'Empty' : still ? 'Still' : playback.playing ? 'Playing' : 'Paused'}</dd></div>
      </dl>
    </div>
  </div>
}
