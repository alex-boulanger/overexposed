import { useRef, useState, type ReactNode } from 'react'
import { Icon } from './icons'
import { formatTime } from './monitor'
import { fileName } from './project'
import type { Media } from './use-media'
import type { Playback } from './use-playback'
import { maxPreviewLength } from './use-render'

export type Range = { start: string; length: string }

/** Everything about the clip: which one, which part to preview, playing the result, and rendering it. */
export function SourceStrip({ clip, media, pickClip, canPick, pickHint, range, setRange, locked = false, playback, playable, fps, still, actions }: {
  clip?: string | null
  media?: Media
  pickClip: () => void
  canPick: boolean
  pickHint: string
  range: Range
  setRange: (range: Range) => void
  /** While a render runs, the clip and range it uses cannot change. */
  locked?: boolean
  playback: Playback
  playable: boolean
  fps?: number
  still: boolean
  actions: ReactNode
}) {
  const duration = media?.duration ?? 0
  const start = Number(range.start) || 0
  const length = Number(range.length) || 0
  const percent = (seconds: number) => `${duration ? Math.min(100, Math.max(0, seconds / duration * 100)) : 0}%`
  const ticks = duration ? Array.from({ length: Math.floor(duration) + 1 }, (_, i) => i) : []
  const tickStep = duration > 30 ? 5 : duration > 12 ? 2 : 1
  const transport = playable && fps
  const frame = transport ? Math.floor(playback.time * fps + 1e-6) : undefined
  const frames = transport && playback.duration ? Math.max(1, Math.round(playback.duration * fps)) : undefined

  // Drag the block to move the range, its edges to trim it, or the empty ruler to draw a new one.
  type Part = 'move' | 'start' | 'end' | 'draw'
  const drag = useRef<{ part: Part; at: number; start: number; length: number; moved: boolean }>(undefined)
  const [dragging, setDragging] = useState<Part>()
  const snap = (seconds: number) => Math.round(seconds * 20) / 20
  const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))
  const minLength = 0.05
  const maxLength = Math.min(maxPreviewLength, duration)
  const timeAt = (clientX: number, ruler: HTMLElement) => {
    const box = ruler.getBoundingClientRect()
    return clamp((clientX - box.left) / box.width * duration, 0, duration)
  }
  const commit = (nextStart: number, nextLength: number) =>
    setRange({ start: snap(nextStart).toFixed(2), length: snap(nextLength).toFixed(2) })

  function dragTo(at: number) {
    const origin = drag.current
    if (!origin) return
    const end = origin.start + origin.length
    if (origin.part === 'move') commit(clamp(origin.start + at - origin.at, 0, duration - origin.length), origin.length)
    else if (origin.part === 'start') {
      const next = clamp(at, Math.max(0, end - maxLength), end - minLength)
      commit(next, end - next)
    } else if (origin.part === 'end') commit(origin.start, clamp(at, origin.start + minLength, Math.min(duration, origin.start + maxLength)) - origin.start)
    else {
      // A click places the current range there; a drag draws a new one from the press point.
      if (!origin.moved && Math.abs(at - origin.at) < duration / 200) return
      origin.moved = true
      const from = Math.min(origin.at, at)
      const to = Math.min(Math.max(origin.at, at), from + maxLength)
      commit(from, Math.max(minLength, to - from))
    }
  }

  const label = `${start.toFixed(2)}–${(start + length).toFixed(2)} s`

  return <div className="source-strip">
    <div className={`source-input${locked ? ' is-locked' : ''}`} role="group" aria-label="Clip and preview range" aria-disabled={locked || undefined}
      inert={locked}>
      {clip
        ? <div className="strip-row">
          <button className="clip-chip" onClick={pickClip} disabled={!canPick} title={`${clip}\n${pickHint}`}>
            <Icon name="clip" /><span>{fileName(clip)}</span>
          </button>
          <span className="source-facts mono">{media
            ? `${media.width} × ${media.height}  ${Number(media.fps.toFixed(3))} fps  ${media.duration.toFixed(2)} s  ${media.has_audio ? 'audio' : 'no audio'}`
            : 'Reading clip…'}</span>
        </div>
        : <div className="strip-row">
          <button className="push primary" onClick={pickClip} disabled={!canPick} title={pickHint}>
            <Icon name="clip" /><span>Choose a clip…</span>
          </button>
          <span className="source-hint">Every render starts from a clip. {pickHint}</span>
        </div>}
      <div className="strip-row">
        <div className={`ruler${duration ? '' : ' is-empty'}${dragging ? ` is-${dragging}` : ''}`} role="slider" tabIndex={duration ? 0 : -1}
          aria-label="Preview range" aria-valuemin={0} aria-valuemax={duration} aria-valuenow={start}
          aria-valuetext={`${label}, ${length.toFixed(2)} seconds`}
          title={duration ? 'Drag the range to move it, its edges to trim it, or the ruler to draw a new one. Arrows move it; Option-arrows change its length.' : undefined}
          onPointerDown={event => {
            if (!duration || event.button !== 0) return
            const ruler = event.currentTarget
            const part = ((event.target as HTMLElement).dataset.part ?? 'draw') as Part
            const at = timeAt(event.clientX, ruler)
            ruler.setPointerCapture(event.pointerId)
            drag.current = { part, at, start, length, moved: false }
            setDragging(part)
            if (part === 'draw') commit(clamp(at, 0, duration - length), length)
          }}
          onPointerMove={event => { if (drag.current) dragTo(timeAt(event.clientX, event.currentTarget)) }}
          onPointerUp={() => { drag.current = undefined; setDragging(undefined) }}
          onPointerCancel={() => { drag.current = undefined; setDragging(undefined) }}
          onKeyDown={event => {
            const direction = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
            if (!direction || !duration) return
            event.preventDefault()
            const step = (event.shiftKey ? 1 : 0.05) * direction
            if (event.altKey) commit(start, clamp(length + step, minLength, Math.min(maxLength, duration - start)))
            else commit(clamp(start + step, 0, duration - length), length)
          }}>
          {ticks.filter(t => t % tickStep === 0).map(t => <span className="tick mono" key={t} style={{ left: percent(t) }}>{t}s</span>)}
          {duration > 0 && <span className="range-block" data-part="move" style={{ left: percent(start), width: `calc(${percent(start + length)} - ${percent(start)})` }}>
            <span className="range-edge is-start" data-part="start" />
            <span className="range-label mono">{label}</span>
            <span className="range-edge is-end" data-part="end" />
          </span>}
          {duration > 0 && playable && <span className="range-playhead" style={{ left: percent(start + playback.time) }} />}
        </div>
      </div>
    </div>

    <div className="player" role="group" aria-label="Player">
      <div className="strip-row">
        <div className="transport">
          <button className="tool" aria-label="First frame" title="First frame" disabled={!transport} onClick={() => playback.seek(0)}><Icon name="first" /></button>
          <button className="tool" aria-label="Previous frame" title="Previous frame" disabled={!transport} onClick={() => playback.step(-1, fps!)}><Icon name="previous" /></button>
          <button className="tool" aria-label={playback.playing ? 'Pause' : 'Play'} title={playback.playing ? 'Pause' : 'Play'} aria-pressed={playback.playing}
            disabled={!transport} onClick={playback.toggle}><Icon name={playback.playing ? 'pause' : 'render'} /></button>
          <button className="tool" aria-label="Next frame" title="Next frame" disabled={!transport} onClick={() => playback.step(1, fps!)}><Icon name="next" /></button>
        </div>
        <input className="playhead" type="range" aria-label="Preview position" min={0} max={playback.duration || 1} step={fps ? 1 / fps : 0.01}
          value={playback.time} disabled={!transport} onChange={event => playback.seek(Number(event.target.value))} />
      </div>
      <div className="strip-row">
        <div className="deck-readout mono" aria-label="Frame and source time">
          <span className={`deck-frame${frame === undefined ? ' is-empty' : ''}`}>{frame === undefined ? (still ? 'still' : '----') : String(frame).padStart(4, '0')}</span>
          <span className="deck-time">{frames ? `/ ${String(frames - 1).padStart(4, '0')}` : ''}<br />{frame !== undefined ? formatTime(start + playback.time) : ''}</span>
        </div>
        <div className="deck-actions">{actions}</div>
      </div>
    </div>
  </div>
}
