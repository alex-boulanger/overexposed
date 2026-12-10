import { Icon } from './icons'
import type { Media } from './use-media'
import type { Playback } from './use-playback'
import { maxPreviewLength } from './use-render'

export type Range = { start: string; length: string }

export function Timeline({ media, range, setRange, playback, fps, playable }: {
  media?: Media
  range: Range
  setRange: (range: Range) => void
  playback: Playback
  fps?: number
  playable: boolean
}) {
  const duration = media?.duration ?? 0
  const start = Number(range.start) || 0
  const length = Number(range.length) || 0
  const percent = (seconds: number) => `${duration ? Math.min(100, Math.max(0, seconds / duration * 100)) : 0}%`
  const ticks = duration ? Array.from({ length: Math.floor(duration) + 1 }, (_, i) => i) : []
  const tickStep = duration > 30 ? 5 : duration > 12 ? 2 : 1
  const transport = playable && fps

  function placeRange(clientX: number, ruler: HTMLElement) {
    const box = ruler.getBoundingClientRect()
    const at = Math.max(0, Math.min(duration - 0.05, (clientX - box.left) / box.width * duration))
    setRange({ ...range, start: (Math.round(at * 20) / 20).toFixed(2) })
  }

  return <div className="timeline">
    <div className="transport">
      <button className="tool" aria-label="First frame" title="First frame" disabled={!transport} onClick={() => playback.seek(0)}><Icon name="first" /></button>
      <button className="tool" aria-label="Previous frame" title="Previous frame" disabled={!transport} onClick={() => playback.step(-1, fps!)}><Icon name="previous" /></button>
      <button className="tool" aria-label={playback.playing ? 'Pause' : 'Play'} title={playback.playing ? 'Pause' : 'Play'} aria-pressed={playback.playing}
        disabled={!transport} onClick={playback.toggle}><Icon name={playback.playing ? 'pause' : 'render'} /></button>
      <button className="tool" aria-label="Next frame" title="Next frame" disabled={!transport} onClick={() => playback.step(1, fps!)}><Icon name="next" /></button>
      <input className="playhead" type="range" aria-label="Preview position" min={0} max={playback.duration || 1} step={fps ? 1 / fps : 0.01}
        value={playback.time} disabled={!transport} onChange={event => playback.seek(Number(event.target.value))} />
    </div>
    <div className="range-row">
      <div className={`ruler${duration ? '' : ' is-empty'}`} role="slider" tabIndex={duration ? 0 : -1}
        aria-label="Preview start" aria-valuemin={0} aria-valuemax={duration} aria-valuenow={start} aria-valuetext={`${start.toFixed(2)} seconds`}
        onPointerDown={event => {
          if (!duration) return
          const ruler = event.currentTarget
          ruler.setPointerCapture(event.pointerId)
          placeRange(event.clientX, ruler)
        }}
        onPointerMove={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) placeRange(event.clientX, event.currentTarget) }}
        onKeyDown={event => {
          const delta = event.key === 'ArrowRight' ? 0.05 : event.key === 'ArrowLeft' ? -0.05 : 0
          if (!delta || !duration) return
          event.preventDefault()
          const next = Math.max(0, Math.min(duration - 0.05, start + delta * (event.shiftKey ? 20 : 1)))
          setRange({ ...range, start: next.toFixed(2) })
        }}>
        {ticks.filter(t => t % tickStep === 0).map(t => <span className="tick mono" key={t} style={{ left: percent(t) }}>{t}s</span>)}
        {duration > 0 && <span className="range-block" style={{ left: percent(start), width: `calc(${percent(start + length)} - ${percent(start)})` }} />}
        {duration > 0 && playable && <span className="range-playhead" style={{ left: percent(start + playback.time) }} />}
        {!duration && <span className="ruler-empty">Choose a clip to set a preview range</span>}
      </div>
      <label className="spin">Start
        <input aria-label="Preview start in seconds" type="number" min="0" max={media?.duration} step="0.05" value={range.start}
          onChange={e => setRange({ ...range, start: e.target.value })} /><span>s</span></label>
      <label className="spin">Length
        <input aria-label="Preview length in seconds" type="number" min="0.05" max={maxPreviewLength} step="0.05" value={range.length}
          onChange={e => setRange({ ...range, length: e.target.value })} /><span>s</span></label>
    </div>
  </div>
}
