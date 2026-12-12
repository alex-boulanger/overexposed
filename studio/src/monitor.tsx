import { useEffect, useRef, useState, type ReactNode } from 'react'
import sampleVideo from './assets/sample-take.mp4'
import samplePoster from './assets/sample-take.jpg'
import type { Playback } from './use-playback'
import type { Preview } from './use-render'

export const formatTime = (seconds: number) => {
  const whole = Math.max(0, seconds)
  const minutes = Math.floor(whole / 60)
  return `${String(minutes).padStart(2, '0')}:${(whole - minutes * 60).toFixed(3).padStart(6, '0')}`
}

export function Monitor({ shown, still, title, stale, playback, developing = false, empty, sample }: {
  shown?: Preview
  still: boolean
  title: string
  stale: boolean
  playback: Playback
  developing?: boolean
  empty: ReactNode
  sample?: { chooseClip: () => void; canChoose: boolean }
}) {
  // A result that has never been on screen arrives with a burn-in; switching back to an old one does not.
  const seen = useRef(new Set<string>())
  const [burn, setBurn] = useState<string>()
  useEffect(() => {
    if (!shown || seen.current.has(shown.url)) return
    seen.current.add(shown.url)
    setBurn(shown.url)
  }, [shown])
  if (sample && !shown) return <SampleTake {...sample} />

  return <div className="monitor">
    <div className={`monitor-screen${developing ? ' is-developing' : ''}`}>
      {shown ? (still
        ? <img key={shown.url} src={shown.url} alt={`${title} still`} />
        : <video key={shown.url} ref={playback.attach} src={shown.url} playsInline loop aria-label="Rendered preview"
          onClick={playback.toggle} />) :
        empty && <div className="monitor-empty">{empty}</div>}
      {developing && <div className={shown ? 'develop' : 'static'} aria-hidden />}
      {stale && !developing && <span className="monitor-flag">Changed since render</span>}
      {burn && burn === shown?.url && <div className="burn" key={burn} aria-hidden onAnimationEnd={() => setBurn(undefined)} />}
    </div>
  </div>
}

function SampleTake({ chooseClip, canChoose }: { chooseClip: () => void; canChoose: boolean }) {
  const video = useRef<HTMLVideoElement>(null)
  const [playing, setPlaying] = useState(false)
  const [unavailable, setUnavailable] = useState(false)
  return <div className="monitor has-sample">
    <div className="monitor-screen">
      {unavailable
        ? <img src={samplePoster} alt="Sample take from Overexposed Studio" />
        : <video ref={video} src={sampleVideo} poster={samplePoster} preload="none" muted playsInline loop
            aria-label="Sample take from Overexposed Studio" onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)} onError={() => setUnavailable(true)} />}
    </div>
    <div className="monitor-sample-controls">
      <span className="mono">Sample take</span>
      {!unavailable && <button className="push small" onClick={() => {
        const player = video.current
        if (player?.paused) void player.play().catch((error: DOMException) => {
          if (error.name !== 'AbortError') setUnavailable(true)
        })
        else player?.pause()
      }}>{playing ? 'Pause sample' : 'Play sample'}</button>}
      {canChoose && <button className="push small primary" onClick={chooseClip}>Choose clip…</button>}
    </div>
  </div>
}
