import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Playback } from './use-playback'
import type { Preview } from './use-render'

export const formatTime = (seconds: number) => {
  const whole = Math.max(0, seconds)
  const minutes = Math.floor(whole / 60)
  return `${String(minutes).padStart(2, '0')}:${(whole - minutes * 60).toFixed(3).padStart(6, '0')}`
}

export function Monitor({ shown, still, title, stale, playback, developing = false, empty }: {
  shown?: Preview
  still: boolean
  title: string
  stale: boolean
  playback: Playback
  developing?: boolean
  empty: ReactNode
}) {
  // A result that has never been on screen arrives with a burn-in; switching back to an old one does not.
  const seen = useRef(new Set<string>())
  const [burn, setBurn] = useState<string>()
  useEffect(() => {
    if (!shown || seen.current.has(shown.url)) return
    seen.current.add(shown.url)
    setBurn(shown.url)
  }, [shown])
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
