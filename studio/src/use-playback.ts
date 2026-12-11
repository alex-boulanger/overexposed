import { useEffect, useState } from 'react'

/** Shared transport for the monitor's video element, driven from the transport under the picture. */
export function usePlayback() {
  const [video, attach] = useState<HTMLVideoElement | null>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [size, setSize] = useState<{ width: number; height: number }>()

  useEffect(() => {
    setTime(0)
    setDuration(0)
    setPlaying(false)
    setSize(undefined)
    if (!video) return
    let frame = 0
    const sync = () => setTime(video.currentTime)
    const tick = () => { sync(); frame = requestAnimationFrame(tick) }
    const loaded = () => {
      setDuration(video.duration)
      setSize({ width: video.videoWidth, height: video.videoHeight })
      sync()
    }
    const play = () => { setPlaying(true); cancelAnimationFrame(frame); frame = requestAnimationFrame(tick) }
    const pause = () => { setPlaying(false); cancelAnimationFrame(frame); sync() }
    const events: [string, () => void][] = [
      ['loadedmetadata', loaded], ['play', play], ['pause', pause], ['ended', pause], ['seeked', sync],
    ]
    events.forEach(([name, handler]) => video.addEventListener(name, handler))
    if (video.readyState >= 1) loaded()
    return () => {
      cancelAnimationFrame(frame)
      events.forEach(([name, handler]) => video.removeEventListener(name, handler))
    }
  }, [video])

  const seek = (seconds: number) => {
    if (video) video.currentTime = Math.max(0, Math.min(seconds, duration || 0))
  }
  return {
    attach, time, duration, playing, size, ready: Boolean(video && duration),
    toggle: () => { if (video) void (video.paused ? video.play() : video.pause()) },
    seek,
    /** Moves by whole frames; lands mid-frame so decoders show the intended one. */
    step(frames: number, fps: number) {
      if (!video) return
      video.pause()
      const index = Math.round(video.currentTime * fps) + frames
      seek((Math.max(0, index) + 0.5) / fps)
    },
  }
}

export type Playback = ReturnType<typeof usePlayback>
