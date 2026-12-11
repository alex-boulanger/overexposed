import { useEffect, useState, type ReactNode } from 'react'
import type { Kind } from './project'
// Fugue Icons by Yusuke Kamiyamane (CC BY 3.0). Imported one by one so only these ship in the bundle.
import cameraPng from './assets/icons/camera.png'
import controlPng from './assets/icons/control.png'
import controlPausePng from './assets/icons/control-pause.png'
import controlSkipBackPng from './assets/icons/control-skip-180.png'
import controlStepBackPng from './assets/icons/control-stop-180.png'
import controlStepPng from './assets/icons/control-stop.png'
import controlStopPng from './assets/icons/control-stop-square.png'
import diskPng from './assets/icons/disk.png'
import documentPlusPng from './assets/icons/document--plus.png'
import filmArrowPng from './assets/icons/film--arrow.png'
import folderOpenPng from './assets/icons/folder-open.png'
import undoPng from './assets/icons/arrow-curve-180-left.png'
import redoPng from './assets/icons/arrow-curve.png'
import routePng from './assets/icons/arrow-switch.png'
import fitPng from './assets/icons/magnifier-zoom-fit.png'
import wandPng from './assets/icons/wand-magic.png'
import filmPng from './assets/icons/film.png'
import nodeInsertPng from './assets/icons/node-insert.png'
import progressGif from './assets/icons/animated/ui-progress-bar-indeterminate.gif'
import progressPng from './assets/icons/ui-progress-bar.png'

/** 16×16 pixel pictograms drawn on the grid; ink is currentColor. */
/** Icons are drawn on a 16 px grid and shown at their own size. */
export const iconSize = 16

function Glyph({ children, size = iconSize, label }: { children: ReactNode; size?: number; label?: string }) {
  return <svg className="glyph" width={size} height={size} viewBox="0 0 16 16" shapeRendering="crispEdges"
    role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}>{children}</svg>
}

const ink = 'currentColor'
const pink = 'var(--signal-pink)'
const cyan = 'var(--cyan-ink)'
const paper = 'var(--paper)'
type Box = [number, number, number, number, string?]
const boxes = (list: Box[]) => list.map(([x, y, w, h, fill = ink], i) => <rect key={i} x={x} y={y} width={w} height={h} fill={fill} />)
const frame = (x: number, y: number, w: number, h: number, fill = ink): Box[] =>
  [[x, y, w, 1, fill], [x, y + h - 1, w, 1, fill], [x, y, 1, h, fill], [x + w - 1, y, 1, h, fill]]

const nodeGlyphs: Record<Kind, ReactNode> = {
  // Film strip with sprocket holes.
  source: boxes([[1, 3, 14, 10], [3, 5, 4, 6, paper], [9, 5, 4, 6, paper],
    [2, 4, 1, 1, paper], [2, 11, 1, 1, paper], [13, 4, 1, 1, paper], [13, 11, 1, 1, paper]]),
  // Vector field: a 3×3 grid of arrow ticks.
  motion: boxes([
    [1, 2, 3, 1, cyan], [4, 1, 1, 3, cyan], [7, 2, 4, 1, cyan], [11, 1, 1, 3, cyan], [12, 3, 1, 1, cyan],
    [1, 8, 4, 1, cyan], [5, 7, 1, 3, cyan], [8, 6, 1, 1, cyan], [9, 7, 1, 1, cyan], [10, 8, 1, 1, cyan], [10, 6, 1, 3, cyan],
    [2, 13, 3, 1, cyan], [5, 12, 1, 3, cyan], [9, 12, 4, 1, cyan], [13, 11, 1, 3, cyan],
  ]),
  // Timing plan: a baseline with planned drops.
  glitch_events: boxes([[1, 14, 14, 1], [2, 10, 1, 4], [4, 12, 1, 2], [6, 4, 2, 10, pink], [9, 11, 1, 3], [11, 6, 2, 8, pink], [14, 12, 1, 2]]),
  // Viewfinder brackets over a histogram.
  hud: boxes([[1, 1, 4, 1], [1, 1, 1, 4], [11, 1, 4, 1], [14, 1, 1, 4], [1, 11, 1, 4], [1, 14, 4, 1], [14, 11, 1, 4], [11, 14, 4, 1],
    [4, 9, 1, 3, cyan], [6, 6, 1, 6, cyan], [8, 4, 1, 8, cyan], [10, 7, 1, 5, cyan], [12, 10, 1, 2, cyan]]),
  // Compression blocks with two smeared out of place.
  datamosh: boxes([[1, 1, 4, 4], [6, 1, 4, 4], [11, 1, 4, 4], [1, 6, 4, 4], [8, 6, 7, 4, pink], [3, 11, 4, 4, pink], [11, 11, 4, 4]]),
  // Separated colour planes.
  chroma: boxes([...frame(1, 3, 9, 9, cyan), ...frame(6, 4, 9, 9, pink), ...frame(3, 2, 9, 9)]),
  // The same frame losing detail on each pass.
  genloss: boxes([...frame(1, 1, 8, 8), [3, 3, 1, 1], [5, 3, 2, 2], [3, 6, 1, 1], ...frame(5, 5, 10, 10), [7, 7, 3, 3], [11, 7, 2, 3], [7, 11, 6, 2]]),
  // A frame feeding into itself.
  feedback: boxes([...frame(1, 1, 14, 14), ...frame(4, 4, 9, 9), ...frame(7, 7, 4, 4), [8, 8, 2, 2, pink]]),
  // A form leaving an exposed trail.
  wake: boxes([[10, 5, 5, 6], [7, 6, 2, 4, 'var(--gray-dark)'], [4, 7, 2, 2, 'var(--gray-dark)'], [1, 7, 2, 2, 'var(--gray-mid)']]),
  // Two branches overlapping.
  mix: boxes([...frame(1, 2, 9, 9), ...frame(6, 5, 9, 9), [6, 5, 4, 6, cyan]]),
  // Overlay layer above a picture.
  composite: boxes([[1, 6, 11, 9], ...frame(4, 1, 11, 9, cyan), [6, 3, 2, 2, cyan], [10, 6, 3, 1, cyan]]),
  // Bit-crushed waveform.
  audio_glitch: boxes([[1, 7, 2, 2], [3, 4, 2, 8], [5, 6, 2, 4], [7, 2, 2, 12, pink], [9, 5, 2, 6], [11, 7, 2, 2], [13, 6, 2, 4]]),
  // Disk with a written label.
  export: boxes([[1, 1, 14, 14], [4, 1, 7, 5, paper], [8, 2, 2, 3], [3, 9, 10, 6, paper], [4, 11, 8, 1], [4, 13, 6, 1]]),
}

const dark = 'var(--gray-dark)'
const mid = 'var(--gray-mid)'
const turn = (angle: number, glyph: ReactNode) => <g transform={`rotate(${angle} 8 8)`}>{glyph}</g>

/** Extra frames shown while the worker runs the node: each one acts out what the node does. */
const runningFrames: Record<Kind, ReactNode[]> = {
  source: [boxes([[1, 3, 14, 10], [3, 5, 4, 6, paper], [9, 5, 4, 6, paper],
    [2, 6, 1, 1, paper], [2, 9, 1, 1, paper], [13, 6, 1, 1, paper], [13, 9, 1, 1, paper]])],
  motion: [turn(90, nodeGlyphs.motion), turn(180, nodeGlyphs.motion), turn(270, nodeGlyphs.motion)],
  glitch_events: [
    boxes([[1, 14, 14, 1], [2, 6, 2, 8, pink], [5, 12, 1, 2], [7, 10, 1, 4], [9, 3, 2, 11, pink], [13, 11, 1, 3]]),
    boxes([[1, 14, 14, 1], [3, 11, 1, 3], [5, 5, 2, 9, pink], [8, 12, 1, 2], [10, 9, 1, 5], [12, 2, 2, 12, pink]]),
  ],
  hud: [boxes([[1, 1, 4, 1], [1, 1, 1, 4], [11, 1, 4, 1], [14, 1, 1, 4], [1, 11, 1, 4], [1, 14, 4, 1], [14, 11, 1, 4], [11, 14, 4, 1],
    [4, 6, 1, 6, cyan], [6, 9, 1, 3, cyan], [8, 5, 1, 7, cyan], [10, 3, 1, 9, cyan], [12, 8, 1, 4, cyan]])],
  datamosh: [
    boxes([[1, 1, 4, 4], [6, 1, 4, 4, pink], [11, 1, 4, 4], [3, 6, 7, 4, pink], [11, 6, 4, 4], [1, 11, 4, 4], [8, 11, 4, 4, pink]]),
    boxes([[1, 1, 4, 4, pink], [6, 1, 4, 4], [9, 2, 6, 4, pink], [1, 6, 4, 4], [6, 6, 4, 4], [11, 11, 4, 4, pink], [1, 11, 4, 4]]),
  ],
  chroma: [
    boxes([...frame(2, 2, 9, 9, cyan), ...frame(5, 5, 9, 9, pink), ...frame(3, 3, 9, 9)]),
    boxes([...frame(3, 3, 9, 9, cyan), ...frame(4, 4, 9, 9, pink), ...frame(3, 3, 9, 9)]),
  ],
  genloss: [boxes([...frame(1, 1, 8, 8), [3, 3, 4, 4], ...frame(5, 5, 10, 10), [7, 7, 6, 6]])],
  feedback: [
    boxes([...frame(1, 1, 14, 14), ...frame(3, 3, 10, 10), ...frame(5, 5, 6, 6), [7, 7, 2, 2, pink]]),
    boxes([...frame(1, 1, 14, 14), ...frame(2, 2, 12, 12), ...frame(4, 4, 8, 8), ...frame(6, 6, 4, 4, pink)]),
  ],
  wake: [
    boxes([[7, 5, 5, 6], [4, 6, 2, 4, dark], [1, 7, 2, 2, mid]]),
    boxes([[4, 5, 5, 6], [1, 6, 2, 4, dark], [12, 7, 2, 2, mid]]),
  ],
  mix: [boxes([...frame(1, 2, 9, 9), ...frame(6, 5, 9, 9), [6, 5, 4, 6, pink]])],
  composite: [boxes([[1, 6, 11, 9], ...frame(4, 2, 11, 9, cyan), [6, 4, 2, 2, cyan], [10, 7, 3, 1, cyan]])],
  audio_glitch: [
    boxes([[1, 5, 2, 6], [3, 7, 2, 2], [5, 3, 2, 10, pink], [7, 6, 2, 4], [9, 2, 2, 12], [11, 5, 2, 6, pink], [13, 7, 2, 2]]),
    boxes([[1, 6, 2, 4], [3, 2, 2, 12, pink], [5, 7, 2, 2], [7, 4, 2, 8], [9, 6, 2, 4], [11, 3, 2, 10], [13, 5, 2, 6, pink]]),
  ],
  export: [
    boxes([[1, 1, 14, 14], [4, 1, 7, 5, paper], [8, 2, 2, 3], [3, 9, 10, 6, paper], [4, 11, 3, 1]]),
    boxes([[1, 1, 14, 14], [4, 1, 7, 5, paper], [8, 2, 2, 3], [3, 9, 10, 6, paper], [4, 11, 8, 1], [4, 13, 2, 1]]),
  ],
}
const frameMs = 160
const reducedMotion = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

export function NodeGlyph({ kind, size, running = false }: { kind: Kind; size?: number; running?: boolean }) {
  const frames = [nodeGlyphs[kind], ...runningFrames[kind]]
  const [index, setIndex] = useState(0)
  useEffect(() => {
    setIndex(0)
    if (!running || reducedMotion()) return
    const timer = setInterval(() => setIndex(current => (current + 1) % frames.length), frameMs)
    return () => clearInterval(timer)
  }, [running, frames.length])
  return <Glyph size={size}>{frames[running ? index : 0]}</Glyph>
}

const uiGlyphs = {
  new: boxes([...frame(3, 1, 9, 14), [9, 1, 3, 3, paper], [9, 1, 1, 4], [9, 4, 4, 1], [12, 4, 1, 1]]),
  open: boxes([[1, 4, 6, 1], [1, 4, 1, 10], [1, 13, 12, 1], [6, 5, 8, 1], [3, 7, 12, 1], [3, 7, 1, 6], [14, 7, 1, 1], [12, 8, 1, 5]]),
  save: boxes([[2, 2, 12, 12], [4, 2, 7, 4, paper], [8, 3, 2, 2], [4, 9, 8, 5, paper]]),
  export: boxes([...frame(1, 5, 10, 10), [8, 1, 7, 1], [14, 1, 1, 7], [12, 3, 1, 1], [11, 4, 1, 1], [10, 5, 1, 1], [9, 6, 1, 1], [8, 7, 1, 1], [7, 8, 1, 1]]),
  random: boxes([...frame(1, 1, 14, 14), [4, 4, 2, 2], [10, 4, 2, 2], [7, 7, 2, 2, pink], [4, 10, 2, 2], [10, 10, 2, 2]]),
  redo: boxes([[10, 2, 1, 1], [11, 3, 1, 1], [12, 4, 1, 1], [13, 5, 1, 1], [12, 6, 1, 1], [11, 7, 1, 1], [10, 8, 1, 1], [4, 5, 9, 1], [3, 6, 1, 1], [2, 7, 1, 5], [3, 12, 1, 1], [4, 13, 6, 1]]),
  undo: boxes([[5, 2, 1, 1], [4, 3, 1, 1], [3, 4, 1, 1], [2, 5, 1, 1], [3, 6, 1, 1], [4, 7, 1, 1], [5, 8, 1, 1], [3, 5, 9, 1], [12, 6, 1, 1], [13, 7, 1, 5], [12, 12, 1, 1], [6, 13, 6, 1]]),
  render: boxes([[4, 2, 2, 12], [6, 3, 2, 10], [8, 4, 2, 8], [10, 6, 2, 4], [12, 7, 1, 2]]),
  still: boxes([[1, 4, 14, 10], [5, 2, 6, 2], [5, 6, 6, 6, paper], [7, 8, 2, 2], [12, 5, 2, 1, paper]]),
  stop: boxes([[3, 3, 10, 10]]),
  fit: boxes([[1, 1, 4, 1], [1, 1, 1, 4], [11, 1, 4, 1], [14, 1, 1, 4], [1, 11, 1, 4], [1, 14, 4, 1], [14, 11, 1, 4], [11, 14, 4, 1], ...frame(5, 5, 6, 6)]),
  route: boxes([[1, 3, 5, 1], [5, 3, 1, 10], [5, 12, 9, 1], [8, 7, 7, 1], [10, 5, 1, 2], [10, 8, 1, 2], [13, 10, 1, 2], [13, 13, 1, 2]]),
  first: boxes([[3, 3, 2, 10], [11, 3, 1, 10], [10, 4, 1, 8], [9, 5, 1, 6], [8, 6, 1, 4], [7, 7, 1, 2]]),
  previous: boxes([[3, 3, 2, 10], [12, 3, 1, 10], [11, 4, 1, 8], [10, 5, 1, 6], [9, 6, 1, 4], [8, 7, 1, 2], [6, 7, 2, 2]]),
  next: boxes([[11, 3, 2, 10], [3, 3, 1, 10], [4, 4, 1, 8], [5, 5, 1, 6], [6, 6, 1, 4], [7, 7, 1, 2], [8, 7, 2, 2]]),
  pause: boxes([[4, 3, 3, 10], [9, 3, 3, 10]]),
  clip: boxes([[1, 3, 14, 10], [3, 5, 4, 6, paper], [9, 5, 4, 6, paper]]),
  add: boxes([[7, 2, 2, 12], [2, 7, 12, 2]]),
  collapse: boxes([[4, 7, 8, 2]]),
  expand: boxes([[4, 7, 8, 2], [7, 4, 2, 8]]),
}
const bitmaps = {
  clip: filmPng, add: nodeInsertPng,
  new: documentPlusPng, open: folderOpenPng, save: diskPng, export: filmArrowPng,
  random: wandPng, undo: undoPng, redo: redoPng, route: routePng, fit: fitPng,
  render: controlPng, still: cameraPng, stop: controlStopPng, pause: controlPausePng,
  first: controlSkipBackPng, previous: controlStepBackPng, next: controlStepPng,
} satisfies Partial<Record<keyof typeof uiGlyphs, string>>
export type UiGlyph = keyof typeof uiGlyphs

/** Bitmap where the icon library has one, otherwise the pixel pictogram. */
export function Icon({ name, label }: { name: UiGlyph; label?: string }) {
  const bitmap = (bitmaps as Partial<Record<UiGlyph, string>>)[name]
  if (bitmap) return <img className="bitmap" src={bitmap} width={iconSize} height={iconSize} alt={label ?? ''} draggable={false} />
  return <Glyph label={label}>{uiGlyphs[name]}</Glyph>
}

/** Indeterminate activity; the still frame stands in when motion is reduced. */
export function Activity() {
  return <picture className="activity">
    <source srcSet={progressPng} media="(prefers-reduced-motion: reduce)" />
    <img className="bitmap" src={progressGif} width={16} height={16} alt="" />
  </picture>
}
