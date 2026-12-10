import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Icon } from './icons'

const layoutKey = 'overexposed.layout'
const defaults = { library: 208, side: 352, monitor: 448, libraryOpen: true, inspectorOpen: true, timelineOpen: true }
export type Layout = typeof defaults
type Size = 'library' | 'side' | 'monitor'
const limits: Record<Size, [number, number]> = { library: [176, 368], side: [288, 736], monitor: [192, 912] }

function restore(): Layout {
  try {
    const saved = JSON.parse(localStorage.getItem(layoutKey) ?? '{}')
    const merged = { ...defaults }
    for (const key of Object.keys(defaults) as (keyof Layout)[]) {
      if (typeof saved[key] === typeof defaults[key]) (merged as Record<string, unknown>)[key] = saved[key]
    }
    for (const key of Object.keys(limits) as Size[]) {
      merged[key] = Math.min(limits[key][1], Math.max(limits[key][0], merged[key]))
    }
    return merged
  } catch { return defaults }
}

/** Panel sizes and visibility, remembered across launches. */
export function useLayout() {
  const [layout, setLayout] = useState(restore)
  useEffect(() => {
    try { localStorage.setItem(layoutKey, JSON.stringify(layout)) }
    catch { /* The layout still works when storage is unavailable. */ }
  }, [layout])
  return {
    layout,
    resize: (key: Size, size: number) => setLayout(current => ({ ...current, [key]: Math.round(Math.min(limits[key][1], Math.max(limits[key][0], size))) })),
    toggle: (key: 'libraryOpen' | 'inspectorOpen' | 'timelineOpen') => setLayout(current => ({ ...current, [key]: !current[key] })),
    reset: () => setLayout(defaults),
  }
}
export type LayoutControl = ReturnType<typeof useLayout>

function Splitter({ label, vertical, size, resize, invert = false }: {
  label: string
  vertical: boolean
  size: number
  resize: (size: number) => void
  invert?: boolean
}) {
  const origin = useRef<{ pointer: number; size: number }>(undefined)
  const sign = invert ? -1 : 1
  return <div className={`splitter ${vertical ? 'splitter-v' : 'splitter-h'}`} role="separator" tabIndex={0}
    aria-label={label} aria-orientation={vertical ? 'vertical' : 'horizontal'} aria-valuenow={size}
    onPointerDown={event => {
      event.currentTarget.setPointerCapture(event.pointerId)
      origin.current = { pointer: vertical ? event.clientX : event.clientY, size }
    }}
    onPointerMove={event => {
      if (!origin.current) return
      const delta = (vertical ? event.clientX : event.clientY) - origin.current.pointer
      resize(origin.current.size + sign * delta)
    }}
    onPointerUp={() => { origin.current = undefined }}
    onKeyDown={event => {
      const keys = vertical ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown']
      const index = keys.indexOf(event.key)
      if (index < 0) return
      event.preventDefault()
      resize(size + sign * (index ? 1 : -1) * (event.shiftKey ? 64 : 16))
    }} />
}

export function Panel({ title, open = true, toggle, actions, className = '', children }: {
  title: string
  open?: boolean
  toggle?: () => void
  actions?: ReactNode
  className?: string
  children: ReactNode
}) {
  return <section className={`panel ${className}${open ? '' : ' is-collapsed'}`} aria-label={title}>
    <header className="panel-title">
      <h2>{title}</h2>
      {actions}
      {toggle && <button className="title-button" onClick={toggle} aria-expanded={open}
        aria-label={`${open ? 'Collapse' : 'Expand'} ${title}`} title={open ? 'Collapse' : 'Expand'}>
        <Icon name={open ? 'collapse' : 'expand'} />
      </button>}
    </header>
    {open && <div className="panel-body">{children}</div>}
  </section>
}

export function Shell({ control, menu, toolbar, library, graph, monitor, inspector, timeline, meter, status }: {
  control: LayoutControl
  menu: ReactNode
  toolbar: ReactNode
  library: ReactNode
  graph: ReactNode
  monitor: ReactNode
  inspector: ReactNode
  timeline: ReactNode
  meter: ReactNode
  status: ReactNode
}) {
  const { layout, resize, toggle } = control
  return <div className="shell" style={{
    '--library': layout.libraryOpen ? `${layout.library}px` : '32px',
    '--side': `${layout.side}px`,
    '--monitor': layout.inspectorOpen ? `${layout.monitor}px` : '1fr',
  } as CSSProperties}>
    {menu}
    {toolbar}
    <div className="workbench">
      <Panel title="Node library" className="library-panel" open={layout.libraryOpen} toggle={() => toggle('libraryOpen')}>{library}</Panel>
      {layout.libraryOpen ? <Splitter label="Resize node library" vertical size={layout.library} resize={size => resize('library', size)} /> : <div className="splitter-gap" />}
      {graph}
      <Splitter label="Resize side panels" vertical invert size={layout.side} resize={size => resize('side', size)} />
      <div className="side">
        {monitor}
        {layout.inspectorOpen && <Splitter label="Resize monitor" vertical={false} size={layout.monitor} resize={size => resize('monitor', size)} />}
        <Panel title="Inspector" className="inspector-panel" open={layout.inspectorOpen} toggle={() => toggle('inspectorOpen')}>{inspector}</Panel>
      </div>
    </div>
    <Panel title="Timeline" className="timeline-panel" open={layout.timelineOpen} toggle={() => toggle('timelineOpen')}>{timeline}</Panel>
    {meter}
    {status}
  </div>
}
