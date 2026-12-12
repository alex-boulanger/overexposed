import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Icon } from './icons'

const layoutKey = 'overexposed.layout'
const defaults = { library: 256, side: 416, libraryOpen: true, inspectorOpen: true, sourceOpen: true }
export type Layout = typeof defaults
type Size = 'library' | 'side'
const limits: Record<Size, [number, number]> = { library: [176, 368], side: [288, 736] }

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
    toggle: (key: 'libraryOpen' | 'inspectorOpen' | 'sourceOpen') => setLayout(current => ({ ...current, [key]: !current[key] })),
    reset: () => setLayout(defaults),
  }
}
export type LayoutControl = ReturnType<typeof useLayout>

function Splitter({ label, size, resize, invert = false }: {
  label: string
  size: number
  resize: (size: number) => void
  invert?: boolean
}) {
  const origin = useRef<{ pointer: number; size: number }>(undefined)
  const sign = invert ? -1 : 1
  return <div className="splitter" role="separator" tabIndex={0}
    aria-label={label} aria-orientation="vertical" aria-valuenow={size}
    onPointerDown={event => {
      event.currentTarget.setPointerCapture(event.pointerId)
      origin.current = { pointer: event.clientX, size }
    }}
    onPointerMove={event => {
      if (!origin.current) return
      const delta = event.clientX - origin.current.pointer
      resize(origin.current.size + sign * delta)
    }}
    onPointerUp={() => { origin.current = undefined }}
    onKeyDown={event => {
      const index = ['ArrowLeft', 'ArrowRight'].indexOf(event.key)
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

export function Shell({ busy = false, control, menu, library, graph, monitor, inspector, source, meter, status }: {
  busy?: boolean
  control: LayoutControl
  menu: ReactNode
  library: ReactNode
  graph: ReactNode
  monitor: ReactNode
  inspector: ReactNode
  source: ReactNode
  meter: ReactNode
  status: ReactNode
}) {
  const { layout, resize, toggle } = control
  const toolsOpen = layout.libraryOpen || layout.inspectorOpen
  return <div className={`shell${busy ? ' is-busy' : ''}`} style={{
    '--tools-width': toolsOpen ? `${layout.library}px` : '32px',
    '--monitor-width': `${layout.side}px`,
  } as CSSProperties}>
    {menu}
    <div className="workbench">
      <div className={`tools${toolsOpen ? '' : ' is-collapsed'}`}>
        <Panel title="Node library" className="library-panel" open={layout.libraryOpen} toggle={() => toggle('libraryOpen')}>{library}</Panel>
        <Panel title="Inspector" className="inspector-panel" open={layout.inspectorOpen} toggle={() => toggle('inspectorOpen')}>{inspector}</Panel>
      </div>
      {toolsOpen ? <Splitter label="Resize library and inspector" size={layout.library} resize={size => resize('library', size)} /> : <div />}
      {graph}
      <Splitter label="Resize monitor" invert size={layout.side} resize={size => resize('side', size)} />
      {monitor}
    </div>
    <Panel title="Source" className="source-panel" open={layout.sourceOpen} toggle={() => toggle('sourceOpen')}>{source}</Panel>
    {meter}
    {status}
  </div>
}
