import { useLayoutEffect, useRef, useState } from 'react'
import { canAdd } from './graph-ops'
import { NodeGlyph } from './icons'
import { categories, definition, type GraphNode, type Kind } from './project'

const kinds = Object.keys(definition) as Kind[]

/** Type-to-filter node palette, opened on the canvas. */
export function QuickAdd({ at, nodes, add, close, title = 'Add node', fits }: {
  at: { x: number; y: number }
  nodes: GraphNode[]
  add: (kind: Kind) => void
  close: () => void
  title?: string
  /** Only nodes that fit where they will attach; the rest are not offered. */
  fits?: (kind: Kind) => boolean
}) {
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const panel = useRef<HTMLDivElement>(null)
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const matches = kinds.filter(kind => canAdd(nodes, kind) && (!fits || fits(kind))).filter(kind => {
    const { label, description, category } = definition[kind]
    const text = `${label} ${description} ${categories[category]}`.toLowerCase()
    return words.every(word => text.includes(word))
  })
  const current = Math.min(active, Math.max(0, matches.length - 1))

  useLayoutEffect(() => {
    const box = panel.current
    if (!box) return
    box.style.left = `${Math.min(at.x, window.innerWidth - box.offsetWidth - 8)}px`
    box.style.top = `${Math.min(at.y, window.innerHeight - box.offsetHeight - 8)}px`
  }, [at, matches.length])

  return <div className="quick-add" ref={panel} role="dialog" aria-label={title}
    onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) close() }}>
    <div className="panel-title"><h2>{title}</h2></div>
    <input autoFocus type="text" aria-label="Find a node" placeholder="Type to find a node" value={query}
      aria-controls="quick-add-list" aria-activedescendant={matches[current] ? `quick-${matches[current]}` : undefined}
      onChange={event => { setQuery(event.target.value); setActive(0) }}
      onKeyDown={event => {
        if (event.key === 'ArrowDown') { event.preventDefault(); setActive((current + 1) % Math.max(1, matches.length)) }
        else if (event.key === 'ArrowUp') { event.preventDefault(); setActive((current - 1 + matches.length) % Math.max(1, matches.length)) }
        else if (event.key === 'Enter' && matches[current]) { event.preventDefault(); add(matches[current]) }
        else if (event.key === 'Escape') { event.preventDefault(); close() }
      }} />
    <div className="quick-list" id="quick-add-list" role="listbox" aria-label="Nodes">
      {matches.map((kind, index) => <div key={kind} id={`quick-${kind}`} role="option" aria-selected={index === current}
        className="quick-item" onPointerEnter={() => setActive(index)} onPointerDown={event => { event.preventDefault(); add(kind) }}>
        <span className="node-glyph"><NodeGlyph kind={kind} /></span>
        <span>{definition[kind].label}</span>
        <small>{categories[definition[kind].category]}</small>
      </div>)}
      {!matches.length && <p className="quick-empty">{query ? `No node matches “${query}”.` : 'No node fits here.'}</p>}
    </div>
  </div>
}
