import { NodeGlyph } from './icons'
import { canAdd } from './graph-ops'
import { categories, definition, type Category, type GraphNode, type Kind } from './project'

export const dragType = 'application/x-overexposed-node'
/** Drag data is unreadable until the drop, so the kind also travels as a type name. */
export const kindType = (kind: string) => `application/x-overexposed-kind-${kind}`
export const draggedKind = (types: readonly string[]) =>
  types.find(type => type.startsWith(kindType('')))?.slice(kindType('').length)
const kinds = Object.keys(definition) as Kind[]

export function Library({ nodes, add }: { nodes: GraphNode[]; add: (kind: Kind) => void }) {
  return <div className="library">
    {(Object.keys(categories) as Category[]).map(category => {
      const members = kinds.filter(kind => definition[kind].category === category)
      if (!members.length) return null
      return <div className={`library-group node-${category}`} key={category} role="group" aria-label={categories[category]}>
        <h3>{categories[category]}</h3>
        {members.map(kind => {
          const available = canAdd(nodes, kind)
          return <button className="library-item" key={kind} disabled={!available} draggable={available}
            title={available ? `${definition[kind].description}. Click to add, or drag onto the graph.` : 'A project has one of these'}
            onClick={() => add(kind)}
            onDragStart={event => {
              event.dataTransfer.setData(dragType, kind)
              event.dataTransfer.setData(kindType(kind), kind)
              event.dataTransfer.effectAllowed = 'copy'
            }}>
            <span className="node-glyph"><NodeGlyph kind={kind} /></span>
            <span className="library-text"><strong>{definition[kind].label}</strong><small>{definition[kind].description}</small></span>
          </button>
        })}
      </div>
    })}
  </div>
}
