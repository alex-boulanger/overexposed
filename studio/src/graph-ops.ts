import type { Connection, Edge, Node, XYPosition } from '@xyflow/react'
import { definition, inputSlot, portType, wireId, type GraphNode, type Kind, type Wire } from './project'

export type CanvasNode = Node<{ entity: GraphNode }, 'effect'>
type Link = Pick<Edge, 'source' | 'target'>

export const maxNodes = 100

export function toNode(entity: GraphNode): CanvasNode {
  return { id: entity.id, type: 'effect', position: { x: entity.x, y: entity.y }, data: { entity } }
}

export function toEdge(wire: Wire): Edge {
  return {
    id: wireId(wire), source: wire.source, sourceHandle: wire.output,
    target: wire.target, targetHandle: wire.input, className: `wire-${wire.output}`,
  }
}

export function toWire(edge: Edge | Connection): Wire {
  return { source: edge.source, output: edge.sourceHandle!, target: edge.target, input: edge.targetHandle! }
}

export function entities(nodes: readonly CanvasNode[]): GraphNode[] {
  return nodes.map(n => ({ ...n.data.entity, x: n.position.x, y: n.position.y }))
}

export function reaches(edges: readonly Link[], from: string, to: string): boolean {
  const seen = new Set<string>()
  const pending = [from]
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    if (id === to) return true
    if (seen.has(id)) continue
    seen.add(id)
    for (const edge of edges) if (edge.source === id) pending.push(edge.target)
  }
  return false
}

export const hasCycle = (edges: readonly Link[]) => edges.some(edge => reaches(edges, edge.target, edge.source))

export function isValidConnection(nodes: readonly GraphNode[], edges: readonly Link[], link: Connection | Edge): boolean {
  const src = nodes.find(n => n.id === link.source)
  const dst = nodes.find(n => n.id === link.target)
  if (!src || !dst || src.id === dst.id || !link.sourceHandle || !link.targetHandle) return false
  const output = portType(src.kind, 'outputs', link.sourceHandle)
  if (!output || output !== portType(dst.kind, 'inputs', link.targetHandle)) return false
  return !reaches(edges, dst.id, src.id)
}

/** Adds a wire, replacing whatever occupied the same input slot. Returns undefined when the wire is invalid. */
export function connect(nodes: readonly GraphNode[], edges: readonly Edge[], link: Connection): Edge[] | undefined {
  if (!isValidConnection(nodes, edges, link)) return undefined
  const wire = toWire(link)
  const kind = nodes.find(node => node.id === wire.target)!.kind
  const slot = inputSlot(kind, wire.input)
  return [
    ...edges.filter(edge => edge.target !== wire.target || inputSlot(kind, edge.targetHandle!) !== slot),
    toEdge(wire),
  ]
}

export function isVideoFilter(kind: Kind): boolean {
  const { inputs, outputs } = definition[kind]
  return Object.keys(inputs).length === 1 && inputs.video === 'video' &&
    Object.keys(outputs).length === 1 && outputs.video === 'video'
}

export function canAdd(nodes: readonly GraphNode[], kind: Kind): boolean {
  return !((kind === 'source' || kind === 'export') && nodes.some(n => n.kind === kind))
}

/** Adds a selected node; a video filter is spliced into the selected video wire. */
export function insertNode(
  nodes: readonly CanvasNode[], edges: readonly Edge[], kind: Kind, position: XYPosition, id: string,
): { nodes: CanvasNode[]; edges: Edge[] } {
  if (nodes.length >= maxNodes) throw new Error(`A project can contain up to ${maxNodes} nodes.`)
  const node = { ...toNode({ id, kind, ...position }), selected: true }
  const next = [...nodes.map(n => ({ ...n, selected: false })), node]
  const wire = isVideoFilter(kind) ? edges.find(edge => edge.selected && edge.sourceHandle === 'video') : undefined
  if (!wire) return { nodes: next, edges: [...edges] }
  const current = toWire(wire)
  return {
    nodes: next,
    edges: [
      ...edges.filter(edge => edge.id !== wire.id),
      toEdge({ ...current, target: id, input: 'video' }),
      toEdge({ ...current, source: id, output: 'video' }),
    ],
  }
}

export const withoutNodes = (edges: readonly Edge[], removed: ReadonlySet<string>) =>
  edges.filter(e => !removed.has(e.source) && !removed.has(e.target))

const starterIds = { source: 'source', mosh: 'datamosh', mix: 'composite', out: 'export' } as const

export function canRouteStarter(ids: ReadonlySet<string>, edges: readonly Edge[]): boolean {
  const { source, mosh, mix, out } = starterIds
  if (![source, mosh, mix, out].every(id => ids.has(id))) return false
  const videoInto = (target: string) => edges.find(e => e.target === target && e.targetHandle === 'video')?.source
  return (videoInto(mosh) === source && videoInto(mix) === mosh && videoInto(out) === mix) ||
    (videoInto(mix) === source && videoInto(mosh) === mix && videoInto(out) === mosh)
}

/** Moves the starter datamosh before or after the HUD composite. */
export function routeStarter(ids: ReadonlySet<string>, edges: readonly Edge[], afterHud: boolean): Edge[] | undefined {
  if (!canRouteStarter(ids, edges)) return undefined
  const { source, mosh, mix, out } = starterIds
  const [a, b] = afterHud ? [mix, mosh] : [mosh, mix]
  const wires: Wire[] = [
    { source, output: 'video', target: a, input: 'video' },
    { source: a, output: 'video', target: b, input: 'video' },
    { source: b, output: 'video', target: out, input: 'video' },
  ]
  const replaced = new Set<string>([a, b, out])
  const next = [...edges.filter(e => !(replaced.has(e.target) && e.targetHandle === 'video')), ...wires.map(toEdge)]
  if (hasCycle(next)) throw new Error('This route would create a cycle.')
  return next
}

export const sameWiring = (a: readonly Wire[], b: readonly Wire[]) => {
  const key = (links: readonly Wire[]) => links.map(wireId).sort().join('\n')
  return key(a) === key(b)
}
