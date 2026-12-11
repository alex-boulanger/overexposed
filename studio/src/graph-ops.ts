import type { Connection, Edge, Node, XYPosition } from '@xyflow/react'
import { definition, inputSlot, portType, wireId, type GraphNode, type Kind, type PortType, type Wire } from './project'

export type CanvasNode = Node<{ entity: GraphNode }, 'effect'>
type Link = Pick<Edge, 'source' | 'target'>

export const maxNodes = 100

export function toNode(entity: GraphNode): CanvasNode {
  return { id: entity.id, type: 'effect', position: { x: entity.x, y: entity.y }, data: { entity } }
}

export function toEdge(wire: Wire): Edge {
  return {
    id: wireId(wire), type: 'wire', source: wire.source, sourceHandle: wire.output,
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

/** Where a new node attaches: spliced onto a wire, fed from an output, or feeding an input. */
export type Attach =
  | { splice: string }
  | { from: { node: string; port: string } }
  | { to: { node: string; port: string } }

const firstPort = (ports: Record<string, PortType>, type: PortType | undefined) =>
  type ? Object.keys(ports).find(port => ports[port] === type) : undefined

/** The input and output a node of `kind` would use to sit on a wire carrying `type`. */
export function spliceVia(kind: Kind, type: PortType | undefined): { input: string; output: string } | undefined {
  const input = firstPort(definition[kind].inputs, type)
  const output = firstPort(definition[kind].outputs, type)
  return input && output ? { input, output } : undefined
}

export function wireType(nodes: readonly GraphNode[], edge: Pick<Edge, 'source' | 'sourceHandle'>): PortType | undefined {
  const source = nodes.find(node => node.id === edge.source)
  return source && edge.sourceHandle ? portType(source.kind, 'outputs', edge.sourceHandle) : undefined
}

/** The type a new node must accept (`from`) or produce (`to`) to attach there. */
function attachType(nodes: readonly GraphNode[], edges: readonly Edge[], attach: Attach): PortType | undefined {
  if ('splice' in attach) {
    const wire = edges.find(edge => edge.id === attach.splice)
    return wire && wireType(nodes, wire)
  }
  const { node, port } = 'from' in attach ? attach.from : attach.to
  const kind = nodes.find(n => n.id === node)?.kind
  return kind && portType(kind, 'from' in attach ? 'outputs' : 'inputs', port)
}

/** Whether a new node of `kind` can attach there. */
export function canAttach(nodes: readonly GraphNode[], edges: readonly Edge[], kind: Kind, attach: Attach): boolean {
  if (!canAdd(nodes, kind)) return false
  const type = attachType(nodes, edges, attach)
  if ('splice' in attach) return Boolean(spliceVia(kind, type))
  return Boolean(firstPort(definition[kind]['from' in attach ? 'inputs' : 'outputs'], type))
}

/** Puts node `id` on a wire: the wire's source feeds it and it feeds the wire's target. Undefined when it cannot. */
export function splice(nodes: readonly GraphNode[], edges: readonly Edge[], id: string, wireId: string): Edge[] | undefined {
  const wire = edges.find(edge => edge.id === wireId)
  const node = nodes.find(n => n.id === id)
  if (!wire || !node || wire.source === id || wire.target === id) return undefined
  const via = spliceVia(node.kind, wireType(nodes, wire))
  if (!via) return undefined
  const slot = inputSlot(node.kind, via.input)
  if (edges.some(edge => edge.target === id && inputSlot(node.kind, edge.targetHandle!) === slot)) return undefined
  const next = [
    ...edges.filter(edge => edge.id !== wire.id),
    toEdge({ source: wire.source, output: wire.sourceHandle!, target: id, input: via.input }),
    toEdge({ source: id, output: via.output, target: wire.target, input: wire.targetHandle! }),
  ]
  return hasCycle(next) ? undefined : next
}

/** Adds a selected node, attached where asked when the types allow it. */
export function insertNode(
  nodes: readonly CanvasNode[], edges: readonly Edge[], kind: Kind, position: XYPosition, id: string, attach?: Attach,
): { nodes: CanvasNode[]; edges: Edge[] } {
  if (nodes.length >= maxNodes) throw new Error(`A project can contain up to ${maxNodes} nodes.`)
  const node = { ...toNode({ id, kind, ...position }), selected: true }
  const next = [...nodes.map(n => ({ ...n, selected: false })), node]
  const graph = entities(next)
  if (!attach || !canAttach(entities([...nodes]), edges, kind, attach)) return { nodes: next, edges: [...edges] }
  if ('splice' in attach) return { nodes: next, edges: splice(graph, edges, id, attach.splice) ?? [...edges] }
  const type = attachType(graph, edges, attach)
  const link = 'from' in attach
    ? { source: attach.from.node, sourceHandle: attach.from.port, target: id, targetHandle: firstPort(definition[kind].inputs, type)! }
    : { source: id, sourceHandle: firstPort(definition[kind].outputs, type)!, target: attach.to.node, targetHandle: attach.to.port }
  return { nodes: next, edges: connect(graph, edges, link) ?? [...edges] }
}

/**
 * Removes nodes with their wires. With `heal`, whatever fed a removed node is reconnected to whatever it fed,
 * port type by port type, so deleting an effect from a chain keeps the chain whole.
 */
export function removeNodes(nodes: readonly GraphNode[], edges: readonly Edge[], removed: ReadonlySet<string>, heal: boolean): Edge[] {
  let list = [...edges]
  if (heal) for (const id of removed) {
    const node = nodes.find(n => n.id === id)
    if (!node) continue
    const incoming = list.filter(edge => edge.target === id)
    const typeIn = (edge: Edge) => portType(node.kind, 'inputs', edge.targetHandle!)
    const healed = list.filter(edge => edge.source === id).flatMap(out => {
      const type = portType(node.kind, 'outputs', out.sourceHandle!)
      const feed = incoming.find(edge => typeIn(edge) === type && edge.targetHandle === out.sourceHandle) ??
        incoming.find(edge => typeIn(edge) === type)
      return feed ? [toEdge({ source: feed.source, output: feed.sourceHandle!, target: out.target, input: out.targetHandle! })] : []
    })
    list = [...list.filter(edge => edge.source !== id && edge.target !== id), ...healed]
  }
  const unique = new Map(withoutNodes(list, removed).map(edge => [edge.id, edge]))
  return [...unique.values()]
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
