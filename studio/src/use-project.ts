import { useRef, useState } from 'react'
import { useEdgesState, useNodesState, useReactFlow, type Connection, type Edge, type EdgeChange, type NodeChange } from '@xyflow/react'
import {
  canRouteStarter, connect, entities, insertNode, isValidConnection, removeNodes, routeStarter, sameWiring, splice,
  toEdge, toNode, toWire,
  type Attach, type CanvasNode,
} from './graph-ops'
import { fileName, starter, type GraphNode, type Kind, type Project, type SettingValue } from './project'
import { randomPipeline, randomSeed } from './random-pipeline'

const maxSeed = 4294967295
const fitPadding = 0.08
const historyLimit = 200
/** Changes with the same key within this window merge into one undo step, like dragging a slider. */
const mergeWindow = 1000
type State = { nodes: CanvasNode[]; edges: Edge[]; seed: string }

/** The editable project: graph, seed, file location and its undo history. */
export function useProject() {
  const [initial] = useState(starter)
  const [nodes, setNodes, changeNodes] = useNodesState<CanvasNode>(initial.nodes.map(toNode))
  const [edges, setEdges, changeEdges] = useEdgesState(initial.edges.map(toEdge))
  const [seed, setSeed] = useState(String(initial.seed))
  const [path, setPath] = useState<string>()
  const [saved, setSaved] = useState<string>()
  const history = useRef<{ past: State[]; future: State[]; key?: string; at: number }>({ past: [], future: [], at: 0 })
  const [, setRevision] = useState(0)
  const { fitView } = useReactFlow<CanvasNode, Edge>()

  const graphNodes = entities(nodes)
  const validSeed = /^\d+$/.test(seed) && Number(seed) <= maxSeed
  const project: Project = { schema_version: 1, seed: Number(seed), nodes: graphNodes, edges: edges.map(toWire) }
  const snapshot = JSON.stringify(project)
  const dirty = saved ? saved !== snapshot : snapshot !== JSON.stringify(initial)
  const source = graphNodes.find(n => n.kind === 'source')
  const selected = nodes.find(n => n.selected)?.data.entity
  const ids = new Set(nodes.map(n => n.id))
  const name = path ? fileName(path).replace(/\.overexposed\.json$|\.json$/i, '') : 'Untitled project'
  const fit = () => requestAnimationFrame(() => { void fitView({ padding: fitPadding, maxZoom: 1 }) })

  /** Call before every change to the project: the current state becomes one undo step. */
  function record(key?: string) {
    const log = history.current
    const now = Date.now()
    if (key && key === log.key && now - log.at < mergeWindow) { log.at = now; return }
    log.past.push({ nodes, edges, seed })
    if (log.past.length > historyLimit) log.past.shift()
    log.future = []
    log.key = key
    log.at = now
    setRevision(r => r + 1)
  }

  function travel(direction: 'undo' | 'redo') {
    const log = history.current
    const [from, to] = direction === 'undo' ? [log.past, log.future] : [log.future, log.past]
    const state = from.pop()
    if (!state) return false
    to.push({ nodes, edges, seed })
    log.key = undefined
    setNodes(state.nodes)
    setEdges(state.edges)
    setSeed(state.seed)
    setRevision(r => r + 1)
    // A whole new graph (a random take) comes back framed; small edits keep the view where it is.
    const kept = state.nodes.filter(n => nodes.some(m => m.id === n.id)).length
    if (kept < Math.min(state.nodes.length, nodes.length) / 2) fit()
    return true
  }

  function updateNode(id: string, patch: (node: GraphNode) => Partial<GraphNode>) {
    setNodes(list => list.map(n => n.id === id ? { ...n, data: { entity: { ...n.data.entity, ...patch(n.data.entity) } } } : n))
  }

  return {
    nodes, edges, seed, path, name, project, snapshot, dirty, validSeed, source, selected,
    canUndo: history.current.past.length > 0,
    canRedo: history.current.future.length > 0,
    undo: () => travel('undo'),
    redo: () => travel('redo'),
    canRoute: canRouteStarter(ids, edges),
    fitPadding,

    setSeed(next: string) {
      record('seed')
      setSeed(next)
    },
    randomizeSeed() {
      record()
      setSeed(String(randomSeed(Number(seed))))
    },
    // Removal goes through deleteSelection, so only selection, dimensions and moves arrive here.
    changeEdges: (changes: EdgeChange<Edge>[]) => changeEdges(changes.filter(change => change.type !== 'remove')),
    changeNodes: (changes: NodeChange<CanvasNode>[]) => changeNodes(changes.filter(change => change.type !== 'remove')),
    /** A node drag is one undo step, recorded when it starts. */
    beginMove: () => record(),
    isValidConnection: (link: Connection | Edge) => isValidConnection(graphNodes, edges, link),
    connect(link: Connection) {
      const next = connect(graphNodes, edges, link)
      if (!next) return
      record()
      setEdges(next)
    },
    /** Moves one end of a wire to another socket. */
    reconnect(old: Edge, link: Connection) {
      const next = connect(graphNodes, edges.filter(edge => edge.id !== old.id), link)
      if (!next) return
      record()
      setEdges(next)
    },
    disconnect(id: string) {
      record()
      setEdges(list => list.filter(edge => edge.id !== id))
    },
    addNode(kind: Kind, position: { x: number; y: number }, attach?: Attach) {
      const next = insertNode(nodes, edges, kind, position, crypto.randomUUID(), attach)
      record()
      setNodes(next.nodes)
      setEdges(next.edges)
    },
    canSplice: (id: string, wire: string) => splice(graphNodes, edges, id, wire) !== undefined,
    /** Drops an existing node onto a wire; the drag that brought it there already recorded the undo step. */
    spliceNode(id: string, wire: string) {
      const next = splice(graphNodes, edges, id, wire)
      if (next) setEdges(next)
      return Boolean(next)
    },
    /** Deletes the selected nodes and wires. With `heal`, chains through deleted nodes are reconnected. */
    deleteSelection(heal: boolean) {
      const removed = new Set(nodes.filter(n => n.selected).map(n => n.id))
      const wires = edges.filter(edge => edge.selected)
      if (!removed.size && !wires.length) return { nodes: 0, healed: 0 }
      record()
      const kept = edges.filter(edge => !edge.selected)
      const next = removeNodes(graphNodes, kept, removed, heal)
      const healed = next.filter(edge => !kept.some(old => old.id === edge.id)).length
      setNodes(list => list.filter(n => !removed.has(n.id)))
      setEdges(next)
      return { nodes: removed.size, healed }
    },
    route(afterHud: boolean) {
      const next = routeStarter(ids, edges, afterHud)
      if (!next) return
      record()
      setEdges(next)
    },
    updateSetting(node: GraphNode, key: string, value: SettingValue) {
      record(`setting:${node.id}:${key}`)
      updateNode(node.id, current => ({ params: { ...current.params, [key]: value } }))
    },
    setSourcePath(clip: string) {
      record()
      if (source) updateNode(source.id, () => ({ path: clip }))
      else setNodes(list => [...list, toNode({ id: crypto.randomUUID(), kind: 'source', x: 0, y: 176, path: clip })])
    },
    load(next: Project, target?: string) {
      setNodes(next.nodes.map(toNode))
      setEdges(next.edges.map(toEdge))
      setSeed(String(next.seed))
      setPath(target)
      setSaved(target ? JSON.stringify(next) : undefined)
      history.current = { past: [], future: [], at: 0 }
      setRevision(r => r + 1)
      fit()
    },
    markSaved(target: string) {
      setPath(target)
      setSaved(snapshot)
    },
    /** Replaces the graph with a new random take, as one undo step. */
    randomize() {
      let next: Project
      do next = randomPipeline(randomSeed(Number(seed)), source?.path)
      while (sameWiring(next.edges, project.edges))
      record()
      setNodes(next.nodes.map(toNode))
      setEdges(next.edges.map(toEdge))
      setSeed(String(next.seed))
      fit()
    },
  }
}
