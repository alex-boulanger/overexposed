import { useState } from 'react'
import { useEdgesState, useNodesState, useReactFlow, type Connection, type Edge, type NodeChange, type Viewport } from '@xyflow/react'
import {
  canRouteStarter, connect, entities, insertNode, isValidConnection, routeStarter, sameWiring, toEdge, toNode, toWire,
  withoutNodes,
  type CanvasNode,
} from './graph-ops'
import { fileName, starter, type GraphNode, type Kind, type Project, type SettingValue } from './project'
import { randomPipeline, randomSeed } from './random-pipeline'

const maxSeed = 4294967295
const fitPadding = 0.08
type Snapshot<View> = { nodes: CanvasNode[]; edges: Edge[]; seed: string; viewport: Viewport; view: View }

/** The editable project: graph, seed, file location and the random-pipeline undo stash. */
export function useProject<View>() {
  const [initial] = useState(starter)
  const [nodes, setNodes, changeNodes] = useNodesState<CanvasNode>(initial.nodes.map(toNode))
  const [edges, setEdges, changeEdges] = useEdgesState(initial.edges.map(toEdge))
  const [seed, setSeed] = useState(String(initial.seed))
  const [path, setPath] = useState<string>()
  const [saved, setSaved] = useState<string>()
  const [previous, setPrevious] = useState<Snapshot<View>>()
  const { fitView, getViewport, setViewport } = useReactFlow<CanvasNode, Edge>()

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

  function updateNode(id: string, patch: (node: GraphNode) => Partial<GraphNode>) {
    setNodes(list => list.map(n => n.id === id ? { ...n, data: { entity: { ...n.data.entity, ...patch(n.data.entity) } } } : n))
  }

  return {
    nodes, edges, seed, path, name, project, snapshot, dirty, validSeed, source, selected,
    canUndo: Boolean(previous),
    canRoute: canRouteStarter(ids, edges),
    fitPadding,

    setSeed,
    randomizeSeed: () => setSeed(String(randomSeed(Number(seed)))),
    changeEdges,
    changeNodes(changes: NodeChange<CanvasNode>[]) {
      const removed = new Set(changes.filter(change => change.type === 'remove').map(change => change.id))
      if (removed.size) setEdges(list => withoutNodes(list, removed))
      changeNodes(changes)
    },
    isValidConnection: (link: Connection | Edge) => isValidConnection(graphNodes, edges, link),
    connect(link: Connection) {
      const next = connect(graphNodes, edges, link)
      if (next) setEdges(next)
    },
    addNode(kind: Kind, position: { x: number; y: number }) {
      const next = insertNode(nodes, edges, kind, position, crypto.randomUUID())
      setNodes(next.nodes)
      setEdges(next.edges)
    },
    route(afterHud: boolean) {
      const next = routeStarter(ids, edges, afterHud)
      if (next) setEdges(next)
    },
    updateSetting(node: GraphNode, key: string, value: SettingValue) {
      updateNode(node.id, current => ({ params: { ...current.params, [key]: value } }))
    },
    setSourcePath(clip: string) {
      if (source) updateNode(source.id, () => ({ path: clip }))
      else setNodes(list => [...list, toNode({ id: crypto.randomUUID(), kind: 'source', x: 0, y: 176, path: clip })])
    },
    load(next: Project, target?: string) {
      setNodes(next.nodes.map(toNode))
      setEdges(next.edges.map(toEdge))
      setSeed(String(next.seed))
      setPath(target)
      setSaved(target ? JSON.stringify(next) : undefined)
      setPrevious(undefined)
      fit()
    },
    markSaved(target: string) {
      setPath(target)
      setSaved(snapshot)
    },
    /** Replaces the graph with a new random take; `view` is restored by `undoRandom`. */
    randomize(view: View) {
      let next: Project
      do next = randomPipeline(randomSeed(Number(seed)), source?.path)
      while (sameWiring(next.edges, project.edges))
      setPrevious({ nodes, edges, seed, viewport: getViewport(), view })
      setNodes(next.nodes.map(toNode))
      setEdges(next.edges.map(toEdge))
      setSeed(String(next.seed))
      fit()
    },
    undoRandom(): View | undefined {
      if (!previous) return undefined
      setNodes(previous.nodes)
      setEdges(previous.edges)
      setSeed(previous.seed)
      setPrevious(undefined)
      requestAnimationFrame(() => { void setViewport(previous.viewport) })
      return previous.view
    },
  }
}
