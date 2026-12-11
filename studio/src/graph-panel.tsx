import { useRef, useState, type ReactNode } from 'react'
import {
  Background, BackgroundVariant, ConnectionLineType, Controls, Panel, ReactFlow,
  type Connection, type Edge, type EdgeChange, type NodeChange,
} from '@xyflow/react'
import { nodeTypes } from './effect-node'
import { edgeTypes, WireContext } from './wire'
import type { Attach, CanvasNode } from './graph-ops'
import { dragType, draggedKind } from './library'
import { definition, type Kind } from './project'

type Point = { x: number; y: number }

/** The topmost wire under a screen point that passes `fits`; wires have a wide invisible hit area and often overlap. */
function wireAt(point: Point, fits: (wire: string) => boolean): string | undefined {
  for (const element of document.elementsFromPoint(point.x, point.y)) {
    const id = element.closest('.react-flow__edge')?.getAttribute('data-id')
    if (id && fits(id)) return id
  }
}

export function GraphPanel(props: {
  nodes: CanvasNode[]
  edges: Edge[]
  running?: string
  fitPadding: number
  /** Adds a node at a screen point, spliced onto `wire` when given. */
  drop: (kind: Kind, point: Point, wire?: string) => void
  quickAdd: (point: Point, attach?: Attach) => void
  changeNodes: (changes: NodeChange<CanvasNode>[]) => void
  changeEdges: (changes: EdgeChange<Edge>[]) => void
  isValidConnection: (link: Connection | Edge) => boolean
  connect: (link: Connection) => void
  canDrop: (kind: Kind, wire: string) => boolean
  canSplice: (node: string, wire: string) => boolean
  spliceNode: (node: string, wire: string) => boolean
  canInsert: (wire: string) => boolean
  beginMove: () => void
  reconnect: (old: Edge, link: Connection) => void
  disconnect: (wire: string) => void
  tools: ReactNode
}) {
  // The wire that would take the node being dragged, from the library or the canvas.
  const [target, setTarget] = useState<string>()
  const [hovered, hover] = useState<string>()
  const [dragging, setDragging] = useState<string>()
  const replugged = useRef(false)
  const replugging = useRef(false)

  const edges = props.edges.map(edge => {
    const classes = [edge.className, edge.target === props.running && 'is-live', edge.id === target && 'is-drop-target'].filter(Boolean).join(' ')
    return classes === edge.className ? edge : { ...edge, className: classes }
  })
  // The node itself says it will splice, since it covers the wire it is over.
  const nodes = target && dragging
    ? props.nodes.map(node => node.id === dragging ? { ...node, className: 'is-splicing' } : node)
    : props.nodes
  const unwired = (node: string) => !props.edges.some(edge => edge.source === node || edge.target === node)

  return <WireContext.Provider value={{ insert: (wire, point) => props.quickAdd(point, { splice: wire }), canInsert: props.canInsert, hovered, hover }}>
    <section className="graph" aria-label="Node graph"
      onDragOver={event => {
        if (!event.dataTransfer.types.includes(dragType)) return
        event.preventDefault()
        event.dataTransfer.dropEffect = 'copy'
        const kind = draggedKind(event.dataTransfer.types) as Kind | undefined
        setTarget(kind && wireAt({ x: event.clientX, y: event.clientY }, wire => props.canDrop(kind, wire)))
      }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setTarget(undefined) }}
      onDrop={event => {
        const kind = event.dataTransfer.getData(dragType) as Kind
        setTarget(undefined)
        if (!Object.hasOwn(definition, kind)) return
        event.preventDefault()
        props.drop(kind, { x: event.clientX, y: event.clientY }, target)
      }}
      onDoubleClick={event => {
        if ((event.target as Element).classList.contains('react-flow__pane')) props.quickAdd({ x: event.clientX, y: event.clientY })
      }}>
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        connectionLineType={ConnectionLineType.Step}
        fitView fitViewOptions={{ padding: props.fitPadding, maxZoom: 1 }}
        minZoom={0.25} maxZoom={2} zoomOnDoubleClick={false} deleteKeyCode={null}
        onNodesChange={props.changeNodes} onEdgesChange={props.changeEdges}
        isValidConnection={props.isValidConnection} onConnect={props.connect}
        onEdgeMouseEnter={(_, edge) => hover(edge.id)}
        onEdgeMouseLeave={() => hover(undefined)}
        onNodeDragStart={(_, node) => { props.beginMove(); setDragging(node.id) }}
        onNodeDrag={(event, node, dragged) => {
          // Only a lone, unwired node can be dropped onto a wire.
          if (dragged.length !== 1 || !unwired(node.id)) { setTarget(undefined); return }
          const point = event instanceof MouseEvent ? event : event.changedTouches[0]
          setTarget(point && wireAt({ x: point.clientX, y: point.clientY }, wire => props.canSplice(node.id, wire)))
        }}
        onNodeDragStop={(_, node) => {
          if (target) props.spliceNode(node.id, target)
          setTarget(undefined)
          setDragging(undefined)
        }}
        onConnectEnd={(event, state) => {
          // A wire let go over empty canvas offers the nodes that can take it there.
          if (replugging.current || state.isValid || state.toHandle || !state.fromHandle?.id || !state.fromNode) return
          const point = event instanceof MouseEvent ? event : event.changedTouches[0]
          const end = { node: state.fromNode.id, port: state.fromHandle.id }
          props.quickAdd({ x: point.clientX, y: point.clientY }, state.fromHandle.type === 'source' ? { from: end } : { to: end })
        }}
        onReconnectStart={() => { replugging.current = true; replugged.current = false }}
        onReconnect={(old, link) => { replugged.current = true; props.reconnect(old, link) }}
        onReconnectEnd={(_, edge, __, state) => {
          // A wire end pulled off its socket and dropped on nothing is unplugged.
          if (!replugged.current && !state.toHandle) props.disconnect(edge.id)
          requestAnimationFrame(() => { replugging.current = false })
        }}
        defaultEdgeOptions={{ interactionWidth: 18 }} connectionLineStyle={{ strokeWidth: 2 }}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={16} size={1.2} color="var(--grid-dot)" />
        <Background id="major" variant={BackgroundVariant.Lines} gap={128} color="var(--grid-line)" />
        <Panel position="top-left" className="graph-tools">{props.tools}</Panel>
        <Controls showInteractive={false} />
      </ReactFlow>
    </section>
  </WireContext.Provider>
}
