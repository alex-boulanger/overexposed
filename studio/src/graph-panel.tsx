import { Background, BackgroundVariant, Controls, ReactFlow, type Connection, type Edge, type EdgeChange, type NodeChange } from '@xyflow/react'
import { nodeTypes } from './effect-node'
import type { CanvasNode } from './graph-ops'
import { dragType } from './library'
import { definition, type Kind } from './project'

export function GraphPanel(props: {
  nodes: CanvasNode[]
  edges: Edge[]
  running?: string
  fitPadding: number
  drop: (kind: Kind, point: { x: number; y: number }) => void
  quickAdd: (point: { x: number; y: number }) => void
  changeNodes: (changes: NodeChange<CanvasNode>[]) => void
  changeEdges: (changes: EdgeChange<Edge>[]) => void
  isValidConnection: (link: Connection | Edge) => boolean
  connect: (link: Connection) => void
}) {
  // Wires feeding the node in progress carry a moving dash.
  const edges = props.running
    ? props.edges.map(edge => edge.target === props.running ? { ...edge, className: `${edge.className} is-live` } : edge)
    : props.edges
  return <section className="graph" aria-label="Node graph"
    onDragOver={event => { if (event.dataTransfer.types.includes(dragType)) { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' } }}
    onDrop={event => {
      const kind = event.dataTransfer.getData(dragType) as Kind
      if (!Object.hasOwn(definition, kind)) return
      event.preventDefault()
      props.drop(kind, { x: event.clientX, y: event.clientY })
    }}
    onDoubleClick={event => {
      if ((event.target as Element).classList.contains('react-flow__pane')) props.quickAdd({ x: event.clientX, y: event.clientY })
    }}>
    <ReactFlow nodes={props.nodes} edges={edges} nodeTypes={nodeTypes}
      fitView fitViewOptions={{ padding: props.fitPadding, maxZoom: 1 }}
      minZoom={0.25} maxZoom={2} zoomOnDoubleClick={false} deleteKeyCode={['Backspace', 'Delete']}
      onNodesChange={props.changeNodes} onEdgesChange={props.changeEdges}
      isValidConnection={props.isValidConnection} onConnect={props.connect}
      defaultEdgeOptions={{ interactionWidth: 18 }} connectionLineStyle={{ strokeWidth: 2 }}
      proOptions={{ hideAttribution: true }}
    >
      <Background variant={BackgroundVariant.Dots} gap={16} size={1.2} color="var(--grid-dot)" />
      <Background id="major" variant={BackgroundVariant.Lines} gap={128} color="var(--grid-line)" />
      <Controls showInteractive={false} />
    </ReactFlow>
  </section>
}
