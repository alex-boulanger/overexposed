import { Background, Controls, ReactFlow, type Connection, type Edge, type EdgeChange, type NodeChange } from '@xyflow/react'
import { nodeTypes } from './effect-node'
import { canAdd, type CanvasNode } from './graph-ops'
import { definition, type GraphNode, type Kind } from './project'
import { RenderStatus } from './workspace'

const kinds = Object.keys(definition) as Kind[]

export function GraphPanel(props: {
  nodes: CanvasNode[]
  edges: Edge[]
  fitPadding: number
  busy: boolean
  canRoute: boolean
  canUndo: boolean
  addNode: (kind: Kind) => void
  route: (afterHud: boolean) => void
  randomize: () => void
  undo: () => void
  changeNodes: (changes: NodeChange<CanvasNode>[]) => void
  changeEdges: (changes: EdgeChange<Edge>[]) => void
  isValidConnection: (link: Connection | Edge) => boolean
  connect: (link: Connection) => void
  closeSettings: () => void
}) {
  const present: GraphNode[] = props.nodes.map(n => n.data.entity)
  return <section className="graph" aria-label="Pipeline">
    <div className="graph-bar">
      <div className="actions">
        <select aria-label="Add node" value="" onChange={e => { if (e.target.value) props.addNode(e.target.value as Kind) }}>
          <option value="" disabled>Add node</option>
          {kinds.map(kind => <option value={kind} key={kind} disabled={!canAdd(present, kind)}>{definition[kind].label}</option>)}
        </select>
        <select aria-label="Rewire datamosh" title="Available on the starter video route" disabled={!props.canRoute} value=""
          onChange={e => props.route(e.target.value === 'after')}>
          <option value="" disabled>Route glitch</option>
          <option value="before">Glitch before HUD</option>
          <option value="after">Glitch after HUD</option>
        </select>
        <button onClick={props.randomize} disabled={props.busy}>Random pipeline</button>
        <button onClick={props.undo} disabled={!props.canUndo || props.busy} aria-label="Undo random pipeline">Undo</button>
      </div>
    </div>
    <div className="graph-canvas">
      <ReactFlow nodes={props.nodes} edges={props.edges} nodeTypes={nodeTypes} colorMode="dark"
        fitView fitViewOptions={{ padding: props.fitPadding }}
        minZoom={0.25} maxZoom={2} deleteKeyCode={['Backspace', 'Delete']}
        onNodesChange={props.changeNodes} onEdgesChange={props.changeEdges}
        isValidConnection={props.isValidConnection} onConnect={props.connect}
        onMoveStart={props.closeSettings}
        defaultEdgeOptions={{ interactionWidth: 18 }}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={24} size={1} color="#535359" />
        <Controls showInteractive={false} />
      </ReactFlow>
      <RenderStatus onCanvas />
    </div>
  </section>
}
