import { createContext, useContext } from 'react'
import { BaseEdge, EdgeLabelRenderer, getSmoothStepPath, type EdgeProps } from '@xyflow/react'

const pad = 5

/** Lets a wire offer to insert a node on itself. */
export const WireContext = createContext<{
  insert: (wire: string, point: { x: number; y: number }) => void
  canInsert: (wire: string) => boolean
  hovered?: string
  hover: (wire?: string) => void
}>({ insert: () => {}, canInsert: () => false, hover: () => {} })

/** Orthogonal signal route with square solder pads where it meets each socket, and an insert button midway. */
function Wire({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, interactionWidth, selected }: EdgeProps) {
  const [path, midX, midY] = getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 0, offset: 16 })
  const { insert, canInsert, hovered, hover } = useContext(WireContext)
  return <>
    <BaseEdge id={id} path={path} interactionWidth={interactionWidth} />
    <rect className="solder" x={sourceX - pad / 2 + 4} y={sourceY - pad / 2} width={pad} height={pad} />
    <rect className="solder" x={targetX - pad / 2 - 4} y={targetY - pad / 2} width={pad} height={pad} />
    {(hovered === id || selected) && canInsert(id) && <EdgeLabelRenderer>
      {/* The label layer sits above every wire, so a neighbouring wire never covers the button. */}
      <button className="wire-add nodrag nopan" aria-label="Insert a node on this wire" title="Insert a node here"
        style={{ transform: `translate(-50%, -50%) translate(${midX}px, ${midY}px)` }}
        onPointerEnter={() => hover(id)} onPointerLeave={() => hover(undefined)}
        onClick={event => { event.stopPropagation(); insert(id, { x: event.clientX, y: event.clientY }) }}>
        <svg width="8" height="8" viewBox="0 0 8 8" shapeRendering="crispEdges" aria-hidden><path d="M0 3h8v2H0zM3 0h2v8H3z" /></svg>
      </button>
    </EdgeLabelRenderer>}
  </>
}

export const edgeTypes = { wire: Wire }
