import { createContext, useContext } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import type { CanvasNode } from './graph-ops'
import { Activity, NodeGlyph } from './icons'
import { definition, fileName, formatSetting, settingValue, visibleSettings } from './project'

export type NodeState = 'running' | 'failed' | 'unwired' | 'cached' | 'stale' | 'idle'
export type NodeRuntime = {
  number: number
  state: NodeState
  /** Measured wall time from the worker; `current` is false once the graph has changed since. */
  ms?: { value: number; current: boolean }
  still?: string
  missing: string[]
  locked?: string
}
export const NodeRuntimeContext = createContext<Map<string, NodeRuntime>>(new Map())

const stateLabels: Record<NodeState, string> = {
  running: 'Running', failed: 'Failed', unwired: 'Unwired', cached: 'Rendered', stale: 'Changed', idle: 'Ready',
}
const maxReadout = 4

function EffectNode({ id, data: { entity }, selected }: NodeProps<CanvasNode>) {
  const kind = definition[entity.kind]
  const runtime = useContext(NodeRuntimeContext).get(id)
  const state = runtime?.state ?? 'idle'
  const readout = visibleSettings(entity).filter(([, setting]) => setting.type !== 'boolean').slice(0, maxReadout)
  return (
    <div className={`node node-${kind.category} is-${state}${selected ? ' is-selected' : ''}`}>
      <div className="node-title">
        <span className="node-glyph"><NodeGlyph kind={entity.kind} /></span>
        <strong>{kind.label}</strong>
        {runtime && <span className="node-number">{String(runtime.number).padStart(3, '0')}</span>}
      </div>
      {runtime?.still && <div className="node-still"><img src={runtime.still} alt="" draggable={false} /></div>}
      <div className="node-body">
        {entity.kind === 'source'
          ? <div className="node-detail" title={entity.path ?? undefined}>{entity.path ? fileName(entity.path) : 'No clip chosen'}</div>
          : readout.length === 0 && <div className="node-detail">{kind.description}</div>}
        {runtime?.locked
          ? <div className="node-detail">{runtime.locked}</div>
          : readout.length > 0 && <dl className="node-readout">
            {readout.map(([key, setting]) => <div key={key}>
              <dt>{setting.label}</dt><dd>{formatSetting(setting, settingValue(entity, key, setting))}</dd>
            </div>)}
          </dl>}
      </div>
      <div className="node-ports">
        <div>
          {Object.entries(kind.inputs).map(([port, type]) => (
            <div className={`port port-in type-${type}`} key={port}>
              <Handle type="target" id={port} position={Position.Left} className={`socket socket-${type}`} />
              {port}
            </div>
          ))}
        </div>
        <div>
          {Object.entries(kind.outputs).map(([port, type]) => (
            <div className={`port port-out type-${type}`} key={port}>
              {port}
              <Handle type="source" id={port} position={Position.Right} className={`socket socket-${type}`} />
            </div>
          ))}
        </div>
      </div>
      <div className="node-foot">
        <span className={runtime?.ms && !runtime.ms.current ? 'is-dim' : undefined}
          title={runtime?.ms ? 'Wall time in the last render' : undefined}>
          {runtime?.ms ? `${runtime.ms.value.toFixed(1)} ms` : '—'}
        </span>
        <span className="node-state" title={state === 'unwired' ? `Connect ${runtime?.missing.join(', ')}` : undefined}>
          {state === 'running' && <Activity />}{stateLabels[state]}
        </span>
      </div>
    </div>
  )
}

export const nodeTypes = { effect: EffectNode }
