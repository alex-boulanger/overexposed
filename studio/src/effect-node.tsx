import { Handle, Position, type NodeProps } from '@xyflow/react'
import type { CanvasNode } from './graph-ops'
import { SettingsButton } from './node-settings'
import { definition, fileName } from './project'

function EffectNode({ data: { entity }, selected }: NodeProps<CanvasNode>) {
  const kind = definition[entity.kind]
  return (
    <div className={`effect ${selected ? 'selected' : ''}`}>
      <div className={`effect-title kind-${entity.kind}`}>
        <i /><strong>{kind.label}</strong>
        {kind.settings && <SettingsButton node={entity} />}
      </div>
      <div className="effect-detail">
        {entity.kind === 'source' ? (entity.path ? fileName(entity.path) : 'Choose a clip') :
          kind.description}
      </div>
      <div className="ports">
        <div>
          {Object.entries(kind.inputs).map(([port, type]) => (
            <div className="port input" key={port}>
              <Handle type="target" id={port} position={Position.Left} className={`port-${type}`} />
              {port}
            </div>
          ))}
        </div>
        <div>
          {Object.entries(kind.outputs).map(([port, type]) => (
            <div className="port output" key={port}>
              {port}
              <Handle type="source" id={port} position={Position.Right} className={`port-${type}`} />
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export const nodeTypes = { effect: EffectNode }
