import type { Edge } from '@xyflow/react'
import type { NodeRuntime } from './effect-node'
import { NodeGlyph } from './icons'
import type { Media } from './use-media'
import {
  categories, definition, fileName, formatSetting, settingValue, visibleSettings,
  type GraphNode, type Setting, type SettingValue,
} from './project'

export function Inspector({ node, nodes, edges, runtime, update, media, pickClip, desktop, busy }: {
  node?: GraphNode
  nodes: GraphNode[]
  edges: Edge[]
  runtime?: NodeRuntime
  update: (node: GraphNode, key: string, value: SettingValue) => void
  media?: Media
  pickClip: () => void
  desktop: boolean
  busy: boolean
}) {
  if (!node) return <div className="inspector-empty">Select a node to see its settings and connections.</div>
  const kind = definition[node.kind]
  const settings = visibleSettings(node)
  const layers = settings.filter(([, setting]) => setting.type === 'boolean' && setting.group === 'show')
  const rows = settings.filter(([, setting]) => !(setting.type === 'boolean' && setting.group === 'show'))
  const labelOf = (id: string) => {
    const other = nodes.find(n => n.id === id)
    return other ? definition[other.kind].label : id
  }

  function control([key, setting]: [string, Setting]) {
    const value = settingValue(node!, key, setting)
    const id = `setting-${key}`
    if (setting.type === 'boolean') {
      // HUD layers without an explicit switch follow the layout; Seeded leaves the choice to the seed.
      const inherited = setting.group === 'show' && node!.params?.[key] === undefined && key !== 'motion_arrows'
      const automatic = inherited && node!.params?.layout === 'seeded'
      const checked = !automatic && !(inherited && node!.params?.layout === 'motion') && value === true
      return <label className="check" key={key} title={automatic ? 'Chosen by the seeded layout' : undefined}>
        <input type="checkbox" checked={checked} aria-checked={automatic ? 'mixed' : checked}
          ref={input => { if (input) input.indeterminate = automatic }}
          onChange={event => update(node!, key, event.target.checked)} />
        <span>{setting.label}</span>
      </label>
    }
    if (setting.type === 'choice') return <tr key={key}>
      <th><label htmlFor={id}>{setting.label}</label></th>
      <td colSpan={2}><select id={id} value={String(value)} onChange={event => update(node!, key, event.target.value)}>
        {Object.entries(setting.choices).map(([choice, label]) => <option value={choice} key={choice}>{label}</option>)}
      </select></td>
    </tr>
    return <tr key={key}>
      <th><label htmlFor={id}>{setting.label}</label></th>
      <td><input id={id} type="range" min={setting.min} max={setting.max} step={setting.step} value={Number(value)}
        onChange={event => update(node!, key, Number(event.target.value))} /></td>
      <td className="value"><output htmlFor={id}>{formatSetting(setting, value)}</output></td>
    </tr>
  }

  return <div className="inspector">
    <div className="inspector-head">
      <span className="node-glyph"><NodeGlyph kind={node.kind} size={32} /></span>
      <div>
        <h2>{kind.label}</h2>
        <p>{kind.description}</p>
      </div>
      {runtime && <span className="inspector-number">{String(runtime.number).padStart(3, '0')}</span>}
    </div>

    {node.kind === 'source' && <fieldset className="group">
      <legend>Clip</legend>
      <p className="mono clip-path" title={node.path ?? undefined}>{node.path ? fileName(node.path) : 'No clip chosen'}</p>
      {media && <table className="props mono"><tbody>
        <tr><th>Frame</th><td>{media.width} × {media.height}</td></tr>
        <tr><th>Rate</th><td>{Number(media.fps.toFixed(3))} fps</td></tr>
        <tr><th>Length</th><td>{media.duration.toFixed(2)} s</td></tr>
        <tr><th>Audio</th><td>{media.has_audio ? 'Yes' : 'None'}</td></tr>
      </tbody></table>}
      <button onClick={pickClip} disabled={!desktop || busy}>{node.path ? 'Relink clip…' : 'Choose clip…'}</button>
    </fieldset>}

    {runtime?.locked
      ? <p className="inspector-note">{runtime.locked}</p>
      : rows.length + layers.length > 0 && <fieldset className="group">
        <legend>Settings</legend>
        {rows.length > 0 && <table className="props"><tbody>
          {rows.filter(([, setting]) => setting.type !== 'boolean').map(control)}
        </tbody></table>}
        {rows.filter(([, setting]) => setting.type === 'boolean').map(control)}
        {layers.length > 0 && <fieldset className="layers"><legend>Show</legend>{layers.map(control)}</fieldset>}
      </fieldset>}

    <fieldset className="group">
      <legend>Connections</legend>
      <table className="props mono"><tbody>
        {Object.entries(kind.inputs).map(([port, type]) => {
          const wire = edges.find(e => e.target === node.id && e.targetHandle === port)
          return <tr key={`in-${port}`}>
            <th><i className={`swatch type-${type}`} />{port}</th>
            <td>{wire ? `← ${labelOf(wire.source)}.${wire.sourceHandle}` : <span className="is-dim">Not connected</span>}</td>
          </tr>
        })}
        {Object.entries(kind.outputs).map(([port, type]) => {
          const count = edges.filter(e => e.source === node.id && e.sourceHandle === port).length
          return <tr key={`out-${port}`}>
            <th><i className={`swatch type-${type}`} />{port}</th>
            <td>{count ? `→ ${count} ${count === 1 ? 'input' : 'inputs'}` : <span className="is-dim">Not used</span>}</td>
          </tr>
        })}
      </tbody></table>
      {runtime && runtime.missing.length > 0 && <p className="inspector-note warn">Connect {runtime.missing.join(', ')} before rendering.</p>}
    </fieldset>

    <p className="inspector-meta mono">
      {categories[kind.category]}{runtime?.ms && `  ${runtime.ms.value.toFixed(1)} ms${runtime.ms.current ? '' : ' (before changes)'}`}
    </p>
  </div>
}

/** Shown when nothing is selected: the project's own settings and whether it can render. */
export function ProjectInspector({ name, dirty, path, seed, setSeed, validSeed, newSeed, media, clip, range, fps, blockers }: {
  name: string
  dirty: boolean
  path?: string
  seed: string
  setSeed: (seed: string) => void
  validSeed: boolean
  newSeed: () => void
  media?: Media
  clip?: string | null
  range: { start: string; length: string }
  fps?: number
  blockers: string[]
}) {
  return <div className="inspector">
    <div className="inspector-head">
      <div>
        <h2>{name}</h2>
        <p>{path ? (dirty ? 'Unsaved changes' : 'Saved') : 'Not saved yet'}</p>
      </div>
    </div>

    <fieldset className="group">
      <legend>Take</legend>
      <table className="props"><tbody>
        <tr>
          <th><label htmlFor="project-seed">Seed</label></th>
          <td><input id="project-seed" type="number" min="0" max="4294967295" step="1" value={seed}
            aria-invalid={!validSeed} onChange={event => setSeed(event.target.value)} /></td>
          <td className="value"><button className="push small" onClick={newSeed}>New seed</button></td>
        </tr>
      </tbody></table>
      {!validSeed && <p className="inspector-note warn">Use a whole number from 0 to 4,294,967,295.</p>}
    </fieldset>

    <fieldset className="group">
      <legend>Clip</legend>
      <p className="mono clip-path" title={clip ?? undefined}>{clip ? fileName(clip) : 'No clip chosen'}</p>
      {media && <table className="props mono"><tbody>
        <tr><th>Frame</th><td>{media.width} × {media.height}</td></tr>
        <tr><th>Rate</th><td>{Number(media.fps.toFixed(3))} fps</td></tr>
        <tr><th>Length</th><td>{media.duration.toFixed(2)} s</td></tr>
        <tr><th>Audio</th><td>{media.has_audio ? 'Yes' : 'None'}</td></tr>
      </tbody></table>}
    </fieldset>

    <fieldset className="group">
      <legend>Preview</legend>
      <table className="props mono"><tbody>
        <tr><th>Frame</th><td>540 × 960</td></tr>
        <tr><th>Rate</th><td>{fps ? `${Number(fps.toFixed(3))} fps` : '—'}</td></tr>
        <tr><th>Range</th><td>{range.start || '—'} s for {range.length || '—'} s</td></tr>
      </tbody></table>
    </fieldset>

    <fieldset className="group">
      <legend>Render</legend>
      {blockers.length
        ? <ul className="blockers">{blockers.map(blocker => <li key={blocker}>{blocker}</li>)}</ul>
        : <p className="ready-line">Ready to render.</p>}
    </fieldset>
  </div>
}
