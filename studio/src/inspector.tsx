import type { NodeRuntime } from './effect-node'
import { NodeGlyph } from './icons'
import {
  categories, definition, formatSetting, settingValue, visibleSettings,
  type GraphNode, type Setting, type SettingValue,
} from './project'

export function Inspector({ node, runtime, update }: {
  node?: GraphNode
  runtime?: NodeRuntime
  update: (node: GraphNode, key: string, value: SettingValue) => void
}) {
  if (!node) return <div className="inspector-empty">Select a node to see its settings and connections.</div>
  const kind = definition[node.kind]
  const settings = visibleSettings(node)
  const layers = settings.filter(([, setting]) => setting.type === 'boolean' && setting.group === 'show')
  const rows = settings.filter(([, setting]) => !(setting.type === 'boolean' && setting.group === 'show'))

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

    {node.kind === 'source' && <p className="inspector-note">Choose the clip and its preview range in the Source strip.</p>}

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

    {runtime && runtime.missing.length > 0 && <p className="inspector-note warn">Connect {runtime.missing.join(', ')} before rendering.</p>}

    <p className="inspector-meta mono">
      {categories[kind.category]}{runtime?.ms && `  ${runtime.ms.value.toFixed(1)} ms${runtime.ms.current ? '' : ' (before changes)'}`}
    </p>
  </div>
}

/** Shown when nothing is selected: the project's own settings and whether it can render. */
export function ProjectInspector({ name, dirty, path, seed, setSeed, validSeed, newSeed, blockers }: {
  name: string
  dirty: boolean
  path?: string
  seed: string
  setSeed: (seed: string) => void
  validSeed: boolean
  newSeed: () => void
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
      <legend>Render</legend>
      {blockers.length
        ? <ul className="blockers">{blockers.map(blocker => <li key={blocker}>{blocker}</li>)}</ul>
        : <p className="ready-line">Ready to render.</p>}
    </fieldset>
  </div>
}
