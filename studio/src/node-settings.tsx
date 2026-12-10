import { createContext, useContext, useLayoutEffect, useRef } from 'react'
import { definition, settingValue, type GraphNode, type Setting, type SettingValue } from './project'

export type SettingsAnchor = { nodeId: string; button: HTMLButtonElement }
export const NodeSettingsContext = createContext<{
  anchor?: SettingsAnchor
  editable: (node: GraphNode) => boolean
  toggle: (anchor: SettingsAnchor) => void
} | null>(null)

export function SettingsButton({ node }: { node: GraphNode }) {
  const settings = useContext(NodeSettingsContext)
  if (!settings?.editable(node)) return null
  const expanded = settings.anchor?.nodeId === node.id
  return <button type="button" className="effect-settings nodrag nopan" aria-label={`${definition[node.kind].label} settings`}
    title="Settings" aria-haspopup="dialog" aria-expanded={expanded} aria-controls={expanded ? 'node-settings' : undefined}
    onClick={event => {
      if (expanded) event.currentTarget.focus({ preventScroll: true })
      settings.toggle({ nodeId: node.id, button: event.currentTarget })
    }}>⚙︎</button>
}

export function NodeSettingsPopover({ node, anchor, update, close }: {
  node: GraphNode
  anchor: HTMLButtonElement
  update: (node: GraphNode, key: string, value: SettingValue) => void
  close: () => void
}) {
  const popover = useRef<HTMLDivElement>(null)
  const definitionEntry = definition[node.kind]
  const settings = definitionEntry.settings ?? {}
  const mode = settings.mode && settingValue(node, 'mode', settings.mode)
  const visible = Object.entries(settings).filter(([, setting]) => !setting.when || setting.when.mode === mode)
  const layers = visible.filter(([, setting]) => setting.type === 'boolean' && setting.group === 'show')

  useLayoutEffect(() => {
    const panel = popover.current
    const canvas = anchor.closest('.graph-canvas')
    if (!panel || !canvas) return
    const place = () => {
      const bounds = canvas.getBoundingClientRect()
      const button = anchor.getBoundingClientRect()
      const gap = 8
      panel.style.maxWidth = `${bounds.width - 2 * gap}px`
      panel.style.maxHeight = `${bounds.height - 2 * gap}px`
      const { offsetWidth: width, offsetHeight: height } = panel
      const x = button.right + gap + width <= bounds.right ? button.right + gap : button.left - gap - width
      panel.style.left = `${Math.max(bounds.left + gap, Math.min(x, bounds.right - width - gap))}px`
      panel.style.top = `${Math.max(bounds.top + gap, Math.min(button.top, bounds.bottom - height - gap))}px`
    }
    anchor.focus({ preventScroll: true })
    panel.showPopover()
    place()
    panel.focus({ preventScroll: true })
    const observer = new ResizeObserver(place)
    observer.observe(canvas)
    observer.observe(panel)
    window.addEventListener('resize', place)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', place)
    }
  }, [anchor])

  function control([key, setting]: [string, Setting]) {
    const value = settingValue(node, key, setting)
    if (setting.type === 'boolean') {
      const inherited = setting.group === 'show' && node.params?.[key] === undefined && key !== 'motion_arrows'
      const automatic = inherited && node.params?.layout === 'seeded'
      const checked = !automatic && !(inherited && node.params?.layout === 'motion') && value === true
      return <label className="settings-toggle" key={key} title={automatic ? 'Chosen by the seeded layout' : undefined}>
        <input type="checkbox" checked={checked} aria-checked={automatic ? 'mixed' : checked}
          ref={input => { if (input) input.indeterminate = automatic }}
          onChange={event => update(node, key, event.target.checked)} />
        {setting.label}
      </label>
    }
    if (setting.type === 'choice') return <label className="field" key={key}>{setting.label}
      <select value={String(value)} onChange={event => update(node, key, event.target.value)}>
        {Object.entries(setting.choices).map(([choice, label]) => <option value={choice} key={choice}>{label}</option>)}
      </select>
    </label>
    const display = setting.unit === '%' ? Math.round(Number(value) * 100) + '%' : value + (setting.unit ?? '')
    return <label className="field slider" key={key}>{setting.label}
      <input type="range" min={setting.min} max={setting.max} step={setting.step} value={Number(value)}
        onChange={event => update(node, key, Number(event.target.value))} />
      <output>{display}</output>
    </label>
  }

  return <div ref={popover} popover="auto" id="node-settings" className="node-settings" role="dialog"
    aria-labelledby="node-settings-title" tabIndex={-1} onToggle={event => { if (event.newState === 'closed') close() }}>
    <div className="sidebar-heading">
      <h2 id="node-settings-title">{definitionEntry.label}</h2>
      <button type="button" className="settings-close" aria-label="Close settings" onClick={() => popover.current?.hidePopover()}>×</button>
    </div>
    {layers.length > 0 && <fieldset className="settings-layers"><legend>Show</legend>{layers.map(control)}</fieldset>}
    {visible.filter(([, setting]) => !(setting.type === 'boolean' && setting.group === 'show')).map(control)}
  </div>
}
