import catalog from '../../src/overexposed_studio/node_catalog.json'

export type Kind = keyof typeof catalog
export type PortType = 'video' | 'audio' | 'overlay' | 'signals' | 'events'
export type SettingValue = number | string | boolean
export type Setting = { label: string; when?: { mode: string } } & (
  { type: 'number' | 'integer'; default: number; min: number; max: number; step: number; unit?: string; random?: { min: number; max: number } } |
  { type: 'choice'; default: string; choices: Record<string, string>; random?: string[] } |
  { default: boolean; type: 'boolean'; group?: 'show' }
)
export type Category = 'input' | 'motion' | 'vision' | 'mosh' | 'composite' | 'audio' | 'output'
export const categories: Record<Category, string> = {
  input: 'Input', motion: 'Motion', vision: 'Vision', mosh: 'Mosh', composite: 'Composite', audio: 'Audio', output: 'Output',
}
type Definition = {
  label: string
  category: Category
  description: string
  inputs: Record<string, PortType>
  outputs: Record<string, PortType>
  oneOfInputs?: string[]
  optional?: string[]
  settings?: Record<string, Setting>
}

export const definition = catalog as Record<Kind, Definition>

export type GraphNode = {
  id: string
  kind: Kind
  x: number
  y: number
  path?: string | null
  intensity?: number | null
  params?: Record<string, SettingValue>
}
export type Wire = { source: string; output: string; target: string; input: string }
export type Project = { schema_version: 1; seed: number; nodes: GraphNode[]; edges: Wire[] }

export const fileName = (path: string) => path.split('/').pop() || path
export const wireId = (wire: Wire) => JSON.stringify([wire.source, wire.output, wire.target, wire.input])

export function settingValue(node: GraphNode, key: string, setting: Setting): SettingValue {
  return node.params?.[key] ?? (node.kind === 'datamosh' && key === 'intensity' ? node.intensity : null) ?? setting.default
}

export function visibleSettings(node: GraphNode): [string, Setting][] {
  const settings = definition[node.kind].settings ?? {}
  const mode = settings.mode && settingValue(node, 'mode', settings.mode)
  return Object.entries(settings).filter(([, setting]) => !setting.when || setting.when.mode === mode)
}

export function formatSetting(setting: Setting, value: SettingValue): string {
  if (setting.type === 'boolean') return value ? 'On' : 'Off'
  if (setting.type === 'choice') return setting.choices[String(value)] ?? String(value)
  if (setting.unit === '%') return `${Math.round(Number(value) * 100)}%`
  return `${value}${setting.unit ?? ''}`
}

/** Inputs that must be wired before the node can render; each one-of group counts once. */
export function missingInputs(kind: Kind, wired: (port: string) => boolean): string[] {
  const { inputs, oneOfInputs = [], optional = [] } = definition[kind]
  const missing = Object.keys(inputs).filter(port => !oneOfInputs.includes(port) && !optional.includes(port) && !wired(port))
  if (oneOfInputs.length && !oneOfInputs.some(wired)) missing.push(oneOfInputs.join(' or '))
  return missing
}

export function portType(kind: Kind, side: 'inputs' | 'outputs', port: string): PortType | undefined {
  const ports = definition[kind][side]
  return Object.hasOwn(ports, port) ? ports[port] : undefined
}

export function inputSlot(kind: Kind, port: string): string {
  const alternatives = definition[kind].oneOfInputs
  return alternatives?.includes(port) ? alternatives[0] : port
}

export function starter(): Project {
  return {
    schema_version: 1, seed: 7,
    nodes: [
      { id: 'source', kind: 'source', x: 0, y: 176 },
      { id: 'hud', kind: 'hud', x: 240, y: 0 },
      { id: 'datamosh', kind: 'datamosh', x: 240, y: 240, intensity: 0.75 },
      { id: 'composite', kind: 'composite', x: 480, y: 128 },
      { id: 'export', kind: 'export', x: 720, y: 128 },
    ],
    edges: [
      { source: 'source', output: 'video', target: 'hud', input: 'video' },
      { source: 'source', output: 'video', target: 'datamosh', input: 'video' },
      { source: 'hud', output: 'signals', target: 'datamosh', input: 'signals' },
      { source: 'hud', output: 'overlay', target: 'composite', input: 'overlay' },
      { source: 'datamosh', output: 'video', target: 'composite', input: 'video' },
      { source: 'composite', output: 'video', target: 'export', input: 'video' },
      { source: 'source', output: 'audio', target: 'export', input: 'audio' },
    ],
  }
}

export function parseProject(value: unknown): Project {
  const p = value as Project
  if (!p || p.schema_version !== 1 || !Number.isInteger(p.seed) || p.seed < 0 || p.seed > 4294967295 ||
      !Array.isArray(p.nodes) || !Array.isArray(p.edges) || p.nodes.length > 100 || p.edges.length > 200) {
    throw new Error('This file is not a supported Studio project.')
  }
  const nodes = new Map<string, GraphNode>()
  for (const n of p.nodes) {
    if (!n || !Object.hasOwn(definition, n.kind) || typeof n.id !== 'string' || !n.id || n.id.length > 80 ||
        nodes.has(n.id) || !Number.isFinite(n.x) || !Number.isFinite(n.y) ||
        (n.path != null && typeof n.path !== 'string') ||
        (n.intensity != null && (!Number.isFinite(n.intensity) || n.intensity < 0 || n.intensity > 1))) {
      throw new Error('This project has an invalid node.')
    }
    if (n.params !== undefined) {
      if (!n.params || typeof n.params !== 'object' || Array.isArray(n.params)) {
        throw new Error('This project has invalid node settings.')
      }
      const specs = definition[n.kind].settings ?? {}
      for (const [key, value] of Object.entries(n.params)) {
        const setting = Object.hasOwn(specs, key) ? specs[key] : undefined
        const valid = setting && (setting.type === 'boolean' ? typeof value === 'boolean' : setting.type === 'choice' ?
          typeof value === 'string' && Object.hasOwn(setting.choices, value) :
          typeof value === 'number' && Number.isFinite(value) && value >= setting.min && value <= setting.max &&
          (setting.type !== 'integer' || Number.isInteger(value)))
        if (!valid) throw new Error(`Invalid ${key} for ${definition[n.kind].label}.`)
      }
    }
    nodes.set(n.id, n)
  }
  const targets = new Set<string>()
  for (const w of p.edges) {
    const source = w && nodes.get(w.source)
    const target = w && nodes.get(w.target)
    const input = JSON.stringify([w?.target, target && inputSlot(target.kind, w.input)])
    const out = source && portType(source.kind, 'outputs', w.output)
    if (!source || !target || !out || out !== portType(target.kind, 'inputs', w.input) || targets.has(input)) {
      throw new Error('This project has an invalid connection.')
    }
    targets.add(input)
  }
  return p
}
