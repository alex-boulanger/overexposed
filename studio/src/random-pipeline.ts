import { definition, type GraphNode, type Kind, type Project, type SettingValue, type Wire } from './project'

export function randomSeed(previous: number): number {
  const roll = new Uint32Array(1)
  do {
    crypto.getRandomValues(roll)
  } while (roll[0] === previous)
  return roll[0]
}

export function randomPipeline(seed: number, path: GraphNode['path']): Project {
  let state = seed
  // Mulberry32 keeps the graph and its parameters reproducible from the project seed.
  function random() {
    state = (state + 0x6d2b79f5) >>> 0
    let value = Math.imul(state ^ (state >>> 15), state | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
  const pick = <T>(choices: readonly T[]): T => choices[Math.floor(random() * choices.length)]
  const between = (lo: number, hi: number, step: number) => {
    const ticks = Math.round((hi - lo) / step)
    return Number((lo + Math.floor(random() * (ticks + 1)) * step).toFixed(2))
  }
  const recipe = pick(['motion', 'hud', 'mix'] as const)
  const filter = pick(['chroma', 'genloss', 'feedback', 'wake'] as const)
  const analysis = recipe === 'hud' ? 'hud' : 'motion'
  function sampleSettings(kind: Kind): Record<string, SettingValue> {
    const values: Record<string, SettingValue> = {}
    for (const [key, setting] of Object.entries(definition[kind].settings ?? {})) {
      if (setting.type === 'boolean' || !setting.random) continue
      if (setting.type === 'choice') {
        values[key] = setting.random.length === 1 ? setting.random[0] : pick(setting.random)
      } else {
        values[key] = between(setting.random.min, setting.random.max, setting.step)
      }
    }
    return values
  }
  const randomized: Kind[] = ['datamosh', 'hud', 'chroma', 'genloss', 'feedback', 'wake', 'mix']
  const settings = Object.fromEntries(randomized.map(kind => [kind, sampleSettings(kind)]))

  const chain: Kind[] = random() < 0.5 ? [filter, 'datamosh'] : ['datamosh', filter]
  if (recipe === 'hud') chain.splice(random() < 0.35 ? chain.indexOf('datamosh') : chain.length, 0, 'composite')
  if (recipe === 'mix') chain.push('mix')
  chain.push('export')

  const nodes: GraphNode[] = [
    { id: 'source', kind: 'source', x: 0, y: 170, path },
    { id: analysis, kind: analysis, x: 235, y: 0, params: settings[analysis] },
    ...chain.map((kind, index) => ({ id: kind, kind, x: (index + 1) * 235, y: 170, params: settings[kind] })),
  ]
  const edges: Wire[] = [
    { source: 'source', output: 'video', target: analysis, input: 'video' },
    { source: analysis, output: 'signals', target: 'datamosh', input: 'signals' },
    { source: 'source', output: 'audio', target: 'export', input: 'audio' },
    ...chain.map((target, index) => ({
      source: index === 0 ? 'source' : chain[index - 1], output: 'video', target, input: 'video',
    })),
  ]
  if (recipe === 'hud') edges.push({ source: 'hud', output: 'overlay', target: 'composite', input: 'overlay' })
  if (recipe === 'mix') edges.push({ source: 'source', output: 'video', target: 'mix', input: 'blend' })
  return { schema_version: 1, seed, nodes, edges }
}
