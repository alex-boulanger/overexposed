import { describe, expect, test } from 'bun:test'
import { definition, inputSlot, parseProject, portType, settingValue, starter, type Project } from '../src/project'

const clone = (): Project => JSON.parse(JSON.stringify(starter()))

describe('parseProject', () => {
  test('accepts the starter', () => {
    expect(parseProject(clone())).toEqual(starter())
  })

  test.each([
    ['schema version', (p: any) => { p.schema_version = 2 }],
    ['seed range', (p: any) => { p.seed = 2 ** 32 }],
    ['unknown kind', (p: any) => { p.nodes[0].kind = 'nope' }],
    ['duplicate id', (p: any) => { p.nodes[1].id = 'source' }],
    ['legacy intensity range', (p: any) => { p.nodes[2].intensity = 2 }],
    ['unknown setting', (p: any) => { p.nodes[1].params = { nope: 1 } }],
    ['setting range', (p: any) => { p.nodes[1].params = { density: 9 } }],
    ['choice value', (p: any) => { p.nodes[1].params = { layout: 'nope' } }],
    ['integer setting', (p: any) => { p.nodes.push({ id: 'g', kind: 'genloss', x: 0, y: 0, params: { passes: 1.5 } }) }],
    ['port type', (p: any) => { p.edges[0].output = 'audio' }],
    ['missing node', (p: any) => { p.edges[0].target = 'missing' }],
    ['double input', (p: any) => { p.edges.push({ ...p.edges[0] }) }],
    ['one-of input', (p: any) => {
      p.nodes.push({ id: 'events', kind: 'glitch_events', x: 0, y: 0 })
      p.edges.push({ source: 'events', output: 'events', target: 'datamosh', input: 'events' })
    }],
  ])('rejects %s', (_, mutate) => {
    const project = clone()
    mutate(project)
    expect(() => parseProject(project)).toThrow()
  })
})

test('ports and slots', () => {
  expect(portType('hud', 'outputs', 'overlay')).toBe('overlay')
  expect(portType('hud', 'outputs', 'toString')).toBeUndefined()
  expect(inputSlot('datamosh', 'events')).toBe('signals')
  expect(inputSlot('datamosh', 'video')).toBe('video')
})

test('settings fall back to legacy intensity, then defaults', () => {
  const spec = definition.datamosh.settings!.intensity
  expect(settingValue({ id: 'd', kind: 'datamosh', x: 0, y: 0 }, 'intensity', spec)).toBe(0.5)
  expect(settingValue({ id: 'd', kind: 'datamosh', x: 0, y: 0, intensity: 0.75 }, 'intensity', spec)).toBe(0.75)
  expect(settingValue({ id: 'd', kind: 'datamosh', x: 0, y: 0, intensity: 0.75, params: { intensity: 0.2 } }, 'intensity', spec)).toBe(0.2)
})
