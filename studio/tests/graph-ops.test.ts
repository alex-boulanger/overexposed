import { describe, expect, test } from 'bun:test'
import {
  canAdd, canAttach, canRouteStarter, connect, entities, hasCycle, insertNode, isValidConnection, isVideoFilter, maxNodes,
  reaches, removeNodes, routeStarter, sameWiring, splice, toEdge, toNode, toWire, withoutNodes,
} from '../src/graph-ops'
import { starter, type Wire } from '../src/project'

const project = starter()
const nodes = project.nodes
const edges = project.edges.map(toEdge)
const ids = new Set(nodes.map(n => n.id))
const link = (source: string, output: string, target: string, input: string) =>
  ({ source, sourceHandle: output, target, targetHandle: input })
const into = (list: ReturnType<typeof toEdge>[], target: string, input = 'video') =>
  list.filter(e => e.target === target && e.targetHandle === input).map(e => e.source)

describe('wires', () => {
  test('round-trip between wires and edges', () => {
    for (const wire of project.edges) expect(toWire(toEdge(wire))).toEqual(wire)
  })

  test('entities take positions from the canvas', () => {
    const node = { ...toNode(nodes[0]), position: { x: 12, y: 34 } }
    expect(entities([node])[0]).toMatchObject({ id: 'source', x: 12, y: 34 })
  })

  test('reachability and cycles', () => {
    expect(reaches(edges, 'source', 'export')).toBe(true)
    expect(reaches(edges, 'export', 'source')).toBe(false)
    expect(hasCycle(edges)).toBe(false)
    expect(hasCycle([...edges, { source: 'export', target: 'source' }])).toBe(true)
  })

  test('connections must match port types and stay acyclic', () => {
    expect(isValidConnection(nodes, edges, link('source', 'video', 'composite', 'video'))).toBe(true)
    expect(isValidConnection(nodes, edges, link('source', 'audio', 'composite', 'video'))).toBe(false)
    expect(isValidConnection(nodes, edges, link('datamosh', 'video', 'datamosh', 'video'))).toBe(false)
    expect(isValidConnection(nodes, edges, link('composite', 'video', 'datamosh', 'video'))).toBe(false)
    expect(isValidConnection(nodes, edges, link('source', 'video', 'missing', 'video'))).toBe(false)
  })

  test('connecting replaces the wire in the same input slot', () => {
    const next = connect(nodes, edges, link('source', 'video', 'composite', 'video'))!
    expect(into(next, 'composite')).toEqual(['source'])
    expect(next).toHaveLength(edges.length)
  })

  test('events replace signals on a one-of input', () => {
    const withEvents = [...nodes, { id: 'events', kind: 'glitch_events' as const, x: 0, y: 0 }]
    const next = connect(withEvents, edges, link('events', 'events', 'datamosh', 'events'))!
    expect(into(next, 'datamosh', 'signals')).toEqual([])
    expect(into(next, 'datamosh', 'events')).toEqual(['events'])
  })
})

describe('adding nodes', () => {
  const canvas = nodes.map(toNode)

  test('only one source and export', () => {
    expect(canAdd(nodes, 'source')).toBe(false)
    expect(canAdd(nodes, 'export')).toBe(false)
    expect(canAdd(nodes, 'chroma')).toBe(true)
  })

  const wire = (source: string, target: string) => edges.find(e => e.source === source && e.target === target)!.id

  test('a new node splices onto a wire of a type it passes through', () => {
    expect(isVideoFilter('chroma')).toBe(true)
    const next = insertNode(canvas, edges, 'chroma', { x: 1, y: 2 }, 'new', { splice: wire('datamosh', 'composite') })
    expect(next.nodes.filter(n => n.selected).map(n => n.id)).toEqual(['new'])
    expect(into(next.edges, 'new')).toEqual(['datamosh'])
    expect(into(next.edges, 'composite')).toEqual(['new'])
    const audio = insertNode(canvas, edges, 'audio_glitch', { x: 0, y: 0 }, 'new', { splice: wire('source', 'export') })
    expect(into(audio.edges, 'export', 'audio')).toEqual(['new'])
  })

  test('a node that cannot pass the wire type is added unwired', () => {
    expect(canAttach(nodes, edges, 'mix', { splice: wire('hud', 'composite') })).toBe(false)
    const next = insertNode(canvas, edges, 'mix', { x: 0, y: 0 }, 'new', { splice: wire('hud', 'composite') })
    expect(next.edges).toEqual(edges)
  })

  test('a node dropped from an output is fed by it', () => {
    expect(canAttach(nodes, edges, 'chroma', { from: { node: 'datamosh', port: 'video' } })).toBe(true)
    expect(canAttach(nodes, edges, 'chroma', { from: { node: 'source', port: 'audio' } })).toBe(false)
    const next = insertNode(canvas, edges, 'chroma', { x: 0, y: 0 }, 'new', { from: { node: 'datamosh', port: 'video' } })
    expect(into(next.edges, 'new')).toEqual(['datamosh'])
    expect(into(next.edges, 'composite')).toEqual(['datamosh'])
  })

  test('a node dropped from an input feeds it, replacing the old wire', () => {
    const next = insertNode(canvas, edges, 'chroma', { x: 0, y: 0 }, 'new', { to: { node: 'composite', port: 'video' } })
    expect(into(next.edges, 'composite')).toEqual(['new'])
    expect(into(next.edges, 'new')).toEqual([])
  })

  test('an existing unwired node splices only when it does not make a cycle', () => {
    const extra = [...nodes, { id: 'loose', kind: 'chroma' as const, x: 0, y: 0 }]
    expect(into(splice(extra, edges, 'loose', wire('composite', 'export'))!, 'export')).toEqual(['loose'])
    expect(splice(extra, edges, 'loose', wire('hud', 'composite'))).toBeUndefined()
    expect(splice(nodes, edges, 'composite', wire('datamosh', 'composite'))).toBeUndefined()
  })

  test('node limit', () => {
    const many = Array.from({ length: maxNodes }, (_, i) => toNode({ id: String(i), kind: 'chroma', x: 0, y: 0 }))
    expect(() => insertNode(many, [], 'chroma', { x: 0, y: 0 }, 'new')).toThrow()
  })

  test('deleting a node reconnects its chain by port type', () => {
    const healed = removeNodes(nodes, edges, new Set(['datamosh']), true)
    expect(into(healed, 'composite')).toEqual(['source'])
    expect(healed.some(e => e.source === 'datamosh' || e.target === 'datamosh')).toBe(false)
    const chain = removeNodes(nodes, edges, new Set(['datamosh', 'composite']), true)
    expect(into(chain, 'export')).toEqual(['source'])
    const hud = removeNodes(nodes, edges, new Set(['hud']), true)
    expect(hud.some(e => e.source === 'hud' || e.target === 'hud')).toBe(false)
    expect(hud.length).toBe(edges.length - 3)
  })

  test('deleting without healing leaves the gap', () => {
    expect(into(removeNodes(nodes, edges, new Set(['datamosh']), false), 'composite')).toEqual([])
  })

  test('removing nodes removes their wires', () => {
    expect(withoutNodes(edges, new Set(['datamosh'])).some(e => e.source === 'datamosh' || e.target === 'datamosh')).toBe(false)
  })
})

describe('starter route', () => {
  test('moves datamosh after the HUD and back', () => {
    expect(canRouteStarter(ids, edges)).toBe(true)
    const after = routeStarter(ids, edges, true)!
    expect(into(after, 'composite')).toEqual(['source'])
    expect(into(after, 'datamosh')).toEqual(['composite'])
    expect(into(after, 'export')).toEqual(['datamosh'])
    expect(canRouteStarter(ids, after)).toBe(true)
    const before = routeStarter(ids, after, false)!
    expect(sameWiring(before.map(toWire), project.edges)).toBe(true)
  })

  test('unavailable once rewired', () => {
    const rewired = connect(nodes, edges, link('source', 'video', 'export', 'video'))!
    expect(canRouteStarter(ids, rewired)).toBe(false)
    expect(routeStarter(ids, rewired, true)).toBeUndefined()
  })

  test('wiring comparison ignores order', () => {
    const wires: Wire[] = [...project.edges].reverse()
    expect(sameWiring(wires, project.edges)).toBe(true)
    expect(sameWiring(wires.slice(1), project.edges)).toBe(false)
  })
})
