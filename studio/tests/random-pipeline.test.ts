import { expect, test } from 'bun:test'
import { definition, parseProject } from '../src/project'
import { randomPipeline, randomSeed } from '../src/random-pipeline'

const seeds = Array.from({ length: 200 }, (_, i) => i * 2654435761 % 2 ** 32)

test('the same seed gives the same pipeline', () => {
  for (const seed of seeds.slice(0, 20)) expect(randomPipeline(seed, '/clip.mp4')).toEqual(randomPipeline(seed, '/clip.mp4'))
})

test('every pipeline is a valid project with sampled settings in range', () => {
  for (const seed of seeds) {
    const project = parseProject(randomPipeline(seed, '/clip.mp4'))
    expect(project.nodes.find(n => n.kind === 'source')?.path).toBe('/clip.mp4')
    for (const node of project.nodes) {
      for (const [key, value] of Object.entries(node.params ?? {})) {
        const setting = definition[node.kind].settings![key]
        if (setting.type === 'choice') expect(setting.random).toContain(value as string)
        else if (setting.type !== 'boolean') {
          expect(value as number).toBeGreaterThanOrEqual(setting.random!.min)
          expect(value as number).toBeLessThanOrEqual(setting.random!.max)
        }
      }
    }
  }
})

test('random seeds differ from the previous one', () => {
  for (let i = 0; i < 20; i++) expect(randomSeed(i)).not.toBe(i)
})
