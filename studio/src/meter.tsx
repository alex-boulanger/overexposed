import type { Progress } from './use-render'

export type PlannedNode = { id: string; number: number; label: string }

/**
 * Full-width render loader, always present so the layout never jumps.
 * While rendering it splits into one segment per node the job runs, filled from the worker's own reports:
 * finished nodes are exposed solid, the running one cycles its dither, the rest wait.
 */
export function Meter({ progress, busy, plan }: { progress?: Progress; busy: boolean; plan: PlannedNode[] }) {
  const fraction = busy ? Math.max(0, Math.min(1, progress?.fraction ?? 0)) : 0
  const done = progress?.timings ?? {}
  // Finished nodes in the order the worker ran them, then the running one, then the rest by number.
  const order = [
    ...Object.keys(done).map(id => plan.find(node => node.id === id)).filter(node => node !== undefined),
    ...plan.filter(node => !(node.id in done) && node.id === progress?.node),
    ...plan.filter(node => !(node.id in done) && node.id !== progress?.node),
  ]
  const started = busy && (progress?.node || Object.keys(done).length > 0)
  return <div className={`meter${busy ? ' is-busy' : ''}${busy && !started ? ' is-waiting' : ''}`} role="progressbar" aria-label="Render progress"
    aria-valuemin={0} aria-valuemax={100} aria-valuenow={busy ? Math.round(fraction * 100) : undefined}
    aria-valuetext={busy ? progress?.stage : 'Idle'}>
    {started && order.map(node => {
      const state = node.id in done ? 'done' : node.id === progress?.node ? 'running' : 'waiting'
      return <div className={`meter-segment is-${state}`} key={node.id} title={`${node.label} ${String(node.number).padStart(3, '0')}`}>
        <span className="mono">{String(node.number).padStart(3, '0')}</span>
      </div>
    })}
  </div>
}
