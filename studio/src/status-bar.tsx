import type { Progress } from './use-render'

/** App state only: what is happening, what the last render cost, how big the graph is. */
export function StatusBar({ error, notice, progress, busy, cancelling, runningLabel, lastRender, counts }: {
  error: string
  notice: string
  progress?: Progress
  busy: boolean
  cancelling: boolean
  runningLabel?: string
  lastRender?: number
  counts: { nodes: number; wires: number }
}) {
  const percent = progress ? ` ${Math.round(progress.fraction * 100)}%` : ''
  const message = error || (busy ? (cancelling ? 'Cancelling render…' : `${runningLabel ?? progress?.stage ?? 'Rendering'}${percent ? ` —${percent}` : ''}. Press Esc to cancel.`) : notice || 'Ready')
  return <footer className="statusbar">
    <div className={`status-cell status-message${error ? ' is-error' : busy ? ' is-busy' : ''}`} role={error ? 'alert' : 'status'}>
      <span>{message}</span>
    </div>
    <div className="status-cell mono" title="Sum of node times in the last render">{lastRender === undefined ? 'Not rendered yet' : `Last render ${lastRender.toFixed(0)} ms`}</div>
    <div className="status-cell mono">{counts.nodes} nodes, {counts.wires} wires</div>
  </footer>
}
