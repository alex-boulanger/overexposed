import type { Progress } from './use-render'

export function StatusBar({ error, notice, job, progress, cancelling, cancel }: {
  error: string
  notice: string
  job?: string
  progress?: Progress
  cancelling: boolean
  cancel: () => void
}) {
  if (!error && !job && !notice) return null
  return <div className={`render-status${error ? ' failure' : ''}`}>
    <span role={error ? 'alert' : 'status'}>{error || (progress ? cancelling ? 'Cancelling render…' : progress.stage : notice)}</span>
    {job && <div className="actions">
      <progress value={progress?.fraction ?? 0} max={1} aria-label="Render progress" />
      <button onClick={cancel} disabled={cancelling}>Cancel</button>
    </div>}
  </div>
}
