import type { Progress } from './use-render'

/** Full-width render loader: always present so the layout never jumps. */
export function Meter({ progress, busy }: { progress?: Progress; busy: boolean }) {
  const fraction = busy ? Math.max(0, Math.min(1, progress?.fraction ?? 0)) : 0
  return <div className={`meter${busy ? ' is-busy' : ''}`} role="progressbar" aria-label="Render progress"
    aria-valuemin={0} aria-valuemax={100} aria-valuenow={busy ? Math.round(fraction * 100) : undefined}
    aria-valuetext={busy ? progress?.stage : 'Idle'}>
    <div className="meter-fill" style={{ width: `${fraction * 100}%` }} />
  </div>
}
