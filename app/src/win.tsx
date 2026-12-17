import type { ReactNode } from 'react'

export type Pane = 'sources' | 'sheet' | 'take'

/** A column: a header line, then its content. No frame. */
export function Win({ head, active, onFocus, className = '', children }: {
  head: ReactNode; active: boolean; onFocus: () => void; className?: string; children: ReactNode
}) {
  return (
    <section className={`col ${className} ${active ? 'active' : ''}`} onMouseDown={onFocus}>
      <header className="hd">{head}</header>
      <div className="wb">{children}</div>
    </section>
  )
}

/** A named part of a column: `// name  aside`. */
export function Group({ name, aside, children, className = '' }: { name: string; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`grp ${className}`}>
      <div className="lbl">// {name}{aside !== undefined && <span className="aside">{aside}</span>}</div>
      {children}
    </section>
  )
}

/** Progress as type: ▮▮▮▯▯▯▯▯▯▯ 38% */
export function Blocks({ value, n = 10 }: { value: number; n?: number }) {
  const v = Math.max(0, Math.min(1, value))
  const lit = Math.round(v * n)
  return (
    <span className="blocks" role="progressbar" aria-valuenow={Math.round(v * 100)} aria-valuemin={0} aria-valuemax={100}>
      <b>{'▮'.repeat(lit)}</b>{'▯'.repeat(n - lit)} {Math.round(v * 100)}%
    </span>
  )
}
