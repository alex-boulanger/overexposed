import type { ReactNode } from 'react'
import { Icon, type UiGlyph } from './icons'

export function Tool({ icon, label, onClick, disabled, pressed, shortcut }: {
  icon: UiGlyph
  label: string
  onClick: () => void
  disabled?: boolean
  pressed?: boolean
  shortcut?: string
}) {
  return <button className="tool" aria-label={label} title={shortcut ? `${label} (${shortcut})` : label}
    aria-pressed={pressed} disabled={disabled} onClick={onClick}><Icon name={icon} /></button>
}

export function Toolbar({ children }: { children: ReactNode }) {
  return <div className="toolbar" role="toolbar" aria-label="Tools">{children}</div>
}

export const ToolGroup = ({ children, label }: { children: ReactNode; label: string }) =>
  <div className="tool-group" role="group" aria-label={label}>{children}</div>
