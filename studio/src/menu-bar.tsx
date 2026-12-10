import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'

export type MenuItem = 'separator' | {
  label: string
  action: () => void
  shortcut?: string
  disabled?: boolean
  checked?: boolean
}
export type Menu = { label: string; items: MenuItem[] }

export function MenuBar({ menus, trailing }: { menus: Menu[]; trailing?: ReactNode }) {
  const [open, setOpen] = useState<number>()
  const bar = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (open === undefined) return
    const close = (event: PointerEvent) => { if (!bar.current?.contains(event.target as Node)) setOpen(undefined) }
    document.addEventListener('pointerdown', close)
    return () => document.removeEventListener('pointerdown', close)
  }, [open])

  const titles = () => [...bar.current?.querySelectorAll<HTMLButtonElement>('.menu-title') ?? []]
  const items = () => [...bar.current?.querySelectorAll<HTMLButtonElement>('.menu-list [role^=menuitem]:not(:disabled)') ?? []]
  const focusItem = (index: number) => requestAnimationFrame(() => {
    const list = items()
    list.at(index % Math.max(1, list.length))?.focus()
  })
  function show(index: number, focus?: 'first' | 'title') {
    const next = (index + menus.length) % menus.length
    setOpen(next)
    if (focus === 'first') focusItem(0)
    if (focus === 'title') titles()[next]?.focus()
  }
  function close() {
    const index = open
    setOpen(undefined)
    if (index !== undefined) titles()[index]?.focus()
  }

  function onTitleKey(event: KeyboardEvent, index: number) {
    if (['ArrowDown', 'Enter', ' '].includes(event.key)) { event.preventDefault(); show(index, 'first') }
    else if (event.key === 'ArrowRight') { event.preventDefault(); open === undefined ? titles()[(index + 1) % menus.length]?.focus() : show(index + 1, 'title') }
    else if (event.key === 'ArrowLeft') { event.preventDefault(); open === undefined ? titles().at(index - 1)?.focus() : show(index - 1, 'title') }
    else if (event.key === 'Escape') close()
  }

  function onListKey(event: KeyboardEvent, index: number) {
    const list = items()
    const at = list.indexOf(document.activeElement as HTMLButtonElement)
    if (event.key === 'ArrowDown') { event.preventDefault(); list[(at + 1) % list.length]?.focus() }
    else if (event.key === 'ArrowUp') { event.preventDefault(); list.at(at - 1)?.focus() }
    else if (event.key === 'ArrowRight') { event.preventDefault(); show(index + 1, 'first') }
    else if (event.key === 'ArrowLeft') { event.preventDefault(); show(index - 1, 'first') }
    else if (event.key === 'Escape' || event.key === 'Tab') { event.preventDefault(); close() }
  }

  return <div className="menubar" role="menubar" aria-label="Application menu" ref={bar}>
    {menus.map((menu, index) => <div className="menu" key={menu.label}>
      <button className="menu-title" role="menuitem" aria-haspopup="menu" aria-expanded={open === index}
        tabIndex={index === 0 ? 0 : -1}
        onClick={() => open === index ? setOpen(undefined) : show(index)}
        onPointerEnter={() => { if (open !== undefined && open !== index) show(index) }}
        onKeyDown={event => onTitleKey(event, index)}>{menu.label}</button>
      {open === index && <div className="menu-list" role="menu" aria-label={menu.label} onKeyDown={event => onListKey(event, index)}>
        {menu.items.map((item, i) => item === 'separator'
          ? <div className="menu-separator" role="separator" key={i} />
          : <button key={item.label} role={item.checked === undefined ? 'menuitem' : 'menuitemcheckbox'}
            aria-checked={item.checked} disabled={item.disabled}
            onClick={() => { setOpen(undefined); item.action() }}>
            <span className="menu-check" aria-hidden>{item.checked ? '✓' : ''}</span>
            <span>{item.label}</span>
            <kbd>{item.shortcut}</kbd>
          </button>)}
      </div>}
    </div>)}
    {trailing && <div className="menubar-trailing">{trailing}</div>}
  </div>
}
