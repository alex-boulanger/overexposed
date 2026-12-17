import { useEffect, useMemo, useState } from 'react'
import { media, peek, State, stem, Take } from './api'
import type { Run } from './main'
import { Blocks, Win } from './win'

const FAMILY: Record<string, string> = { all: 'tout', glitch: 'glitch', vision: 'vision', looks: 'looks' }

export function Sheet({ st, clips, selected, select, run, active, onFocus }: {
  st: State; clips: string[]; selected: string | null; select: (t: Take | null) => void; run: Run
  active: boolean; onFocus: () => void
}) {
  const [count, setCount] = useState(6)
  const [family, setFamily] = useState('all')
  const [ratio, setRatio] = useState('9:16')
  const [show, setShow] = useState<'all' | 'kept' | 'clips'>('all')

  const takes = useMemo(() => st.takes.filter(t =>
    show === 'kept' ? t.kept : show === 'clips' ? clips.includes(t.recipe.clip) : true), [st.takes, show, clips])

  // keyboard: ← → to move, K keep, M more like this, V vary, F final, ⌫ forget
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select, textarea')) return
      const i = takes.findIndex(t => t.id === selected)
      const t = takes[i]
      const cols = Math.max(1, Math.round((document.querySelector('.grid')?.clientWidth ?? 1000) / 160))
      const go = (k: number) => { const n = takes[Math.min(takes.length - 1, Math.max(0, (i < 0 ? 0 : i) + k))]; if (n) select(n) }
      if (e.key === 'ArrowRight') go(1)
      else if (e.key === 'ArrowLeft') go(-1)
      else if (e.key === 'ArrowDown') go(cols)
      else if (e.key === 'ArrowUp') go(-cols)
      else if (e.key === 'p' && clips.length) run('propose', { clips, count, family, ratio })
      else if (!t) return
      else if (e.key === 'k') run('keep', { id: t.id, kept: !t.kept })
      else if (e.key === 'm') run('more', { id: t.id, count: 4 })
      else if (e.key === 'v') run('vary', { id: t.id, count: 4 })
      else if (e.key === 'f') run('final', { id: t.id })
      else if ((e.key === 'Backspace' || e.key === 'Delete') && !t.kept) { go(1); run('forget', { id: t.id }) }
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [takes, selected, select, run, clips, count, family, ratio])

  const looks = useMemo(() => new Set(st.nodes.filter(n => n.look).map(n => n.key)), [st.nodes])
  const propose = () => run('propose', { clips, count, family, ratio })

  const kept = st.takes.filter(t => t.kept).length

  const head = (
    <>
      <button className="tag hot" onClick={propose} disabled={!clips.length}
        title={clips.length ? 'Tirer des chaînes au hasard sur les clips choisis (P)' : 'Choisis d’abord des clips à gauche'}>[P] proposer</button>
      <span className="opts">
        <span className="dim">×</span><input className="num" type="number" min={1} max={24} value={count} onChange={e => setCount(+e.target.value)} aria-label="Nombre de prises" />
        <span className="dim">famille=</span>
        <select value={family} onChange={e => setFamily(e.target.value)} aria-label="Famille d’effets">
          {st.families.map(f => <option key={f} value={f}>{FAMILY[f] ?? f}</option>)}
        </select>
        <span className="dim">format=</span>
        <select value={ratio} onChange={e => setRatio(e.target.value)} aria-label="Format">
          {['9:16', '4:5', '1:1', '16:9'].map(r => <option key={r}>{r}</option>)}
        </select>
        <span className="dim wide-only">brouillon=540p/12fps</span>
      </span>
      <span className="sp" />
      <span className="opts" role="tablist" aria-label="Afficher">
        <span className="dim">voir=</span>
        {([['all', 'toutes'], ['clips', 'ces clips'], ['kept', `gardées(${kept})`]] as const).map(([k, l], i) => (
          <span key={k}>{i > 0 && <span className="dim"> | </span>}
            <button role="tab" aria-selected={show === k} className={`opt ${show === k ? 'on' : ''}`} onClick={() => setShow(k)}>{l}</button>
          </span>
        ))}
      </span>
    </>
  )

  return (
    <Win head={head} active={active} onFocus={onFocus} className="center">
      <div className="grid">
        {takes.length === 0 && (
          <div className="empty">
            <p>{clips.length ? 'clique [P] proposer : la machine tire des chaînes au hasard sur tes clips.' : 'choisis des clips à gauche, puis [P] proposer.'}</p>
            <p className="dim">← → ↑ ↓ naviguer · [K] garder · [M] plus comme ça · [V] varier · [F] rendu final · [⌫] oublier</p>
          </div>
        )}
        {takes.map((t, i) => <Card key={t.id} n={i + 1} t={t} looks={looks} sel={t.id === selected} onClick={() => select(t)} run={run} />)}
      </div>
    </Win>
  )
}

function Card({ n, t, looks, sel, onClick, run }: { n: number; t: Take; looks: Set<string>; sel: boolean; onClick: () => void; run: Run }) {
  const p = t.progress
  const live = t.status === 'running' ? peek(t) : null
  const final = t.final_status === 'done' ? 'final' : t.final_status === 'running' || t.final_status === 'queued' ? 'final…' : null
  return (
    <div className={`take ${sel ? 'sel' : ''} ${t.status}`} onClick={onClick} aria-selected={sel}
      title={`${stem(t.recipe.clip)} · seed ${t.recipe.seed} · ${why(t.why)}`}>
      <div className="well" style={{ aspectRatio: t.recipe.ratio.replace(':', '/') }}>
        {t.status === 'done' && t.video
          ? <video src={media(t.video, t.seconds)} autoPlay muted loop playsInline />
          : (
            <div className="snow">
              {live && <img className={`peek ${p.peek_src ? 'src' : ''}`} src={live} alt="" />}
              {t.status === 'running' && (!live || p.peek_src) && <span className="scan" aria-hidden />}
              {t.status === 'queued' && <span>en attente</span>}
              {t.status === 'cancelled' && <span>annulée <a onClick={e => { e.stopPropagation(); run('retry', { id: t.id }) }}>relancer</a></span>}
              {t.status === 'failed' && <span className="bad" title={t.error ?? ''}>échec <a onClick={e => { e.stopPropagation(); run('retry', { id: t.id }) }}>relancer</a></span>}
            </div>
          )}
        <div className="lab"><b>{String(n).padStart(2, '0')}</b><Chain t={t} looks={looks} /></div>
        {t.status === 'running' && <div className="bar"><span>{p.peek_src ? 'analyse ' : ''}{p.label?.split('/')[1] ?? '…'}</span> <Blocks value={p.fraction ?? 0} /></div>}
        {t.status === 'running' && <div className="frac" style={{ width: `${(p.fraction ?? 0) * 100}%` }} />}
        <div className="tags">
          {final && <span className="tag">{final}</span>}
          <button className={`tag keep ${t.kept ? 'on' : ''}`} title={t.kept ? 'Ne plus garder (K)' : 'Garder (K)'}
            onClick={e => { e.stopPropagation(); run('keep', { id: t.id, kept: !t.kept }) }}>{t.kept ? 'gardée' : '[K] garder'}</button>
        </div>
      </div>
    </div>
  )
}

export function Chain({ t, looks }: { t: Take; looks: Set<string> }) {
  const steps = t.recipe.steps.filter(s => s.on)
  return (
    <span className="chain">
      {steps.length === 0 && <i>clip brut</i>}
      {steps.map((s, i) => (
        <i key={i} className={looks.has(s.node) ? 'look' : ''}>{s.node.split('/')[1]}</i>
      ))}
    </span>
  )
}

export function why(w: string) {
  if (w.startsWith('preset:')) return w.slice(7)
  if (w.startsWith('more:')) return 'plus comme ça'
  if (w.startsWith('vary:')) return 'variante'
  if (w.startsWith('edit:')) return 'retouche'
  return w === 'proposal' ? 'au hasard' : w
}
