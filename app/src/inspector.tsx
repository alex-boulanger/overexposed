import { useEffect, useMemo, useState } from 'react'
import { media, peek, stem, NodeDef, Param, Recipe, State, Step, Take } from './api'
import type { Run } from './main'
import { why } from './sheet'
import { Blocks, Group, Win } from './win'

export function Inspector({ st, take, select, run, active, onFocus }: {
  st: State; take: Take | null; select: (t: Take | null) => void; run: Run; active: boolean; onFocus: () => void
}) {
  const [draft, setDraft] = useState<Recipe | null>(null)
  const [drag, setDrag] = useState<number | null>(null)
  const nodes = useMemo(() => Object.fromEntries(st.nodes.map(n => [n.key, n])), [st.nodes])

  // a new selection: start editing a copy of its recipe
  useEffect(() => { setDraft(take ? structuredClone(take.recipe) : null) }, [take?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!take || !draft) {
    return (
      <Win head={<span className="dim">// prise</span>} active={active} onFocus={onFocus} className="right">
        <div className="well big-empty"><p>clique une prise pour la voir en grand et retoucher sa chaîne.</p></div>
        <Presets st={st} />
      </Win>
    )
  }

  const dirty = JSON.stringify(draft) !== JSON.stringify(take.recipe)
  const setSteps = (steps: Step[]) => setDraft({ ...draft, steps })
  const patch = (i: number, s: Partial<Step>) => setSteps(draft.steps.map((x, k) => k === i ? { ...x, ...s } : x))
  const move = (from: number, to: number) => {
    const steps = [...draft.steps]
    const [s] = steps.splice(from, 1)
    steps.splice(to, 0, s)
    setSteps(steps)
  }
  const add = (key: string) => key && setSteps([...draft.steps, { node: key, params: {}, seed: rand(), on: true }])
  const render = async () => {
    const t = await run<Take>('edit', { id: take.id, recipe: draft })
    if (t) select(t)
  }
  const busy = take.status === 'running' || take.status === 'queued'
  const finalBusy = take.final_status === 'running' || take.final_status === 'queued'

  const label = take.recipe.steps.filter(s => s.on).map(s => s.node.split('/')[1]).join('+') || 'clip brut'

  return (
    <Win head={<><span className="dim">// prise</span><span className="sp" /><span className="dim">seed={take.recipe.seed}</span></>} active={active} onFocus={onFocus} className="right">
      <div className="well player" style={{ aspectRatio: take.recipe.ratio.replace(':', '/') }}>
        {busy || finalBusy
          ? (
            <div className="snow live">
              {peek(take) && <img className={`peek ${take.progress.peek_src ? 'src' : ''}`} src={peek(take)!} alt="" />}
              {(!peek(take) || take.progress.peek_src) && <span className="scan" aria-hidden />}
              <div className="bar"><span>{take.progress.peek_src ? 'analyse ' : ''}{take.progress.final ? 'final ' : ''}{take.progress.label?.split('/')[1] ?? (take.status === 'queued' || take.final_status === 'queued' ? 'en attente' : '…')}</span> <Blocks value={take.progress.fraction ?? 0} /></div>
              <div className="frac" style={{ width: `${(take.progress.fraction ?? 0) * 100}%` }} />
            </div>
          )
          : take.status === 'done' && take.video
            ? <video key={take.video + take.seconds + (take.final ?? '')} src={media(take.final ?? take.video, take.seconds)} autoPlay muted loop controls playsInline />
            : <div className="snow"><span>{take.status === 'failed' ? 'échec du rendu' : 'pas encore rendue'}</span></div>}
        <div className="lab"><b className="hot">{label}</b></div>
      </div>
      <div className="facts">
        <span>{stem(take.recipe.clip)}</span>
        <span>{take.final ? '1080p final' : '540p brouillon'}</span>
        <span>{take.recipe.ratio}</span>
        {take.seconds ? <span>{take.seconds.toFixed(1)}s</span> : null}
        <span>{why(take.why)}</span>
        {take.final && <a onClick={() => run('reveal', { path: take.final })}>finder</a>}
      </div>
      {take.error && <div className="err" title={take.error}>{take.error.slice(0, 200)}</div>}

      <div className="acts">
        <button className={`btn ${take.kept ? 'on' : ''}`} aria-pressed={take.kept} onClick={() => run('keep', { id: take.id, kept: !take.kept })}>[K] {take.kept ? 'gardée' : 'garder'}</button>
        <button className="btn" onClick={() => run('more', { id: take.id, count: 4 })}>[M] plus comme ça</button>
        <button className="btn" onClick={() => run('vary', { id: take.id, count: 4 })}>[V] varier</button>
        {busy || finalBusy
          ? <button className="btn hot" onClick={() => run('cancel', { id: take.id })}>[■] arrêter</button>
          : <button className="btn" onClick={() => run('final', { id: take.id })}>[F] {take.final ? 'refaire le final' : 'rendu final'}</button>}
        {!take.kept && !busy && <button className="btn quiet" onClick={() => { select(null); run('forget', { id: take.id }) }}>[⌫] oublier</button>}
      </div>

      <Group name="chaîne" aside={dirty ? <span className="hot-t">modifiée</span> : 'glisser pour réordonner'} className="stack">
        {draft.steps.map((s, i) => {
          const n = nodes[s.node]
          return (
            <div key={i} className={`atom ${s.on ? '' : 'off'} ${drag === i ? 'dragging' : ''}`} draggable
              onDragStart={() => setDrag(i)} onDragEnd={() => setDrag(null)}
              onDragOver={e => { e.preventDefault(); if (drag !== null && drag !== i) { move(drag, i); setDrag(i) } }}>
              <div className="hd2">
                <span className="grip" aria-hidden>⋮</span>
                <span className="n">{s.node.split('/')[1]}</span>
                <span className="k">{n ? (n.look ? 'look' : n.kind) : 'pack absent'}</span>
                <span className="sp" />
                <button className="link" title="Nouveau seed" onClick={() => patch(i, { seed: rand() })}>seed</button>
                <button className="link" title={s.on ? 'Couper cet effet' : 'Remettre cet effet'} onClick={() => patch(i, { on: !s.on })}>{s.on ? 'on' : 'off'}</button>
                <button className="link" title="Retirer cet effet" onClick={() => setSteps(draft.steps.filter((_, k) => k !== i))}>×</button>
              </div>
              {n && s.on && Object.keys(n.params).length > 0 && (
                <div className="bd">
                  {Object.entries(n.params).map(([k, p]) => (
                    <Control key={k} name={k} p={p} value={k in s.params ? s.params[k] : p.default}
                      set={v => patch(i, { params: v === p.default ? omit(s.params, k) : { ...s.params, [k]: v } })} />
                  ))}
                </div>
              )}
            </div>
          )
        })}
        <AddNode nodes={st.nodes} add={add} />
        <div className="opts">
          <span className="dim">départ=</span><input className="num" type="number" min={0} step={0.5} value={draft.start} onChange={e => setDraft({ ...draft, start: +e.target.value })} /><span className="dim">s</span>
          <span className="dim">durée=</span><input className="num" type="number" min={0} max={60} step={0.5} placeholder="max" value={draft.length ?? ''} onChange={e => setDraft({ ...draft, length: +e.target.value || null })} /><span className="dim">s</span>
        </div>
        <div className="opts">
          <button className={`btn ${dirty ? 'hot' : ''}`} disabled={!dirty} onClick={render}>[↵] rendre cette version</button>
          <button className="btn quiet" disabled={!dirty} onClick={() => setDraft(structuredClone(take.recipe))}>annuler</button>
        </div>
        <code className="recipe">{take.chain}</code>
      </Group>
    </Win>
  )
}

function Control({ name, p, value, set }: { name: string; p: Param; value: unknown; set: (v: unknown) => void }) {
  const label = <span title={p.help}>{name.replace(/_/g, ' ')}</span>
  if (p.type === 'boolean') {
    return <label className="p">{label}<input type="checkbox" checked={Boolean(value)} onChange={e => set(e.target.checked)} /><span /></label>
  }
  if (p.type === 'choice') {
    return (
      <label className="p">{label}
        <select value={String(value)} onChange={e => set(p.choices!.find(c => String(c) === e.target.value))}>
          {p.choices!.map(c => <option key={String(c)}>{String(c)}</option>)}
        </select><span />
      </label>
    )
  }
  if (p.type === 'integer' || p.type === 'number') {
    const step = p.type === 'integer' ? 1 : ((p.max ?? 1) - (p.min ?? 0)) / 100
    const v = Number(value)
    return (
      <label className="p">{label}
        <input type="range" min={p.min} max={p.max} step={step} value={v}
          style={{ ['--p' as string]: `${(((v - (p.min ?? 0)) / ((p.max ?? 1) - (p.min ?? 0))) * 100).toFixed(1)}%` }}
          onChange={e => set(p.type === 'integer' ? Math.round(+e.target.value) : Math.round(+e.target.value * 1000) / 1000)} />
        <span className="v">{p.type === 'integer' ? v : v.toFixed(2)}</span>
      </label>
    )
  }
  return <label className="p">{label}<input value={String(value)} onChange={e => set(e.target.value)} /><span /></label>
}

function AddNode({ nodes, add }: { nodes: NodeDef[]; add: (key: string) => void }) {
  return (
    <select className="add" value="" onChange={e => add(e.target.value)}>
      <option value="">+ effet</option>
      {[...new Set(nodes.map(n => n.pack))].map(pack => (
        <optgroup key={pack} label={pack}>
          {nodes.filter(n => n.pack === pack).map(n => <option key={n.key} value={n.key}>{n.id}{n.look ? ' (look entier)' : ''} : {n.doc.split('\n')[0].slice(0, 60)}</option>)}
        </optgroup>
      ))}
    </select>
  )
}

function Presets({ st }: { st: State }) {
  return (
    <Group name="presets" aside="[P] en tire parfois un" className="stack">
      <ul className="presets">
        {st.presets.map(p => (
          <li key={p.key}><b>{p.key}</b> <span className="dim">{p.about}</span><code>{p.chain.map(c => c.split('/')[1]).join(' › ')}</code></li>
        ))}
      </ul>
      {Object.entries(st.packs).filter(([, e]) => e).map(([k, e]) => <div key={k} className="err">pack {k} ne charge pas : {e?.split('\n')[0]}</div>)}
    </Group>
  )
}

const rand = () => Math.floor(Math.random() * 1_000_000)
const omit = (o: Record<string, unknown>, k: string) => Object.fromEntries(Object.entries(o).filter(([x]) => x !== k))
