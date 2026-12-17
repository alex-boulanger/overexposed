import { StrictMode, useCallback, useEffect, useMemo, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { act, State, state as fetchState, Take } from './api'
import { Inspector } from './inspector'
import { Sheet } from './sheet'
import { Sources } from './sources'
import './style.css'
import { Blocks, Pane } from './win'

function App() {
  const [st, setSt] = useState<State | null>(null)
  const [down, setDown] = useState<string | null>(null)
  const [selected, setSelected] = useState<string | null>(new URLSearchParams(location.hash.slice(1)).get('take'))
  const [clips, setClips] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [pane, setPane] = useState<Pane>('sheet')

  const refresh = useCallback(async () => {
    try {
      setSt(await fetchState())
      setDown(null)
    } catch (e) {
      setDown(String(e))
    }
  }, [])

  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 1000)
    return () => clearInterval(t)
  }, [refresh])

  // every action: run it, show its error if any, refresh at once
  const run = useCallback(async <T,>(name: string, body: Record<string, unknown> = {}) => {
    setError(null)
    try {
      const r = await act<T>(name, body)
      refresh()
      return r
    } catch (e) {
      setError(String(e).replace(/^Error: /, ''))
      return undefined
    }
  }, [refresh])

  const take = useMemo(() => st?.takes.find(t => t.id === selected) ?? null, [st, selected])

  if (!st) {
    return (
      <div className="boot">
        <div className="boot-w">
          <div className="hd"><span className="tag">overexposed</span></div>
          <div className="wb">
            <p>{down ? 'le worker ne répond pas encore. si ça dure : .venv/bin/ovx serve' : 'démarrage…'}</p>
            <Blocks value={down ? 0.2 : 0.6} />
          </div>
        </div>
      </div>
    )
  }

  const select = (t: Take | null) => setSelected(t?.id ?? null)

  const focus = (p: Pane) => () => setPane(p)

  return (
    <div className="desk">
      <main className="main">
        <Sources st={st} clips={clips} setClips={setClips} run={run} active={pane === 'sources'} onFocus={focus('sources')} />
        <Sheet st={st} clips={clips} selected={selected} select={select} run={run} active={pane === 'sheet'} onFocus={focus('sheet')} />
        <Inspector st={st} take={take} select={select} run={run} active={pane === 'take'} onFocus={focus('take')} />
      </main>
      <footer className="status">
        {down && <span className="bad">worker injoignable</span>}
        {error && <span className="bad grow" onClick={() => setError(null)} title="Cliquer pour fermer">! {error}</span>}
        <Running st={st} />
        <span>file={st.queued}</span>
        <span>clips={clips.length}</span>
        <span>cache={(st.cache_bytes / 1e9).toFixed(2)}G <button className="link" onClick={() => confirm('Vider le cache ? Tout se recalcule au besoin.') && run('clear-cache')}>vider</button></span>
        <span className="sp" />
        {st.version && <span title="version du worker">v{st.version}</span>}
        <span title={st.home}>{st.home.replace(/^\/Users\/[^/]+/, '~')}</span>
      </footer>
    </div>
  )
}

function Running({ st }: { st: State }) {
  const running = Array.isArray(st.running) ? st.running : st.running ? [st.running] : []  // an older worker sent one id
  const ts = st.takes.filter(t => running.includes(t.id))
  if (!ts.length) return <span>au repos</span>
  return (
    <>
      {ts.map(t => {
        const p = t.progress
        return (
          <span key={t.id} className="run">
            ▶ {p.final ? 'final ' : ''}{p.label?.split('/')[1] ?? '…'}{p.of ? ` ${(p.step ?? 0) + 1}/${p.of}` : ''} <Blocks value={p.fraction ?? 0} n={6} />
          </span>
        )
      })}
    </>
  )
}

export type Run = <T = unknown>(name: string, body?: Record<string, unknown>) => Promise<T | undefined>

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
