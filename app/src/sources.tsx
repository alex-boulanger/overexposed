import { useEffect, useRef, useState } from 'react'
import { fileName, State, thumb } from './api'
import type { Run } from './main'
import { Group, Win } from './win'

const inTauri = '__TAURI_INTERNALS__' in window

type Cut = 'harvest' | 'parts' | 'whole'

export function Sources({ st, clips, setClips, run, active, onFocus }: {
  st: State; clips: string[]; setClips: (c: string[]) => void; run: Run; active: boolean; onFocus: () => void
}) {
  const [source, setSource] = useState('')
  const [cut, setCut] = useState<Cut>('harvest')
  const [parts, setParts] = useState(4)
  const [length, setLength] = useState(15)
  const [over, setOver] = useState(false)
  const [open, setOpen] = useState<string | null>(st.sources[0]?.name ?? null)

  const bring = async (what: string) => {
    if (!what.trim()) return
    await run('get', { source: what.trim(), cut, parts, length, count: 5 })
    setSource('')
  }

  const bringRef = useRef(bring)
  bringRef.current = bring

  // a file dropped on the window (Tauri gives real paths)
  useEffect(() => {
    if (!inTauri) return
    let off: (() => void) | undefined
    import('@tauri-apps/api/webview').then(({ getCurrentWebview }) =>
      getCurrentWebview().onDragDropEvent(e => {
        if (e.payload.type === 'over' || e.payload.type === 'enter') setOver(true)
        else if (e.payload.type === 'leave') setOver(false)
        else if (e.payload.type === 'drop') {
          setOver(false)
          for (const p of e.payload.paths) bringRef.current(p)
        }
      }).then(u => { off = u }))
    return () => off?.()
  }, [])

  const pick = async () => {
    const { open } = await import('@tauri-apps/plugin-dialog')
    const f = await open({ multiple: false, filters: [{ name: 'Vidéo', extensions: ['mp4', 'mov', 'm4v', 'webm', 'mkv', 'avi'] }] })
    if (typeof f === 'string') bring(f)
  }

  // a job that just finished: open its source and choose its clips
  const lastDone = st.jobs.find(j => j.status === 'done')
  useEffect(() => {
    if (lastDone?.name) {
      setOpen(lastDone.name)
      setClips(lastDone.clips)
    }
  }, [lastDone?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (c: string) => setClips(clips.includes(c) ? clips.filter(x => x !== c) : [...clips, c])

  const nClips = st.sources.reduce((n, s) => n + s.clips.length, 0)

  return (
    <Win head={<span className="tag">overexposed</span>} active={active} onFocus={onFocus} className={`left ${over ? 'over' : ''}`}>
      <Group name="importer">
        <label className="prompt">
          <span aria-hidden>&gt;</span>
          <input value={source} placeholder="lien youtube ou fichier" aria-label="Lien YouTube ou chemin d’une vidéo"
            onChange={e => setSource(e.target.value)} onKeyDown={e => e.key === 'Enter' && bring(source)} />
        </label>
        <div className="opts" role="radiogroup" aria-label="Découpe">
          <span className="dim">coupe=</span>
          {(['harvest', 'parts', 'whole'] as Cut[]).map(c => (
            <button key={c} role="radio" aria-checked={cut === c} className={`opt ${cut === c ? 'on' : ''}`} onClick={() => setCut(c)}>
              {c === 'harvest' ? 'extraits' : c === 'parts' ? 'parts' : 'entière'}
            </button>
          ))}
        </div>
        <div className="opts">
          {cut === 'harvest' && <><span className="dim">len=</span><input className="num" type="number" min={3} max={60} value={length} onChange={e => setLength(+e.target.value)} /><span className="dim">s</span></>}
          {cut === 'parts' && <><span className="dim">n=</span><input className="num" type="number" min={2} max={20} value={parts} onChange={e => setParts(+e.target.value)} /></>}
          <span className="sp" />
          <button className="btn" onClick={() => bring(source)} disabled={!source.trim()}>importer</button>
        </div>
        {inTauri && <p className="hint">ou <a onClick={pick}>parcourir</a>, ou glisser une vidéo sur la fenêtre</p>}
      </Group>

      {st.jobs.filter(j => j.status !== 'done').map(j => (
        <div key={j.id} className={`job ${j.status}`}>
          <span>{fileName(j.source).slice(0, 34)}</span>
          <span className={j.status === 'running' ? 'dim' : 'bad'}>{j.status === 'running' ? j.message : `échec : ${j.message}`}</span>
        </div>
      ))}

      {st.sources.length === 0 && (
        <Group name="clips"><p className="hint">importe une vidéo : ses clips apparaissent ici. clique un clip pour le choisir.</p></Group>
      )}
      {st.sources.map(s => {
        const all = s.clips.length > 0 && s.clips.every(c => clips.includes(c))
        const isOpen = open === s.name
        return (
          <Group key={s.name} name={`clips · ${s.name} (${s.clips.length})`} aside={
            <>
              <button className="link" onClick={() => setOpen(isOpen ? null : s.name)}>{isOpen ? 'replier' : 'voir'}</button>
              {s.clips.length > 0 && (
                <button className="link" onClick={() => setClips(all ? clips.filter(c => !s.clips.includes(c)) : [...new Set([...clips, ...s.clips])])}>
                  {all ? 'aucun' : 'tous'}
                </button>
              )}
            </>
          }>
            {isOpen && (
              <div className="clips">
                {s.clips.map((c, i) => (
                  <button key={c} className={`clip ${clips.includes(c) ? 'on' : ''}`} onClick={() => toggle(c)} title={fileName(c)} aria-pressed={clips.includes(c)}>
                    <img src={thumb(c)} loading="lazy" alt="" />
                    <span>{String(i + 1).padStart(2, '0')}</span>
                  </button>
                ))}
              </div>
            )}
          </Group>
        )
      })}

      <p className="folder dim">sources={st.sources.length} clips={nClips} prises={st.takes.length} rendus={st.renders}</p>
    </Win>
  )
}
