import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { ask, open, save } from '@tauri-apps/plugin-dialog'
import { About } from './about'
import { NodeRuntimeContext, type NodeRuntime } from './effect-node'
import { reaches } from './graph-ops'
import { GraphPanel } from './graph-panel'
import { Icon } from './icons'
import { Inspector, ProjectInspector } from './inspector'
import { Library } from './library'
import { MenuBar, type Menu } from './menu-bar'
import { Meter } from './meter'
import { Monitor } from './monitor'
import { definition, fileName, missingInputs, parseProject, starter, type Kind, type Project } from './project'
import { QuickAdd } from './quick-add'
import { Panel, Shell, useLayout } from './shell'
import { StatusBar } from './status-bar'
import { Timeline, type Range } from './timeline'
import { Tool, ToolGroup, Toolbar } from './toolbar'
import { useMediaProbe } from './use-media'
import { usePlayback } from './use-playback'
import { useProject } from './use-project'
import { errorText, maxPreviewLength, useRender, type PreviewMode } from './use-render'
import '@fontsource/ibm-plex-mono/latin-400.css'
import '@fontsource/ibm-plex-mono/latin-500.css'
import '@fontsource/space-grotesk/latin-500.css'
import '@fontsource/space-grotesk/latin-700.css'
import '@xyflow/react/dist/style.css'
import './style.css'

const projectFilters = [{ name: 'Overexposed project', extensions: ['json'] }]
const mediaFilters = [{ name: 'Video', extensions: ['mp4', 'mov', 'mkv', 'm4v', 'webm', 'avi'] }]
const appTitle = 'Overexposed Studio'
const preview = { width: 540, height: 960, maxFps: 12 }
const isMac = typeof navigator !== 'undefined' && /Mac/.test(navigator.platform)
const mod = isMac ? '⌘' : 'Ctrl+'

function App() {
  const desktop = isTauri()
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [previewMode, setPreviewMode] = useState<PreviewMode>('preview')
  const [range, setRange] = useState<Range>({ start: '0', length: '3' })
  const fileDialog = useRef(false)
  const [quickAdd, setQuickAdd] = useState<{ x: number; y: number }>()
  const [about, setAbout] = useState(false)
  const flow = useReactFlow()
  const layout = useLayout()
  const playback = usePlayback()
  const graph = useProject<PreviewMode>()
  const render = useRender({ error: setError, notice: setNotice })
  const clip = graph.source?.path
  const { media, revision, reprobe } = useMediaProbe(clip, desktop, {
    onStart: () => setRange(current => ({ ...current, start: '0' })),
    onError: problem => setError(errorText(problem)),
  })

  const selected = graph.selected
  const previewNode = previewMode === 'still' ? selected : undefined
  const shown = previewMode === 'still' ? (selected ? render.stills.get(selected.id) : undefined) : render.preview
  const previewKey = JSON.stringify([
    graph.seed, graph.project.nodes.map(({ x: _x, y: _y, ...node }) => node), graph.project.edges,
    range.start, range.length, revision,
  ])
  const ready = Boolean(clip) && Boolean(media) && graph.validSeed
  const validRange = range.start !== '' && range.length !== '' && Number(range.start) >= 0 &&
    Number(range.start) < (media?.duration ?? 0) && Number(range.length) > 0 && Number(range.length) <= maxPreviewLength
  const busy = Boolean(render.job)
  const previewFps = media ? Math.min(media.fps, preview.maxFps) : undefined
  const playable = Boolean(shown && previewMode === 'preview' && playback.ready)
  const lastRender = render.timings && Object.values(render.timings.values).reduce((sum, ms) => sum + ms, 0)

  const runtime = new Map<string, NodeRuntime>(graph.project.nodes.map((node, index) => {
    const wired = (port: string) => graph.edges.some(e => e.target === node.id && e.targetHandle === port)
    const missing = missingInputs(node.kind, wired)
    const still = render.stills.get(node.id)
    const ms = render.timings?.values[node.id]
    const state = render.running === node.id ? 'running'
      : render.failed === node.id && error ? 'failed'
      : missing.length ? 'unwired'
      : still ? (still.key === previewKey ? 'cached' : 'stale')
      : 'idle'
    return [node.id, {
      number: index + 1, state, missing, still: still?.url,
      ms: ms === undefined ? undefined : { value: ms, current: render.timings!.key === previewKey },
      locked: node.kind === 'datamosh' && wired('events') ? 'Intensity follows the connected Glitch events node.' : undefined,
    }]
  }))

  const target = previewNode ?? graph.project.nodes.find(n => n.kind === 'export')
  const blockers: string[] = []
  if (!desktop) blockers.push('Open the desktop app to render local media.')
  if (!clip) blockers.push('Choose a clip.')
  else if (!media) blockers.push('Wait for the clip to load.')
  if (!graph.validSeed) blockers.push('Use a whole-number seed.')
  if (media && !validRange) blockers.push(`Set a start inside the clip and a length up to ${maxPreviewLength} s.`)
  if (previewMode === 'still' && !selected) blockers.push('Select a node to render its still.')
  if (previewMode === 'preview' && !target) blockers.push('Add an export node.')
  for (const node of graph.project.nodes) {
    const missing = runtime.get(node.id)?.missing ?? []
    if (target && missing.length && (node.id === target.id || reaches(graph.edges, node.id, target.id))) {
      blockers.push(`Connect ${missing.join(', ')} on ${definition[node.kind].label}.`)
    }
  }
  const canRender = !busy && blockers.length === 0

  function addAt(kind: Kind, point?: { x: number; y: number }) {
    const canvas = document.querySelector('.graph')?.getBoundingClientRect()
    if (!canvas) return
    const at = point ?? { x: canvas.left + canvas.width / 2, y: canvas.top + canvas.height / 2 }
    try {
      graph.addNode(kind, flow.screenToFlowPosition({ x: at.x - 104, y: at.y - 40 }))
      setError('')
    } catch (problem) { setError(errorText(problem)) }
  }

  function route(afterHud: boolean) {
    try {
      graph.route(afterHud)
      setError('')
    } catch (problem) { setError(errorText(problem)) }
  }

  async function pickClip() {
    if (!desktop) return
    try {
      const result = await open({ filters: mediaFilters })
      if (typeof result !== 'string') return
      setError('')
      reprobe()
      graph.setSourcePath(result)
    } catch (problem) { setError(errorText(problem)) }
  }

  function loadProject(project: Project, target?: string) {
    graph.load(project, target)
    reprobe()
    render.clear()
    setPreviewMode('preview')
    setNotice('')
    setError('')
  }

  async function openProject() {
    try {
      if (graph.dirty && !await ask('Open a different project and discard unsaved changes?', { title: appTitle })) return
      const result = await open({ filters: projectFilters })
      if (typeof result !== 'string') return
      loadProject(parseProject(await invoke('read_project', { path: result })), result)
    } catch (problem) { setError(errorText(problem)) }
  }

  async function newProject() {
    try {
      if (graph.dirty && !await ask('Start a new project and discard unsaved changes?', { title: appTitle })) return
      loadProject(starter())
    } catch (problem) { setError(errorText(problem)) }
  }

  async function saveProject() {
    if (!graph.validSeed) { setError('Use a whole-number seed from 0 to 4,294,967,295.'); return }
    try {
      const target = graph.path ?? await save({ filters: projectFilters, defaultPath: 'Untitled.overexposed.json' })
      if (!target) return
      await invoke('write_project', { path: target, project: graph.project })
      graph.markSaved(target)
      setError('')
      setNotice('Project saved.')
    } catch (problem) { setError(errorText(problem)) }
  }

  function randomizePipeline() {
    graph.randomize(previewMode)
    setPreviewMode('preview')
    setError('')
    setNotice('Generated a new pipeline.')
  }

  function undoRandomPipeline() {
    const view = graph.undoRandom()
    if (view === undefined) return
    setPreviewMode(view)
    setError('')
    setNotice('Restored the previous pipeline.')
  }

  const startRender = (mode: PreviewMode | 'export', nodeId?: string) => render.run(
    graph.project, previewKey, mode, { start: Number(range.start), length: Number(range.length) }, nodeId,
  )
  /** Renders what the Monitor shows: the pipeline range, or the selected node as a still. */
  const renderCurrent = () => {
    if (!canRender) return
    if (previewMode === 'still' && selected) void startRender('still', selected.id)
    else void startRender('preview')
  }

  async function exportVideo() {
    if (ready) await startRender('export')
    else setError(graph.validSeed ? 'Choose a source clip before exporting.' : 'Enter a valid project seed before exporting.')
  }

  async function guarded(action: () => Promise<void> | void) {
    if (render.isBusy() || fileDialog.current) return
    fileDialog.current = true
    try { await action() } finally { fileDialog.current = false }
  }

  const typing = (target: EventTarget | null) =>
    target instanceof HTMLElement && (target.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName))

  const shortcut = useEffectEvent((event: KeyboardEvent) => {
    const command = event.metaKey || event.ctrlKey
    const key = event.key.toLowerCase()
    if (command && !event.altKey) {
      const actions: Record<string, () => Promise<void> | void> = event.shiftKey
        ? { e: exportVideo }
        : { n: newProject, o: openProject, s: saveProject, l: pickClip }
      if (actions[key]) { event.preventDefault(); void guarded(actions[key]) }
      // Keep the webview from reloading or zooming like a browser page.
      if (['r', '=', '-', '+', '0', 'p'].includes(key)) event.preventDefault()
      return
    }
    if (event.key === 'F5') { event.preventDefault(); renderCurrent() }
    else if (event.key === 'Escape' && busy && !(event.target as Element).closest?.('.menubar, .quick-add, dialog')) void render.cancel()
    else if (key === 'a' && !typing(event.target) && !quickAdd && !about) {
      event.preventDefault()
      openQuickAdd()
    }
  })
  useEffect(() => {
    const keys = (event: KeyboardEvent) => shortcut(event)
    const menu = (event: MouseEvent) => { if (!typing(event.target)) event.preventDefault() }
    window.addEventListener('keydown', keys)
    window.addEventListener('contextmenu', menu)
    return () => {
      window.removeEventListener('keydown', keys)
      window.removeEventListener('contextmenu', menu)
    }
  }, [])

  const title = `${graph.name}${graph.dirty ? ' *' : ''}`
  useEffect(() => {
    document.title = `${title} — Overexposed Studio`
    if (desktop) void getCurrentWindow().setTitle(document.title).catch(() => {})
  }, [title, desktop])

  // The Node tab follows the selection whenever the selected node already has a still.
  const selectedId = selected?.id
  useEffect(() => {
    if (selectedId && render.stills.has(selectedId)) setPreviewMode('still')
  }, [selectedId])

  function openQuickAdd(point?: { x: number; y: number }) {
    const canvas = document.querySelector('.graph')?.getBoundingClientRect()
    if (!canvas) return
    setQuickAdd(point ?? { x: canvas.left + canvas.width / 2 - 128, y: canvas.top + canvas.height / 3 })
  }

  const selection = () => ({ nodes: flow.getNodes().filter(n => n.selected), edges: flow.getEdges().filter(e => e.selected) })
  const menus: Menu[] = [
    { label: 'File', items: [
      { label: 'New project', shortcut: `${mod}N`, action: () => void guarded(newProject), disabled: busy },
      { label: 'Open project…', shortcut: `${mod}O`, action: () => void guarded(openProject), disabled: busy || !desktop },
      { label: 'Save project', shortcut: `${mod}S`, action: () => void guarded(saveProject), disabled: busy || !desktop },
      'separator',
      { label: clip ? 'Relink clip…' : 'Choose clip…', shortcut: `${mod}L`, action: () => void guarded(pickClip), disabled: busy || !desktop },
      { label: 'Export MP4…', shortcut: `${mod}⇧E`, action: () => void guarded(exportVideo), disabled: busy || !desktop },
    ] },
    { label: 'Edit', items: [
      { label: 'Undo random pipeline', action: undoRandomPipeline, disabled: !graph.canUndo || busy },
      { label: 'Delete selection', shortcut: '⌫', action: () => void flow.deleteElements(selection()),
        disabled: !graph.nodes.some(n => n.selected) && !graph.edges.some(e => e.selected) },
    ] },
    { label: 'Graph', items: [
      { label: 'Add node…', shortcut: 'A', action: () => openQuickAdd() },
      { label: 'Random pipeline', action: randomizePipeline, disabled: busy },
      { label: 'New seed', action: graph.randomizeSeed },
      'separator',
      { label: 'Glitch before HUD', action: () => route(false), disabled: !graph.canRoute },
      { label: 'Glitch after HUD', action: () => route(true), disabled: !graph.canRoute },
      'separator',
      { label: 'Fit graph to view', action: () => void flow.fitView({ padding: graph.fitPadding, maxZoom: 1 }) },
    ] },
    { label: 'Render', items: [
      { label: previewMode === 'still' ? 'Render node still' : 'Render preview', shortcut: 'F5', action: renderCurrent, disabled: !canRender },
      { label: 'Cancel render', shortcut: 'Esc', action: () => void render.cancel(), disabled: !busy || render.cancelling },
      'separator',
      { label: 'Show pipeline output', action: () => setPreviewMode('preview'), checked: previewMode === 'preview' },
      { label: 'Show selected node', action: () => setPreviewMode('still'), checked: previewMode === 'still' },
    ] },
    { label: 'View', items: [
      { label: 'Node library', action: () => layout.toggle('libraryOpen'), checked: layout.layout.libraryOpen },
      { label: 'Inspector', action: () => layout.toggle('inspectorOpen'), checked: layout.layout.inspectorOpen },
      { label: 'Timeline', action: () => layout.toggle('timelineOpen'), checked: layout.layout.timelineOpen },
      'separator',
      { label: 'Reset layout', action: layout.reset },
    ] },
    { label: 'Help', items: [
      { label: 'About Overexposed Studio', action: () => setAbout(true) },
    ] },
  ]

  const monitorTitle = previewMode === 'preview' ? 'Pipeline output'
    : previewNode ? `${definition[previewNode.kind].label} ${String(runtime.get(previewNode.id)?.number ?? 0).padStart(3, '0')}`
    : 'No node selected'
  const emptyMonitor = <p>{
    !desktop ? 'Open the desktop app to render local media.'
    : !clip ? 'Choose a clip from the toolbar to start.'
    : previewMode === 'still' ? (selected ? 'Press F5 to render a still of this node.' : 'Select a node, then press F5 to render its still.')
    : 'Press F5 to render the preview range.'
  }</p>

  const renderLabel = previewMode === 'still' ? 'Render still' : 'Render preview'
  return <NodeRuntimeContext.Provider value={runtime}>
    <Shell control={layout}
      menu={<MenuBar menus={menus} trailing={<span className="project-title" title={graph.path}>{title}</span>} />}
      toolbar={<Toolbar>
        <ToolGroup label="Clip">
          <button className="clip-chip" onClick={() => void guarded(pickClip)} disabled={busy || !desktop}
            title={clip ? `${clip}\nClick to relink (${mod}L)` : `Choose a clip (${mod}L)`}>
            <Icon name="clip" />
            <span>{clip ? fileName(clip) : 'Choose a clip…'}</span>
          </button>
        </ToolGroup>
        <ToolGroup label="Graph">
          <Tool icon="add" label="Add node" shortcut="A" onClick={() => openQuickAdd()} />
          <Tool icon="random" label="Random pipeline" onClick={randomizePipeline} disabled={busy} />
          <Tool icon="undo" label="Undo random pipeline" onClick={undoRandomPipeline} disabled={!graph.canUndo || busy} />
          <Tool icon="fit" label="Fit graph to view" onClick={() => void flow.fitView({ padding: graph.fitPadding, maxZoom: 1 })} />
        </ToolGroup>
        <ToolGroup label="Render">
          {busy
            ? <button className="push render-button" onClick={() => void render.cancel()} disabled={render.cancelling} title="Cancel render (Esc)">
                <Icon name="stop" /><span>{render.cancelling ? 'Cancelling…' : 'Cancel'}</span>
              </button>
            : <button className="push primary render-button" onClick={renderCurrent} disabled={!canRender}
                title={canRender ? `${renderLabel} (F5)` : blockers.join('\n')}>
                <Icon name={previewMode === 'still' ? 'still' : 'render'} /><span>{renderLabel}</span>
              </button>}
        </ToolGroup>
        <ToolGroup label="Export">
          <Tool icon="export" label="Export MP4" shortcut={`${mod}⇧E`} onClick={() => void guarded(exportVideo)} disabled={busy || !desktop} />
        </ToolGroup>
      </Toolbar>}
      library={<Library nodes={graph.project.nodes} add={kind => addAt(kind)} />}
      graph={<GraphPanel nodes={graph.nodes} edges={graph.edges} running={render.running} fitPadding={graph.fitPadding}
        drop={addAt} quickAdd={openQuickAdd} changeNodes={graph.changeNodes} changeEdges={graph.changeEdges}
        isValidConnection={graph.isValidConnection} connect={graph.connect} />}
      monitor={<Panel title="Monitor" className="monitor-panel" actions={<div className="tabs" role="tablist" aria-label="Monitor source">
          <button role="tab" aria-selected={previewMode === 'preview'} onClick={() => setPreviewMode('preview')}>Pipeline</button>
          <button role="tab" aria-selected={previewMode === 'still'} onClick={() => setPreviewMode('still')}>Node</button>
        </div>}>
        <Monitor shown={shown} still={previewMode === 'still'} title={monitorTitle}
          stale={Boolean(shown && shown.key !== previewKey)} playback={playback} fps={previewFps}
          start={Number(range.start) || 0} empty={emptyMonitor} />
      </Panel>}
      inspector={selected
        ? <Inspector node={selected} nodes={graph.project.nodes} edges={graph.edges}
          runtime={runtime.get(selected.id)} update={graph.updateSetting}
          media={media} pickClip={() => void guarded(pickClip)} desktop={desktop} busy={busy} />
        : <ProjectInspector name={graph.name} dirty={graph.dirty} path={graph.path} seed={graph.seed} setSeed={graph.setSeed}
          validSeed={graph.validSeed} newSeed={graph.randomizeSeed} media={media} clip={clip} range={range}
          fps={previewFps} blockers={blockers} />}
      timeline={<Timeline media={media} range={range} setRange={setRange} playback={playback} fps={previewFps} playable={playable} />}
      meter={<Meter progress={render.progress} busy={busy} />}
      status={<StatusBar error={error} notice={notice} progress={render.progress} busy={busy}
        cancelling={render.cancelling} lastRender={lastRender} counts={{ nodes: graph.nodes.length, wires: graph.edges.length }} />}
    />
    {quickAdd && <QuickAdd at={quickAdd} nodes={graph.project.nodes} close={() => setQuickAdd(undefined)}
      add={kind => { addAt(kind, { x: quickAdd.x + 128, y: quickAdd.y + 40 }); setQuickAdd(undefined) }} />}
    {about && <About close={() => setAbout(false)} />}
  </NodeRuntimeContext.Provider>
}

createRoot(document.getElementById('root')!).render(<ReactFlowProvider><App /></ReactFlowProvider>)
