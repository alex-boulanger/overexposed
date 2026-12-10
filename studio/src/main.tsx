import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { ask, open, save } from '@tauri-apps/plugin-dialog'
import { GraphPanel } from './graph-panel'
import { NodeSettingsContext, NodeSettingsPopover, type SettingsAnchor } from './node-settings'
import { PreviewPanel, type Range } from './preview-panel'
import { parseProject, starter, type GraphNode, type Kind, type Project } from './project'
import { StatusBar } from './status-bar'
import { useMediaProbe } from './use-media'
import { useProject } from './use-project'
import { errorText, maxPreviewLength, useRender, type PreviewMode } from './use-render'
import { RenderStatus, Workspace } from './workspace'
import '@xyflow/react/dist/style.css'
import './style.css'

const projectFilters = [{ name: 'Overexposed project', extensions: ['json'] }]
const mediaFilters = [{ name: 'Video', extensions: ['mp4', 'mov', 'mkv', 'm4v', 'webm', 'avi'] }]
const appTitle = 'Overexposed Studio'

function App() {
  const desktop = isTauri()
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [settingsAnchor, setSettingsAnchor] = useState<SettingsAnchor>()
  const [previewMode, setPreviewMode] = useState<PreviewMode>('preview')
  const [range, setRange] = useState<Range>({ start: '0', length: '3' })
  const fileDialog = useRef(false)
  const { screenToFlowPosition } = useReactFlow()
  const graph = useProject<PreviewMode>()
  const render = useRender({ error: setError, notice: setNotice })
  const clip = graph.source?.path
  const { media, revision, reprobe } = useMediaProbe(clip, desktop, {
    onStart: () => setRange(current => ({ ...current, start: '0' })),
    onError: problem => setError(errorText(problem)),
  })

  const selected = graph.selected
  const settingsNode = graph.project.nodes.find(n => n.id === settingsAnchor?.nodeId)
  const previewNode = previewMode === 'still' ? selected : undefined
  const shown = previewNode ? render.stills.get(previewNode.id) : render.preview
  const previewKey = JSON.stringify([
    graph.seed, graph.project.nodes.map(({ x: _x, y: _y, ...node }) => node), graph.project.edges,
    range.start, range.length, revision,
  ])
  const ready = Boolean(clip) && Boolean(media) && graph.validSeed
  const validRange = range.start !== '' && range.length !== '' && Number(range.start) >= 0 &&
    Number(range.start) < (media?.duration ?? 0) && Number(range.length) > 0 && Number(range.length) <= maxPreviewLength
  const busy = Boolean(render.job)

  function addNode(kind: Kind) {
    const canvas = document.querySelector('.graph-canvas')?.getBoundingClientRect()
    if (!canvas) return
    try {
      graph.addNode(kind, screenToFlowPosition({ x: canvas.left + canvas.width / 2 - 80, y: canvas.top + canvas.height / 2 - 45 }))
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
    setSettingsAnchor(undefined)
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
    setSettingsAnchor(undefined)
    setPreviewMode('preview')
    setError('')
    setNotice('Generated a new pipeline.')
  }

  function undoRandomPipeline() {
    const view = graph.undoRandom()
    if (view === undefined) return
    setSettingsAnchor(undefined)
    setPreviewMode(view)
    setError('')
    setNotice('Restored the previous pipeline.')
  }

  const startRender = (mode: PreviewMode | 'export', nodeId?: string) => render.run(
    graph.project, previewKey, mode, { start: Number(range.start), length: Number(range.length) }, nodeId,
  )

  const fileCommand = useEffectEvent(async (action: string) => {
    if (render.isBusy() || fileDialog.current) return
    fileDialog.current = true
    try {
      switch (action) {
        case 'studio-new': await newProject(); break
        case 'studio-open': await openProject(); break
        case 'studio-save': await saveProject(); break
        case 'studio-export':
          if (ready) await startRender('export')
          else setError(graph.validSeed ? 'Choose a source clip before exporting.' : 'Enter a valid project seed before exporting.')
          break
      }
    } finally { fileDialog.current = false }
  })

  useEffect(() => {
    if (!desktop) return
    const subscription = listen<string>('studio-file', event => { void fileCommand(event.payload) })
    void subscription.catch(problem => setError(errorText(problem)))
    return () => { void subscription.then(dispose => dispose(), () => {}) }
  }, [desktop])

  const editable = (node: GraphNode) => node.kind !== 'datamosh' ||
    !graph.edges.some(edge => edge.target === node.id && edge.targetHandle === 'events')

  return <NodeSettingsContext.Provider value={{
    anchor: settingsAnchor,
    editable,
    toggle: anchor => setSettingsAnchor(current => current?.button === anchor.button ? undefined : anchor),
  }}>
    <Workspace
      graph={<GraphPanel nodes={graph.nodes} edges={graph.edges} fitPadding={graph.fitPadding} busy={busy}
        canRoute={graph.canRoute} canUndo={graph.canUndo} addNode={addNode} route={route}
        randomize={randomizePipeline} undo={undoRandomPipeline}
        changeNodes={graph.changeNodes} changeEdges={graph.changeEdges}
        isValidConnection={graph.isValidConnection} connect={graph.connect}
        closeSettings={() => setSettingsAnchor(undefined)} />}
      preview={<PreviewPanel shown={shown} stale={Boolean(shown && shown.key !== previewKey)} node={previewNode}
        canShowNode={Boolean(selected)} showNode={node => setPreviewMode(node ? 'still' : 'preview')}
        clip={clip} media={media} desktop={desktop} busy={busy} pickClip={pickClip}
        range={range} setRange={setRange}
        canRender={desktop && ready && validRange && !busy}
        render={() => void startRender(previewNode ? 'still' : 'preview', previewNode?.id)}
        status={<RenderStatus />}
        seed={graph.seed} setSeed={graph.setSeed} randomizeSeed={graph.randomizeSeed}
        projectName={graph.name} dirty={graph.dirty} />}
      status={(error || render.job || notice) && <StatusBar error={error} notice={notice} job={render.job}
        progress={render.progress} cancelling={render.cancelling} cancel={render.cancel} />}
    />
    {settingsAnchor && settingsNode && editable(settingsNode) && <NodeSettingsPopover key={settingsNode.id} node={settingsNode}
      anchor={settingsAnchor.button} update={graph.updateSetting}
      close={() => setSettingsAnchor(current => current === settingsAnchor ? undefined : current)} />}
  </NodeSettingsContext.Provider>
}

createRoot(document.getElementById('root')!).render(<ReactFlowProvider><App /></ReactFlowProvider>)
