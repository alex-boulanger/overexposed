import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import {
  DockviewDefaultTab, DockviewReact, themeDark,
  type DockviewApi, type DockviewReadyEvent, type DockviewWillDropEvent, type EdgeGroupPosition, type IDockviewPanelHeaderProps,
} from 'dockview-react'
import 'dockview-react/dist/styles/dockview.css'

const layoutKey = 'overexposed.preview-layout'
type WorkspaceContent = Record<'preview' | 'graph' | 'status', ReactNode>
const Content = createContext<WorkspaceContent | null>(null)
const PreviewVisible = createContext(true)

const components = {
  graph: () => useContext(Content)?.graph,
  preview: () => useContext(Content)?.preview,
}
const PanelTab = (props: IDockviewPanelHeaderProps) => <DockviewDefaultTab {...props} hideClose />

function dockPreview(dock: DockviewApi, edge: EdgeGroupPosition) {
  const horizontal = edge === 'top' || edge === 'bottom'
  const group = dock.getEdgeGroup(edge) ?? dock.addEdgeGroup(edge, {
    id: `dock-${edge}`,
    initialSize: horizontal ? 255 : 310,
    minimumSize: horizontal ? 160 : 190,
    collapsedSize: 30,
    autoReveal: true,
  })
  const panel = dock.getPanel('preview')
  const target = dock.groups.find(entry => entry.id === group.id)
  if (panel && target && panel.group !== target) panel.api.moveTo({ group: target, position: 'center' })
  if (!panel) dock.addPanel({ id: 'preview', component: 'preview', title: 'Preview', position: { referenceGroup: group.id } })
  group.expand()
}

function dropPanel(event: DockviewWillDropEvent) {
  event.preventDefault()
  const data = event.getData()
  if ((event.kind !== 'edge' && event.group?.id !== 'graph') || !data || data.viewId !== event.api.id || event.position === 'center') return
  if (data.groupId === event.api.getPanel('preview')?.group.id) dockPreview(event.api, event.position)
}

function isPreviewVisible(dock: DockviewApi) {
  const panel = dock.getPanel('preview')
  return Boolean(panel?.api.isVisible && !panel.group.api.isCollapsed())
}

export function RenderStatus({ onCanvas = false }: { onCanvas?: boolean }) {
  const previewVisible = useContext(PreviewVisible)
  const status = useContext(Content)?.status
  return status && (onCanvas ? !previewVisible : previewVisible)
    ? <div className={onCanvas ? 'canvas-status' : 'preview-status'}>{status}</div>
    : null
}

export function Workspace(content: WorkspaceContent) {
  const [dock, setDock] = useState<DockviewApi>()
  const [previewVisible, setPreviewVisible] = useState(true)

  function ready({ api }: DockviewReadyEvent) {
    try {
      const saved = localStorage.getItem(layoutKey)
      if (saved) api.fromJSON(JSON.parse(saved))
      const graph = api.getPanel('graph')
      if (graph?.api.location.type !== 'grid' ||
          api.getPanel('preview')?.api.location.type !== 'edge') api.clear()
      else graph.group.locked = true
    } catch { api.clear() }
    if (!api.getPanel('graph')) {
      const graph = api.addGroup({ id: 'graph', direction: 'right', hideHeader: true, locked: true, constraints: { minimumWidth: 320, minimumHeight: 220 } })
      api.addPanel({ id: 'graph', component: 'graph', title: 'Pipeline', position: { referenceGroup: graph.id } })
      dockPreview(api, 'right')
    }
    setPreviewVisible(isPreviewVisible(api))
    setDock(api)
  }

  useEffect(() => {
    if (!dock) return
    let pending = false
    const update = () => {
      if (pending) return
      pending = true
      queueMicrotask(() => {
        if (!pending) return
        pending = false
        setPreviewVisible(isPreviewVisible(dock))
        try { localStorage.setItem(layoutKey, JSON.stringify(dock.toJSON())) }
        catch { /* The layout remains usable when storage is unavailable. */ }
      })
    }
    const subscriptions = [
      dock.onDidLayoutChange(update),
      dock.getPanel('graph')?.api.onDidDimensionsChange(update),
    ]
    return () => {
      pending = false
      subscriptions.forEach(subscription => subscription?.dispose())
    }
  }, [dock])

  return <main className="studio-workspace">
    <Content.Provider value={content}>
      <PreviewVisible.Provider value={previewVisible}>
        <DockviewReact components={components} defaultTabComponent={PanelTab} theme={themeDark}
          disableFloatingGroups dndStrategy="pointer" dndEdges={{ activationSize: { value: 38, type: 'pixels' } }}
          onReady={ready} onWillDrop={dropPanel} />
      </PreviewVisible.Provider>
    </Content.Provider>
  </main>
}
