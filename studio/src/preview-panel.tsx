import type { ReactNode } from 'react'
import type { Media } from './use-media'
import { maxPreviewLength, type Preview } from './use-render'
import { definition, fileName, type GraphNode } from './project'

export type Range = { start: string; length: string }

export function PreviewPanel(props: {
  shown?: Preview
  stale: boolean
  node?: GraphNode
  canShowNode: boolean
  showNode: (node: boolean) => void
  clip?: string | null
  media?: Media
  desktop: boolean
  busy: boolean
  pickClip: () => void
  range: Range
  setRange: (range: Range) => void
  canRender: boolean
  render: () => void
  status: ReactNode
  seed: string
  setSeed: (seed: string) => void
  randomizeSeed: () => void
  projectName: string
  dirty: boolean
}) {
  const { shown, node, clip, media, range } = props
  const title = props.dirty ? `${props.projectName} · Unsaved changes` : props.projectName
  return <aside className="dock-panel preview-panel" aria-label="Preview">
    <div className="viewer">
      <div className="screen">
        {shown ? (node
          ? <img key={shown.url} src={shown.url} alt={`${definition[node.kind].label} still preview`} />
          : <video key={shown.url} src={shown.url} controls playsInline aria-label="Rendered preview" />) :
          <div className="preview-empty">
            {clip ? <p>{node ? 'Render a still from this node' : 'Render a short range to preview'}</p> :
              props.desktop ? <button onClick={props.pickClip} disabled={props.busy}>Choose clip</button> :
              <p>Open the desktop app to render local media.</p>}
          </div>}
      </div>
      <div className="preview-tools">
        <div className="sidebar-heading">
          <div className="actions preview-modes" aria-label="Preview mode">
            <button aria-pressed={!node} onClick={() => props.showNode(false)}>Pipeline</button>
            <button aria-pressed={!!node} disabled={!props.canShowNode} onClick={() => props.showNode(true)}>Node</button>
          </div>
        </div>
        {(node || props.stale) && (
          <div className="preview-detail">
            {node && <span>{definition[node.kind].label}</span>}
            {props.stale && <small>Changes pending</small>}
          </div>
        )}
        <div className="range">
          <label>Start <span>sec</span><input aria-label="Preview start in seconds" type="number" min="0" max={media?.duration} step="0.05"
            value={range.start} onChange={e => props.setRange({ ...range, start: e.target.value })} /></label>
          <label>Length <span>sec</span><input aria-label="Preview length in seconds" type="number" min="0.05" max={maxPreviewLength} step="0.05"
            value={range.length} onChange={e => props.setRange({ ...range, length: e.target.value })} /></label>
          <button onClick={props.render} disabled={!props.canRender}>{node ? 'Render still' : 'Render'}</button>
        </div>
        {props.status}
        <div className="field">
          <label htmlFor="project-seed">Project seed</label>
          <input id="project-seed" type="number" min="0" max="4294967295" step="1" value={props.seed} onChange={e => props.setSeed(e.target.value)} />
          <button type="button" onClick={props.randomizeSeed} aria-label="Randomize project seed">Randomize</button>
        </div>
        <details className="project">
          <summary>Project <span className="project-name" title={title}>{props.projectName}{props.dirty && ' ●'}</span></summary>
          <div className="sidebar-heading"><h2>Source</h2>
            <button onClick={props.pickClip} disabled={!props.desktop || props.busy}>{clip ? 'Relink' : 'Choose clip'}</button></div>
          {clip && <div className="clip" title={clip}>{fileName(clip)}</div>}
          {media && <div className="meta">{media.width} × {media.height} · {media.duration.toFixed(2)} s · {Number(media.fps.toFixed(2))} fps · {media.has_audio ? 'Audio' : 'Silent'}</div>}
        </details>
      </div>
    </div>
  </aside>
}
