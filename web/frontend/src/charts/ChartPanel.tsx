import { useEffect, useMemo, useState } from 'react'
import { api, figureUrl } from '../api'
import { changedParams, choiceLabel, initialValue, parseValue, type FieldValue } from '../form'
import type { IntervalsPayload, Meta, Param, Run } from '../types'
import { MidWidth, Parallel, Pca, Radar, Silhouette, Interval2d, type ChartData } from './Charts'

// Views drawn in the browser; every other figure in /api/meta is drawn by the library on the server.
const VIEWS: { fig: string; label: string }[] = [
  { fig: 'Interval2d', label: 'Interval 2D' },
  { fig: 'IntervalParallelCoordinates', label: 'Parallel coordinates' },
  { fig: 'IntervalRadarChart', label: 'Radar' },
  { fig: 'IntervalMidpointWidth', label: 'Midpoint–width' },
  { fig: 'SilhouettePlot', label: 'Silhouette' },
  { fig: 'IntervalPCAPlot', label: 'PCA' },
]

const LIBRARY_LABELS: Record<string, string> = {
  HeatMap: 'Distance matrix', Dendrogram: 'Dendrogram', FuzzyMembershipPlot: 'Memberships',
  'IntervalSOMPlot.u_matrix': 'SOM U-matrix', 'IntervalSOMPlot.prototypes': 'SOM prototypes',
}

// Parameters the web preview draws; the others only change the downloaded matplotlib figure.
const LIVE: Record<string, string[]> = {
  Interval2d: ['alpha', 'fill_intervals', 'centroid_alpha', 'max_samples_per_cluster', 'title'],
  IntervalParallelCoordinates: ['alpha', 'beta', 'use_bundling', 'uncertainty_alpha', 'centroid_alpha', 'max_samples_per_cluster', 'title'],
  IntervalRadarChart: ['alpha', 'centroid_alpha', 'max_samples_per_cluster', 'title'],
  IntervalMidpointWidth: ['alpha', 'centroid_alpha', 'max_samples_per_cluster', 'title'],
  SilhouettePlot: ['alpha', 'gap', 'title'],
  IntervalPCAPlot: ['show_centers', 'max_samples_per_cluster', 'title'],
}
// Slider ranges for float parameters.
const RANGES: Record<string, [number, number, number]> = {
  alpha: [0, 1, 0.05], centroid_alpha: [0, 1, 0.05], uncertainty_alpha: [0, 1, 0.05], beta: [0, 1, 0.05], margin: [0, 1, 0.05],
}

function seededSubset(labels: number[], perCluster: number | null, seed = 42): number[] {
  if (perCluster == null) return labels.map((_, i) => i)
  let s = seed >>> 0
  const rand = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  const byCluster = new Map<number, number[]>()
  labels.forEach((l, i) => byCluster.set(l, [...(byCluster.get(l) ?? []), i]))
  const out: number[] = []
  for (const idx of byCluster.values()) {
    const a = [...idx]
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] }
    out.push(...a.slice(0, perCluster))
  }
  return out.sort((x, y) => x - y)
}

export default function ChartPanel({ meta, run, data, focus, hover, setHover }: {
  meta: Meta; run: Run; data: IntervalsPayload; focus: number; hover: number; setHover: (i: number) => void
}) {
  const views = [
    ...VIEWS.map(v => ({ ...v, library: false })),
    ...meta.figures
      .filter(f => !VIEWS.some(v => v.fig === f.name) && (f.algorithms === null || f.algorithms.includes(run.algorithm)))
      .map(f => ({ fig: f.name, library: true,
        label: f.name === 'HeatMap' && run.is_similarity ? 'Similarity matrix' : LIBRARY_LABELS[f.name] ?? f.name })),
  ]
  const [chosen, setChosen] = useState('Interval2d')
  // A view that the selected run does not offer (a dendrogram after switching to K-Means) falls back to the first.
  const view = Math.max(0, views.findIndex(v => v.fig === chosen))
  const library = views[view].library
  const [fx, setFx] = useState(0)
  const [fy, setFy] = useState(Math.min(1, data.features.length - 1))
  const [values, setValues] = useState<Record<string, Record<string, FieldValue>>>({})
  const [sil, setSil] = useState<{ values: number[]; mean: number } | null>(null)
  const [pca, setPca] = useState<{ points: [number, number][]; centroids: [number, number][]; explained_variance_ratio: number[] } | null>(null)
  const [extraError, setExtraError] = useState<string | null>(null)

  const fig = views[view].fig
  const spec: Param[] = meta.figures.find(f => f.name === fig)?.params ?? []
  const n = data.labels.length
  // Large data: the preview starts with a per-cluster sample; the panel shows it as a changed parameter.
  const webDefault = (p: Param): FieldValue => {
    if (p.name === 'max_samples_per_cluster' && n > 400) return '100'
    if (fig === 'Dendrogram' && p.name === 'n_clusters') return String(run.n_clusters)
    if (fig === 'Dendrogram' && p.name === 'truncate_mode' && n > 100) return 'lastp'
    return initialValue(p)
  }
  const fieldValue = (p: Param) => values[fig]?.[p.name] ?? webDefault(p)
  const parsed: Record<string, unknown> = {}
  const errors: string[] = []
  for (const p of spec) {
    try { parsed[p.name] = parseValue(p, fieldValue(p)) } catch (e) { errors.push((e as Error).message); parsed[p.name] = p.default }
  }
  const set = (name: string, v: FieldValue) => setValues(s => ({ ...s, [fig]: { ...(s[fig] ?? {}), [name]: v } }))

  useEffect(() => { setSil(null); setPca(null); setExtraError(null) }, [run.id])
  useEffect(() => {
    if (fig === 'SilhouettePlot' && !sil) api.silhouette(run.id).then(setSil).catch(e => setExtraError(e.message))
    if (fig === 'IntervalPCAPlot' && !pca) api.pca(run.id).then(setPca).catch(e => setExtraError(e.message))
  }, [fig, run.id, sil, pca])

  const per = parsed.max_samples_per_cluster as number | null | undefined
  const shown = useMemo(() => seededSubset(run.labels, per ?? null), [run.labels, per])
  const d: ChartData = { X: data.intervals, labels: run.labels, centroids: run.centroids, features: data.features, names: data.labels, shown }
  const ia = { focus, hover, setHover }

  const figureParams = () => {
    const values2 = Object.fromEntries(spec.map(p => [p.name, fieldValue(p)]))
    const out: Record<string, unknown> = changedParams(spec, values2)
    if (fig === 'Interval2d') out.features = [fx, fy]
    if (fig === 'IntervalMidpointWidth') out.features = [fx]
    return out
  }
  const call = (() => {
    const p = figureParams()
    const pair = run.is_similarity ? 'pairwise_similarity' : 'pairwise_distance'
    const base = {
      SilhouettePlot: `X, labels, metric=${JSON.stringify(run.distance_func)}`,
      IntervalPCAPlot: 'X, labels, centroids=centers',
      HeatMap: `${pair}(X, ${JSON.stringify(run.distance_func)}), labels=labels`,
      Dendrogram: 'model.get_dendrogram_data()',
      FuzzyMembershipPlot: run.algorithm === 'IntervalGaussianMixture' ? 'model.predict_proba(X)' : 'model.U',
      'IntervalSOMPlot.u_matrix': 'model',
      'IntervalSOMPlot.prototypes': 'model, feature_names=names',
    }[fig] ?? 'X, centers, labels'
    const pick = p.features as number[] | undefined
    delete p.features
    const args = Object.entries(p).map(([k, v]) => `${k}=${v === null ? 'None' : typeof v === 'boolean' ? (v ? 'True' : 'False') : Array.isArray(v) ? `(${v.join(', ')})` : JSON.stringify(v)}`)
    const X = fig === 'Interval2d' && pick ? `X[:, [${pick.join(', ')}]]` : 'X'
    if (fig === 'IntervalMidpointWidth' && pick) args.push(`features=[${pick.join(', ')}]`)
    return `${fig.includes('.') ? fig : `${fig}.visualize`}(${[base.replace(/^X\b/, X), ...args].join(',\n    ')})`
  })()

  const title = String(parsed.title ?? '') || views[view].label
  const sampleNote = library ? 'Drawn by the library' : fig === 'SilhouettePlot' ? `All ${n} samples` : shown.length < n ? `${shown.length} of ${n} samples` : `All ${n} samples`

  return (
    <section className="panel">
      <div className="panel-head">
        <div className="seg" role="tablist" aria-label="Chart type">
          {views.map((v, i) => <button key={v.fig} role="tab" aria-selected={i === view} className={i === view ? 'on' : ''} onClick={() => setChosen(v.fig)}>{v.label}</button>)}
        </div>
        {(fig === 'Interval2d' || fig === 'IntervalMidpointWidth') && (
          <label className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>{fig === 'Interval2d' ? 'x' : 'feature'}
            <select value={fx} onChange={e => setFx(+e.target.value)}>{data.features.map((f, i) => <option key={f} value={i}>{f}</option>)}</select>
          </label>
        )}
        {fig === 'Interval2d' && (
          <label className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>y
            <select value={fy} onChange={e => setFy(+e.target.value)}>{data.features.map((f, i) => <option key={f} value={i}>{f}</option>)}</select>
          </label>
        )}
        <div className="spacer" />
        <span className="tiny muted">{sampleNote}</span>
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 4 }} className="small">
        <span style={{ fontWeight: 500 }}>{title}</span>
        <code className="muted">interClusLib.visualization.{fig}</code>
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'flex-start' }}>
        <div style={{ flex: '1 1 460px', minWidth: 0 }}>
          {extraError && <div className="banner err">{extraError}</div>}
          {fig === 'Interval2d' && <Interval2d d={d} ia={ia} p={parsed} fx={fx} fy={fy} />}
          {fig === 'IntervalParallelCoordinates' && <Parallel d={d} ia={ia} p={parsed} />}
          {fig === 'IntervalRadarChart' && <Radar d={d} ia={ia} p={parsed} />}
          {fig === 'IntervalMidpointWidth' && <MidWidth d={d} ia={ia} p={parsed} f={fx} />}
          {fig === 'SilhouettePlot' && (sil ? <Silhouette values={sil.values} labels={run.labels} k={run.n_clusters} p={parsed} focus={focus} mean={sil.mean} /> : <div className="muted small">Computing silhouette values…</div>)}
          {library && <LibraryFigure url={errors.length ? null : figureUrl(run.id, fig, figureParams(), 'png', 110)} label={views[view].label} />}
          {fig === 'IntervalPCAPlot' && (pca ? <Pca points={pca.points} centroids={pca.centroids} ratio={pca.explained_variance_ratio} d={d} ia={ia} p={parsed} /> : <div className="muted small">Fitting IntervalPCA…</div>)}
        </div>
        <aside aria-label="Figure parameters" style={{ flex: '0 1 250px', minWidth: 220, border: '1px solid var(--line-soft)', borderRadius: 10, padding: 12, display: 'flex', flexDirection: 'column', gap: 10, background: '#FCFCFD' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
            <strong>Figure parameters</strong>
            <button className="btn link small" onClick={() => setValues(s => ({ ...s, [fig]: {} }))}>Reset</button>
          </div>
          <div className="tiny muted" style={{ lineHeight: 1.45 }}>Arguments of <code>{fig.includes('.') ? fig : `${fig}.visualize`}()</code>, read from the library.{library ? ' The preview is drawn by the library with these values.' : <> <span className="tag plain">figure</span> only changes the downloaded figure.</>}</div>
          {spec.map(p => <ParamField key={p.name} p={p} value={fieldValue(p)} live={library || (LIVE[fig]?.includes(p.name) ?? false)}
            range={fig === 'IntervalParallelCoordinates' && p.name === 'alpha' ? [0, 0.25, 0.01] : RANGES[p.name]}
            changed={JSON.stringify(parsed[p.name]) !== JSON.stringify(p.default)} onChange={v => set(p.name, v)} />)}
          {errors.length > 0 && <div className="banner err">{errors.join('; ')}</div>}
          <pre className="code" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word', fontSize: 11, padding: 8 }}>{call}</pre>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(['png', 'svg', 'pdf'] as const).map(f => (
              <a key={f} className="btn small" href={errors.length ? undefined : figureUrl(run.id, fig, figureParams(), f, f === 'png' ? 300 : 150)} download>{f.toUpperCase()}</a>
            ))}
          </div>
        </aside>
      </div>
    </section>
  )
}

function ParamField({ p, value, live, changed, range, onChange }: { p: Param; value: FieldValue; live: boolean; changed: boolean; range?: [number, number, number]; onChange: (v: FieldValue) => void }) {
  const head = (
    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, alignItems: 'center' }} className="small">
      <code style={{ color: 'var(--text)' }}>{p.name}</code>
      <span style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
        {!live && <span className="tag plain">figure</span>}
        {range && <code style={{ color: changed ? 'var(--accent)' : 'var(--muted)', fontSize: 11 }}>{Number(value).toFixed(2)}</code>}
      </span>
    </div>
  )
  let control
  if (p.kind === 'bool') control = <label className="check"><input type="checkbox" checked={Boolean(value)} onChange={e => onChange(e.target.checked)} />{value ? 'True' : 'False'}</label>
  else if (p.kind === 'select') control = <select className="input" value={String(value)} onChange={e => onChange(e.target.value)}>{(p.choices ?? []).map(c => <option key={choiceLabel(c)}>{choiceLabel(c)}</option>)}</select>
  else if (range && p.kind === 'float') control = <input type="range" aria-label={p.name} min={range[0]} max={range[1]} step={range[2]} value={Number(value)} onChange={e => onChange(e.target.value)} style={{ width: '100%', accentColor: '#4F46E5' }} />
  else control = <input className="input" aria-label={p.name} value={String(value)} placeholder={p.default === null ? 'None' : ''} onChange={e => onChange(e.target.value)} style={changed ? { borderColor: 'var(--accent)' } : undefined} />
  return <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>{head}{control}</div>
}

/** A figure drawn by the library on the server; refetched (debounced) when its parameters change. */
function LibraryFigure({ url, label }: { url: string | null; label: string }) {
  const [src, setSrc] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!url) return
    const ctrl = new AbortController()
    setLoading(true)
    const timer = window.setTimeout(async () => {
      try {
        const res = await fetch(url, { signal: ctrl.signal })
        if (!res.ok) {
          const body = await res.json().catch(() => ({ detail: res.statusText }))
          throw new Error(typeof body.detail === 'string' ? body.detail : res.statusText)
        }
        const blob = await res.blob()
        setSrc(old => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(blob) })
        setError(null)
      } catch (e) {
        if ((e as Error).name !== 'AbortError') setError((e as Error).message)
      } finally {
        if (!ctrl.signal.aborted) setLoading(false)
      }
    }, 350)
    return () => { ctrl.abort(); window.clearTimeout(timer) }
  }, [url])
  useEffect(() => () => { if (src) URL.revokeObjectURL(src) }, []) // eslint-disable-line react-hooks/exhaustive-deps
  if (error) return <div className="banner err">{error}</div>
  if (!src) return <div className="muted small" style={{ padding: 20 }}>Drawing with the library…</div>
  return <img src={src} alt={label} style={{ width: '100%', height: 'auto', opacity: loading ? 0.55 : 1, transition: 'opacity 0.15s' }} />
}
