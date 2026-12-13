import { useEffect, useState } from 'react'
import { api, labelsUrl } from '../api'
import type { AppCtx } from '../App'
import { fmt } from '../colors'

export default function ExportPage({ ctx }: { ctx: AppCtx }) {
  const { runs } = ctx
  const [id, setId] = useState(ctx.runId ?? runs[runs.length - 1]?.id ?? '')
  const [code, setCode] = useState('')
  const [pipeline, setPipeline] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const run = runs.find(r => r.id === id)

  useEffect(() => {
    if (!id) return
    setError(null)
    api.code(id).then(setCode).catch(e => setError(e.message))
    api.pipeline(id).then(p => setPipeline(JSON.stringify(p, null, 2))).catch(e => setError(e.message))
  }, [id])

  const download = (text: string, name: string, type: string) => {
    const url = URL.createObjectURL(new Blob([text], { type }))
    const a = document.createElement('a')
    a.href = url; a.download = name; a.click()
    URL.revokeObjectURL(url)
  }
  const copy = async () => {
    try { await navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1500) } catch { setError('Copying was blocked by the browser; select the code and copy it by hand.') }
  }

  return (
    <div className="page">
      <aside className="col" style={{ flex: '1 1 280px', maxWidth: 340 }}>
        <section className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <h2>Export</h2>
          <label className="field">Run
            <select value={id} onChange={e => setId(e.target.value)}>
              {runs.map((r, i) => <option key={r.id} value={r.id}>#{i + 1} {r.algorithm.replace('Interval', '')} · k={r.n_clusters} · silhouette {fmt(r.metrics.silhouette)}</option>)}
            </select>
          </label>
          <div className="label">FILES</div>
          <a className="btn" href={id ? labelsUrl(id) : undefined} download>Cluster labels (CSV)</a>
          <a className="btn" href={id ? labelsUrl(id, true) : undefined} download>Labels with the data (CSV)</a>
          <button className="btn" disabled={!code} onClick={() => download(code, 'interclus_run.py', 'text/x-python')}>Python script (.py)</button>
          <button className="btn" disabled={!pipeline} onClick={() => download(pipeline, 'pipeline.json', 'application/json')}>Pipeline (JSON)</button>
          <div className="tiny muted" style={{ lineHeight: 1.5 }}>Figures are downloaded from the chart panel of the cluster page, with the parameters set there.</div>
        </section>
      </aside>
      <main className="col" style={{ flex: '999 1 560px' }}>
        {error && <div className="banner err">{error}</div>}
        {run && (
          <section className="panel">
            <div className="panel-head">
              <h2>Reproduce this run in Python</h2>
              <div className="spacer" />
              <button className="btn small" onClick={copy} disabled={!code}>{copied ? 'Copied' : 'Copy'}</button>
            </div>
            <p className="small muted" style={{ marginTop: 0 }}>Generated from the steps that produced the data and the parameters of the run. Running it prints the same metrics as above.</p>
            <pre className="code">{code || 'Loading…'}</pre>
          </section>
        )}
        {pipeline && (
          <section className="panel">
            <div className="panel-head"><h2>Pipeline</h2></div>
            <pre className="code">{pipeline}</pre>
          </section>
        )}
      </main>
    </div>
  )
}
