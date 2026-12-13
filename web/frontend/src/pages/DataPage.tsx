import { useEffect, useState } from 'react'
import { api } from '../api'
import type { AppCtx } from '../App'
import type { CheckReport, Step } from '../types'
import { fmt } from '../colors'

const SKIP = 'skip'

function describeStep(s: Step): string {
  if (s.op === 'rename') return `Rename ${Object.keys((s.columns as object) ?? {}).length} columns`
  if (s.op === 'impute') return `Missing values: ${s.action}`
  if (s.op === 'invert') return `Inverted intervals: ${s.action}`
  if (s.op === 'normalize') return String(s.method)
  return s.op
}

export default function DataPage({ ctx }: { ctx: AppCtx }) {
  const { meta, dataset, setDataset } = ctx
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [examples, setExamples] = useState<{ name: string; title: string }[]>([])
  const [metric, setMetric] = useState('')
  const [report, setReport] = useState<CheckReport | null>(null)
  const [over, setOver] = useState(false)
  const [impute, setImpute] = useState(SKIP)
  const [invert, setInvert] = useState(SKIP)
  const [normalize, setNormalize] = useState('MinMaxNormalizer')

  useEffect(() => { api.examples().then(setExamples).catch(() => undefined) }, [])

  useEffect(() => {
    if (!dataset) { setReport(null); return }
    api.check(dataset.id, metric || undefined).then(r => {
      setReport(r)
      const has = (c: string) => r.findings.some(f => f.check === c)
      setImpute(has('missing') ? 'fill_mean' : SKIP)
      setInvert(has('inverted') ? 'swap' : SKIP)
    }).catch(e => setError(e.message))
  }, [dataset, metric])

  const act = async (fn: () => Promise<void>) => {
    setBusy(true); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }

  const onFile = (file: File | undefined) => file && act(async () => setDataset(await api.upload(file)))
  const renames = dataset?.suggested_renames ?? {}
  const hasRenames = Object.keys(renames).length > 0
  const normalized = dataset?.steps.some(s => s.op === 'normalize')

  const preprocessSteps = (): Step[] => [
    ...(impute !== SKIP ? [{ op: 'impute' as const, action: impute }] : []),
    ...(invert !== SKIP ? [{ op: 'invert' as const, action: invert }] : []),
    ...(normalize !== SKIP && !normalized ? [{ op: 'normalize' as const, method: normalize }] : []),
  ]

  return (
    <div className="page">
      <div className="col" style={{ flex: '1 1 360px', maxWidth: 440 }}>
        <section className="panel">
          <div className="panel-head"><h2>Data</h2></div>
          <label className={`drop${over ? ' over' : ''}`}
            onDragOver={e => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
            onDrop={e => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0]) }}>
            <input type="file" accept=".csv,.txt,.xlsx,.xls" style={{ display: 'none' }} onChange={e => onFile(e.target.files?.[0])} />
            <div style={{ color: 'var(--text)', fontWeight: 500 }}>Drop a CSV or Excel file, or click to choose</div>
            <div className="small" style={{ marginTop: 4 }}>Columns named <code>feature_lower</code> / <code>feature_upper</code>; other names can be mapped below</div>
          </label>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', marginTop: 10 }} className="small muted">
            Or an example:
            {examples.map(x => (
              <button key={x.name} className="btn small" disabled={busy} onClick={() => act(async () => setDataset(await api.loadExample(x.name)))}>{x.title}</button>
            ))}
          </div>
        </section>

        {dataset && hasRenames && (
          <section className="panel">
            <div className="panel-head"><h2>Column mapping</h2></div>
            <p className="small muted" style={{ marginTop: 0 }}>These columns look like interval bounds but are not named the way the library expects.</p>
            <table className="tbl">
              <thead><tr><th style={{ width: '50%' }}>File column</th><th>Becomes</th></tr></thead>
              <tbody>{Object.entries(renames).map(([a, b]) => <tr key={a}><td><code>{a}</code></td><td><code>{b}</code></td></tr>)}</tbody>
            </table>
            <button className="btn primary" style={{ marginTop: 10 }} disabled={busy}
              onClick={() => act(async () => setDataset(await api.rename(dataset.id, renames)))}>Apply mapping</button>
          </section>
        )}

        {dataset && (
          <section className="panel">
            <div className="panel-head"><h2>Preprocessing</h2><span className="small muted">each step makes a new version of the data</span></div>
            <div style={{ display: 'grid', gap: 10 }}>
              <label className="field">Missing values · MissingValueImputer
                <select value={impute} onChange={e => setImpute(e.target.value)}>
                  <option value={SKIP}>Skip</option>
                  {meta.missing_actions.filter(a => a !== 'ignore').map(a => <option key={a}>{a}</option>)}
                </select>
              </label>
              <label className="field">Inverted intervals · InvertedIntervalHandler
                <select value={invert} onChange={e => setInvert(e.target.value)}>
                  <option value={SKIP}>Skip</option>
                  {meta.inversion_actions.filter(a => a !== 'ignore').map(a => <option key={a}>{a}</option>)}
                </select>
              </label>
              <label className="field">Normalization
                <select value={normalized ? SKIP : normalize} disabled={normalized} onChange={e => setNormalize(e.target.value)}>
                  <option value={SKIP}>{normalized ? 'Already normalized' : 'Skip'}</option>
                  {meta.normalizers.map(n => <option key={n.name}>{n.name}</option>)}
                </select>
              </label>
              <button className="btn" disabled={busy || preprocessSteps().length === 0}
                onClick={() => act(async () => setDataset(await api.preprocess(dataset.id, preprocessSteps())))}>{preprocessSteps().length === 0 ? 'Nothing to apply' : `Apply ${preprocessSteps().length} step${preprocessSteps().length === 1 ? '' : 's'}`}</button>
            </div>
            {dataset.steps.length > 0 && (
              <div className="steps" style={{ marginTop: 12 }}>
                <div className="label">APPLIED</div>
                {dataset.steps.map((s, i) => {
                  const r = dataset.reports[i] as Record<string, unknown> | undefined
                  const rows = r && r.rows_before !== r.rows_after ? ` · rows ${r.rows_before} → ${r.rows_after}` : ''
                  const found = r?.missing_before != null ? ` · ${r.missing_before} missing` : r?.inverted_before != null ? ` · ${r.inverted_before} inverted` : ''
                  return <div className="step" key={i}><span style={{ color: '#16A34A' }}>✓</span><div><div className="t">{describeStep(s)}</div><div className="tiny muted">{found}{rows}</div></div></div>
                })}
              </div>
            )}
          </section>
        )}
      </div>

      <div className="col" style={{ flex: '999 1 560px' }}>
        {error && <div className="banner err">{error}</div>}
        {!dataset && <section className="panel"><h2>Start with data</h2><p className="muted">Upload a file or load an example. The data check runs as soon as data are loaded.</p></section>}
        {dataset && report && (
          <section className="panel">
            <div className="panel-head">
              <h2>Data check</h2>
              <code className="muted">check_interval_data(data{metric ? `, metric="${metric}"` : ''})</code>
              <div className="spacer" />
              <label className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>metric
                <select value={metric} onChange={e => setMetric(e.target.value)}>
                  <option value="">none</option>
                  {[...meta.distances, ...meta.similarities].map(d => <option key={d}>{d}</option>)}
                </select>
              </label>
              <button className="btn primary" disabled={report.counts.error > 0} onClick={() => ctx.go('cluster')}>Continue to clustering</button>
            </div>
            <div className="metrics" style={{ marginBottom: 12 }}>
              {(['error', 'warning', 'info'] as const).map(s => (
                <div key={s} className={`banner ${report.counts[s] === 0 ? 'ok' : s === 'error' ? 'err' : s === 'warning' ? 'warn' : 'info'}`}>
                  <div>{s === 'info' ? 'Notes' : s[0].toUpperCase() + s.slice(1) + 's'}</div>
                  <div style={{ fontSize: 22, fontWeight: 600 }}>{report.counts[s]}</div>
                </div>
              ))}
            </div>
            {report.counts.error > 0 && <div className="banner err" style={{ marginBottom: 10 }}>Fix the errors before clustering: map the columns or apply the preprocessing on the left.</div>}
            <div className="steps">
              {report.findings.map((f, i) => (
                <div key={i} className="step">
                  <span className={`tag ${f.severity}`}>{f.severity}</span>
                  <div style={{ minWidth: 0 }}>
                    <div><code>{f.check}</code>{f.feature && <span className="muted"> · {f.feature}</span>}{f.count != null && <span className="muted"> · {f.count}{f.share != null ? ` (${fmt(f.share * 100, 1)} %)` : ''}</span>}</div>
                    <div className="small" style={{ color: 'var(--text-2)', marginTop: 2 }}>{f.message}</div>
                    {f.rows && f.rows.length > 0 && <div className="tiny muted" style={{ marginTop: 2 }}>Rows: {f.rows.slice(0, 8).join(', ')}{f.rows.length > 8 ? ' …' : ''}</div>}
                  </div>
                </div>
              ))}
              {report.findings.length === 0 && <div className="small muted">No findings.</div>}
            </div>
          </section>
        )}
        {dataset && (
          <section className="panel">
            <div className="panel-head"><h2>Preview</h2><span className="small muted">first {dataset.preview.length} of {dataset.n_samples} rows</span></div>
            <div className="scroll-x">
              <table className="tbl">
                <thead><tr><th>Row</th>{dataset.features.map(f => <th key={f}>{f}</th>)}{dataset.reference_columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
                <tbody>
                  {dataset.preview.map(r => (
                    <tr key={r.label}>
                      <th style={{ fontWeight: 500 }}>{r.label}</th>
                      {r.intervals.map((iv, j) => <td key={j} className="mono">[{fmt(iv[0], 2)}, {fmt(iv[1], 2)}]</td>)}
                      {dataset.reference_columns.map(c => <td key={c}>{String(r.reference[c] ?? '–')}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
