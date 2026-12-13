import { useEffect, useState } from 'react'
import { api } from '../api'
import type { AppCtx } from '../App'
import type { CheckReport, Param, Step, Version } from '../types'
import { fmt } from '../colors'
import { changedParams, initialValue, type FieldValue } from '../form'
import { stepLabel } from './ClusterPage'

const SKIP = 'skip'

function reportText(r: Record<string, unknown> | null | undefined): string {
  if (!r) return ''
  const parts: string[] = []
  if (r.missing_before != null) parts.push(`${r.missing_before} missing before`)
  if (r.inverted_before != null) parts.push(`${r.inverted_before} inverted before`)
  if (r.rows_before != null && r.rows_before !== r.rows_after) parts.push(`rows ${r.rows_before} → ${r.rows_after}`)
  return parts.join(' · ')
}

function ParamInput({ p, value, onChange }: { p: Param; value: FieldValue; onChange: (v: FieldValue) => void }) {
  return (
    <label className="field" style={{ flex: '1 1 110px' }}>
      <span><code>{p.name}</code> <span className="tiny">default {Array.isArray(p.default) ? p.default.join(', ') : String(p.default)}</span></span>
      <input type="text" value={String(value)} onChange={e => onChange(e.target.value)} />
    </label>
  )
}

/** The versions of the loaded data as a tree: each child is its parent plus one step. */
function VersionTree({ versions, current, runsOn, onSelect }: {
  versions: Version[]; current: string; runsOn: (id: string) => number; onSelect: (id: string) => void
}) {
  const children = (id: string | null) => versions.filter(v => v.parent_id === id)
  const roots = versions.filter(v => !versions.some(o => o.id === v.parent_id))
  const node = (v: Version, depth: number): JSX.Element => {
    const warnings = (v.report?.warnings as string[] | undefined) ?? []
    const runs = runsOn(v.id)
    return (
      <div key={v.id}>
        <button onClick={() => onSelect(v.id)} aria-current={v.id === current}
          className={`step${v.id === current ? ' on' : ''}`}
          style={{ marginLeft: depth * 14, width: `calc(100% - ${depth * 14}px)`, font: 'inherit', textAlign: 'left', cursor: 'pointer', background: v.id === current ? undefined : '#fff', marginBottom: 4 }}>
          <span style={{ color: v.id === current ? 'var(--accent)' : '#9CA3AF' }}>{v.id === current ? '●' : '○'}</span>
          <div>
            <div className="t">{v.step ? stepLabel(v.step) : 'Loaded data'}</div>
            <div className="tiny muted">{[`${v.n_samples} rows`, reportText(v.report), runs ? `${runs} run${runs > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ')}</div>
            {warnings.map((w, i) => <div key={i} className="tiny" style={{ color: 'var(--warn-text)', marginTop: 2 }}>⚠ {w}</div>)}
          </div>
        </button>
        {children(v.id).map(c => node(c, depth + 1))}
      </div>
    )
  }
  return <div>{roots.map(r => node(r, 0))}</div>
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
  const [fillValue, setFillValue] = useState('')
  const [normValues, setNormValues] = useState<Record<string, Record<string, FieldValue>>>({})
  const [versions, setVersions] = useState<Version[]>([])
  const [notes, setNotes] = useState<string[]>([])

  useEffect(() => { api.examples().then(setExamples).catch(() => undefined) }, [])
  useEffect(() => {
    if (dataset) api.versions(dataset.id).then(setVersions).catch(e => setError(e.message))
    else setVersions([])
  }, [dataset])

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

  const normSpec = meta.normalizers.find(n => n.name === normalize)?.params ?? []
  const normValue = (p: Param) => normValues[normalize]?.[p.name] ?? initialValue(p)
  let stepError: string | null = null
  const preprocessSteps = (): Step[] => {
    const steps: Step[] = []
    if (impute !== SKIP) {
      const step: Step = { op: 'impute', action: impute }
      if (impute === 'fill_custom') {
        const v = Number(fillValue)
        if (fillValue.trim() === '' || Number.isNaN(v)) stepError = 'fill_custom needs a number to fill with'
        else step.fill_value = v
      }
      steps.push(step)
    }
    if (invert !== SKIP) steps.push({ op: 'invert', action: invert })
    if (normalize !== SKIP && !normalized) {
      const step: Step = { op: 'normalize', method: normalize }
      try {
        const params = changedParams(normSpec, Object.fromEntries(normSpec.map(p => [p.name, normValue(p)])))
        if (Object.keys(params).length) step.params = params
      } catch (e) { stepError = (e as Error).message }
      steps.push(step)
    }
    return steps
  }
  const planned = preprocessSteps()
  const apply = () => act(async () => {
    const next = await api.preprocess(dataset!.id, planned)
    const added = next.reports.slice(dataset!.reports.length)
    setNotes(added.flatMap(r => (r.warnings as string[] | undefined) ?? []))
    setDataset(next)
  })
  const switchTo = (id: string) => act(async () => { setNotes([]); setDataset(await api.dataset(id)) })
  const runsOn = (id: string) => ctx.runs.filter(r => r.dataset_id === id).length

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
              {impute === 'fill_custom' && (
                <label className="field" style={{ marginTop: -4 }}><span><code>fill_value</code> · the value written into every missing bound</span>
                  <input type="number" step="any" value={fillValue} onChange={e => setFillValue(e.target.value)} placeholder="required" />
                </label>
              )}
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
                {normalized && <span className="tiny">To try another normalization, select the version before it under Versions.</span>}
              </label>
              {!normalized && normalize !== SKIP && normSpec.length > 0 && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: -4 }}>
                  {normSpec.map(p => <ParamInput key={p.name} p={p} value={normValue(p)}
                    onChange={v => setNormValues(s => ({ ...s, [normalize]: { ...(s[normalize] ?? {}), [p.name]: v } }))} />)}
                </div>
              )}
              {stepError && <div className="banner err">{stepError}</div>}
              <button className="btn" disabled={busy || planned.length === 0 || stepError !== null} onClick={apply}>
                {planned.length === 0 ? 'Nothing to apply' : `Apply ${planned.length} step${planned.length === 1 ? '' : 's'}`}</button>
              {notes.length > 0 && (
                <div className="banner warn"><strong>Library messages</strong>
                  <ul style={{ margin: '4px 0 0', paddingLeft: 18 }}>{notes.map((n, i) => <li key={i}>{n}</li>)}</ul></div>
              )}
            </div>
          </section>
        )}

        {dataset && versions.length > 0 && (
          <section className="panel">
            <div className="panel-head"><h2>Versions</h2><span className="small muted">select one to check it, cluster it, or branch from it</span></div>
            <VersionTree versions={versions} current={dataset.id} runsOn={runsOn} onSelect={switchTo} />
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
