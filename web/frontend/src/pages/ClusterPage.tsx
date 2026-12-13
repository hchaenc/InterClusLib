import { useEffect, useState } from 'react'
import { api } from '../api'
import type { AppCtx } from '../App'
import ChartPanel from '../charts/ChartPanel'
import { clusterColor, fmt } from '../colors'
import { choiceLabel, fieldsFromParams, initialValue, stableJson, type FieldValue } from '../form'
import type { DatasetSummary, IntervalsPayload, Param, Run, Step } from '../types'

export const METRIC_LABELS: Record<string, string> = {
  silhouette: 'Silhouette', calinski_harabasz: 'Calinski–Harabasz', davies_bouldin: 'Davies–Bouldin', dunn: 'Dunn', distortion: 'Distortion',
}
const DETAIL_LABELS: Record<string, string> = {
  inertia: 'Inertia', objective: 'Objective', n_iter: 'Iterations', converged: 'Converged', log_likelihood: 'Log-likelihood',
  bic: 'BIC', aic: 'AIC', n_parameters: 'Free parameters', quantization_error: 'Quantization error', topographic_error: 'Topographic error',
}

const pyValue = (v: unknown) => (v === null ? 'None' : Array.isArray(v) ? `(${v.join(', ')})` : String(v))

export function stepLabel(s: Step): string {
  if (s.op === 'rename') return 'Column mapping'
  if (s.op === 'impute') return `MissingValueImputer · ${s.action}${s.fill_value != null ? ` = ${s.fill_value}` : ''}`
  if (s.op === 'invert') return `InvertedIntervalHandler · ${s.action}`
  if (s.op === 'normalize') {
    const params = Object.entries((s.params as Record<string, unknown> | undefined) ?? {})
    return `${s.method}${params.length ? `(${params.map(([k, v]) => `${k}=${pyValue(v)}`).join(', ')})` : ''}`
  }
  return s.op
}
const stepsText = (steps: Step[]) => (steps.length ? steps.map(stepLabel).join(' → ') : 'no preprocessing')
const showValue = (v: unknown) => (v === null ? 'None' : Array.isArray(v) ? `(${v.join(', ')})` : String(v))
const RELATION_TEXT = { current: 'this data', earlier: 'an earlier version of this data', sibling: 'another version of this data', other: 'other data' }

export function AlgorithmForm({ ctx, onSuggestK, hide = [] }: { ctx: AppCtx; onSuggestK?: () => void; hide?: string[] }) {
  const { meta, form, setForm } = ctx
  const spec = meta.algorithms.find(a => a.name === form.algorithm)!
  const value = (p: Param): FieldValue => form.values[form.algorithm]?.[p.name] ?? initialValue(p)
  const set = (name: string, v: FieldValue) =>
    setForm({ ...form, values: { ...form.values, [form.algorithm]: { ...(form.values[form.algorithm] ?? {}), [name]: v } } })
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <label className="field">Algorithm
        <select value={form.algorithm} onChange={e => setForm({ ...form, algorithm: e.target.value })}>
          {meta.algorithms.map(a => <option key={a.name}>{a.name}</option>)}
        </select>
      </label>
      {spec.params.filter(p => !hide.includes(p.name)).map(p => (
        <div key={p.name} className="field">
          <span style={{ display: 'flex', justifyContent: 'space-between' }}><code>{p.name}</code>{p.default !== null && p.kind !== 'bool' && <span className="tiny">default {String(Array.isArray(p.default) ? p.default.join(', ') : p.default)}</span>}</span>
          {p.kind === 'bool'
            ? <label className="check"><input type="checkbox" checked={Boolean(value(p))} onChange={e => set(p.name, e.target.checked)} />{value(p) ? 'True' : 'False'}</label>
            : p.kind === 'select'
              ? <select value={String(value(p))} onChange={e => set(p.name, e.target.value)}>{(p.choices ?? []).map(c => <option key={choiceLabel(c)}>{choiceLabel(c)}</option>)}</select>
              : <input type={p.kind === 'int' || p.kind === 'float' ? 'number' : 'text'} step={p.kind === 'float' ? 'any' : undefined}
                  value={String(value(p))} placeholder={p.default === null ? 'None' : undefined} onChange={e => set(p.name, e.target.value)} />}
          {p.name === 'n_clusters' && onSuggestK && <button className="btn link small" style={{ alignSelf: 'flex-start' }} onClick={onSuggestK}>Not sure? Suggest k from metrics</button>}
        </div>
      ))}
    </div>
  )
}

type Relation = 'current' | 'earlier' | 'sibling' | 'other'
const GROUPS: [Relation, string][] = [
  ['current', 'ON THIS DATA'], ['earlier', 'ON AN EARLIER VERSION'], ['sibling', 'ON ANOTHER VERSION'], ['other', 'ON OTHER DATA'],
]

export default function ClusterPage({ ctx }: { ctx: AppCtx }) {
  const { meta, dataset, runs, runId, setRunId, form, setForm } = ctx
  const ds = dataset!
  const [datasets, setDatasets] = useState<Record<string, DatasetSummary>>({ [ds.id]: ds })
  const [intervals, setIntervals] = useState<Record<string, IntervalsPayload>>({})
  const [busy, setBusy] = useState(false)
  const [adding, setAdding] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [metrics, setMetrics] = useState<string[]>(['silhouette', 'calinski_harabasz', 'davies_bouldin'])
  const [focus, setFocus] = useState(-1)
  const [hover, setHover] = useState(-1)

  // Summaries of the data sets the runs were fitted on, to tell which version of the data each run used.
  useEffect(() => {
    setDatasets(d => ({ ...d, [ds.id]: ds }))
    const missing = [...new Set(runs.map(r => r.dataset_id))].filter(id => !datasets[id])
    missing.forEach(id => api.dataset(id).then(s => setDatasets(d => ({ ...d, [id]: s }))).catch(() => undefined))
  }, [runs, ds]) // eslint-disable-line react-hooks/exhaustive-deps

  const relation = (r: Run): Relation => {
    if (r.dataset_id === ds.id) return 'current'
    if (ds.lineage.includes(r.dataset_id)) return 'earlier'
    const other = datasets[r.dataset_id]
    return other && other.lineage[0] === ds.lineage[0] ? 'sibling' : 'other'
  }
  const onCurrent = runs.filter(r => relation(r) === 'current')
  const run = runs.find(r => r.id === runId) ?? onCurrent[onCurrent.length - 1]
  const runData = run ? intervals[run.dataset_id] : undefined
  const runDs = run ? datasets[run.dataset_id] : undefined
  const stale = run ? relation(run) !== 'current' : false

  useEffect(() => {
    if (run && !intervals[run.dataset_id]) {
      api.intervals(run.dataset_id).then(p => setIntervals(m => ({ ...m, [run.dataset_id]: p }))).catch(e => setError(e.message))
    }
  }, [run?.dataset_id]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setFocus(-1); setHover(-1) }, [run?.id])

  // Does the form on the right still describe the run on screen?
  let formParams: Record<string, unknown> | null = null
  let formError: string | null = null
  try { formParams = ctx.formParams() } catch (e) { formError = (e as Error).message }
  const changes: string[] = []
  if (run) {
    if (form.algorithm !== run.algorithm) changes.push(`algorithm ${run.algorithm} → ${form.algorithm}`)
    else if (formParams && stableJson(formParams) !== stableJson(run.params)) {
      for (const k of [...new Set([...Object.keys(run.params), ...Object.keys(formParams)])].sort()) {
        if (JSON.stringify(run.params[k]) === JSON.stringify(formParams[k])) continue
        const dflt = meta.algorithms.find(a => a.name === run.algorithm)?.params.find(p => p.name === k)?.default
        const show = (v: unknown) => (v === undefined ? `${showValue(dflt)} (default)` : showValue(v))
        changes.push(`${k} ${show(run.params[k])} → ${show(formParams[k])}`)
      }
    }
  }
  const edited = changes.length > 0 || formError !== null

  const select = (r: Run) => {
    setRunId(r.id)
    const spec = meta.algorithms.find(a => a.name === r.algorithm)
    if (spec) setForm({ algorithm: r.algorithm, values: { ...form.values, [r.algorithm]: fieldsFromParams(spec.params, r.params) } })
  }
  const act = async (fn: () => Promise<void>) => {
    setBusy(true); setError(null)
    try { await fn() } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const submit = () => act(async () => {
    ctx.addRun(await api.createRun({ dataset_id: ds.id, algorithm: form.algorithm, params: ctx.formParams(), metrics }))
  })
  const rerunOnCurrent = (r: Run) => act(async () => {
    const created = await api.createRun({ dataset_id: ds.id, algorithm: r.algorithm, params: r.params, metrics: Object.keys(r.metrics) })
    ctx.addRun(created)
    select(created)
  })
  const addMetric = async (m: string) => {
    if (!run) return
    setAdding(m); setError(null)
    try { ctx.updateRun(await api.addMetrics(run.id, [m])) } catch (e) { setError((e as Error).message) } finally { setAdding(null) }
  }

  const hv = run && runData && hover >= 0 ? hover : -1
  const missingMetrics = run ? meta.metrics.filter(m => run.metrics[m.name] == null) : []
  const orderedMetrics = run ? meta.metrics.filter(m => run.metrics[m.name] !== undefined) : []
  // K-Means reports the same value as inertia and as objective; show it once.
  const details = run ? Object.entries(run.extra).filter(([k, v]) => v !== null && typeof v !== 'object'
    && !(k === 'objective' && run.extra.inertia === v)) : []
  const number = (r: Run) => runs.indexOf(r) + 1

  return (
    <div className="page">
      <aside className="col" style={{ flex: '1 1 220px', maxWidth: 270 }}>
        <section className="panel">
          <div className="label" style={{ marginBottom: 8 }}>PIPELINE</div>
          <div className="steps">
            <div className="step"><span style={{ color: '#16A34A' }}>✓</span><div><div className="t">{ds.name}</div><div className="tiny muted">{ds.n_samples} rows · {ds.features.join(', ')}</div></div></div>
            {ds.steps.map((s, i) => <div className="step" key={i}><span style={{ color: '#16A34A' }}>✓</span><div className="t">{stepLabel(s)}</div></div>)}
            <div className="step on">
              <span style={{ color: 'var(--accent)' }}>●</span>
              <div>
                <div className="t">{form.algorithm}</div>
                <div className="tiny muted">
                  {!run ? 'not run yet' : stale ? `showing run #${number(run)}, fitted on ${RELATION_TEXT[relation(run)]}` : edited ? `parameters edited since run #${number(run)}` : `run #${number(run)} · ${run.n_clusters} clusters · ${run.distance_func}`}
                </div>
              </div>
            </div>
            <button className="btn small" onClick={() => ctx.go('data')}>Change data or preprocessing</button>
          </div>
        </section>
        <section className="panel">
          {runs.length === 0 && <div className="small muted">No runs yet.</div>}
          {GROUPS.map(([rel, title]) => {
            const group = runs.filter(r => relation(r) === rel)
            if (!group.length) return null
            return (
              <div key={rel} style={{ marginBottom: 10 }}>
                <div className="label" style={{ marginBottom: 6 }}>RUNS {title}</div>
                {group.map(r => (
                  <div key={r.id} style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '5px 8px', borderRadius: 6, background: r.id === run?.id ? '#F1F2F5' : undefined }} className="small">
                    <button className="btn link small" style={{ color: rel === 'current' ? 'var(--text)' : 'var(--muted)', flex: 1, textAlign: 'left' }} onClick={() => select(r)}
                      title={datasets[r.dataset_id] ? `${datasets[r.dataset_id].name}: ${stepsText(datasets[r.dataset_id].steps)}` : undefined}>
                      #{number(r)} {r.algorithm.replace('Interval', '')} k={r.n_clusters}
                    </button>
                    <span className="muted">{fmt(r.metrics.silhouette)}</span>
                    <button className="btn link small" aria-label={`Delete run ${number(r)}`} onClick={() => ctx.removeRun(r.id)}>×</button>
                  </div>
                ))}
              </div>
            )
          })}
          {runs.length > 0 && <div className="tiny muted">Number on the right: silhouette. Selecting a run loads its parameters into the form.</div>}
        </section>
      </aside>

      <main className="col" style={{ flex: '999 1 560px' }}>
        {error && <div className="banner err">{error}</div>}
        {!run && <section className="panel"><h2>Run a clustering</h2><p className="muted">Choose an algorithm and its parameters on the right, then run it. Each run is kept, so you can compare runs later.</p></section>}
        {run && stale && (
          <div className="banner warn" style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
            <div style={{ flex: '1 1 320px' }}>
              <strong>Run #{number(run)} was fitted on {RELATION_TEXT[relation(run)]}.</strong>
              <div>Its data: {runDs ? `${runDs.name} · ${stepsText(runDs.steps)}` : '…'}</div>
              <div>Current data: {ds.name} · {stepsText(ds.steps)}</div>
            </div>
            {runDs && runDs.features.join() === ds.features.join()
              ? <button className="btn" disabled={busy} onClick={() => rerunOnCurrent(run)}>Run with these parameters on the current data</button>
              : <span className="small">The features differ, so it cannot be rerun on the current data.</span>}
          </div>
        )}
        {run && !stale && edited && (
          <div className="banner info" style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
            <div style={{ flex: '1 1 320px' }}>
              <strong>The parameters on the right are not those of run #{number(run)}.</strong>
              <div>{formError ?? changes.join(' · ')}</div>
            </div>
            <button className="btn small" onClick={() => select(run)}>Restore run #{number(run)}</button>
            <button className="btn small primary" disabled={busy || formError !== null} onClick={submit}>Run</button>
          </div>
        )}
        {run && (
          <>
            <div className="metrics">
              {orderedMetrics.map(m => (
                <div className="metric" key={m.name}><div className="small muted">{METRIC_LABELS[m.name] ?? m.name}</div><div className="v">{fmt(run.metrics[m.name])}</div>
                  <div className="tiny muted">{m.maximize ? 'higher is better' : 'lower is better'}</div></div>
              ))}
              <div className="metric"><div className="small muted">Fit time</div><div className="v">{run.elapsed < 1 ? `${(run.elapsed * 1000).toFixed(0)} ms` : `${run.elapsed.toFixed(2)} s`}</div><div className="tiny muted">{run.algorithm}</div></div>
              {missingMetrics.length > 0 && (
                <div className="metric" style={{ borderStyle: 'dashed' }}>
                  <div className="small muted">Add a metric to this run</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 6 }}>
                    {missingMetrics.map(m => <button key={m.name} className="btn small" disabled={adding !== null} onClick={() => addMetric(m.name)}>{adding === m.name ? 'Computing…' : `+ ${METRIC_LABELS[m.name] ?? m.name}`}</button>)}
                  </div>
                </div>
              )}
            </div>
            {details.length > 0 && (
              <section className="panel" style={{ padding: '10px 14px' }}>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 22px', alignItems: 'baseline' }} className="small">
                  <span className="label">MODEL</span>
                  {details.map(([k, v]) => (
                    <span key={k}><span className="muted">{DETAIL_LABELS[k] ?? k}</span>{' '}
                      <strong style={{ fontWeight: 600, color: k === 'converged' && v === false ? 'var(--err-text)' : undefined }}>{typeof v === 'number' ? fmt(v, Number.isInteger(v) ? 0 : 4) : String(v)}</strong></span>
                  ))}
                </div>
              </section>
            )}
            {run.warnings.length > 0 && <div className="banner warn"><strong>Library messages</strong><ul style={{ margin: '4px 0 0', paddingLeft: 18 }}>{run.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul></div>}
            <section className="panel" style={{ paddingBottom: 8 }}>
              <div className="panel-head" style={{ marginBottom: 0 }}>
                <h2>Clusters</h2>
                <div className="legend">
                  {run.sizes.map((n, c) => (
                    <button key={c} className={focus === c ? 'on' : focus >= 0 ? 'off' : ''} onClick={() => setFocus(focus === c ? -1 : c)}>
                      <span className="swatch" style={{ background: clusterColor(c) }} />Cluster {c + 1} ({n})
                    </button>
                  ))}
                </div>
              </div>
            </section>
            {runData ? <ChartPanel meta={meta} run={run} data={runData} focus={focus} hover={hover} setHover={setHover} /> : <section className="panel muted small">Loading the data of this run…</section>}
            <div className="banner info" style={{ minHeight: 40 }}>
              {hv >= 0 && runData ? (
                <span><strong>{runData.labels[hv]}</strong> · cluster {run.labels[hv] + 1} · {runData.features.map((f, j) => `${f} [${fmt(runData.intervals[hv][j][0], 2)}, ${fmt(runData.intervals[hv][j][1], 2)}]`).join(' · ')}</span>
              ) : <span>Hover a sample to see its intervals. Click a cluster above to isolate it.</span>}
            </div>
            {runData && (
              <section className="panel">
                <div className="panel-head"><h2>Cluster profiles</h2><span className="small muted">centroids, in the units of the processed data</span></div>
                <div className="scroll-x">
                  <table className="tbl">
                    <thead><tr><th>Cluster</th><th className="num">Size</th>{runData.features.map(f => <th key={f}>{f}</th>)}</tr></thead>
                    <tbody>{run.centroids.map((c, i) => (
                      <tr key={i}><th><span style={{ display: 'inline-flex', gap: 6, alignItems: 'center', fontWeight: 500 }}><span className="swatch" style={{ background: clusterColor(i) }} />Cluster {i + 1}</span></th>
                        <td className="num">{run.sizes[i]}</td>{c.map((iv, j) => <td key={j} className="mono">[{fmt(iv[0], 3)}, {fmt(iv[1], 3)}]</td>)}</tr>
                    ))}</tbody>
                  </table>
                </div>
              </section>
            )}
          </>
        )}
      </main>

      <aside className="panel" style={{ flex: '1 1 240px', maxWidth: 300, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <h2>Parameters</h2>
        <AlgorithmForm ctx={ctx} onSuggestK={meta.algorithms.find(a => a.name === form.algorithm)?.needs_k ? () => ctx.go('k') : undefined} />
        <fieldset style={{ border: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
          <legend className="field" style={{ marginBottom: 4 }}>Metrics</legend>
          {meta.metrics.map(m => (
            <label key={m.name} className="check"><input type="checkbox" checked={metrics.includes(m.name)}
              onChange={e => setMetrics(e.target.checked ? [...metrics, m.name] : metrics.filter(x => x !== m.name))} />{METRIC_LABELS[m.name] ?? m.name}</label>
          ))}
        </fieldset>
        {formError && <div className="banner err">{formError}</div>}
        <button className="btn primary" style={{ minHeight: 44 }} disabled={busy || formError !== null} onClick={submit}>{busy ? 'Running…' : 'Run'}</button>
        <div className="tiny muted" style={{ lineHeight: 1.5 }}>Fields come from <code>GET /api/meta</code>, which reads the library's signatures. Only values that differ from the defaults are sent. Each run is kept.</div>
      </aside>
    </div>
  )
}
