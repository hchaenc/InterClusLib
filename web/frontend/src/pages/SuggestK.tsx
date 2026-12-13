import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { AppCtx } from '../App'
import { fmt } from '../colors'
import type { Job } from '../types'
import { AlgorithmForm } from './ClusterPage'

const LABELS: Record<string, string> = {
  distortion: 'Distortion', silhouette: 'Silhouette', calinski_harabasz: 'Calinski–Harabasz', davies_bouldin: 'Davies–Bouldin', dunn: 'Dunn',
  elbow: 'Elbow', l_method: 'L method',
}
const METHOD_NOTE: Record<string, string> = {
  elbow: 'ElbowMethod on distortion', l_method: 'LMethod on distortion',
  silhouette: 'MaxMinClusterEvaluator, max', calinski_harabasz: 'MaxMinClusterEvaluator, max',
  davies_bouldin: 'MaxMinClusterEvaluator, min', dunn: 'MaxMinClusterEvaluator, max',
}

function Curve({ name, ks, values, pick, maximize }: { name: string; ks: number[]; values: (number | null)[]; pick: number | null; maximize: boolean | null }) {
  const W = 300, H = 150, L = 44, R = 290, T = 14, B = 124
  const vs = values.filter((v): v is number => v != null)
  if (!vs.length) return null
  const lo = Math.min(...vs), hi = Math.max(...vs), span = hi - lo || 1
  const x = (k: number) => L + ((k - ks[0]) / (ks[ks.length - 1] - ks[0] || 1)) * (R - L)
  const y = (v: number) => B - ((v - lo) / span) * (B - T)
  const pts = ks.map((k, i) => (values[i] == null ? null : [x(k), y(values[i]!)] as const)).filter(Boolean) as (readonly [number, number])[]
  return (
    <figure style={{ margin: 0, border: '1px solid var(--line-soft)', borderRadius: 10, padding: 10 }}>
      <figcaption className="small" style={{ display: 'flex', justifyContent: 'space-between' }}>
        <strong>{LABELS[name] ?? name}</strong>
        <span className="muted tiny">{maximize == null ? 'look for the bend' : maximize ? 'higher is better' : 'lower is better'}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${LABELS[name] ?? name} for k from ${ks[0]} to ${ks[ks.length - 1]}`}>
        {[lo, (lo + hi) / 2, hi].map((t, i) => <g key={i}><line x1={L} x2={R} y1={y(t)} y2={y(t)} stroke="#EEF0F3" /><text x={L - 6} y={y(t) + 4} fontSize={10} fill="#5B6270" textAnchor="end">{fmt(t, 2)}</text></g>)}
        {ks.map(k => <text key={k} x={x(k)} y={B + 16} fontSize={10} fill="#5B6270" textAnchor="middle">{k}</text>)}
        {pick != null && ks.includes(pick) && <line x1={x(pick)} x2={x(pick)} y1={T} y2={B} stroke="#4F46E5" strokeDasharray="3 3" />}
        <polyline points={pts.map(p => p.join(',')).join(' ')} fill="none" stroke="#1F2430" strokeWidth={1.8} />
        {ks.map((k, i) => values[i] == null ? null : <circle key={k} cx={x(k)} cy={y(values[i]!)} r={k === pick ? 5 : 3} fill={k === pick ? '#4F46E5' : '#1F2430'} />)}
      </svg>
    </figure>
  )
}

export default function SuggestK({ ctx }: { ctx: AppCtx }) {
  const { meta, dataset, form, setForm } = ctx
  const [kMin, setKMin] = useState(2)
  const [kMax, setKMax] = useState(Math.min(8, dataset!.n_samples - 1))
  const [metrics, setMetrics] = useState(['distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin'])
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<number>()

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const poll = (id: string) => {
    api.job(id).then(j => {
      setJob(j)
      if (j.status === 'running') timer.current = window.setTimeout(() => poll(id), 400)
    }).catch(e => setError(e.message))
  }
  const start = async () => {
    setError(null)
    try {
      const params = { ...ctx.formParams() }
      delete params.n_clusters
      const j = await api.startKRange({ dataset_id: dataset!.id, algorithm: form.algorithm, params, k_min: kMin, k_max: kMax, metrics })
      setJob(j); poll(j.id)
    } catch (e) { setError((e as Error).message) }
  }
  const useK = (k: number) => {
    setForm({ ...form, values: { ...form.values, [form.algorithm]: { ...(form.values[form.algorithm] ?? {}), n_clusters: String(k) } } })
    ctx.go('cluster')
  }

  const running = job?.status === 'running'
  const res = job?.result
  const ks = res?.k ?? []
  const sug = res?.suggestions ?? {}
  const votes = Object.values(sug).map(s => s.k).filter((k): k is number => k != null)
  const tally = [...new Set(votes)].map(k => ({ k, n: votes.filter(v => v === k).length })).sort((a, b) => b.n - a.n || a.k - b.k)
  const needsK = meta.algorithms.filter(a => a.needs_k).map(a => a.name)

  return (
    <div className="page">
      <aside className="panel" style={{ flex: '1 1 260px', maxWidth: 320, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <button className="btn link small" style={{ alignSelf: 'flex-start' }} onClick={() => ctx.go('cluster')}>← Back to clustering</button>
        <h2>Suggest k</h2>
        <p className="small muted" style={{ margin: 0, lineHeight: 1.5 }}>
          Fits the algorithm below once for every k in the range, on the current data (<strong>{dataset!.name}</strong>{dataset!.steps.length ? `, after ${dataset!.steps.length} step${dataset!.steps.length > 1 ? 's' : ''}` : ''}), then applies the library's selection methods to the curves. Choosing k needs clustering: nothing here can be computed without fitting.
        </p>
        {!needsK.includes(form.algorithm) && <div className="banner warn">{form.algorithm} has no n_clusters. Choose another algorithm.</div>}
        <AlgorithmForm ctx={{ ...ctx, meta: { ...meta, algorithms: meta.algorithms.filter(a => a.needs_k) } }} hide={['n_clusters']} />
        <div style={{ display: 'flex', gap: 8 }}>
          <label className="field" style={{ flex: 1 }}>k from<input type="number" min={2} value={kMin} onChange={e => setKMin(+e.target.value)} /></label>
          <label className="field" style={{ flex: 1 }}>to<input type="number" min={3} value={kMax} onChange={e => setKMax(+e.target.value)} /></label>
        </div>
        <fieldset style={{ border: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
          <legend className="field" style={{ marginBottom: 4 }}>Curves</legend>
          {meta.metrics.map(m => (
            <label key={m.name} className="check"><input type="checkbox" checked={metrics.includes(m.name)}
              onChange={e => setMetrics(e.target.checked ? [...metrics, m.name] : metrics.filter(x => x !== m.name))} />{LABELS[m.name]}{m.name === 'distortion' && <span className="tiny muted">(elbow, L method)</span>}</label>
          ))}
        </fieldset>
        {running
          ? <button className="btn" style={{ minHeight: 44 }} onClick={() => api.cancelJob(job!.id).catch(e => setError(e.message))}>Cancel</button>
          : <button className="btn primary" style={{ minHeight: 44 }} disabled={!needsK.includes(form.algorithm) || metrics.length === 0} onClick={start}>Compute {Math.max(0, kMax - kMin + 1)} fits</button>}
        {job && (
          <div>
            <div className="progress"><div style={{ width: `${(job.done / job.total) * 100}%` }} /></div>
            <div className="tiny muted" style={{ marginTop: 4 }}>{job.status === 'running' ? `${job.done} of ${job.total} · ${job.current ?? ''}` : `${job.status} · ${job.done} of ${job.total} fits`}</div>
          </div>
        )}
      </aside>

      <main className="col" style={{ flex: '999 1 560px' }}>
        {error && <div className="banner err">{error}</div>}
        {job?.error && <div className="banner err">{job.error}</div>}
        {!res && <section className="panel"><h2>Metric curves</h2><p className="muted">Run the computation to see how each metric changes with k.</p></section>}
        {res && ks.length > 0 && (
          <>
            {tally.length > 0 && (
              <section className="panel">
                <div className="panel-head"><h2>What the methods suggest</h2><span className="small muted">k = {ks[0]}–{ks[ks.length - 1]}</span></div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
                  {tally.map(t => (
                    <button key={t.k} className="btn" onClick={() => useK(t.k)} style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', minWidth: 140 }}>
                      <span style={{ fontSize: 20, fontWeight: 600 }}>k = {t.k}</span>
                      <span className="tiny muted">{t.n} of {votes.length} methods · use this k</span>
                    </button>
                  ))}
                </div>
                <table className="tbl" style={{ marginTop: 12 }}>
                  <thead><tr><th>Method</th><th>Rule</th><th className="num">k</th></tr></thead>
                  <tbody>{Object.entries(sug).map(([m, s]) => <tr key={m}><td>{LABELS[m] ?? m}</td><td className="muted"><code>{METHOD_NOTE[m]}</code></td><td className="num">{s.k ?? <span className="muted" title={s.error}>–</span>}</td></tr>)}</tbody>
                </table>
                <p className="tiny muted" style={{ marginBottom: 0 }}>The methods often disagree; a k that suits the purpose of the analysis can be a better choice than the majority.</p>
              </section>
            )}
            <section className="panel">
              <div className="panel-head"><h2>Curves</h2></div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
                {Object.entries(res.metrics).map(([m, byK]) => (
                  <Curve key={m} name={m} ks={ks} values={ks.map(k => byK[String(k)] ?? null)}
                    pick={m === 'distortion' ? (sug.elbow?.k ?? null) : (sug[m]?.k ?? null)}
                    maximize={m === 'distortion' ? null : meta.metrics.find(x => x.name === m)?.maximize ?? null} />
                ))}
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  )
}
