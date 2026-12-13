import { useEffect, useState } from 'react'
import { api } from '../api'
import type { AppCtx } from '../App'
import { clusterColor, fmt } from '../colors'
import type { Comparison, Run } from '../types'

const METRIC_LABELS: Record<string, string> = {
  silhouette: 'Silhouette', calinski_harabasz: 'Calinski–Harabasz', davies_bouldin: 'Davies–Bouldin', dunn: 'Dunn', distortion: 'Distortion',
}

function runName(runs: Run[], r: Run) {
  return `#${runs.indexOf(r) + 1} ${r.algorithm.replace('Interval', '')} · k=${r.n_clusters} · ${r.distance_func}`
}

export default function ComparePage({ ctx }: { ctx: AppCtx }) {
  const { meta, runs, dataset } = ctx
  const [a, setA] = useState(runs[runs.length - 1]?.id ?? '')
  const [b, setB] = useState(runs.length > 1 ? `run:${runs[runs.length - 2].id}` : dataset?.reference_columns[0] ? `ref:${dataset.reference_columns[0]}` : '')
  const [cmp, setCmp] = useState<Comparison | null>(null)
  const [error, setError] = useState<string | null>(null)

  const runA = runs.find(r => r.id === a)
  const sameData = runs.filter(r => runA && r.dataset_id === runA.dataset_id && r.id !== a)
  // Reference columns of the data set the run was fitted on (they survive preprocessing).
  const refs = runA && dataset && runA.dataset_id === dataset.id ? dataset.reference_columns : (dataset?.reference_columns ?? [])

  useEffect(() => {
    setCmp(null); setError(null)
    if (!a || !b) return
    const other = b.startsWith('run:') ? { b: b.slice(4) } : { reference: b.slice(4) }
    api.compare(a, other).then(setCmp).catch(e => setError(e.message))
  }, [a, b])

  const maxCount = cmp ? Math.max(...cmp.counts.flat()) : 1
  const metricNames = [...new Set(runs.flatMap(r => Object.keys(r.metrics)))]
  const best = (m: string) => {
    const vals = runs.map(r => r.metrics[m]).filter((v): v is number => v != null)
    if (!vals.length) return null
    return meta.metrics.find(x => x.name === m)?.maximize ? Math.max(...vals) : Math.min(...vals)
  }

  return (
    <div className="page">
      <main className="col" style={{ flex: '1 1 100%' }}>
        {error && <div className="banner err">{error}</div>}
        <section className="panel">
          <div className="panel-head"><h2>All runs</h2><span className="small muted">best value of each metric in bold; metrics are only comparable on the same data</span></div>
          <div className="scroll-x">
            <table className="tbl">
              <thead><tr><th>Run</th><th>Data</th><th className="num">Sizes</th>{metricNames.map(m => <th key={m} className="num">{METRIC_LABELS[m] ?? m}</th>)}<th className="num">Time</th><th /></tr></thead>
              <tbody>{runs.map(r => (
                <tr key={r.id}>
                  <td>{runName(runs, r)}</td>
                  <td className="muted small">{r.dataset_id === dataset?.id ? dataset.name : r.dataset_id}</td>
                  <td className="num mono">{r.sizes.join(' / ')}</td>
                  {metricNames.map(m => <td key={m} className="num" style={{ fontWeight: r.metrics[m] != null && r.metrics[m] === best(m) ? 600 : 400 }}>{fmt(r.metrics[m])}</td>)}
                  <td className="num">{r.elapsed.toFixed(2)} s</td>
                  <td><button className="btn link small" onClick={() => { ctx.setRunId(r.id); ctx.go('cluster') }}>Open</button></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>Agreement between two labelings</h2>
            <div className="spacer" />
            <label className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>Rows
              <select value={a} onChange={e => setA(e.target.value)}>{runs.map(r => <option key={r.id} value={r.id}>{runName(runs, r)}</option>)}</select>
            </label>
            <label className="field" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>Columns
              <select value={b} onChange={e => setB(e.target.value)}>
                <option value="">Choose…</option>
                {sameData.length > 0 && <optgroup label="Runs on the same data">{sameData.map(r => <option key={r.id} value={`run:${r.id}`}>{runName(runs, r)}</option>)}</optgroup>}
                {refs.length > 0 && <optgroup label="Reference columns">{refs.map(c => <option key={c} value={`ref:${c}`}>{c}</option>)}</optgroup>}
              </select>
            </label>
          </div>
          {!cmp && !error && <p className="muted small">Choose a second run on the same data, or a reference column such as a known class.</p>}
          {cmp && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 20, alignItems: 'flex-start' }}>
              <div className="metric" style={{ flex: '0 0 200px' }}>
                <div className="small muted">Adjusted Rand index</div>
                <div className="v">{cmp.ari.toFixed(3)}</div>
                <div className="tiny muted" style={{ lineHeight: 1.5 }}>1 = same grouping, about 0 = no more agreement than chance. Cluster numbers need not match.</div>
              </div>
              <div className="scroll-x" style={{ flex: '1 1 400px' }}>
                <table className="tbl" style={{ width: 'auto' }}>
                  <thead><tr><th>{runA ? `Run #${runs.indexOf(runA) + 1}` : ''} ↓ · {b.startsWith('run:') ? `Run #${runs.findIndex(r => r.id === cmp.against) + 1}` : cmp.against} →</th>{cmp.columns.map(c => <th key={c} className="num">{b.startsWith('run:') ? `Cluster ${+c + 1}` : c}</th>)}<th className="num">Total</th></tr></thead>
                  <tbody>{cmp.rows.map((rName, i) => (
                    <tr key={rName}>
                      <th style={{ fontWeight: 500 }}><span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}><span className="swatch" style={{ background: clusterColor(+rName) }} />Cluster {+rName + 1}</span></th>
                      {cmp.counts[i].map((n, j) => (
                        <td key={j} className="num" style={{ background: n ? `rgba(79, 70, 229, ${0.08 + 0.6 * (n / maxCount)})` : undefined, color: n / maxCount > 0.6 ? '#fff' : undefined, minWidth: 52 }}>{n}</td>
                      ))}
                      <td className="num muted">{cmp.counts[i].reduce((s, v) => s + v, 0)}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  )
}
