import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from './api'
import { changedParams, initialValue, type FieldValue } from './form'
import type { DatasetSummary, Meta, Run } from './types'
import DataPage from './pages/DataPage'
import ClusterPage from './pages/ClusterPage'
import SuggestK from './pages/SuggestK'
import ComparePage from './pages/ComparePage'
import ExportPage from './pages/ExportPage'

export type Page = 'data' | 'cluster' | 'k' | 'compare' | 'export'

export interface AlgoForm {
  algorithm: string
  values: Record<string, Record<string, FieldValue>>
}

export interface AppCtx {
  meta: Meta
  dataset: DatasetSummary | null
  setDataset: (d: DatasetSummary | null) => void
  runs: Run[]
  addRun: (r: Run) => void
  updateRun: (r: Run) => void
  removeRun: (id: string) => void
  runId: string | null
  setRunId: (id: string | null) => void
  form: AlgoForm
  setForm: (f: AlgoForm) => void
  formParams: () => Record<string, unknown>
  go: (p: Page) => void
}

const SAVED = 'icl-studio-session'

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [page, setPage] = useState<Page>('data')
  const [dataset, setDataset] = useState<DatasetSummary | null>(null)
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState<string | null>(null)
  const [form, setForm] = useState<AlgoForm>({ algorithm: 'IntervalKMeans', values: {} })

  useEffect(() => {
    api.meta().then(m => {
      setMeta(m)
      // Restore the last session if the server still has it (it keeps data in memory only).
      const saved = JSON.parse(localStorage.getItem(SAVED) ?? 'null')
      if (saved?.datasetId) {
        api.dataset(saved.datasetId).then(async d => {
          setDataset(d)
          const restored = (await Promise.all((saved.runIds ?? []).map((id: string) => api.run(id).catch(() => null))))
            .filter(Boolean) as Run[]
          setRuns(restored)
          if (restored.length) setRunId(restored[restored.length - 1].id)
          if (saved.form) setForm(saved.form)
          setPage(saved.page && saved.page !== 'k' ? saved.page : 'data')
        }).catch(() => localStorage.removeItem(SAVED))
      }
    }).catch(e => setError(e.message))
  }, [])

  useEffect(() => {
    if (!dataset) return
    localStorage.setItem(SAVED, JSON.stringify({ datasetId: dataset.id, runIds: runs.map(r => r.id), form, page }))
  }, [dataset, runs, form, page])

  const formParams = useCallback(() => {
    const spec = meta?.algorithms.find(a => a.name === form.algorithm)
    if (!spec) return {}
    const values = Object.fromEntries(spec.params.map(p => [p.name, form.values[form.algorithm]?.[p.name] ?? initialValue(p)]))
    return changedParams(spec.params, values)
  }, [meta, form])

  const ctx: AppCtx | null = useMemo(() => meta && {
    meta, dataset, setDataset, runs, runId, setRunId, form, setForm, formParams, go: setPage,
    addRun: (r: Run) => { setRuns(rs => [...rs, r]); setRunId(r.id) },
    updateRun: (r: Run) => setRuns(rs => rs.map(x => (x.id === r.id ? r : x))),
    removeRun: (id: string) => {
      setRuns(rs => rs.filter(r => r.id !== id))
      setRunId(cur => (cur === id ? null : cur))
      api.deleteRun(id).catch(() => undefined)
    },
  }, [meta, dataset, runs, runId, form, formParams])

  const steps: [Page, string, boolean][] = [
    ['data', '1 Data', true],
    ['cluster', '2 Cluster', !!dataset],
    ['compare', '3 Compare', runs.length > 0],
    ['export', '4 Export', runs.length > 0],
  ]

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><rect x="2" y="5" width="10" height="7" rx="1.5" fill="none" stroke="#4F46E5" strokeWidth="1.6" /><rect x="9" y="10" width="11" height="7" rx="1.5" fill="none" stroke="#1F2430" strokeWidth="1.6" /></svg>
          interClusLib studio
        </div>
        {dataset && <span className="chip">{dataset.name} · {dataset.n_samples} × {dataset.features.length} intervals</span>}
        <nav className="nav" aria-label="Workflow">
          {steps.map(([p, label, enabled]) => (
            <button key={p} className={page === p || (p === 'cluster' && page === 'k') ? 'on' : ''} disabled={!enabled} onClick={() => setPage(p)}>{label}</button>
          ))}
        </nav>
        <div className="spacer" />
        <span className="status">
          <span className="dot" style={{ background: meta ? '#16A34A' : error ? '#DC2626' : '#9CA3AF' }} />
          {meta ? `API · interClusLib ${meta.library_version}` : error ? 'API not reachable' : 'Connecting…'}
        </span>
      </header>
      {error && <div className="page"><div className="banner err" style={{ flex: 1 }}>{error}</div></div>}
      {ctx && page === 'data' && <DataPage ctx={ctx} />}
      {ctx && page === 'cluster' && dataset && <ClusterPage ctx={ctx} />}
      {ctx && page === 'k' && dataset && <SuggestK ctx={ctx} />}
      {ctx && page === 'compare' && <ComparePage ctx={ctx} />}
      {ctx && page === 'export' && <ExportPage ctx={ctx} />}
    </>
  )
}
