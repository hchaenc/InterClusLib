import type {
  CheckReport, Comparison, DatasetSummary, IntervalsPayload, Job, Meta, Run, RunSummary, Step, Version,
} from './types'

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new ApiError("Can't reach the API. Is the backend running on port 8000?", 0)
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON */ }
    throw new ApiError(detail, res.status)
  }
  const type = res.headers.get('content-type') ?? ''
  return (type.includes('application/json') ? res.json() : res.text()) as Promise<T>
}

const json = (body: unknown): RequestInit => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})

export const api = {
  meta: () => request<Meta>('/api/meta'),
  examples: () => request<{ name: string; title: string }[]>('/api/examples'),
  loadExample: (name: string) => request<DatasetSummary>(`/api/datasets/examples/${name}`, { method: 'POST' }),
  upload: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<DatasetSummary>('/api/datasets/upload', { method: 'POST', body: form })
  },
  dataset: (id: string) => request<DatasetSummary>(`/api/datasets/${id}`),
  versions: (id: string) => request<Version[]>(`/api/datasets/${id}/versions`),
  intervals: (id: string) => request<IntervalsPayload>(`/api/datasets/${id}/intervals`),
  check: (id: string, metric?: string) =>
    request<CheckReport>(`/api/datasets/${id}/check${metric ? `?metric=${encodeURIComponent(metric)}` : ''}`),
  rename: (id: string, columns: Record<string, string>) =>
    request<DatasetSummary>(`/api/datasets/${id}/rename`, json({ columns })),
  preprocess: (id: string, steps: Step[]) =>
    request<DatasetSummary>(`/api/datasets/${id}/preprocess`, json({ steps })),
  createRun: (body: { dataset_id: string; algorithm: string; params: Record<string, unknown>; metrics?: string[] }) =>
    request<Run>('/api/runs', json(body)),
  runs: () => request<RunSummary[]>('/api/runs'),
  run: (id: string) => request<Run>(`/api/runs/${id}`),
  addMetrics: (id: string, metrics: string[]) => request<Run>(`/api/runs/${id}/metrics`, json({ metrics })),
  deleteRun: (id: string) => request<unknown>(`/api/runs/${id}`, { method: 'DELETE' }),
  silhouette: (id: string) => request<{ values: number[]; mean: number }>(`/api/runs/${id}/silhouette`),
  pca: (id: string) => request<{ points: [number, number][]; centroids: [number, number][]; explained_variance_ratio: number[] }>(`/api/runs/${id}/pca`),
  compare: (a: string, other: { b?: string; reference?: string }) => {
    const q = new URLSearchParams({ a, ...(other.b ? { b: other.b } : { reference: other.reference ?? '' }) })
    return request<Comparison>(`/api/compare?${q}`)
  },
  startKRange: (body: { dataset_id: string; algorithm: string; params: Record<string, unknown>; k_min: number; k_max: number; metrics: string[] }) =>
    request<Job>('/api/jobs/k-range', json(body)),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  cancelJob: (id: string) => request<Job>(`/api/jobs/${id}`, { method: 'DELETE' }),
  code: (id: string) => request<string>(`/api/runs/${id}/export/code`),
  pipeline: (id: string) => request<unknown>(`/api/runs/${id}/export/pipeline`),
}

export const figureUrl = (runId: string, kind: string, params: Record<string, unknown>, format = 'png', dpi = 150) =>
  `/api/runs/${runId}/figure/${kind}?${new URLSearchParams({ format, dpi: String(dpi), params: JSON.stringify(params) })}`

export const labelsUrl = (runId: string, withData = false) =>
  `/api/runs/${runId}/export/labels.csv${withData ? '?with_data=true' : ''}`
