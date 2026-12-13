// Shapes of the API's JSON answers (see web/backend/app).

export type Interval = [number | null, number | null]

export interface Param {
  name: string
  default: unknown
  kind: 'int' | 'float' | 'bool' | 'select' | 'text' | 'tuple' | 'optional'
  choices: (string | number)[] | null
}

export interface Meta {
  library_version: string
  algorithms: { name: string; params: Param[]; needs_k: boolean }[]
  distances: string[]
  similarities: string[]
  normalizers: { name: string; params: Param[] }[]
  missing_actions: string[]
  inversion_actions: string[]
  metrics: { name: string; maximize: boolean }[]
  figures: { name: string; params: Param[]; algorithms: string[] | null }[]
}

export interface Step {
  op: 'rename' | 'impute' | 'invert' | 'normalize'
  [key: string]: unknown
}

export interface DatasetSummary {
  id: string
  name: string
  parent_id: string | null
  n_samples: number
  features: string[]
  reference_columns: string[]
  suggested_renames: Record<string, string>
  steps: Step[]
  reports: Record<string, unknown>[]
  lineage: string[]
  preview: { label: string; intervals: Interval[]; reference: Record<string, unknown> }[]
}

export interface Version {
  id: string
  parent_id: string | null
  step: Step | null
  report: Record<string, unknown> | null
  n_samples: number
  created: number
}

export interface IntervalsPayload {
  features: string[]
  labels: string[]
  intervals: [number, number][][]
  reference: Record<string, (string | null)[]>
}

export interface Finding {
  severity: 'error' | 'warning' | 'info'
  check: string
  feature: string | null
  count: number | null
  share: number | null
  rows: (string | number)[] | null
  message: string
}

export interface CheckReport {
  ok: boolean
  counts: { error: number; warning: number; info: number }
  findings: Finding[]
  metric: string | null
}

export interface RunSummary {
  id: string
  dataset_id: string
  algorithm: string
  params: Record<string, unknown>
  metrics: Record<string, number | null>
  warnings: string[]
  elapsed: number
  sizes: number[]
  n_clusters: number
  distance_func: string
  is_similarity: boolean
  extra: Record<string, unknown>
  created: number
}

export interface Run extends RunSummary {
  labels: number[]
  centroids: [number, number][][]
}

export interface Comparison {
  rows: string[]
  columns: string[]
  counts: number[][]
  ari: number
  against: string
}

export interface Job {
  id: string
  kind: string
  status: 'running' | 'finished' | 'cancelled' | 'failed'
  done: number
  total: number
  current: string | null
  error: string | null
  request: { dataset_id: string; algorithm: string; params: Record<string, unknown>; metrics: string[] } | null
  result: {
    k: number[]
    metrics: Record<string, Record<string, number | null>>
    suggestions: Record<string, { k: number | null; from: string; error?: string }>
  } | null
}
