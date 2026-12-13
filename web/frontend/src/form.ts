import type { Param } from './types'

/** Form state of one parameter: a string for text fields, a boolean for check boxes. */
export type FieldValue = string | boolean

export const choiceLabel = (c: unknown) => (c === null ? 'None' : String(c))

/** Form state for a parameter value (the default, or a value stored with a run). */
export function fieldFromValue(p: Param, v: unknown): FieldValue {
  if (p.kind === 'bool') return Boolean(v)
  if (p.kind === 'select') return choiceLabel(v)
  if (v === null || v === undefined) return ''
  if (Array.isArray(v)) return v.join(', ')
  return String(v)
}

export const initialValue = (p: Param): FieldValue => fieldFromValue(p, p.default)

/** Form state of all parameters of an algorithm, from the parameters a run was made with. */
export function fieldsFromParams(spec: Param[], params: Record<string, unknown>): Record<string, FieldValue> {
  return Object.fromEntries(spec.map(p => [p.name, fieldFromValue(p, p.name in params ? params[p.name] : p.default)]))
}

/** JSON with sorted keys, to compare parameter sets. */
export const stableJson = (o: Record<string, unknown>) =>
  JSON.stringify(Object.keys(o).sort().map(k => [k, o[k]]))

/** Parse a field back into the JSON value the API expects; throws with a readable message. */
export function parseValue(p: Param, raw: FieldValue): unknown {
  if (p.kind === 'bool') return Boolean(raw)
  const s = String(raw).trim()
  if (p.kind === 'select') {
    const hit = (p.choices ?? []).find(c => choiceLabel(c) === s)
    return hit === undefined ? s : hit
  }
  if (s === '' || s === 'None') {
    if (p.default === null) return null
    throw new Error(`${p.name} needs a value`)
  }
  if (p.kind === 'int') {
    if (!/^-?\d+$/.test(s)) throw new Error(`${p.name} must be a whole number`)
    return parseInt(s, 10)
  }
  if (p.kind === 'float') {
    const v = Number(s)
    if (Number.isNaN(v)) throw new Error(`${p.name} must be a number`)
    return v
  }
  if (p.kind === 'tuple') {
    const parts = s.split(',').map(x => Number(x.trim()))
    if (parts.some(Number.isNaN)) throw new Error(`${p.name} must be numbers separated by commas`)
    return parts
  }
  if (p.kind === 'optional') {
    if (s.includes(',')) {
      const parts = s.split(',').map(x => Number(x.trim()))
      if (parts.some(Number.isNaN)) throw new Error(`${p.name}: numbers separated by commas, or None`)
      return parts
    }
    const v = Number(s)
    return Number.isNaN(v) ? s : v
  }
  return s
}

/** Only the parameters that differ from the library's defaults, so exported code stays short. */
export function changedParams(params: Param[], values: Record<string, FieldValue>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const p of params) {
    if (!(p.name in values)) continue
    const v = parseValue(p, values[p.name])
    if (JSON.stringify(v) !== JSON.stringify(p.default)) out[p.name] = v
  }
  return out
}
