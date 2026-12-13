// Okabe–Ito based palette: distinguishable with colour-vision deficiencies, and on white.
const PALETTE = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9', '#CC79A7', '#8C6D31', '#555555']

export const clusterColor = (c: number) => PALETTE[((c % PALETTE.length) + PALETTE.length) % PALETTE.length]

/** The darker shade the library uses for centroids (colour × 0.7). */
export const darker = (hex: string, f = 0.7) =>
  '#' + [1, 3, 5].map(i => Math.round(parseInt(hex.slice(i, i + 2), 16) * f).toString(16).padStart(2, '0')).join('')

export const fmt = (v: number | null | undefined, digits = 3) =>
  v == null || Number.isNaN(v) ? '–' : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-US') : v.toFixed(digits)
