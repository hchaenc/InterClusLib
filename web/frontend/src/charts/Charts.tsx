// Interactive SVG versions of the library's figures. They follow the library's drawing rules where
// they matter for reading the chart; the exact matplotlib figure is a download away.
import type { ReactNode } from 'react'
import { clusterColor, darker } from '../colors'

export const W = 640
export const H = 360
const L = 50, R = 620, T = 20, B = 320

type Iv = [number, number]
export interface ChartData {
  X: Iv[][]              // samples × features × [lower, upper]
  labels: number[]
  centroids: Iv[][]
  features: string[]
  names: string[]
  shown: number[]        // indices of the samples to draw
}
export interface Interaction {
  focus: number
  hover: number
  setHover: (i: number) => void
}
type P = Record<string, unknown>

const lin = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0)
const r1 = (v: number) => Math.round(v * 10) / 10
const num = (v: unknown, d: number) => (typeof v === 'number' && !Number.isNaN(v) ? v : d)

function niceTicks(lo: number, hi: number, n = 6) {
  const span = hi - lo || 1
  const raw = span / n, mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) ?? raw
  const out: number[] = []
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(Math.abs(t) < 1e-12 ? 0 : +t.toPrecision(6))
  return out
}

function Axes({ x, y, xt, yt, xLabel, yLabel }: { x: (v: number) => number; y: (v: number) => number; xt: number[]; yt: number[]; xLabel?: string; yLabel?: string }) {
  return (
    <g>
      {xt.map(t => <g key={'x' + t}><line x1={x(t)} x2={x(t)} y1={T} y2={B} stroke="#EEF0F3" /><text x={x(t)} y={B + 16} fontSize={11} fill="#5B6270" textAnchor="middle">{t}</text></g>)}
      {yt.map(t => <g key={'y' + t}><line x1={L} x2={R} y1={y(t)} y2={y(t)} stroke="#EEF0F3" /><text x={L - 8} y={y(t) + 4} fontSize={11} fill="#5B6270" textAnchor="end">{t}</text></g>)}
      {xLabel && <text x={R} y={H - 4} fontSize={11} fill="#5B6270" textAnchor="end">{xLabel}</text>}
      {yLabel && <text x={L} y={12} fontSize={11} fill="#5B6270">{yLabel}</text>}
    </g>
  )
}

const Svg = ({ label, children, onLeave }: { label: string; children: ReactNode; onLeave: () => void }) => (
  <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={label} onMouseLeave={onLeave}>{children}</svg>
)

const front = (idx: number[], hover: number) => (idx.includes(hover) ? [...idx.filter(i => i !== hover), hover] : idx)

// ---------------------------------------------------------------- Interval2d

export function Interval2d({ d, ia, p, fx, fy }: { d: ChartData; ia: Interaction; p: P; fx: number; fy: number }) {
  const pts = d.shown.map(i => d.X[i])
  const all = [...pts, ...d.centroids]
  const xs = all.flatMap(s => s[fx]), ys = all.flatMap(s => s[fy])
  const padX = (Math.max(...xs) - Math.min(...xs)) * 0.05, padY = (Math.max(...ys) - Math.min(...ys)) * 0.05
  const x = lin(Math.min(...xs) - padX, Math.max(...xs) + padX, L, R), y = lin(Math.min(...ys) - padY, Math.max(...ys) + padY, B, T)
  const alpha = num(p.alpha, 0.3), fill = Boolean(p.fill_intervals), calpha = num(p.centroid_alpha, 0.6)
  return (
    <Svg label="Interval rectangles of two features, coloured by cluster" onLeave={() => ia.setHover(-1)}>
      <Axes x={x} y={y} xt={niceTicks(Math.min(...xs), Math.max(...xs))} yt={niceTicks(Math.min(...ys), Math.max(...ys))} xLabel={d.features[fx]} yLabel={d.features[fy]} />
      {front(d.shown, ia.hover).map(i => {
        const s = d.X[i], c = d.labels[i], on = ia.focus < 0 || ia.focus === c, hv = ia.hover === i
        return <rect key={i} x={r1(x(s[fx][0]))} y={r1(y(s[fy][1]))} width={r1(x(s[fx][1]) - x(s[fx][0]))} height={r1(y(s[fy][0]) - y(s[fy][1]))}
          fill={clusterColor(c)} fillOpacity={!on ? 0.02 : hv ? 0.6 : fill ? alpha : 0} stroke={clusterColor(c)}
          strokeOpacity={!on ? 0.06 : hv ? 1 : fill ? Math.min(1, alpha + 0.2) : alpha} strokeWidth={hv ? 2.5 : 1} onMouseEnter={() => ia.setHover(i)} />
      })}
      {d.centroids.map((s, c) => {
        const on = ia.focus < 0 || ia.focus === c
        return <rect key={'c' + c} x={r1(x(s[fx][0]))} y={r1(y(s[fy][1]))} width={r1(x(s[fx][1]) - x(s[fx][0]))} height={r1(y(s[fy][0]) - y(s[fy][1]))}
          fill={darker(clusterColor(c))} fillOpacity={on && fill ? calpha : 0} stroke={darker(clusterColor(c))} strokeOpacity={on ? 1 : 0.1} strokeWidth={2.5} pointerEvents="none" />
      })}
    </Svg>
  )
}

// ---------------------------------------------------------------- Parallel coordinates (curve bundling)

export function Parallel({ d, ia, p }: { d: ChartData; ia: Interaction; p: P }) {
  const nf = d.features.length
  const mins = d.features.map((_, k) => Math.min(...d.X.map(s => s[k][0]), ...d.centroids.map(s => s[k][0])))
  const maxs = d.features.map((_, k) => Math.max(...d.X.map(s => s[k][1]), ...d.centroids.map(s => s[k][1])))
  const nrm = (v: number, k: number) => (v - mins[k]) / (maxs[k] - mins[k] || 1)
  const NX = d.features.map((_, k) => (nf === 1 ? 0.5 : k / (nf - 1)))
  const PX = (n: number) => r1(60 + n * 540), PY = (n: number) => r1(340 - n * 300)
  const al = num(p.alpha, 1 / 6), be = p.use_bundling === false ? 0 : num(p.beta, 0.8)
  const ua = num(p.uncertainty_alpha, 0.2), ca = num(p.centroid_alpha, 0.4)
  const k = d.centroids.length
  // Bundling points: per segment, clusters sorted by the mean midpoint of their samples, spread over 0.1–0.9.
  const bund: number[][] = []
  for (let i = 0; i < nf - 1; i++) {
    const means = Array.from({ length: k }, (_, c) => {
      const idx = d.labels.map((l, j) => (l === c ? j : -1)).filter(j => j >= 0)
      if (!idx.length) return { c, m: Infinity }
      const m = idx.reduce((acc, j) => acc + (nrm((d.X[j][i][0] + d.X[j][i][1]) / 2, i) + nrm((d.X[j][i + 1][0] + d.X[j][i + 1][1]) / 2, i + 1)) / 2, 0) / idx.length
      return { c, m }
    }).sort((a, b) => a.m - b.m)
    const ys: number[] = []
    means.forEach((e, r) => { ys[e.c] = means.length === 1 ? 0.5 : 0.1 + (0.8 * r) / (means.length - 1) })
    bund.push(ys)
  }
  const pt = (x: number, y: number) => `${PX(x)} ${PY(y)}`
  const seg = (i: number, yl: number, yr: number, c: number) => {
    const xl = NX[i], xr = NX[i + 1], mx = (xl + xr) / 2
    const q = (yl + yr) / 2, my = bund[i]?.[c] === undefined ? q : q + be * (bund[i][c] - q)
    return { xl, xr, mx, my, yl, yr, c1: [xl + al * (mx - xl), yl], c2: [mx - al * (mx - xl), my], c3: [mx + al * (xr - mx), my], c4: [xr - al * (xr - mx), yr] }
  }
  type Seg = ReturnType<typeof seg>
  const fwd = (g: Seg) => ` C${pt(g.c1[0], g.c1[1])} ${pt(g.c2[0], g.c2[1])} ${pt(g.mx, g.my)} C${pt(g.c3[0], g.c3[1])} ${pt(g.c4[0], g.c4[1])} ${pt(g.xr, g.yr)}`
  const bwd = (g: Seg) => ` C${pt(g.c4[0], g.c4[1])} ${pt(g.c3[0], g.c3[1])} ${pt(g.mx, g.my)} C${pt(g.c2[0], g.c2[1])} ${pt(g.c1[0], g.c1[1])} ${pt(g.xl, g.yl)}`
  const shapes = (lo: number[], hi: number[], c: number) => {
    const curve = (ys: number[]) => ys.slice(0, -1).map((_, i) => seg(i, ys[i], ys[i + 1], c))
    const Lc = curve(lo), Uc = curve(hi), Mc = curve(lo.map((v, j) => (v + hi[j]) / 2))
    return {
      band: `M${pt(NX[0], lo[0])}${Lc.map(fwd).join('')} L${pt(NX[nf - 1], hi[nf - 1])}${[...Uc].reverse().map(bwd).join('')} Z`,
      mid: `M${pt(NX[0], (lo[0] + hi[0]) / 2)}${Mc.map(fwd).join('')}`,
    }
  }
  const norm2 = (s: Iv[]) => [s.map((v, j) => nrm(v[0], j)), s.map((v, j) => nrm(v[1], j))]
  return (
    <Svg label="Parallel coordinates with curve bundling; each sample is a band from its lower to its upper bounds" onLeave={() => ia.setHover(-1)}>
      {d.features.map((f, j) => (
        <g key={f}>
          <line x1={PX(NX[j])} x2={PX(NX[j])} y1={40} y2={340} stroke="#6B7280" />
          <text x={PX(NX[j])} y={14} fontSize={12} fontWeight={600} fill="#1F2430" textAnchor="middle">{f}</text>
          <text x={PX(NX[j])} y={32} fontSize={11} fill="#5B6270" textAnchor="middle">{+maxs[j].toPrecision(3)}</text>
          <text x={PX(NX[j])} y={356} fontSize={11} fill="#5B6270" textAnchor="middle">{+mins[j].toPrecision(3)}</text>
        </g>
      ))}
      {nf > 1 && front(d.shown, ia.hover).map(i => {
        const c = d.labels[i], on = ia.focus < 0 || ia.focus === c, hv = ia.hover === i
        const [lo, hi] = norm2(d.X[i]), sh = shapes(lo, hi, c)
        return <g key={i}>
          <path d={sh.band} fill={clusterColor(c)} fillOpacity={hv ? 0.6 : on ? ua : 0.02} stroke={hv ? '#1F2430' : 'none'} strokeWidth={hv ? 1.5 : 0} onMouseEnter={() => ia.setHover(i)} />
          <path d={sh.mid} fill="none" stroke={clusterColor(c)} strokeOpacity={on ? 0.7 : 0.05} strokeWidth={1} pointerEvents="none" />
        </g>
      })}
      {nf > 1 && d.centroids.map((s, c) => {
        const on = ia.focus < 0 || ia.focus === c, [lo, hi] = norm2(s), sh = shapes(lo, hi, c), col = darker(clusterColor(c))
        return <g key={'c' + c} pointerEvents="none">
          <path d={sh.band} fill={col} fillOpacity={on ? ca : 0.04} />
          <path d={sh.mid} fill="none" stroke={col} strokeOpacity={on ? 1 : 0.1} strokeWidth={2.5} />
          {s.map((v, j) => <circle key={j} cx={PX(NX[j])} cy={PY(nrm((v[0] + v[1]) / 2, j))} r={5} fill={col} fillOpacity={on ? 1 : 0.1} stroke="#fff" strokeWidth={1.2} />)}
        </g>
      })}
    </Svg>
  )
}

// ---------------------------------------------------------------- Radar (features scaled to [0, 1] like the library)

export function Radar({ d, ia, p }: { d: ChartData; ia: Interaction; p: P }) {
  const nf = d.features.length, cx = 320, cy = 180, rad = 140
  const mins = d.features.map((_, k) => Math.min(...d.X.map(s => s[k][0]), ...d.centroids.map(s => s[k][0])))
  const maxs = d.features.map((_, k) => Math.max(...d.X.map(s => s[k][1]), ...d.centroids.map(s => s[k][1])))
  const ang = (k: number) => -Math.PI / 2 + (2 * Math.PI * k) / nf
  const at = (k: number, v: number) => { const r = ((v - mins[k]) / (maxs[k] - mins[k] || 1)) * rad; return `${r1(cx + r * Math.cos(ang(k)))} ${r1(cy + r * Math.sin(ang(k)))}` }
  const ring = (s: Iv[]) => `M${s.map((v, k) => at(k, v[1])).join(' L')} Z M${s.map((v, k) => at(k, v[0])).join(' L')} Z`
  const mid = (s: Iv[]) => `M${s.map((v, k) => at(k, (v[0] + v[1]) / 2)).join(' L')} Z`
  const alpha = num(p.alpha, 0.2), ca = num(p.centroid_alpha, 0.4)
  return (
    <Svg label="Radar chart: each sample and centroid is a band between its lower and upper bounds" onLeave={() => ia.setHover(-1)}>
      {[0.25, 0.5, 0.75, 1].map(f => <circle key={f} cx={cx} cy={cy} r={rad * f} fill="none" stroke="#E4E7EC" />)}
      {d.features.map((f, k) => (
        <g key={f}>
          <line x1={cx} y1={cy} x2={r1(cx + rad * Math.cos(ang(k)))} y2={r1(cy + rad * Math.sin(ang(k)))} stroke="#C9CED6" />
          <text x={r1(cx + (rad + 18) * Math.cos(ang(k)))} y={r1(cy + 4 + (rad + 14) * Math.sin(ang(k)))} fontSize={12} fontWeight={600} fill="#1F2430" textAnchor={Math.abs(Math.cos(ang(k))) < 0.2 ? 'middle' : Math.cos(ang(k)) > 0 ? 'start' : 'end'}>{f}</text>
        </g>
      ))}
      {front(d.shown, ia.hover).map(i => {
        const c = d.labels[i], on = ia.focus < 0 || ia.focus === c, hv = ia.hover === i
        return <g key={i} onMouseEnter={() => ia.setHover(i)}>
          <path d={ring(d.X[i])} fill={clusterColor(c)} fillRule="evenodd" fillOpacity={hv ? 0.55 : on ? alpha : 0.01} stroke={clusterColor(c)} strokeOpacity={on ? 0.5 : 0.03} strokeWidth={0.8} strokeDasharray="3 2" />
          <path d={mid(d.X[i])} fill="none" stroke={clusterColor(c)} strokeOpacity={hv ? 1 : on ? 0.7 : 0.04} strokeWidth={hv ? 2 : 1.2} pointerEvents="none" />
        </g>
      })}
      {d.centroids.map((s, c) => {
        const on = ia.focus < 0 || ia.focus === c, col = darker(clusterColor(c))
        return <g key={'c' + c} pointerEvents="none">
          <path d={ring(s)} fill={col} fillRule="evenodd" fillOpacity={on ? ca : 0.03} />
          <path d={mid(s)} fill="none" stroke={col} strokeOpacity={on ? 1 : 0.1} strokeWidth={2.5} />
        </g>
      })}
    </Svg>
  )
}

// ---------------------------------------------------------------- Midpoint–width

export function MidWidth({ d, ia, p, f }: { d: ChartData; ia: Interaction; p: P; f: number }) {
  const mids = d.shown.map(i => (d.X[i][f][0] + d.X[i][f][1]) / 2), widths = d.shown.map(i => d.X[i][f][1] - d.X[i][f][0])
  const cm = d.centroids.map(s => (s[f][0] + s[f][1]) / 2), cw = d.centroids.map(s => s[f][1] - s[f][0])
  const all = [...mids, ...cm], allW = [...widths, ...cw]
  const pad = (Math.max(...all) - Math.min(...all)) * 0.05
  const x = lin(Math.min(...all) - pad, Math.max(...all) + pad, L, R), y = lin(0, Math.max(...allW) * 1.08, B, T)
  const alpha = num(p.alpha, 0.6), ca = num(p.centroid_alpha, 1)
  return (
    <Svg label="Midpoint against width of one interval feature" onLeave={() => ia.setHover(-1)}>
      <Axes x={x} y={y} xt={niceTicks(Math.min(...all), Math.max(...all))} yt={niceTicks(0, Math.max(...allW))} xLabel={`${d.features[f]} midpoint`} yLabel={`${d.features[f]} width`} />
      {front(d.shown, ia.hover).map(i => {
        const c = d.labels[i], on = ia.focus < 0 || ia.focus === c, hv = ia.hover === i
        const m = (d.X[i][f][0] + d.X[i][f][1]) / 2, w = d.X[i][f][1] - d.X[i][f][0]
        return <circle key={i} cx={r1(x(m))} cy={r1(y(w))} r={hv ? 7 : 4} fill={clusterColor(c)} fillOpacity={hv ? 1 : on ? alpha : 0.05} stroke="#fff" strokeWidth={0.8} onMouseEnter={() => ia.setHover(i)} />
      })}
      {d.centroids.map((_, c) => {
        const X0 = x(cm[c]), Y0 = y(cw[c])
        return <path key={c} d={`M${r1(X0 - 7)} ${r1(Y0 - 7)} L${r1(X0 + 7)} ${r1(Y0 + 7)} M${r1(X0 - 7)} ${r1(Y0 + 7)} L${r1(X0 + 7)} ${r1(Y0 - 7)}`}
          stroke={darker(clusterColor(c))} strokeOpacity={ia.focus < 0 || ia.focus === c ? ca : 0.08} strokeWidth={3.5} strokeLinecap="round" pointerEvents="none" />
      })}
    </Svg>
  )
}

// ---------------------------------------------------------------- Silhouette (all samples, like SilhouettePlot)

export function Silhouette({ values, labels, k, p, focus, mean }: { values: number[]; labels: number[]; k: number; p: P; focus: number; mean: number }) {
  const lo = Math.min(-0.1, Math.min(...values)), hi = Math.max(0.2, Math.max(...values))
  const x = lin(lo, hi, L, R)
  const n = values.length, gap = p.gap == null ? Math.max(2, Math.round(0.02 * n)) : num(p.gap, 0)
  const rh = (B - T) / (n + (k + 1) * gap)
  let yy = T + gap * rh
  const alpha = num(p.alpha, 0.85)
  const areas = Array.from({ length: k }, (_, c) => {
    const vals = values.filter((_, i) => labels[i] === c).sort((a, b) => b - a)
    const y0 = yy, ptsArr = [`${r1(x(0))},${r1(y0)}`]
    vals.forEach((v, j) => { const t = y0 + j * rh; ptsArr.push(`${r1(x(v))},${r1(t)}`, `${r1(x(v))},${r1(t + rh)}`) })
    yy = y0 + vals.length * rh
    ptsArr.push(`${r1(x(0))},${r1(yy)}`)
    const ly = (y0 + yy) / 2 + 4
    yy += gap * rh
    return { c, points: ptsArr.join(' '), ly, n: vals.length }
  })
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Silhouette value of every sample, grouped by cluster">
      <Axes x={x} y={() => -10} xt={niceTicks(lo, hi)} yt={[]} xLabel="silhouette value" />
      {areas.map(a => <g key={a.c}>
        <polygon points={a.points} fill={clusterColor(a.c)} fillOpacity={focus < 0 || focus === a.c ? alpha : 0.1} />
        {a.n > 0 && <text x={L - 6} y={a.ly} fontSize={11} fill="#444B58" textAnchor="end">{a.c + 1}</text>}
      </g>)}
      <line x1={x(mean)} x2={x(mean)} y1={T} y2={B} stroke="#B91C1C" strokeWidth={1.5} strokeDasharray="4 3" />
      <text x={x(mean)} y={12} fontSize={11} fill="#B91C1C" textAnchor="middle">mean {mean.toFixed(3)}</text>
    </svg>
  )
}

// ---------------------------------------------------------------- PCA of interval centres

export function Pca({ points, centroids, ratio, d, ia, p }: { points: [number, number][]; centroids: [number, number][] | null; ratio: number[]; d: ChartData; ia: Interaction; p: P }) {
  const xs = points.map(q => q[0]), ys = points.map(q => q[1])
  const px = (Math.max(...xs) - Math.min(...xs)) * 0.05, py = (Math.max(...ys) - Math.min(...ys)) * 0.05
  const x = lin(Math.min(...xs) - px, Math.max(...xs) + px, L, R), y = lin(Math.min(...ys) - py, Math.max(...ys) + py, B, T)
  return (
    <Svg label="PCA of interval centres, coloured by cluster" onLeave={() => ia.setHover(-1)}>
      <Axes x={x} y={y} xt={niceTicks(Math.min(...xs), Math.max(...xs))} yt={niceTicks(Math.min(...ys), Math.max(...ys))}
        xLabel={`PC1 · ${(ratio[0] * 100).toFixed(1)} %`} yLabel={`PC2 · ${(ratio[1] * 100).toFixed(1)} %`} />
      {p.show_centers !== false && front(d.shown, ia.hover).map(i => {
        const c = d.labels[i], on = ia.focus < 0 || ia.focus === c, hv = ia.hover === i
        return <circle key={i} cx={r1(x(points[i][0]))} cy={r1(y(points[i][1]))} r={hv ? 7 : 4} fill={clusterColor(c)} fillOpacity={hv ? 1 : on ? 0.8 : 0.06} stroke="#fff" strokeWidth={0.8} onMouseEnter={() => ia.setHover(i)} />
      })}
      {centroids?.map((q, c) => <path key={c} d={`M${r1(x(q[0]) - 7)} ${r1(y(q[1]) - 7)} L${r1(x(q[0]) + 7)} ${r1(y(q[1]) + 7)} M${r1(x(q[0]) - 7)} ${r1(y(q[1]) + 7)} L${r1(x(q[0]) + 7)} ${r1(y(q[1]) - 7)}`}
        stroke={darker(clusterColor(c))} strokeOpacity={ia.focus < 0 || ia.focus === c ? 1 : 0.1} strokeWidth={3.5} strokeLinecap="round" pointerEvents="none" />)}
    </Svg>
  )
}
