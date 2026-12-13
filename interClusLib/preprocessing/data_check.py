"""
Data check report for interval data: finds problems before clustering, without changing the data.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from interClusLib.IntervalData import IntervalData

SEVERITIES = ('error', 'warning', 'info')
OVERLAP_SIMILARITIES = ('jaccard', 'dice', 'bidirectional_min', 'bidirectional_prod', 'hedjazi')

_PAIR = re.compile(r"(.*)_(lower|upper)", re.IGNORECASE)
# Other common ways to name the two bounds of a feature: suffixes and prefixes
_ALT_SUFFIX = re.compile(r"(.+?)[_ .\-]?(min|max|low|high|lo|hi|lb|ub|left|right|inf|sup|start|end)", re.IGNORECASE)
_ALT_PREFIX = re.compile(r"(min|max|low|high|lo|hi|lb|ub|left|right|inf|sup|start|end)[_ .\-]?(.+)", re.IGNORECASE)
_LOW_WORDS = {'min', 'low', 'lo', 'lb', 'left', 'inf', 'start'}


def modified_z_scores(values):
    """
    Modified z-scores 0.6745 (x - median) / MAD (Iglewicz & Hoaglin, 1993). If the MAD is 0, the mean
    absolute deviation from the median times 1.253314 is used instead; if that is 0 too, all scores are 0.
    """
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad > 0:
        return 0.6745 * (x - med) / mad
    mean_ad = np.mean(np.abs(x - med))
    return np.zeros_like(x) if mean_ad == 0 else (x - med) / (1.253314 * mean_ad)


def isolated_outliers(values, threshold=3.5, gap=1.0, max_group=2):
    """
    Boolean mask of isolated outliers: values with |modified z-score| > threshold that are separated from
    all other values by a gap larger than `gap` robust standard deviations, alone or in a group of at most
    `max_group` values.

    The isolation condition keeps whole clusters from being flagged: in clustered data a small or
    wide cluster has large z-scores too, but its members are close to each other, whereas an entry
    error usually stands alone.
    """
    x = np.asarray(values, dtype=float)
    if len(x) < 3:
        return np.zeros(len(x), dtype=bool)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    robust_sd = mad / 0.6745 if mad > 0 else 1.253314 * np.mean(np.abs(x - med))
    if robust_sd == 0:
        return np.zeros(len(x), dtype=bool)
    order = np.argsort(x, kind='stable')
    group = np.concatenate([[0], np.cumsum(np.diff(x[order]) > gap * robust_sd)])
    small = np.empty(len(x), dtype=bool)
    small[order] = np.bincount(group)[group] <= max_group
    return small & (np.abs(modified_z_scores(x)) > threshold)


class DataCheckReport:
    """
    Result of check_interval_data.

    Attributes
    ----------
    findings : list of dict
        One entry per problem, with keys 'severity' ('error', 'warning' or 'info'), 'check', 'feature'
        (or None), 'count', 'share' (of the samples, or None), 'rows' (row labels, or None) and 'message'.
    n_samples, n_features : int
    features : list of str
    metric : str or None
    """

    def __init__(self, findings, n_samples, features, metric):
        order = {s: i for i, s in enumerate(SEVERITIES)}
        self.findings = sorted(findings, key=lambda f: order[f['severity']])
        self.n_samples = n_samples
        self.features = list(features)
        self.n_features = len(self.features)
        self.metric = metric

    @property
    def ok(self):
        """True if there are no errors (warnings and notes may remain)."""
        return not any(f['severity'] == 'error' for f in self.findings)

    def count(self, severity):
        return sum(f['severity'] == severity for f in self.findings)

    def get(self, check):
        """All findings of one check, e.g. report.get('degenerate')."""
        return [f for f in self.findings if f['check'] == check]

    def to_frame(self):
        """The findings as a DataFrame (rows lists included)."""
        cols = ['severity', 'check', 'feature', 'count', 'share', 'message', 'rows']
        return pd.DataFrame(self.findings, columns=cols)

    def summary(self):
        return (f"{self.n_samples} samples, {self.n_features} interval features"
                + (f", metric '{self.metric}'" if self.metric else "")
                + f": {self.count('error')} errors, {self.count('warning')} warnings, {self.count('info')} notes")

    def print(self, max_rows=5):
        """Print the report; at most max_rows example row labels per finding."""
        print("=== Interval Data Check ===")
        print(self.summary())
        if not self.findings:
            print("No problems found.")
            return
        for severity in SEVERITIES:
            items = [f for f in self.findings if f['severity'] == severity]
            if not items:
                continue
            print(f"\n{severity.upper()}S")
            for f in items:
                where = f" [{f['feature']}]" if f['feature'] else ""
                print(f"  - {f['check']}{where}: {f['message']}")
                if f['rows']:
                    shown = ", ".join(str(r) for r in f['rows'][:max_rows])
                    more = f" ... (+{len(f['rows']) - max_rows})" if len(f['rows']) > max_rows else ""
                    print(f"      rows: {shown}{more}")

    def __repr__(self):
        return f"<DataCheckReport: {self.summary()}>"


def _to_frame(data):
    if isinstance(data, IntervalData):
        return data.data
    if isinstance(data, pd.DataFrame):
        return data
    arr = np.asarray(data)
    if arr.ndim == 3 and arr.shape[2] == 2:
        cols = {}
        for j in range(arr.shape[1]):
            cols[f"f{j}_lower"] = arr[:, j, 0]
            cols[f"f{j}_upper"] = arr[:, j, 1]
        return pd.DataFrame(cols)
    raise ValueError("data must be an IntervalData, a DataFrame or an array of shape (n_samples, n_dims, 2)")


def _alt_bound_pairs(columns):
    """Columns that look like the two bounds of a feature under another naming, e.g. LB_T1 / UB_T1."""
    groups = {}
    for col in columns:
        for pattern, word_idx, base_idx in ((_ALT_SUFFIX, 2, 1), (_ALT_PREFIX, 1, 2)):
            m = pattern.fullmatch(str(col))
            if m:
                side = 'lower' if m.group(word_idx).lower() in _LOW_WORDS else 'upper'
                groups.setdefault((pattern is _ALT_PREFIX, m.group(base_idx)), {})[side] = col
                break
    return [(base, g['lower'], g['upper']) for (_, base), g in groups.items() if 'lower' in g and 'upper' in g]


def check_interval_data(data, metric=None, tolerance=1e-10, outlier_threshold=3.5, outlier_gap=1.0, scale_ratio=10.0,
                        saturation_threshold=0.25, max_pair_samples=300, random_state=0):
    """
    Check interval data for problems before clustering. The data are not changed.

    Parameters
    ----------
    data : IntervalData, DataFrame or ndarray of shape (n_samples, n_dims, 2)
        Bound columns must be named '<feature>_lower' / '<feature>_upper' (arrays are named f0, f1, ...).
    metric : str, optional
        The distance or similarity you plan to use; enables the checks that depend on it.
    tolerance : float, default=1e-10
        Same meaning as in InvertedIntervalHandler.
    outlier_threshold : float, default=3.5
        A midpoint or width is reported as a possible outlier when its modified z-score (Iglewicz &
        Hoaglin, 1993) is above this value ...
    outlier_gap : float, default=1.0
        ... and it is separated from all other values of that feature by more than this many robust
        standard deviations (alone or with one other value). Without this condition, whole clusters
        are flagged: on 50 clustered data sets (make_interval_blobs, 200 samples, 4 clusters) the
        z-score rule alone flagged samples in 30 data sets, with the gap condition in 1, while a
        planted 10-fold width and a shifted midpoint were found in all 50.
    scale_ratio : float, default=10.0
        Report when the largest standard deviation of the midpoints of a feature is more than this many
        times the smallest (distances are then dominated by a few features).
    saturation_threshold : float, default=0.25
        For overlap-based similarities: report when, for more than this share of the pairs of a sample
        and one of its 10 nearest neighbors, the similarity is 0 (distance 1), i.e. the measure cannot
        tell even nearby samples apart. Neighbors are found with the Hausdorff distance on bounds
        scaled per feature. Only neighbor pairs are used because in clustered data most pairs from
        different clusters do not overlap at all, which is harmless.
    max_pair_samples : int, default=300
        The saturation check uses at most this many randomly chosen samples.
    random_state : int, default=0

    Returns
    -------
    DataCheckReport

    Checks
    ------
    Errors (must be fixed before clustering): no recognized interval columns, a bound column without
    its partner, non-numeric bounds, missing bounds, infinite bounds, inverted intervals.
    Warnings (may distort the results): degenerate intervals (lower == upper), constant features,
    duplicate samples, rows with every bound missing, duplicate row labels, possible outliers in
    midpoint or width, very different feature scales, saturated overlap similarities.
    Notes: intervals inverted within the tolerance, columns that look like bounds under another
    naming, other columns that are ignored.
    """
    df = _to_frame(data)
    findings = []

    def add(severity, check, message, feature=None, count=None, share=None, rows=None):
        findings.append(dict(severity=severity, check=check, feature=feature, count=count, share=share,
                             rows=None if rows is None else list(rows), message=message))

    n = len(df)

    # ------------------------------------------------------------------ columns
    sides = {}
    for col in df.columns:
        m = _PAIR.fullmatch(str(col))
        if m:
            sides.setdefault(m.group(1), {})[m.group(2).lower()] = col
    pairs = [(base, s['lower'], s['upper']) for base, s in sides.items() if 'lower' in s and 'upper' in s]
    for base, s in sides.items():
        if len(s) == 1:
            side, col = next(iter(s.items()))
            other = 'upper' if side == 'lower' else 'lower'
            add('error', 'unpaired_column', f"column '{col}' has no matching '{base}_{other}' column, "
                f"so feature '{base}' is ignored by every algorithm", feature=base)
    used = {c for _, lo, up in pairs for c in (lo, up)} | {c for s in sides.values() for c in s.values()}
    others = [c for c in df.columns if c not in used]
    for base, lo, up in _alt_bound_pairs(others):
        add('info' if pairs else 'error', 'unrecognized_bounds',
            f"columns '{lo}' and '{up}' look like the bounds of '{base}' but are not recognized; "
            f"rename them to '{base}_lower' and '{base}_upper' to use them", feature=base)
    alt_cols = {c for _, lo, up in _alt_bound_pairs(others) for c in (lo, up)}
    ignored = [c for c in others if c not in alt_cols]
    if ignored and pairs:
        add('info', 'ignored_columns', f"{len(ignored)} column(s) are not interval bounds and are ignored: "
            + ", ".join(map(str, ignored[:10])) + (" ..." if len(ignored) > 10 else ""), count=len(ignored))
    if not pairs:
        if not any(f['check'] == 'unrecognized_bounds' for f in findings):
            add('error', 'no_interval_columns', "no '<feature>_lower' / '<feature>_upper' column pairs found")
        return DataCheckReport(findings, n, [], metric)

    features = [base for base, _, _ in pairs]
    if n == 0:
        add('error', 'empty', "the data have no rows")
        return DataCheckReport(findings, n, features, metric)
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated(keep=False)].unique()
        add('warning', 'duplicate_labels', f"{len(dup)} row label(s) occur more than once; the preprocessing "
            "tools address rows by label, so reset or fix the index first", count=len(dup), rows=dup)

    # ------------------------------------------------------------------ values
    L = np.full((n, len(pairs)), np.nan)
    U = np.full((n, len(pairs)), np.nan)
    for j, (base, lo, up) in enumerate(pairs):
        for arr, col in ((L, lo), (U, up)):
            raw = df[col]
            num = pd.to_numeric(raw, errors='coerce')
            bad = num.isna() & raw.notna()
            if bad.any():
                examples = ", ".join(repr(v) for v in raw[bad].unique()[:3])
                add('error', 'non_numeric', f"column '{col}' has {int(bad.sum())} non-numeric value(s), e.g. "
                    f"{examples}; they are counted as missing below", feature=base, count=int(bad.sum()),
                    share=bad.mean(), rows=df.index[bad.to_numpy()])
            arr[:, j] = num.to_numpy(dtype=float)

    labels = df.index
    missing = np.isnan(L) | np.isnan(U)
    infinite = np.isinf(L) | np.isinf(U)
    valid = ~missing & ~infinite
    width = np.where(valid, U - L, np.nan)

    for j, base in enumerate(features):
        def rows(mask):
            return labels[mask]
        if missing[:, j].any():
            c = int(missing[:, j].sum())
            add('error', 'missing', f"{c} interval(s) with a missing bound; use MissingValueImputor",
                feature=base, count=c, share=c / n, rows=rows(missing[:, j]))
        if infinite[:, j].any():
            c = int(infinite[:, j].sum())
            add('error', 'infinite', f"{c} interval(s) with an infinite bound (an open interval?); "
                "MissingValueImputor treats them as missing", feature=base, count=c, share=c / n,
                rows=rows(infinite[:, j]))
        diff = np.where(valid[:, j], L[:, j] - U[:, j], -np.inf)
        inv = diff > tolerance
        if inv.any():
            c = int(inv.sum())
            add('error', 'inverted', f"{c} interval(s) with lower > upper; use InvertedIntervalHandler",
                feature=base, count=c, share=c / n, rows=rows(inv))
        near = (diff > 0) & ~inv
        if near.any():
            c = int(near.sum())
            add('info', 'near_inverted', f"{c} interval(s) with lower > upper by at most {tolerance:g} "
                "(rounding); InvertedIntervalHandler turns them into points", feature=base, count=c,
                share=c / n, rows=rows(near))

        ok = valid[:, j] & (width[:, j] >= 0)
        if not ok.any():
            continue
        w, mid = width[ok, j], (L[ok, j] + U[ok, j]) / 2
        deg = ok & (width[:, j] == 0)
        if deg.any():
            c = int(deg.sum())
            note = ""
            if metric in OVERLAP_SIMILARITIES:
                note = f" With '{metric}', two different points always get similarity 0, however close they are."
            add('warning', 'degenerate', f"{c} of {int(ok.sum())} intervals are single points (lower == upper). "
                "Overlap similarities (Jaccard, Dice, bidirectional, Hedjazi) cannot tell points apart by "
                "distance, IntervalGaussianMixture needs positive widths, and IntervalPCA's vertices method "
                "gives such samples less weight." + note, feature=base, count=c, share=c / n, rows=rows(deg))
        if np.ptp(mid) == 0 and np.ptp(w) == 0 and ok.sum() > 1:
            add('warning', 'constant', "every interval of this feature is the same; it carries no "
                "information and some normalizers map it to a single value", feature=base)
            continue
        idx = np.where(ok)[0]
        for what, values in (('midpoint', mid), ('width', w)):
            out = isolated_outliers(values, outlier_threshold, outlier_gap)
            if out.any():
                c = int(out.sum())
                add('warning', f'{what}_outlier', f"{c} sample(s) with an isolated, unusual {what} "
                    f"(|modified z| > {outlier_threshold:g}, far from all other values); check for entry errors",
                    feature=base, count=c, share=c / n, rows=labels[idx[out]])

    # ------------------------------------------------------------------ samples
    all_missing = (missing | infinite).all(axis=1)
    if all_missing.any():
        c = int(all_missing.sum())
        add('warning', 'empty_rows', f"{c} row(s) have no usable bound at all; drop them rather than "
            "impute them", count=c, share=c / n, rows=labels[all_missing])
    bound_cols = [c for _, lo, up in pairs for c in (lo, up)]
    dup = df[bound_cols].duplicated(keep='first').to_numpy() & ~all_missing
    if dup.any():
        c = int(dup.sum())
        add('warning', 'duplicates', f"{c} row(s) repeat an earlier row exactly; duplicates give those "
            "samples more weight in every clustering", count=c, share=c / n, rows=labels[dup])

    # ------------------------------------------------------------------ features together
    sds = {}
    for j, base in enumerate(features):
        ok = valid[:, j] & (width[:, j] >= 0)
        if ok.sum() > 1:
            sd = np.std((L[ok, j] + U[ok, j]) / 2)
            if sd > 0:
                sds[base] = sd
    if len(sds) > 1 and metric not in OVERLAP_SIMILARITIES:
        hi, lo = max(sds, key=sds.get), min(sds, key=sds.get)
        ratio = sds[hi] / sds[lo]
        if ratio > scale_ratio:
            add('warning', 'scale', f"the midpoints of '{hi}' vary {ratio:.0f} times more than those of '{lo}'; "
                "distances will be dominated by the large-scale features. Normalize first (MinMaxNormalizer "
                "or ZScoreNormalizer)", count=None)

    # ------------------------------------------------------------------ metric
    if metric in OVERLAP_SIMILARITIES:
        usable = np.where(valid.all(axis=1) & (width >= 0).all(axis=1))[0]
        if len(usable) > 2:
            rng = np.random.RandomState(random_state)
            take = usable if len(usable) <= max_pair_samples else rng.choice(usable, max_pair_samples, replace=False)
            from interClusLib.metric import SIMILARITY_FUNCTIONS, distance_matrix
            from interClusLib.metric import DISTANCE_FUNCTIONS
            X = np.stack([L[take], U[take]], axis=2)
            mid = X.mean(axis=2)
            sd = mid.std(axis=0)
            sd[sd == 0] = 1.0
            Xs = (X - mid.mean(axis=0)[None, :, None]) / sd[None, :, None]
            H = distance_matrix(DISTANCE_FUNCTIONS['hausdorff'], Xs)
            np.fill_diagonal(H, np.inf)
            k = min(10, len(take) - 1)
            neighbors = np.argsort(H, axis=1)[:, :k]
            D = distance_matrix(SIMILARITY_FUNCTIONS[metric], X, None, True)
            share = float(np.mean(D[np.arange(len(take))[:, None], neighbors] >= 1 - 1e-12))
            if share > saturation_threshold:
                add('warning', 'saturation', f"for {share:.0%} of the pairs of a sample and one of its {k} nearest "
                    f"neighbors the {metric} similarity is 0 (no overlap), so the measure cannot tell nearby "
                    "samples apart. Consider a distance such as 'hausdorff'",
                    share=share)

    return DataCheckReport(findings, n, features, metric)
