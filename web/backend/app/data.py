"""Loading, describing, checking and preprocessing data sets."""
import json
import io
import math

import numpy as np
import pandas as pd

from interClusLib import IntervalData
from interClusLib._columns import interval_pairs
from interClusLib.datasets import load_china_modified, load_china_temp, make_interval_blobs
from interClusLib.preprocessing import (InvertedIntervalHandler, MissingValueImputer, check_interval_data)
from interClusLib.preprocessing.data_check import _alt_bound_pairs

from .meta import NORMALIZERS
from .store import Dataset, compute_lock, new_id, store


class UserError(ValueError):
    """An error caused by the request; the API answers it with status 422 and the message."""


class NotFound(LookupError):
    """An unknown data set, run or job id; the API answers it with status 404."""


EXAMPLES = {
    'china_temp': ('ChinaTemp', load_china_temp, 'load_china_temp()'),
    'china_modified': ('ChinaModified', load_china_modified, 'load_china_modified()'),
    'blobs': ('Random blobs', lambda: make_interval_blobs(n_samples=300, n_clusters=4, n_dims=3, random_state=0),
              'make_interval_blobs(n_samples=300, n_clusters=4, n_dims=3, random_state=0)'),
}


def clean(value):
    """Make numpy and NaN values JSON safe."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def get_dataset(dataset_id):
    ds = store.datasets.get(dataset_id)
    if ds is None:
        raise NotFound(f"data set {dataset_id} not found")
    return ds


def from_example(name):
    if name not in EXAMPLES:
        raise UserError(f"unknown example {name!r}; choose one of {list(EXAMPLES)}")
    title, loader, _ = EXAMPLES[name]
    with compute_lock:
        data = loader()
    return store.add('datasets', Dataset(new_id('ds'), title, data, {'kind': 'example', 'name': name}))


def from_upload(filename, content):
    lower = filename.lower()
    try:
        if lower.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        elif lower.endswith(('.csv', '.txt')):
            df = pd.read_csv(io.BytesIO(content))
        else:
            raise UserError("upload a .csv or .xlsx file")
    except UserError:
        raise
    except Exception as exc:
        raise UserError(f"could not read {filename}: {exc}") from exc
    index_col = bool(df.columns.size) and (str(df.columns[0]).startswith('Unnamed') or str(df.columns[0]) == '')
    if index_col:
        df = df.set_index(df.columns[0])
        df.index.name = None
    name = filename.replace('\\', '/').rsplit('/', 1)[-1]
    return store.add('datasets', Dataset(new_id('ds'), name, IntervalData(df),
                                         {'kind': 'file', 'filename': name, 'index_col': index_col}))


def suggested_renames(df):
    """Columns named like LB_T1 / UB_T1 that the library does not recognise, and the names it expects."""
    used = {c for _, lo, up in interval_pairs(df.columns) for c in (lo, up)}
    others = [c for c in df.columns if c not in used]
    renames = {}
    for base, lo, up in _alt_bound_pairs(others):
        renames[lo] = f"{base}_lower"
        renames[up] = f"{base}_upper"
    return renames


def reference_columns(ds):
    used = {c for _, lo, up in interval_pairs(ds.data.data.columns) for c in (lo, up)}
    return [c for c in ds.data.data.columns if c not in used]


def lineage_ids(ds):
    """Ids of the data set's versions, from the loaded data to this one."""
    ids = [ds.id]
    while ds.parent_id:
        ds = get_dataset(ds.parent_id)
        ids.append(ds.id)
    return ids[::-1]


def summary(ds, preview_rows=8):
    df = ds.data.data
    pairs = interval_pairs(df.columns)
    refs = reference_columns(ds)
    preview = []
    for idx in df.index[:preview_rows]:
        row = df.loc[idx]
        preview.append({
            'label': str(idx),
            'intervals': [[row[lo], row[up]] for _, lo, up in pairs],
            'reference': {c: row[c] for c in refs},
        })
    return clean({
        'id': ds.id, 'name': ds.name, 'parent_id': ds.parent_id,
        'n_samples': int(len(df)), 'features': [f for f, _, _ in pairs],
        'reference_columns': refs,
        'suggested_renames': suggested_renames(df),
        'steps': ds.steps, 'reports': ds.reports,
        'lineage': lineage_ids(ds),
        'preview': preview,
    })


def intervals_payload(ds):
    """Everything the charts need: the bounds, the row labels and the reference columns."""
    df = ds.data.data
    refs = reference_columns(ds)
    return clean({
        'features': ds.data.features,
        'labels': [str(i) for i in df.index],
        'intervals': ds.data.get_intervals() if len(ds.data.features) else [],
        'reference': {c: [None if pd.isna(v) else str(v) for v in df[c]] for c in refs},
    })


def check(ds, metric=None):
    with compute_lock:
        report = check_interval_data(ds.data, metric=metric or None)
    counts = {s: sum(f['severity'] == s for f in report.findings) for s in ('error', 'warning', 'info')}
    return clean({'ok': report.ok, 'counts': counts, 'findings': report.findings, 'metric': metric})


def _same_step(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def find_child(ds, step):
    """The version already made from ``ds`` by the same step, if any (the steps are deterministic)."""
    for other in store.datasets.values():
        if other.parent_id == ds.id and other.steps and _same_step(other.steps[-1], step):
            return other
    return None


def derive(ds, data, name, step, report):
    child = Dataset(new_id('ds'), name, data, ds.source, parent_id=ds.id,
                    steps=ds.steps + [step], reports=ds.reports + [report])
    return store.add('datasets', child)


def versions(ds):
    """Every version of the loaded data that ``ds`` belongs to, parents before children."""
    root = lineage_ids(ds)[0]
    members = [d for d in store.datasets.values() if lineage_ids(d)[0] == root]
    members.sort(key=lambda d: (len(d.steps), d.created))
    return [clean({'id': d.id, 'parent_id': d.parent_id, 'step': d.steps[-1] if d.steps else None,
                   'report': d.reports[-1] if d.reports else None, 'n_samples': int(len(d.data.data)),
                   'created': d.created}) for d in members]


def rename_columns(ds, renames):
    unknown = [c for c in renames if c not in ds.data.data.columns]
    if unknown:
        raise UserError(f"unknown columns: {unknown}")
    step = {'op': 'rename', 'columns': dict(renames)}
    existing = find_child(ds, step)
    if existing is not None:
        return existing
    data = IntervalData(ds.data.data.rename(columns=renames))
    return derive(ds, data, ds.name, step,
                  {'op': 'rename', 'renamed': len(renames)})


def _apply_step(data, step):
    op = step.get('op')
    if op == 'impute':
        imp = MissingValueImputer()
        before = imp.check_missing_values(data)
        out = imp.fix_missing_values(data, action=step.get('action', 'drop_rows'), fill_value=step.get('fill_value'))
        return out, {'op': op, 'action': step.get('action', 'drop_rows'), 'missing_before': before['total_missing'],
                     'rows_before': len(data.data), 'rows_after': len(out.data)}
    if op == 'invert':
        handler = InvertedIntervalHandler()
        found = handler.check_intervals(data)
        out = handler.fix_inverted_intervals(data, action=step.get('action', 'swap'))
        n_found = found.get('total_inverted', found.get('n_inverted')) if isinstance(found, dict) else None
        return out, {'op': op, 'action': step.get('action', 'swap'), 'inverted_before': n_found,
                     'rows_before': len(data.data), 'rows_after': len(out.data)}
    if op == 'normalize':
        method = step.get('method')
        if method not in NORMALIZERS:
            raise UserError(f"unknown normalizer {method!r}")
        params = dict(step.get('params') or {})
        if 'feature_range' in params and params['feature_range'] is not None:
            params['feature_range'] = tuple(params['feature_range'])
        out = NORMALIZERS[method](**params).fit_transform(data)
        return out, {'op': op, 'method': method, 'params': params}
    raise UserError(f"unknown preprocessing step {op!r}")


def preprocess(ds, steps):
    if not steps:
        raise UserError("give at least one step")
    # Compute every step first, so a failing step leaves no half-made versions behind.
    import warnings
    done, data = [], ds.data
    for step in steps:
        with compute_lock, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                data, report = _apply_step(data, step)
            except UserError:
                raise
            except Exception as exc:
                raise UserError(f"{step.get('op')}: {exc}") from exc
        report['warnings'] = list(dict.fromkeys(str(w.message) for w in caught))
        done.append((dict(step), data, clean(report)))
    current = ds
    for step, data, report in done:
        current = find_child(current, step) or derive(current, data, ds.name, step, report)
    return current
