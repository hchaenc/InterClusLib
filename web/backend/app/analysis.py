"""Clustering runs, metrics, the k-range job and comparisons."""
import inspect
import threading
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from interClusLib.decomposition import IntervalPCA
from interClusLib.evaluation import (EVALUATION, EVALUATION_MAXIMIZE, silhouette_samples)
from interClusLib.model_selection import ElbowMethod, LMethod, MaxMinClusterEvaluator

from .data import NotFound, UserError, clean, get_dataset
from .meta import ALGORITHMS, METRICS
from .store import Job, Run, compute_lock, new_id, store

DEFAULT_METRICS = ['silhouette', 'calinski_harabasz', 'davies_bouldin']


def get_run(run_id):
    run = store.runs.get(run_id)
    if run is None:
        raise NotFound(f"run {run_id} not found")
    return run


def make_model(algorithm, params):
    if algorithm not in ALGORITHMS:
        raise UserError(f"unknown algorithm {algorithm!r}")
    cls = ALGORITHMS[algorithm]
    allowed = set(inspect.signature(cls.__init__).parameters) - {'self', 'kwargs'}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise UserError(f"{algorithm} has no parameter(s) {unknown}")
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.items()}
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise UserError(f"{algorithm}: {exc}") from exc


def intervals_of(ds):
    X = ds.data.get_intervals()
    if X.size == 0:
        raise UserError("the data set has no interval features")
    if np.isnan(X).any():
        raise UserError("the data contain missing bounds; impute or drop them first")
    return X


def compute_metrics(X, labels, centers, metric, is_sim, names):
    out, notes = {}, []
    n_clusters = len(np.unique(labels))
    for name in names:
        if name not in EVALUATION:
            raise UserError(f"unknown metric {name!r}")
        if n_clusters < 2 and name != 'distortion':
            out[name] = None
            notes.append(f"{name} needs at least 2 clusters")
            continue
        func = EVALUATION[name]
        try:
            if name in ('silhouette', 'dunn'):
                value = func(X, labels, metric, centers=centers, is_similarity=is_sim)
            else:
                value = func(X, labels, centers, metric, is_similarity=is_sim)
            out[name] = float(value)
        except Exception as exc:  # report, do not fail the run
            out[name] = None
            notes.append(f"{name}: {exc}")
    return out, notes


def fit(X, algorithm, params, metrics):
    model = make_model(algorithm, params)
    with compute_lock, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        start = time.perf_counter()
        try:
            model.fit(X)
        except (TypeError, ValueError) as exc:
            raise UserError(f"{algorithm}: {exc}") from exc
        elapsed = time.perf_counter() - start
        labels = np.asarray(model.labels_)
        centers = np.asarray(model.centroids_)
        values, notes = compute_metrics(X, labels, centers, model.distance_func, bool(model.isSim), metrics)
    messages = [str(w.message) for w in caught] + notes
    return model, labels, centers, values, messages, elapsed


def create_run(dataset_id, algorithm, params, metrics=None):
    ds = get_dataset(dataset_id)
    make_model(algorithm, params)  # report bad parameters before problems in the data
    X = intervals_of(ds)
    model, labels, centers, values, messages, elapsed = fit(X, algorithm, params, metrics or DEFAULT_METRICS)
    extra = {}
    for attr in ('inertia_', 'objective_', 'n_iter_', 'converged_', 'log_likelihood_', 'bic_', 'aic_',
                 'n_parameters_', 'quantization_error_', 'topographic_error_'):
        if hasattr(model, attr):
            extra[attr.rstrip('_')] = clean(getattr(model, attr))
    run = Run(new_id('run'), dataset_id, algorithm, dict(params), labels, centers, values,
              list(dict.fromkeys(messages)), elapsed, model.distance_func, bool(model.isSim), extra, model=model)
    return store.add('runs', run)


def add_metrics(run, names):
    """Compute metrics a run does not have yet, on the data it was fitted on."""
    missing = [m for m in dict.fromkeys(names) if m not in run.metrics or run.metrics[m] is None]
    if not missing:
        return run
    X = intervals_of(get_dataset(run.dataset_id))
    with compute_lock, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        values, notes = compute_metrics(X, run.labels, run.centroids, run.distance_func, run.is_similarity, missing)
    run.metrics = {m: ({**run.metrics, **values}).get(m) for m in METRICS if m in run.metrics or m in values}
    run.warnings = list(dict.fromkeys(run.warnings + [str(w.message) for w in caught] + notes))
    return run


def run_payload(run, full=True):
    sizes = np.bincount(run.labels, minlength=len(run.centroids)).tolist() if len(run.labels) else []
    out = {
        'id': run.id, 'dataset_id': run.dataset_id, 'algorithm': run.algorithm, 'params': run.params,
        'metrics': run.metrics, 'warnings': run.warnings, 'elapsed': run.elapsed, 'sizes': sizes,
        'n_clusters': int(len(run.centroids)), 'distance_func': run.distance_func,
        'is_similarity': run.is_similarity, 'extra': run.extra, 'created': run.created,
    }
    if full:
        out['labels'] = run.labels
        out['centroids'] = run.centroids
    return clean(out)


def silhouette(run):
    X = intervals_of(get_dataset(run.dataset_id))
    with compute_lock:
        values = silhouette_samples(X, run.labels, run.distance_func, is_similarity=run.is_similarity)
    return clean({'values': values, 'mean': float(np.mean(values))})


def pca(run):
    X = intervals_of(get_dataset(run.dataset_id))
    with compute_lock:
        model = IntervalPCA(n_components=2).fit(X)
        centers = model.transform_centers(X)
        cent = model.transform_centers(run.centroids) if run.centroids.ndim == 3 else None
    return clean({'points': centers, 'centroids': cent,
                  'explained_variance_ratio': np.asarray(model.explained_variance_ratio_)})


def compare(run_a, run_b=None, reference=None):
    a = run_a.labels
    if run_b is not None:
        if len(run_b.labels) != len(a):
            raise UserError("the two runs have a different number of samples")
        b, b_name = run_b.labels, run_b.id
    else:
        ds = get_dataset(run_a.dataset_id)
        if reference not in ds.data.data.columns:
            raise UserError(f"no reference column {reference!r}")
        b, b_name = ds.data.data[reference].astype(str).to_numpy(), reference
    table = pd.crosstab(pd.Series(a, name='a'), pd.Series(b, name='b'))
    return clean({
        'rows': [str(r) for r in table.index], 'columns': [str(c) for c in table.columns],
        'counts': table.to_numpy(), 'ari': float(adjusted_rand_score(b, a)), 'against': b_name,
    })


# ---------------------------------------------------------------- k-range job

def suggestions(results, k_values):
    """Which k each selection method of the library picks from the computed curves."""
    out = {}
    lo, hi = min(k_values), max(k_values)
    curves = {m: {k: v for k, v in results[m].items() if v is not None} for m in results}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if len(curves.get('distortion', {})) >= 3:
            for name, method in (('elbow', ElbowMethod(lo, hi)), ('l_method', LMethod(lo, hi))):
                try:
                    out[name] = {'k': int(method.evaluate(curves['distortion'])), 'from': 'distortion'}
                except Exception as exc:
                    out[name] = {'k': None, 'from': 'distortion', 'error': str(exc)}
        for m in ('silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn'):
            if len(curves.get(m, {})) >= 1:
                ev = MaxMinClusterEvaluator(lo, hi, find_max=EVALUATION_MAXIMIZE[m])
                out[m] = {'k': int(ev.evaluate(curves[m])), 'from': m}
    return out


def _k_range_worker(job, X, algorithm, params, k_values, metrics):
    results = {m: {} for m in metrics}
    try:
        for i, k in enumerate(k_values):
            if job.cancel.is_set():
                job.status = 'cancelled'
                break
            job.current = f"k = {k}"
            _, _, _, values, messages, elapsed = fit(X, algorithm, {**params, 'n_clusters': k}, metrics)
            for m in metrics:
                results[m][k] = values.get(m)
            job.done = i + 1
            job.result = clean({'k': k_values[:i + 1], 'metrics': results, 'suggestions': {}})
        else:
            job.status = 'finished'
        job.result = clean({'k': k_values[:job.done], 'metrics': results,
                            'suggestions': suggestions(results, k_values[:job.done]) if job.done else {}})
    except Exception as exc:
        job.status, job.error = 'failed', str(exc)
    job.current = None


def start_k_range(dataset_id, algorithm, params, k_min, k_max, metrics=None):
    ds = get_dataset(dataset_id)
    X = intervals_of(ds)
    if 'n_clusters' not in inspect.signature(ALGORITHMS.get(algorithm, object).__init__).parameters:
        raise UserError(f"{algorithm} does not take n_clusters")
    if not (2 <= k_min < k_max <= min(30, len(X) - 1)):
        raise UserError("need 2 <= k_min < k_max <= 30 and fewer than the number of samples")
    metrics = metrics or ['distortion'] + DEFAULT_METRICS
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise UserError(f"unknown metrics {unknown}")
    params = {k: v for k, v in params.items() if k != 'n_clusters'}
    make_model(algorithm, {**params, 'n_clusters': k_min})  # validate before starting
    k_values = list(range(k_min, k_max + 1))
    job = store.add('jobs', Job(new_id('job'), 'k_range', total=len(k_values)))
    job.request = {'dataset_id': dataset_id, 'algorithm': algorithm, 'params': params, 'metrics': metrics}
    threading.Thread(target=_k_range_worker, args=(job, X, algorithm, params, k_values, metrics),
                     daemon=True).start()
    return job


def job_payload(job):
    return clean({'id': job.id, 'kind': job.kind, 'status': job.status, 'done': job.done, 'total': job.total,
                  'current': job.current, 'result': job.result, 'error': job.error,
                  'request': getattr(job, 'request', None)})
