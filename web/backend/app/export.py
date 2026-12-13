"""Matplotlib figures drawn by the library, and code, pipeline and tables to download."""
import io
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import interClusLib  # noqa: E402

from .analysis import intervals_of  # noqa: E402
from .data import EXAMPLES, UserError, get_dataset  # noqa: E402
from .meta import FIGURE_ALGORITHMS, FIGURES, describe, FIGURE_DATA_ARGS  # noqa: E402
from interClusLib.metric import SIMILARITY_FUNCTIONS, pairwise_distance, pairwise_similarity  # noqa: E402

HEATMAP_MAX_SAMPLES = 2000
from .store import compute_lock  # noqa: E402

FORMATS = {'png': 'image/png', 'svg': 'image/svg+xml', 'pdf': 'application/pdf'}


def figure(run, kind, params, fmt='png', dpi=150):
    if kind not in FIGURES:
        raise UserError(f"unknown figure {kind!r}")
    if fmt not in FORMATS:
        raise UserError(f"format must be one of {list(FORMATS)}")
    if kind in FIGURE_ALGORITHMS and run.algorithm not in FIGURE_ALGORITHMS[kind]:
        raise UserError(f"{kind} is only for {', '.join(FIGURE_ALGORITHMS[kind])}")
    if kind in FIGURE_ALGORITHMS and run.model is None:
        raise UserError(f"{kind} needs the fitted model, which this run does not keep")
    ds = get_dataset(run.dataset_id)
    X, C, names = intervals_of(ds), run.centroids, list(ds.data.features)
    params = dict(params or {})
    pick = params.pop('features', None)
    if kind == 'Interval2d':
        pick = pick if pick is not None else [0, 1]
        if len(pick) != 2:
            raise UserError("Interval2d needs two features")
    if pick is not None and kind in ('Interval2d',):
        X, C, names = X[:, pick], C[:, pick], [names[i] for i in pick]
    allowed = {p['name'] for p in describe(FIGURES[kind], skip=FIGURE_DATA_ARGS)}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise UserError(f"{kind} has no parameter(s) {unknown}")
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in params.items()}
    if kind in ('IntervalMidpointWidth', 'IntervalSOMPlot.prototypes') and pick is not None:
        kwargs['features'] = list(pick)
    if kind == 'HeatMap':
        if len(X) > HEATMAP_MAX_SAMPLES:
            raise UserError(f"HeatMap draws an n × n matrix; this data has {len(X)} samples "
                            f"(at most {HEATMAP_MAX_SAMPLES})")
        with compute_lock:
            if run.distance_func in SIMILARITY_FUNCTIONS:
                matrix = pairwise_similarity(X, run.distance_func)
            else:
                matrix = pairwise_distance(X, run.distance_func)
        data_args = dict(matrix=matrix, labels=run.labels)
    elif kind == 'Dendrogram':
        data_args = dict(dendrogram_data=run.model.get_dendrogram_data())
    elif kind == 'FuzzyMembershipPlot':
        membership = run.model.U if hasattr(run.model, 'U') else run.model.predict_proba(X)
        data_args = dict(membership=membership)
    elif kind.startswith('IntervalSOMPlot.'):
        data_args = dict(som=run.model)
        if kind.endswith('prototypes'):
            data_args['feature_names'] = names
    elif kind == 'SilhouettePlot':
        data_args = dict(intervals=X, labels=run.labels, metric=run.distance_func, is_similarity=run.is_similarity)
    elif kind == 'IntervalPCAPlot':
        data_args = dict(intervals=X, labels=run.labels, centroids=C, feature_names=names)
    else:
        data_args = dict(intervals=X, centroids=C, labels=run.labels, feature_names=names)
    with compute_lock:
        try:
            result = FIGURES[kind](**data_args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise UserError(f"{kind}: {exc}") from exc
        fig = result[0] if isinstance(result, tuple) else result
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    return buf.getvalue(), FORMATS[fmt]


# ---------------------------------------------------------------- reproducible code

def lineage(ds):
    chain = []
    while ds is not None:
        chain.append(ds)
        ds = get_dataset(ds.parent_id) if ds.parent_id else None
    return chain[::-1]


def _py(value):
    if isinstance(value, list):
        value = tuple(value)
    return repr(value)


def _kwargs(params):
    return ', '.join(f"{k}={_py(v)}" for k, v in params.items())


def pipeline(run):
    ds = get_dataset(run.dataset_id)
    return {
        'library': f"interClusLib {interClusLib.__version__}",
        'dataset': ds.source,
        'steps': ds.steps,
        'cluster': {'algorithm': run.algorithm, 'params': run.params},
        'metrics': list(run.metrics),
    }


def code(run):
    ds = get_dataset(run.dataset_id)
    src = ds.source
    imports = {'from interClusLib.clustering import ' + run.algorithm}
    body = []
    if src['kind'] == 'example':
        loader = EXAMPLES[src['name']][2]
        imports.add('from interClusLib.datasets import ' + loader.split('(')[0])
        body.append(f"data = {loader}")
    else:
        imports.add('import pandas as pd')
        imports.add('from interClusLib import IntervalData')
        reader = 'read_excel' if src['filename'].lower().endswith(('.xlsx', '.xls')) else 'read_csv'
        index = ', index_col=0' if src.get('index_col') else ''
        body.append(f"data = IntervalData(pd.{reader}({src['filename']!r}{index}))")
    for step in ds.steps:
        op = step['op']
        if op == 'rename':
            body.append(f"data = IntervalData(data.data.rename(columns={step['columns']!r}))")
        elif op == 'impute':
            imports.add('from interClusLib.preprocessing import MissingValueImputer')
            extra = f", fill_value={step['fill_value']!r}" if step.get('fill_value') is not None else ''
            body.append(f"data = MissingValueImputer().fix_missing_values(data, action={step.get('action', 'drop_rows')!r}{extra})")
        elif op == 'invert':
            imports.add('from interClusLib.preprocessing import InvertedIntervalHandler')
            body.append(f"data = InvertedIntervalHandler().fix_inverted_intervals(data, action={step.get('action', 'swap')!r})")
        elif op == 'normalize':
            imports.add('from interClusLib.preprocessing import ' + step['method'])
            body.append(f"data = {step['method']}({_kwargs(step.get('params') or {})}).fit_transform(data)")
    body.append('')
    body.append('X = data.get_intervals()')
    body.append(f"model = {run.algorithm}({_kwargs(run.params)})")
    body.append('model.fit(X)')
    body.append('labels, centers = model.labels_, model.centroids_')
    if run.metrics:
        names = {'silhouette': 'silhouette_score', 'calinski_harabasz': 'calinski_harabasz_index',
                 'davies_bouldin': 'davies_bouldin_index', 'dunn': 'dunn_index', 'distortion': 'distortion_score'}
        imports.add('from interClusLib.evaluation import ' + ', '.join(names[m] for m in run.metrics))
        body.append('')
        metric = repr(run.distance_func)
        sim = ', is_similarity=True' if run.is_similarity else ''
        for m in run.metrics:
            if m in ('silhouette', 'dunn'):
                body.append(f"print({m!r}, {names[m]}(X, labels, {metric}, centers=centers{sim}))")
            else:
                body.append(f"print({m!r}, {names[m]}(X, labels, centers, {metric}{sim}))")
    order = sorted(imports, key=lambda line: (not line.startswith('import'), line))
    return '\n'.join(order) + '\n\n' + '\n'.join(body) + '\n'


def labels_csv(run, with_data=False):
    ds = get_dataset(run.dataset_id)
    if with_data:
        df = ds.data.data.copy()
        df['cluster'] = run.labels
    else:
        df = pd.DataFrame({'cluster': run.labels}, index=ds.data.data.index)
    return df.to_csv().encode()


def pipeline_json(run):
    return json.dumps(pipeline(run), indent=2, default=str).encode()
