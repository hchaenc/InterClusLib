"""End-to-end tests of the API through FastAPI's test client, against the real library."""
import io
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from interClusLib.datasets import load_china_temp
from interClusLib.preprocessing import MinMaxNormalizer
from interClusLib.clustering import IntervalKMeans
from interClusLib.evaluation import silhouette_score

client = TestClient(app)
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src', 'interClusLib', 'datasets', 'data')


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture(scope='module')
def scaled_china_temp():
    ds = ok(client.post('/api/datasets/examples/china_temp'))
    return ok(client.post(f"/api/datasets/{ds['id']}/preprocess",
                          json={'steps': [{'op': 'normalize', 'method': 'MinMaxNormalizer'}]}))


@pytest.fixture(scope='module')
def kmeans_run(scaled_china_temp):
    return ok(client.post('/api/runs', json={
        'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalKMeans',
        'params': {'n_clusters': 4, 'distance_func': 'hausdorff', 'random_state': 0}}))


def test_meta_lists_library_signatures():
    m = ok(client.get('/api/meta'))
    algos = {a['name']: a for a in m['algorithms']}
    assert set(algos) >= {'IntervalKMeans', 'IntervalGaussianMixture', 'IntervalSOM'}
    kmeans = {p['name']: p for p in algos['IntervalKMeans']['params']}
    assert kmeans['n_clusters']['default'] == 3 and kmeans['n_clusters']['kind'] == 'int'
    assert 'hausdorff' in kmeans['distance_func']['choices']
    assert algos['IntervalSOM']['needs_k'] is False
    figs = {f['name']: {p['name'] for p in f['params']} for f in m['figures']}
    assert {'beta', 'use_bundling', 'uncertainty_alpha'} <= figs['IntervalParallelCoordinates']
    assert 'intervals' not in figs['Interval2d']


def test_example_summary_and_check():
    ds = ok(client.post('/api/datasets/examples/china_temp'))
    assert ds['n_samples'] == 899 and ds['features'] == ['T1', 'T2', 'T3', 'T4']
    assert ds['reference_columns'] == ['GeoReg']
    rep = ok(client.get(f"/api/datasets/{ds['id']}/check", params={'metric': 'hausdorff'}))
    assert rep['counts'] == {'error': 0, 'warning': 0, 'info': 1}
    assert rep['findings'][0]['check'] == 'ignored_columns'


def test_upload_with_lb_ub_names_suggests_and_applies_renames():
    with open(os.path.join(DATA_DIR, 'ChinaTemp.csv'), 'rb') as fh:
        ds = ok(client.post('/api/datasets/upload', files={'file': ('ChinaTemp.csv', fh, 'text/csv')}))
    assert ds['features'] == [] and ds['suggested_renames']['LB_T1'] == 'T1_lower'
    rep = ok(client.get(f"/api/datasets/{ds['id']}/check"))
    assert rep['counts']['error'] == 4 and {f['check'] for f in rep['findings']} == {'unrecognized_bounds'}
    renamed = ok(client.post(f"/api/datasets/{ds['id']}/rename", json={'columns': ds['suggested_renames']}))
    assert renamed['features'] == ['T1', 'T2', 'T3', 'T4'] and renamed['parent_id'] == ds['id']
    assert ok(client.get(f"/api/datasets/{renamed['id']}/check"))['counts']['error'] == 0


def test_preprocess_china_modified_until_clean():
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    before = ok(client.get(f"/api/datasets/{ds['id']}/check"))
    assert before['counts']['error'] > 0
    done = ok(client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [
        {'op': 'impute', 'action': 'fill_mean'}, {'op': 'invert', 'action': 'swap'},
        {'op': 'normalize', 'method': 'ZScoreNormalizer'}]}))
    assert [s['op'] for s in done['steps']] == ['impute', 'invert', 'normalize']
    assert done['reports'][0]['missing_before'] == 50 and done['reports'][1]['inverted_before'] == 17
    assert ok(client.get(f"/api/datasets/{done['id']}/check"))['counts']['error'] == 0


def test_run_matches_the_library(kmeans_run):
    X = MinMaxNormalizer().fit_transform(load_china_temp()).get_intervals()
    model = IntervalKMeans(n_clusters=4, distance_func='hausdorff', random_state=0).fit(X)
    assert kmeans_run['labels'] == model.labels_.tolist()
    assert kmeans_run['metrics']['silhouette'] == pytest.approx(silhouette_score(X, model.labels_, 'hausdorff'))
    assert sorted(kmeans_run['sizes']) == [104, 170, 238, 387]
    assert np.asarray(kmeans_run['centroids']).shape == (4, 4, 2)


def test_every_algorithm_runs(scaled_china_temp):
    m = ok(client.get('/api/meta'))
    for a in m['algorithms']:
        params = {'n_clusters': 3} if a['needs_k'] else {'grid': [2, 2]}
        if a['name'] == 'IntervalSpectralClustering':
            params['distance_func'] = 'euclidean'
        run = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'], 'algorithm': a['name'],
                                                 'params': params}))
        assert len(run['labels']) == 899, a['name']


def test_silhouette_pca_and_compare(kmeans_run, scaled_china_temp):
    sil = ok(client.get(f"/api/runs/{kmeans_run['id']}/silhouette"))
    assert len(sil['values']) == 899 and sil['mean'] == pytest.approx(kmeans_run['metrics']['silhouette'])
    pca = ok(client.get(f"/api/runs/{kmeans_run['id']}/pca"))
    assert np.asarray(pca['points']).shape == (899, 2) and pca['explained_variance_ratio'][0] > 0.9
    ref = ok(client.get('/api/compare', params={'a': kmeans_run['id'], 'reference': 'GeoReg'}))
    assert ref['ari'] == pytest.approx(0.2721, abs=1e-3) and len(ref['columns']) == 6
    gm = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'],
                                           'algorithm': 'IntervalGaussianMixture',
                                           'params': {'n_clusters': 4, 'random_state': 0}}))
    both = ok(client.get('/api/compare', params={'a': kmeans_run['id'], 'b': gm['id']}))
    assert np.asarray(both['counts']).sum() == 899


def test_k_range_job_finishes_with_suggestions(scaled_china_temp):
    job = ok(client.post('/api/jobs/k-range', json={
        'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalKMeans',
        'params': {'distance_func': 'hausdorff', 'random_state': 0}, 'k_min': 2, 'k_max': 6}))
    for _ in range(200):
        job = ok(client.get(f"/api/jobs/{job['id']}"))
        if job['status'] != 'running':
            break
        time.sleep(0.05)
    assert job['status'] == 'finished' and job['done'] == 5
    assert set(job['result']['metrics']) == {'distortion', 'silhouette', 'calinski_harabasz', 'davies_bouldin'}
    assert job['result']['suggestions']['silhouette']['k'] == 2
    assert 'elbow' in job['result']['suggestions']


def test_k_range_job_can_be_cancelled(scaled_china_temp):
    job = ok(client.post('/api/jobs/k-range', json={
        'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalGaussianMixture',
        'params': {'random_state': 0}, 'k_min': 2, 'k_max': 12}))
    ok(client.delete(f"/api/jobs/{job['id']}"))
    for _ in range(400):
        job = ok(client.get(f"/api/jobs/{job['id']}"))
        if job['status'] != 'running':
            break
        time.sleep(0.05)
    assert job['status'] == 'cancelled' and job['done'] < 11


@pytest.mark.parametrize('kind,params', [
    ('Interval2d', {'features': [2, 3], 'fill_intervals': True}),
    ('IntervalParallelCoordinates', {'beta': 0.5, 'max_samples_per_cluster': 20}),
    ('IntervalRadarChart', {}), ('IntervalMidpointWidth', {}), ('SilhouettePlot', {'alpha': 0.5}),
    ('IntervalPCAPlot', {'show_rectangles': False}),
])
def test_figures_are_drawn_by_the_library(kmeans_run, kind, params):
    import json
    r = client.get(f"/api/runs/{kmeans_run['id']}/figure/{kind}", params={'params': json.dumps(params)})
    assert r.status_code == 200, r.text
    assert r.content[:4] == b'\x89PNG'


def test_figure_rejects_unknown_parameter(kmeans_run):
    r = client.get(f"/api/runs/{kmeans_run['id']}/figure/Interval2d", params={'params': '{"nope": 1}'})
    assert r.status_code == 422 and 'nope' in r.json()['detail']


def test_exported_code_reproduces_the_run(kmeans_run, tmp_path):
    code = client.get(f"/api/runs/{kmeans_run['id']}/export/code").text
    script = tmp_path / 'run.py'
    script.write_text(code)
    out = subprocess.run([sys.executable, '-W', 'ignore', str(script)], capture_output=True, text=True, check=True)
    printed = dict(line.split(' ', 1) for line in out.stdout.strip().splitlines())
    assert float(printed['silhouette']) == pytest.approx(kmeans_run['metrics']['silhouette'])


def test_exported_code_for_an_upload_with_steps(tmp_path):
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    done = ok(client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [
        {'op': 'impute', 'action': 'fill_mean'}, {'op': 'invert', 'action': 'swap'}]}))
    run = ok(client.post('/api/runs', json={'dataset_id': done['id'], 'algorithm': 'IntervalKMedoids',
                                             'params': {'n_clusters': 3, 'random_state': 1}}))
    code = client.get(f"/api/runs/{run['id']}/export/code").text
    assert 'fix_missing_values' in code and 'fix_inverted_intervals' in code
    script = tmp_path / 'run.py'
    script.write_text(code)
    out = subprocess.run([sys.executable, '-W', 'ignore', str(script)], capture_output=True, text=True, check=True)
    assert out.stdout.startswith('silhouette ')


def test_labels_csv(kmeans_run):
    df = pd.read_csv(io.StringIO(client.get(f"/api/runs/{kmeans_run['id']}/export/labels.csv").text), index_col=0)
    assert df['cluster'].tolist() == kmeans_run['labels'] and df.index[0] == 'AnQing_1974'


def test_errors():
    assert client.get('/api/datasets/ds_missing').status_code == 404
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    r = client.post('/api/runs', json={'dataset_id': ds['id'], 'algorithm': 'IntervalKMeans', 'params': {}})
    assert r.status_code == 422 and 'missing' in r.json()['detail']
    r = client.post('/api/runs', json={'dataset_id': ds['id'], 'algorithm': 'Nope', 'params': {}})
    assert r.status_code == 422
    r = client.post('/api/runs', json={'dataset_id': ds['id'], 'algorithm': 'IntervalKMeans', 'params': {'k': 3}})
    assert r.status_code == 422 and "'k'" in r.json()['detail']


def test_lineage_lists_versions(scaled_china_temp):
    assert len(scaled_china_temp['lineage']) == 2 and scaled_china_temp['lineage'][-1] == scaled_china_temp['id']
    assert scaled_china_temp['lineage'][0] == scaled_china_temp['parent_id']


def test_metrics_can_be_added_to_a_run(scaled_china_temp):
    run = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalKMeans',
                                             'params': {'n_clusters': 4, 'random_state': 0}, 'metrics': ['silhouette']}))
    assert list(run['metrics']) == ['silhouette']
    more = ok(client.post(f"/api/runs/{run['id']}/metrics", json={'metrics': ['dunn', 'distortion', 'silhouette']}))
    assert list(more['metrics']) == ['silhouette', 'dunn', 'distortion']
    assert more['metrics']['silhouette'] == run['metrics']['silhouette'] and more['metrics']['dunn'] > 0
    assert ok(client.get(f"/api/runs/{run['id']}"))['metrics'] == more['metrics']
    assert client.post(f"/api/runs/{run['id']}/metrics", json={'metrics': ['nope']}).status_code == 422


def test_model_details_are_reported(scaled_china_temp):
    gm = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalGaussianMixture',
                                            'params': {'n_clusters': 3, 'random_state': 0}}))
    assert {'bic', 'aic', 'converged', 'n_iter', 'log_likelihood'} <= set(gm['extra'])


def _figure(run, kind, params=None):
    import json
    return client.get(f"/api/runs/{run['id']}/figure/{kind}", params={'params': json.dumps(params or {}), 'format': 'svg'})


@pytest.mark.parametrize('algorithm,params,kinds', [
    ('IntervalAgglomerativeClustering', {'n_clusters': 3}, ['Dendrogram']),
    ('IntervalFuzzyCMeans', {'n_clusters': 3}, ['FuzzyMembershipPlot']),
    ('IntervalGaussianMixture', {'n_clusters': 3, 'random_state': 0}, ['FuzzyMembershipPlot']),
    ('IntervalSOM', {'grid': [3, 3], 'random_state': 0}, ['IntervalSOMPlot.u_matrix', 'IntervalSOMPlot.prototypes']),
])
def test_model_specific_figures(scaled_china_temp, algorithm, params, kinds):
    run = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'], 'algorithm': algorithm, 'params': params}))
    for kind in kinds:
        r = _figure(run, kind)
        assert r.status_code == 200, r.text
        assert r.headers['content-type'].startswith('image/svg+xml')


def test_model_specific_figure_rejects_other_algorithms(kmeans_run):
    r = _figure(kmeans_run, 'Dendrogram')
    assert r.status_code == 422 and 'IntervalAgglomerativeClustering' in r.json()['detail']


def test_heatmap_for_distance_and_similarity(scaled_china_temp, kmeans_run):
    assert _figure(kmeans_run, 'HeatMap', {'cmap': 'viridis'}).status_code == 200
    sim = ok(client.post('/api/runs', json={'dataset_id': scaled_china_temp['id'], 'algorithm': 'IntervalKMedoids',
                                             'params': {'n_clusters': 3, 'distance_func': 'jaccard', 'random_state': 0}}))
    assert sim['is_similarity'] is True
    assert _figure(sim, 'HeatMap').status_code == 200


def test_meta_marks_model_specific_figures():
    figs = {f['name']: f for f in ok(client.get('/api/meta'))['figures']}
    assert figs['Dendrogram']['algorithms'] == ['IntervalAgglomerativeClustering']
    assert figs['HeatMap']['algorithms'] is None
    assert {p['name'] for p in figs['IntervalSOMPlot.prototypes']['params']} >= {'background', 'features'}
    assert 'matrix' not in {p['name'] for p in figs['HeatMap']['params']}


def test_fill_custom_and_normalizer_parameters():
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    r = client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [{'op': 'impute', 'action': 'fill_custom'}]})
    assert r.status_code == 422 and 'fill_value' in r.json()['detail']
    done = ok(client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [
        {'op': 'impute', 'action': 'fill_custom', 'fill_value': 0},
        {'op': 'invert', 'action': 'swap'},
        {'op': 'normalize', 'method': 'MinMaxNormalizer', 'params': {'feature_range': [-1, 1]}}]}))
    X = np.asarray(ok(client.get(f"/api/datasets/{done['id']}/intervals"))['intervals'])
    assert X.min() == pytest.approx(-1) and X.max() == pytest.approx(1)
    run = ok(client.post('/api/runs', json={'dataset_id': done['id'], 'algorithm': 'IntervalKMeans', 'params': {}}))
    code = client.get(f"/api/runs/{run['id']}/export/code").text
    assert "fill_value=0" in code and "feature_range=(-1, 1)" in code


def test_failed_step_leaves_no_versions():
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    r = client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [
        {'op': 'impute', 'action': 'fill_mean'}, {'op': 'normalize', 'method': 'Nope'}]})
    assert r.status_code == 422
    assert len(ok(client.get(f"/api/datasets/{ds['id']}/versions"))) == 1


def test_versions_form_a_tree_and_identical_steps_are_reused():
    root = ok(client.post('/api/datasets/examples/china_temp'))
    a = ok(client.post(f"/api/datasets/{root['id']}/preprocess", json={'steps': [{'op': 'normalize', 'method': 'MinMaxNormalizer'}]}))
    again = ok(client.post(f"/api/datasets/{root['id']}/preprocess", json={'steps': [{'op': 'normalize', 'method': 'MinMaxNormalizer'}]}))
    assert again['id'] == a['id']
    b = ok(client.post(f"/api/datasets/{root['id']}/preprocess", json={'steps': [{'op': 'normalize', 'method': 'ZScoreNormalizer'}]}))
    c = ok(client.post(f"/api/datasets/{root['id']}/preprocess", json={'steps': [
        {'op': 'normalize', 'method': 'MinMaxNormalizer', 'params': {'feature_range': [0, 10]}}]}))
    assert len({a['id'], b['id'], c['id']}) == 3
    versions = ok(client.get(f"/api/datasets/{b['id']}/versions"))
    assert [v['id'] for v in versions][0] == root['id'] and len(versions) == 4
    assert {v['parent_id'] for v in versions[1:]} == {root['id']}
    assert versions[0]['step'] is None and versions[1]['step']['op'] == 'normalize'


def test_preprocessing_warnings_are_reported():
    ds = ok(client.post('/api/datasets/examples/china_modified'))
    done = ok(client.post(f"/api/datasets/{ds['id']}/preprocess", json={'steps': [{'op': 'impute', 'action': 'drop_rows'}]}))
    assert 'warnings' in done['reports'][-1]
    assert done['reports'][-1]['rows_after'] < done['reports'][-1]['rows_before']
