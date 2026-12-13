import warnings

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from interClusLib.clustering import IntervalGaussianMixture
from interClusLib.clustering.IntervalGaussianMixture import (
    to_midpoint_logrange, from_midpoint_logrange, configuration_mask, n_covariance_parameters)


def simulate(n_per=60, p=3, k=3, configuration=1, seed=0):
    """Intervals drawn from a k-component Gaussian model in MidPoint / LogRange space."""
    rng = np.random.RandomState(seed)
    d, mask = 2 * p, configuration_mask(p, configuration)
    Z, y = [], []
    for c in range(k):
        mu = np.empty(d)
        mu[0::2] = rng.uniform(-6, 6, p)
        mu[1::2] = rng.uniform(-1, 1.5, p)
        A = rng.randn(d, d)
        S = (A @ A.T / d + 0.3 * np.eye(d)) * mask
        S += np.eye(d) * max(0.0, 0.05 - np.linalg.eigvalsh(S).min())
        Z.append(rng.multivariate_normal(mu, S * 0.5, n_per))
        y += [c] * n_per
    return from_midpoint_logrange(np.vstack(Z)), np.array(y)


def test_transform_round_trip_and_degenerate_intervals():
    X, _ = simulate()
    np.testing.assert_allclose(from_midpoint_logrange(to_midpoint_logrange(X)), X, atol=1e-12)
    Z = to_midpoint_logrange(np.array([[[1.0, 3.0]]]))
    np.testing.assert_allclose(Z, [[2.0, np.log(2.0)]])
    with pytest.raises(ValueError, match="non-degenerate"):
        IntervalGaussianMixture().fit(np.array([[[1.0, 1.0]], [[0.0, 2.0]]]))


def test_configuration_masks_and_parameter_counts():
    m2 = configuration_mask(2, 2)
    assert m2[0, 1] and not m2[0, 2] and not m2[0, 3]      # Mid1-LR1 yes, Mid1-Mid2 no, Mid1-LR2 no
    m3 = configuration_mask(2, 3)
    assert m3[0, 2] and m3[1, 3] and not m3[0, 1]          # Mid-Mid yes, LR-LR yes, Mid-LR no
    assert {c: n_covariance_parameters(3, c) for c in (1, 2, 3, 4)} == {1: 21, 2: 9, 3: 12, 4: 6}
    model = IntervalGaussianMixture(n_clusters=3, configuration=2, covariance_type='homoscedastic')
    assert model.n_parameters(3) == 2 + 3 * 6 + 9


@pytest.mark.parametrize("configuration, covariance_type, sk_type",
                         [(1, 'heteroscedastic', 'full'), (1, 'homoscedastic', 'tied'), (4, 'heteroscedastic', 'diag')])
def test_matches_sklearn_from_same_start(configuration, covariance_type, sk_type):
    X, _ = simulate(configuration=configuration, seed=3)
    Z = to_midpoint_logrange(X)
    m = IntervalGaussianMixture(n_clusters=3, configuration=configuration, covariance_type=covariance_type,
                                max_iter=2000, tol=1e-12)
    resp = m._initial_resp(Z, np.random.RandomState(0))
    w, mu, cov = m._m_step(Z, resp)
    prec = {'full': np.linalg.inv(cov), 'tied': np.linalg.inv(cov[0]),
            'diag': 1 / np.diagonal(cov, axis1=1, axis2=2)}[sk_type]
    g = GaussianMixture(3, covariance_type=sk_type, weights_init=w, means_init=mu, precisions_init=prec,
                        max_iter=2000, tol=1e-12, reg_covar=1e-6).fit(Z)
    _, loglik, _, _, _ = m._em(Z, resp)
    assert loglik == pytest.approx(g.score(Z) * len(Z), abs=1e-6)


@pytest.mark.parametrize("configuration", [1, 2, 3, 4])
@pytest.mark.parametrize("covariance_type", ['heteroscedastic', 'homoscedastic'])
def test_em_never_decreases_log_likelihood(configuration, covariance_type):
    X, _ = simulate(configuration=configuration, seed=configuration)
    Z = to_midpoint_logrange(X)
    m = IntervalGaussianMixture(n_clusters=3, configuration=configuration, covariance_type=covariance_type,
                                max_iter=200, tol=1e-12)
    history = np.array(m._em(Z, m._initial_resp(Z, np.random.RandomState(0)))[4])
    assert np.all(np.diff(history) >= -1e-8 * np.abs(history[:-1]))


@pytest.mark.parametrize("configuration", [2, 3])
def test_masked_estimate_is_constrained_mle(configuration):
    X, _ = simulate(n_per=200, k=1, configuration=configuration, seed=1)
    Z = to_midpoint_logrange(X)
    m = IntervalGaussianMixture(n_clusters=1, configuration=configuration, reg_covar=0.0)
    _, mu, cov = m._m_step(Z, np.ones((len(Z), 1)))
    base = m._log_gaussian(Z, mu, cov).sum()
    mask, rng = configuration_mask(3, configuration), np.random.RandomState(0)
    for _ in range(300):
        E = rng.randn(6, 6) * 0.02
        C = cov[0] + (E + E.T) / 2 * mask
        if np.linalg.eigvalsh(C).min() > 0:
            assert m._log_gaussian(Z, mu, C[None]).sum() <= base + 1e-9


def test_covariances_follow_configuration():
    X, _ = simulate(configuration=3, seed=2)
    for configuration in (1, 2, 3, 4):
        m = IntervalGaussianMixture(n_clusters=3, configuration=configuration, random_state=0).fit(X)
        off = ~configuration_mask(3, configuration)
        assert np.all(m.covariances_[:, off] == 0)
    m = IntervalGaussianMixture(n_clusters=3, covariance_type='homoscedastic', random_state=0).fit(X)
    assert np.allclose(m.covariances_[0], m.covariances_[1])


def test_fitted_attributes():
    X, y = simulate(seed=5)
    m = IntervalGaussianMixture(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(y, m.labels_) > 0.95
    proba = m.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(proba.argmax(axis=1), m.labels_)
    assert m.score_samples(X).sum() == pytest.approx(m.log_likelihood_)
    assert m.bic_ == pytest.approx(-2 * m.log_likelihood_ + m.n_parameters_ * np.log(len(X)))
    np.testing.assert_allclose(to_midpoint_logrange(m.centroids_), m.means_.reshape(3, -1))
    assert m.centroids_.shape == (3, 3, 2)


def test_bic_selects_true_number_of_components():
    X, y = simulate(n_per=70, configuration=2, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best, table = IntervalGaussianMixture.select(X, k_range=range(1, 5), random_state=0)
    assert best.n_clusters == 3
    assert table[0]['bic'] == best.bic_ and all(a['bic'] <= b['bic'] for a, b in zip(table, table[1:]))
    assert len(table) == 4 * 4 * 2


def test_metrics_for_k_range_include_bic():
    X, _ = simulate(n_per=30, seed=1)
    res = IntervalGaussianMixture(random_state=0).compute_metrics_for_k_range(
        X, min_clusters=2, max_clusters=4, metrics=['bic', 'silhouette'])
    assert min(res['bic'], key=res['bic'].get) == 3
    labels, centers = IntervalGaussianMixture(random_state=0).cluster_and_return(X, 3)
    assert centers.shape == (3, 3, 2)


# ------------------------------------------------------------------ reference values from MAINT.Data
# Computed with R 4.4.1, MAINT.Data 2.8.0: Idtmclust(IData(ChinaTemp[1:8]), G = 1, CovCase = 1:4).
# examples/ChinaTemp.csv contains the same 899 x 8 bounds as MAINT.Data's ChinaTemp data set.
MAINT_DATA_K1 = {   # configuration: (log-likelihood, BIC)
    1: (-7336.25432625524, 14971.7651060272),
    2: (-11564.903748663, 23265.8331580155),
    3: (-8390.35081423526, 16971.1375534357),
    4: (-12648.7596443462, 25406.3398172439),
}
# Best model by BIC among G = 1:5, CovCase = 1:4, Mxt = "HomandHet" in MAINT.Data
MAINT_DATA_BEST = dict(k=5, configuration=1, covariance_type='heteroscedastic', bic=13388.18)


def china_temp():
    import os
    import pandas as pd
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'examples', 'ChinaTemp.csv')
    bounds = pd.read_csv(path, index_col=0).iloc[:, :8].to_numpy()
    return bounds.reshape(len(bounds), 4, 2)


@pytest.mark.parametrize("configuration", [1, 2, 3, 4])
def test_single_component_matches_maint_data(configuration):
    X = china_temp()
    for covariance_type in ('heteroscedastic', 'homoscedastic'):
        m = IntervalGaussianMixture(n_clusters=1, configuration=configuration, covariance_type=covariance_type,
                                    reg_covar=0.0, n_init=1, random_state=0).fit(X)
        loglik, bic = MAINT_DATA_K1[configuration]
        assert m.log_likelihood_ == pytest.approx(loglik, abs=1e-6)
        assert m.bic_ == pytest.approx(bic, abs=1e-6)


def test_selection_on_china_temp_agrees_with_maint_data():
    X = china_temp()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best, _ = IntervalGaussianMixture.select(X, k_range=range(1, 6), random_state=1)
    assert (best.n_clusters, best.configuration, best.covariance_type) == (
        MAINT_DATA_BEST['k'], MAINT_DATA_BEST['configuration'], MAINT_DATA_BEST['covariance_type'])
    assert best.bic_ <= MAINT_DATA_BEST['bic'] + 1e-6      # same model, at least as good an optimum


def test_init_options_and_extra_starts():
    X, y = simulate(seed=4)
    for init in ('mixed', 'kmeans', 'points', 'random'):
        m = IntervalGaussianMixture(n_clusters=3, init=init, n_init=3, random_state=0).fit(X)
        assert m.labels_.shape == (len(X),)
    with pytest.raises(ValueError):
        IntervalGaussianMixture(init='hc')
    good = IntervalGaussianMixture(n_clusters=3, random_state=0).fit(X)
    seeded = IntervalGaussianMixture(n_clusters=3, init='random', n_init=1, random_state=0).fit(
        X, init_resp=[good.predict_proba(X)])
    assert seeded.log_likelihood_ >= good.log_likelihood_ - 1e-6
