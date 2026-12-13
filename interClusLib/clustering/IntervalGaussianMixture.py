import logging
import warnings

import numpy as np
from scipy.special import logsumexp

from interClusLib.clustering.AbstractIntervalClustering import AbstractIntervalClustering

logger = logging.getLogger(__name__)

CONFIGURATIONS = (1, 2, 3, 4)
COVARIANCE_TYPES = ('heteroscedastic', 'homoscedastic')


def to_midpoint_logrange(intervals):
    """
    (n_samples, n_dims, 2) bounds -> (n_samples, 2 * n_dims) features, ordered per variable as
    [MidPoint_1, LogRange_1, MidPoint_2, LogRange_2, ...], with LogRange = ln(upper - lower).

    Raises ValueError for degenerate intervals (upper <= lower), which the model does not cover.
    """
    x = np.asarray(intervals, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 2:
        raise ValueError(f"Expected intervals of shape (n_samples, n_dims, 2), got {x.shape}")
    width = x[..., 1] - x[..., 0]
    if np.any(~(width > 0)):
        n_bad = int(np.sum(~(width > 0)))
        raise ValueError(
            f"{n_bad} interval(s) have upper <= lower (or NaN). The Gaussian model for interval data "
            "uses ln(upper - lower) and assumes every interval is non-degenerate."
        )
    features = np.empty((x.shape[0], x.shape[1], 2))
    features[..., 0] = x.mean(axis=2)
    features[..., 1] = np.log(width)
    return features.reshape(x.shape[0], -1)


def from_midpoint_logrange(features):
    """Inverse of to_midpoint_logrange: (n, 2 * n_dims) -> intervals (n, n_dims, 2)."""
    f = np.asarray(features, dtype=np.float64).reshape(len(features), -1, 2)
    half = np.exp(f[..., 1]) / 2
    return np.stack([f[..., 0] - half, f[..., 0] + half], axis=-1)


def configuration_mask(n_dims, configuration):
    """
    Boolean (2p, 2p) mask of the covariance entries a configuration allows (features ordered per variable).

    1: unrestricted.
    2: variables independent; the MidPoint of each variable may be correlated with its own LogRange.
    3: MidPoints may be correlated with each other, LogRanges with each other, no MidPoint-LogRange correlation.
    4: no correlations (diagonal).
    """
    variable = np.repeat(np.arange(n_dims), 2)
    kind = np.tile([0, 1], n_dims)          # 0 = MidPoint, 1 = LogRange
    if configuration == 1:
        return np.ones((2 * n_dims, 2 * n_dims), dtype=bool)
    if configuration == 2:
        return variable[:, None] == variable[None, :]
    if configuration == 3:
        return kind[:, None] == kind[None, :]
    if configuration == 4:
        return np.eye(2 * n_dims, dtype=bool)
    raise ValueError(f"configuration must be one of {CONFIGURATIONS}, got {configuration!r}")


def n_covariance_parameters(n_dims, configuration):
    """Free parameters of one covariance matrix (the allowed entries of its upper triangle)."""
    return int(np.triu(configuration_mask(n_dims, configuration)).sum())


class IntervalGaussianMixture(AbstractIntervalClustering):
    """
    Gaussian model-based clustering of interval data (Brito, Duarte Silva & Dias, 2015).

    Each interval [l, u] is represented by its MidPoint (l + u) / 2 and LogRange ln(u - l), and the
    resulting 2p-dimensional vectors are modelled by a mixture of Gaussians fitted with EM. The
    covariance matrices are restricted to one of the configurations of Brito & Duarte Silva (2012),
    as implemented in the R package MAINT.Data:

    - 1: unrestricted;
    - 2: different variables independent, each MidPoint may be correlated with its own LogRange;
    - 3: MidPoints correlated among themselves and LogRanges among themselves, but no
      MidPoint-LogRange correlation;
    - 4: all MidPoints and LogRanges uncorrelated (diagonal).

    For each configuration the covariance matrix is block diagonal after reordering, so the M-step
    maximum likelihood estimate is the unrestricted estimate with the forbidden entries set to zero.

    Degenerate intervals (upper <= lower) are not supported, because ln(0) is undefined.

    Parameters
    ----------
    n_clusters : int, default=2
        Number of mixture components.
    configuration : {1, 2, 3, 4}, default=1
        Covariance configuration (see above).
    covariance_type : {'heteroscedastic', 'homoscedastic'}, default='heteroscedastic'
        One covariance matrix per component, or one matrix shared by all components.
    n_init : int, default=10
        Number of EM runs from different initializations; the run with the highest log-likelihood is kept.
    init : {'mixed', 'kmeans', 'points', 'random'}, default='mixed'
        Starting partitions, all computed on the standardized MidPoint/LogRange features:
        'kmeans' a K-Means partition; 'points' k randomly chosen samples as centers, every sample
        assigned to the nearest; 'random' random soft responsibilities; 'mixed' the first run
        from 'kmeans' and the others from 'points'. In a comparison with MAINT.Data on its
        ChinaTemp data, K-Means starts all fell into the same local optimum and random soft
        responsibilities often collapsed to a single component, while 'points' starts reached
        the best optima; hence the default.
    max_iter : int, default=500
    tol : float, default=1e-6
        EM stops when the mean log-likelihood per sample improves by less than tol.
    reg_covar : float, default=1e-6
        Added to the diagonal of every covariance matrix for numerical stability.
    min_weight, max_condition, max_variance_ratio : float, default=1e-3, 1e6, 1e6
        Rules that reject spurious EM solutions, with the defaults of MAINT.Data's EMControl
        (protol, k2max, MaxVarGRt): a run is discarded if a mixing proportion is below min_weight,
        if a component's correlation matrix has a condition number above max_condition, or if, for
        some MidPoint or LogRange, the ratio of the largest to the smallest component variance is
        above max_variance_ratio. Without these rules EM can, for example, add a component around a
        single sample and so "improve" the likelihood and BIC.
    random_state : int, RandomState or None, default=None
    distance_func : str or callable, default='euclidean'
        Only used by compute_metrics_for_k_range for the evaluation indices; the model itself uses no distance.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Component with the highest posterior probability.
    weights_ : ndarray of shape (n_clusters,)
    means_ : ndarray of shape (n_clusters, n_dims, 2)
        Component means of (MidPoint, LogRange) for every variable.
    covariances_ : ndarray of shape (n_clusters, 2 * n_dims, 2 * n_dims)
        Covariance matrices, features ordered [MidPoint_1, LogRange_1, MidPoint_2, ...]. For the
        homoscedastic model all matrices are equal.
    centroids_ : ndarray of shape (n_clusters, n_dims, 2)
        The interval of each component mean: midpoint ± exp(LogRange) / 2.
    log_likelihood_ : float
        Total log-likelihood of the training data.
    bic_, aic_ : float
        -2 log L + p log n and -2 log L + 2 p; lower is better.
    n_parameters_ : int
    converged_ : bool
    n_iter_ : int
    """

    def __init__(self, n_clusters=2, configuration=1, covariance_type='heteroscedastic', n_init=10,
                 init='mixed', max_iter=500, tol=1e-6, reg_covar=1e-6, random_state=None,
                 distance_func='euclidean', min_weight=1e-3, max_condition=1e6, max_variance_ratio=1e6):
        super().__init__(n_clusters=n_clusters, distance_func=distance_func)
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"configuration must be one of {CONFIGURATIONS}, got {configuration!r}")
        if covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}, got {covariance_type!r}")
        if init not in ('mixed', 'kmeans', 'points', 'random'):
            raise ValueError(f"init must be 'mixed', 'kmeans', 'points' or 'random', got {init!r}")
        self.configuration = configuration
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.min_weight = min_weight
        self.max_condition = max_condition
        self.max_variance_ratio = max_variance_ratio

    # ------------------------------------------------------------------ EM pieces
    def _m_step(self, Z, resp):
        """Weighted MLE of weights, means and (masked) covariances from responsibilities."""
        n, d = Z.shape
        nk = resp.sum(axis=0) + 10 * np.finfo(float).eps
        weights = nk / n
        means = (resp.T @ Z) / nk[:, None]
        mask = configuration_mask(d // 2, self.configuration)
        covs = np.empty((self.n_clusters, d, d))
        for k in range(self.n_clusters):
            diff = Z - means[k]
            covs[k] = (resp[:, k, None] * diff).T @ diff
        if self.covariance_type == 'homoscedastic':
            covs[:] = covs.sum(axis=0) / n
        else:
            covs /= nk[:, None, None]
        covs *= mask
        covs[:, np.arange(d), np.arange(d)] += self.reg_covar
        return weights, means, covs

    @staticmethod
    def _log_gaussian(Z, means, covs):
        """(n, k) log densities of every sample under every component."""
        n, d = Z.shape
        out = np.empty((n, len(means)))
        for k in range(len(means)):
            L = np.linalg.cholesky(covs[k])
            sol = np.linalg.solve(L, (Z - means[k]).T)
            out[:, k] = (-0.5 * np.sum(sol ** 2, axis=0) - np.sum(np.log(np.diag(L)))
                         - 0.5 * d * np.log(2 * np.pi))
        return out

    def _e_step(self, Z, weights, means, covs):
        weighted = self._log_gaussian(Z, means, covs) + np.log(weights)
        log_norm = logsumexp(weighted, axis=1)
        return np.exp(weighted - log_norm[:, None]), float(log_norm.sum())

    def _initial_resp(self, Z, rng, method=None):
        """Starting responsibilities for one EM run (method defaults to self.init; 'mixed' means 'points')."""
        method = method or self.init
        n = Z.shape[0]
        if method == 'random':
            resp = rng.rand(n, self.n_clusters)
            return resp / resp.sum(axis=1, keepdims=True)
        scale = Z.std(axis=0)
        scale[scale == 0] = 1.0
        Zs = (Z - Z.mean(axis=0)) / scale
        if method == 'kmeans':
            from sklearn.cluster import KMeans
            labels = KMeans(n_clusters=self.n_clusters, n_init=1,
                            random_state=rng.randint(2 ** 31 - 1)).fit_predict(Zs)
        else:  # 'points' (and the non-first runs of 'mixed')
            centers = Zs[rng.choice(n, self.n_clusters, replace=False)]
            labels = ((Zs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        resp = np.zeros((n, self.n_clusters))
        resp[np.arange(n), labels] = 1.0
        return resp

    def _em(self, Z, resp):
        """Run EM from initial responsibilities; returns (params, log_likelihood, n_iter, converged, history)."""
        params = self._m_step(Z, resp)
        resp, loglik = self._e_step(Z, *params)
        history = [loglik]
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            params = self._m_step(Z, resp)
            resp, new_loglik = self._e_step(Z, *params)
            history.append(new_loglik)
            if abs(new_loglik - loglik) / len(Z) < self.tol:
                converged = True
                loglik = new_loglik
                break
            loglik = new_loglik
        return params, loglik, n_iter, converged, history

    def _spurious_reason(self, weights, covs):
        """None for an acceptable solution, otherwise a short description of the violated rule."""
        if weights.min() < self.min_weight:
            return f"mixing proportion {weights.min():.2g} < {self.min_weight:g}"
        sd = np.sqrt(np.diagonal(covs, axis1=1, axis2=2))
        corr = covs / (sd[:, :, None] * sd[:, None, :])
        cond = max(np.linalg.cond(c) for c in corr)
        if not np.isfinite(cond) or cond > self.max_condition:
            return f"correlation condition number {cond:.2g} > {self.max_condition:g}"
        var = np.diagonal(covs, axis1=1, axis2=2)
        ratio = (var.max(axis=0) / var.min(axis=0)).max()
        if ratio > self.max_variance_ratio:
            return f"variance ratio across components {ratio:.2g} > {self.max_variance_ratio:g}"
        return None

    # ------------------------------------------------------------------ API
    def n_parameters(self, n_dims):
        """Free parameters: mixing weights, means and covariance entries."""
        n_cov = n_covariance_parameters(n_dims, self.configuration)
        n_cov_matrices = self.n_clusters if self.covariance_type == 'heteroscedastic' else 1
        return (self.n_clusters - 1) + self.n_clusters * 2 * n_dims + n_cov_matrices * n_cov

    def fit(self, intervals, init_resp=None):
        """
        Fit the mixture to interval data of shape (n_samples, n_dims, 2).

        init_resp : list of (n_samples, n_clusters) arrays, optional
            Extra starting responsibilities, each used for one additional EM run (select() passes the
            posterior of the unrestricted model when fitting the restricted configurations).
        """
        Z = to_midpoint_logrange(intervals)
        n, d = Z.shape
        if n < self.n_clusters:
            raise ValueError(f"Number of samples ({n}) must be >= n_clusters ({self.n_clusters})")
        rng = self.random_state if isinstance(self.random_state, np.random.RandomState) \
            else np.random.RandomState(self.random_state)

        starts = [('kmeans' if self.init == 'mixed' and run == 0 else None) for run in range(self.n_init)]
        starts += list(init_resp or [])
        best, rejected = None, []
        for run, start in enumerate(starts):
            try:
                resp = start if isinstance(start, np.ndarray) else self._initial_resp(Z, rng, start)
                result = self._em(Z, resp)
            except np.linalg.LinAlgError as e:
                warnings.warn(f"EM run {run} failed (singular covariance): {e}")
                continue
            reason = self._spurious_reason(result[0][0], result[0][2])
            if reason is not None:
                logger.info(f"EM run {run} discarded as spurious: {reason}")
                rejected.append(reason)
                continue
            logger.info(f"EM run {run}: log-likelihood = {result[1]:.6f} after {result[2]} iterations")
            if best is None or result[1] > best[1]:
                best = result
        if best is None:
            detail = f" ({len(rejected)} rejected as spurious, e.g. {rejected[0]})" if rejected else ""
            raise RuntimeError(f"No valid EM solution{detail}; try fewer components or more n_init")

        (weights, means, covs), loglik, n_iter, converged, _ = best
        if not converged:
            warnings.warn(f"EM did not converge within max_iter={self.max_iter} iterations")

        self.weights_ = weights
        self.means_ = means.reshape(self.n_clusters, d // 2, 2)
        self.covariances_ = covs
        self.log_likelihood_ = loglik
        self.n_parameters_ = self.n_parameters(d // 2)
        self.bic_ = -2 * loglik + self.n_parameters_ * np.log(n)
        self.aic_ = -2 * loglik + 2 * self.n_parameters_
        self.converged_ = converged
        self.n_iter_ = n_iter
        self.labels_ = self.predict(intervals)
        self.centroids_ = from_midpoint_logrange(means)
        self.train_data = np.asarray(intervals, dtype=np.float64)
        return self

    def _check_fitted(self):
        if getattr(self, 'means_', None) is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")

    def predict_proba(self, intervals):
        """Posterior probability of every component, shape (n_samples, n_clusters)."""
        self._check_fitted()
        Z = to_midpoint_logrange(intervals)
        resp, _ = self._e_step(Z, self.weights_, self.means_.reshape(self.n_clusters, -1), self.covariances_)
        return resp

    def predict(self, intervals):
        return np.argmax(self.predict_proba(intervals), axis=1).astype(np.int32)

    def fit_predict(self, intervals):
        return self.fit(intervals).labels_

    def score_samples(self, intervals):
        """Log-density of every sample in MidPoint/LogRange space."""
        self._check_fitted()
        Z = to_midpoint_logrange(intervals)
        weighted = self._log_gaussian(Z, self.means_.reshape(self.n_clusters, -1), self.covariances_) + np.log(self.weights_)
        return logsumexp(weighted, axis=1)

    def _clone(self, **overrides):
        params = dict(n_clusters=self.n_clusters, configuration=self.configuration,
                      covariance_type=self.covariance_type, n_init=self.n_init, init=self.init,
                      max_iter=self.max_iter, tol=self.tol, reg_covar=self.reg_covar,
                      random_state=self.random_state, distance_func=self.distance_func,
                      min_weight=self.min_weight, max_condition=self.max_condition,
                      max_variance_ratio=self.max_variance_ratio)
        params.update(overrides)
        return self.__class__(**params)

    @classmethod
    def select(cls, intervals, k_range=range(1, 7), configurations=CONFIGURATIONS,
               covariance_types=COVARIANCE_TYPES, **kwargs):
        """
        Fit every combination of k, configuration and covariance type and pick the lowest BIC,
        as model selection is done in Brito, Duarte Silva & Dias (2015).

        As in MAINT.Data, the restricted configurations (2, 3, 4) are also started from the solution
        of the unrestricted configuration 1 with the same k and covariance type, when it is fitted.

        Returns
        -------
        best : fitted IntervalGaussianMixture with the lowest BIC
        table : list of dicts with keys k, configuration, covariance_type, log_likelihood,
            n_parameters, bic, aic, converged; sorted by BIC
        """
        table, best = [], None
        configurations = sorted(configurations)          # configuration 1 first, to seed the others
        for k in k_range:
            for covariance_type in covariance_types:
                seed_resp = []
                for configuration in configurations:
                    model = cls(n_clusters=k, configuration=configuration, covariance_type=covariance_type, **kwargs)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model.fit(intervals, init_resp=seed_resp)
                    except (RuntimeError, ValueError) as e:
                        if 'non-degenerate' in str(e):
                            raise
                        warnings.warn(f"k={k}, configuration={configuration}, {covariance_type}: {e}")
                        continue
                    if configuration == 1 and k > 1:
                        seed_resp = [model.predict_proba(intervals)]
                    table.append(dict(k=k, configuration=configuration, covariance_type=covariance_type,
                                      log_likelihood=model.log_likelihood_, n_parameters=model.n_parameters_,
                                      bic=model.bic_, aic=model.aic_, converged=model.converged_))
                    if best is None or model.bic_ < best.bic_:
                        best = model
        if best is None:
            raise RuntimeError("No model could be fitted")
        table.sort(key=lambda row: row['bic'])
        return best, table

    def compute_metrics_for_k_range(self, intervals, min_clusters=2, max_clusters=10,
                                    metrics=['silhouette', 'calinski_harabasz', 'davies_bouldin', 'bic'],
                                    distance_func=None, is_similarity=False, **kwargs):
        """
        Fit one model per k and compute evaluation indices. Besides the names in
        interClusLib.evaluation.EVALUATION, 'bic' and 'aic' are accepted (lower is better).
        """
        from interClusLib.evaluation import EVALUATION
        own = {'bic', 'aic'}
        for metric in metrics:
            if metric not in EVALUATION and metric not in own:
                raise ValueError(f"Unknown metric: {metric}. Available options: {list(EVALUATION.keys()) + sorted(own)}")
        func = distance_func or self.distance_func
        sim = self.isSim if func is self.distance_func else bool(is_similarity)

        results = {metric: {} for metric in metrics}
        for k in range(min_clusters, max_clusters + 1):
            logger.info(f"Computing metrics for k={k}...")
            try:
                model = self._clone(n_clusters=k).fit(intervals)
            except Exception as e:
                warnings.warn(f"Error fitting model for k={k}: {e}")
                continue
            for metric in metrics:
                try:
                    if metric in own:
                        results[metric][k] = getattr(model, metric + '_')
                    else:
                        results[metric][k] = EVALUATION[metric](
                            data=intervals, labels=model.labels_, centers=model.centroids_,
                            metric=func, is_similarity=sim)
                except Exception as e:
                    warnings.warn(f"Error calculating {metric} for k={k}: {e}")
        return results

    def cluster_and_return(self, data, k):
        """Fit with k components and return (labels, centroids); usable as GapStatistic's cluster_func."""
        model = self._clone(n_clusters=k).fit(data)
        return model.labels_, model.centroids_
