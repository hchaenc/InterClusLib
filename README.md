# InterClusLib

InterClusLib is a Python library for clustering and visualizing interval-valued data. It provides clustering algorithms, preprocessing tools, distance and similarity measures for intervals, evaluation indices, methods for choosing the number of clusters, and plots.

## Features

- Clustering algorithms for interval data: K-Means (with exact centers for Euclidean, Hausdorff and Manhattan distances), K-Medoids, Fuzzy C-Means (with optional adaptive weights), Gaussian model-based clustering, spectral clustering, self-organizing maps and agglomerative hierarchical clustering
- Preprocessing: a data check report (missing, infinite, inverted and degenerate intervals, duplicates, outliers, column problems), handling of inverted intervals (lower > upper), missing-value imputation, normalization
- Interval distances (Hausdorff, Euclidean, Manhattan, Chebyshev, cosine) and similarities (Jaccard, Dice, bidirectional, Hedjazi)
- Evaluation indices: distortion, silhouette, Calinski-Harabasz, Davies-Bouldin, Dunn
- Choosing the number of clusters: Elbow method, L method, Gap statistic
- Dimension reduction: interval PCA (centers and vertices methods, checked against R's RSDA), classical MDS, metric MDS and t-SNE of interval distances
- Visualization: 2D/3D interval plots, midpoint-width plots, parallel coordinates, radar charts, fuzzy membership plots, silhouette plots, interval PCA rectangles, MDS / t-SNE maps, SOM U-matrix and prototypes, dendrograms, heat maps

## Installation

Install the development version from source:

```bash
git clone https://github.com/hchaenc/InterClusLib.git
cd InterClusLib
pip install -e .            # add [excel] for Excel files, [test] for pytest
```

The package is not yet published on PyPI.

### Dependencies

Installed automatically by `pip install`:

- NumPy
- pandas
- SciPy
- scikit-learn (1.2 or later)
- matplotlib
- openpyxl, only for `IntervalData.from_excel` / `save_to_excel` (`pip install -e ".[excel]"`)

The test suite is run with Python 3.12, NumPy 1.26, pandas 2.2, SciPy 1.13, scikit-learn 1.4 and matplotlib 3.10. The minimum versions in `pyproject.toml` are the oldest releases that have the functions the library uses; they have not been tested.

## Data format

All algorithms work on a NumPy array of shape `(n_samples, n_dims, 2)`, where the last axis is `[lower, upper]`.

`IntervalData` wraps a pandas DataFrame whose interval columns are named `<feature>_lower` and `<feature>_upper` (case-insensitive). Other columns are kept but ignored. `get_intervals()` returns the array.

```python
from interClusLib import IntervalData
from interClusLib.datasets import load_china_temp, make_interval_blobs

# data = IntervalData.from_csv("my_data.csv", index_col=0)  # your own data
data = load_china_temp()                                     # an example data set: features T1 ... T4
data.summary()
X = data.get_intervals()                                     # shape (899, 4, 2)

# Synthetic data for experiments
blobs = make_interval_blobs(n_samples=300, n_clusters=3, n_dims=4, random_state=0)
```

Only complete pairs count as features: a `<feature>_lower` column without its `<feature>_upper` partner is ignored (`check_interval_data` reports it).

## Quick Start

Run from the repository root:

```python
from interClusLib.datasets import load_china_modified
from interClusLib.preprocessing import InvertedIntervalHandler, MissingValueImputer, MinMaxNormalizer
from interClusLib.clustering import IntervalKMeans
from interClusLib.model_selection import LMethod
from interClusLib.visualization import IntervalParallelCoordinates

# Load the example data (it contains inverted intervals and missing values on purpose)
raw = load_china_modified()     # 135 rows with missing values and inverted intervals

# Preprocessing
data = InvertedIntervalHandler().fix_inverted_intervals(raw, action="swap")
data = MissingValueImputer().fix_missing_values(data, action="fill_mean")
data = MinMaxNormalizer().fit_transform(data)
X = data.get_intervals()

# Clustering
kmeans = IntervalKMeans(n_clusters=3, distance_func="euclidean", random_state=43)
kmeans.fit(X)
print(kmeans.labels_[:10])
print(kmeans.centroids_.shape)   # (3, 4, 2)

# Plot the clusters
fig, ax = IntervalParallelCoordinates.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_)

# Evaluation indices for k = 2..10
metric_results = kmeans.compute_metrics_for_k_range(
    X, min_clusters=2, max_clusters=10,
    metrics=["distortion", "silhouette", "davies_bouldin", "calinski_harabasz", "dunn"],
)

# Choose the number of clusters
l_method = LMethod(min_clusters=2, max_clusters=10)
optimal_k = l_method.evaluate(metric_results["distortion"])
print(f"L method optimal k: {optimal_k}")
```

## Detailed Features

### Clustering algorithms (`clustering` module)

Every algorithm takes `distance_func`, which is either the name of a built-in distance or similarity (see [Distances and similarities](#distances-and-similarities-metric-module)) or a callable. For a callable that returns a similarity, pass `is_similarity=True`.

#### Interval K-Means

```python
from interClusLib.clustering import IntervalKMeans

kmeans = IntervalKMeans(n_clusters=4, max_iter=300, distance_func="hausdorff", random_state=42)
kmeans.fit(X)

print(kmeans.labels_)
centers = kmeans.centroids_          # shape (n_clusters, n_dims, 2)
new_labels = kmeans.predict(X[:5])
```

`center` controls how a cluster center is computed: `"mean"` (mean lower and upper bound), `"median"`, or `"auto"` (default), which uses the median for `"hausdorff"` and `"manhattan"` and the mean otherwise. See [Cluster centers](#cluster-centers) below.

#### Interval K-Medoids

```python
from interClusLib.clustering import IntervalKMedoids

kmed = IntervalKMedoids(n_clusters=4, distance_func="jaccard", method="pam", n_init=3, random_state=0)
kmed.fit(X)

print(kmed.labels_)
print(kmed.medoid_indices_)          # the samples that represent the clusters
centers = kmed.centroids_            # the medoid intervals, shape (n_clusters, n_dims, 2)
print(kmed.inertia_)                 # sum of distances to the medoids (the minimized objective)
```

Each cluster is represented by one of its own samples, so no "average interval" is needed and the method is exact for every distance and similarity. `method="pam"` (default) uses the PAM swap search; `method="alternate"` is faster but finds worse solutions more often. The full distance matrix is computed once, so memory grows with the square of the number of samples.

#### Interval Fuzzy C-Means

```python
from interClusLib.clustering import IntervalFuzzyCMeans

fcm = IntervalFuzzyCMeans(n_clusters=4, m=2.0, max_iter=300, random_state=0)
fcm.fit(X)

print(fcm.U.shape)                   # membership matrix, shape (n_samples, n_clusters)
print(fcm.get_crisp_assignments()[:10])
centers = fcm.centroids_
```

With `adaptive_weights=True`, each dimension gets a weight that is learned during fitting (de Carvalho, 2007).

#### Gaussian model-based clustering

```python
from interClusLib.clustering import IntervalGaussianMixture

# Fit all combinations of k, covariance configuration and covariance type, keep the lowest BIC
best, table = IntervalGaussianMixture.select(X, k_range=range(1, 7), random_state=0)
print(best.n_clusters, best.configuration, best.covariance_type, best.bic_)
for row in table[:3]:
    print(row)

# Or fit one model
gmm = IntervalGaussianMixture(n_clusters=3, configuration=1, covariance_type="heteroscedastic", random_state=0)
gmm.fit(X)
proba = gmm.predict_proba(X)          # posterior probabilities, shape (n_samples, n_clusters)
```

Each interval is represented by its MidPoint `(l + u) / 2` and LogRange `ln(u − l)`, and these are modelled with a mixture of Gaussians fitted by EM (Brito, Duarte Silva & Dias, 2015; R package MAINT.Data). The covariance configurations are those used in MAINT.Data:

| `configuration` | Allowed correlations | Free parameters per matrix (p variables) |
|---|---|---|
| 1 | All MidPoints and LogRanges | p(2p + 1) |
| 2 | Only between the MidPoint and the LogRange of the same variable | 3p |
| 3 | MidPoints among themselves and LogRanges among themselves, no MidPoint–LogRange | p(p + 1) |
| 4 | None (diagonal) | 2p |

`covariance_type="heteroscedastic"` gives each component its own matrix, `"homoscedastic"` one shared matrix. BIC is `−2 log L + (number of parameters) · log n`; lower is better. The model requires every interval to have a positive width (ln 0 is undefined); degenerate intervals raise a `ValueError`.

Like MAINT.Data, EM runs that end in a spurious solution are discarded: a mixing proportion below `min_weight` (1e-3), a component correlation matrix with condition number above `max_condition` (1e6), or a ratio of component variances above `max_variance_ratio` (1e6). BIC can still prefer an extra component that holds only a few samples when it fits them well, so check the cluster sizes of the selected model (`np.bincount(best.labels_)`).

EM is started `n_init` times (default 10): the first run from a K-Means partition and the others from k randomly chosen samples as centers (`init="mixed"`), all on standardized MidPoint/LogRange features. In `select()`, the restricted configurations are also started from the unrestricted solution, as MAINT.Data does. These starting rules and `reg_covar` (added to the covariance diagonals) are this library's own choices.

**Checked against MAINT.Data 2.8.0** on its ChinaTemp data (the same 899 observations as `load_china_temp()`), for k = 1–5, all four configurations, homoscedastic and heteroscedastic (40 models):

- With MAINT.Data's fitted parameters, this implementation gives the same log-likelihood (difference < 1e-10) and BIC, the covariance matrices have zeros exactly where the configuration requires, and one M-step from MAINT.Data's posterior probabilities reproduces its parameters (relative difference < 1e-14).
- Fitted from scratch, both select the same model (heteroscedastic, configuration 1, k = 5). EM is a local method, so the optima found differ per model: with three different random seeds this implementation reached a higher log-likelihood than MAINT.Data for 21–23 of the 40 models and a lower one for 0–2 (by at most 10).

#### Spectral clustering

```python
from interClusLib.clustering import IntervalSpectralClustering

spec = IntervalSpectralClustering(n_clusters=3, distance_func="hedjazi", random_state=0)
spec.fit(X)
print(spec.labels_)
```

The affinity matrix is the similarity itself for a similarity measure, or a Gaussian kernel of the distance for a distance measure, with the local scaling of Zelnik-Manor & Perona (2004) by default (`n_neighbors=7`) or a global kernel `exp(−gamma·d²)` if `gamma` is given. The clustering itself is scikit-learn's `SpectralClustering` with a precomputed affinity. Spectral clustering can find non-convex clusters (for example nested rings) that K-Means, K-Medoids and the Gaussian mixture cannot. It has no centers and no `predict`; `centroids_` holds the mean bounds of each cluster for use with the evaluation indices and plots. With Jaccard or Dice, intervals that do not overlap get affinity 0, which can disconnect the graph; Hedjazi or a distance avoids this. Spectral clustering of interval-valued symbolic data is studied by Pełka & Dudek (2015) and Pełka (2016); the evidence there is limited and mixed (Pełka 2016 found ensemble clustering more stable).

#### Self-organizing map

```python
from interClusLib.clustering import IntervalSOM

som = IntervalSOM(grid=(6, 8), distance_func="hausdorff", topology="hexagonal", random_state=0).fit(X)
som.labels_                 # node of each sample (row-major index into the grid)
som.centroids_              # node prototypes, shape (48, n_dims, 2)
som.hits_                   # samples per node
som.quantization_error_, som.topographic_error_
som.u_matrix()              # mean distance of each prototype to its neighbors
```

The batch SOM of de Carvalho, Bertrand & Simões (2016), without their adaptive variable weights. It minimizes Σᵢ Σₛ K_T(δ(f(xᵢ), s)) d(xᵢ, wₛ), where f(xᵢ) is the sample's node, δ the distance between two nodes on the grid and K_T(δ) = exp(−δ²/2T²) the neighborhood kernel. The temperature T decreases from `T_max` to `T_min`. As T approaches 0, the method becomes K-Means with an exact center. The prototype update is exact for three distances:

| `distance_func` | d in the objective | Prototype |
|---|---|---|
| `euclidean` | squared Euclidean distance of the bounds | kernel-weighted mean bounds |
| `manhattan` | L1 distance of the bounds | kernel-weighted median bounds |
| `hausdorff` | Hausdorff distance (L1 on midpoint, half-width) | kernel-weighted median midpoint ± median half-width |

Any other distance, any similarity or a callable uses the dissimilarity SOM (Kohonen & Somervuo 1998; El Golli, Conan-Guez & Rossi 2004). There every prototype is a training sample, which needs the full n × n distance matrix. `method="medoid"` forces this for any distance.

Two choices are this library's own:

- **Normalized kernel.** Each row of the kernel matrix is scaled to sum to 1 (`normalize_kernel=True`). With the unscaled kernel, border and corner nodes win the assignment for many samples. In our tests with median and medoid prototypes on uniformly spread data, up to 60 of the 64 nodes of an 8 × 8 map stayed empty.
- **Defaults.** The other defaults are `T_max` = half of the largest grid distance, `T_min=0.3`, 30 temperature steps and a PCA initialization.

What the tests check:

- At a fixed temperature, the objective never increases. This holds for every distance and for the medoid version.
- As T → 0, the fixed points are those of K-Means with the same distance.
- On intervals generated from a two-dimensional latent variable, the node positions explain over 97% of the variance of the latent values for the three batch distances, and over 90% for Hedjazi.

Similarities that saturate give a much weaker order. With `jaccard`, every pair of non-overlapping intervals is at distance 1; in the same test the node positions explained about 55%.

SOM nodes are not clusters: a map usually has many more nodes than the data has groups. Groups show up as regions of the U-matrix, separated by borders with large values (see the plots below).

#### Interval agglomerative clustering

```python
from interClusLib.clustering import IntervalAgglomerativeClustering

agg = IntervalAgglomerativeClustering(n_clusters=4, linkage="average", distance_func="jaccard")
agg.fit(X)

print(agg.labels_)
```

`linkage` is one of `"single"`, `"complete"`, `"average"` and `"ward"`. Ward linkage is only meaningful with `distance_func="euclidean"`; with other measures a warning is issued.

#### Cluster centers

Whether an algorithm's center update is exact depends on the measure:

| Algorithm | Exact for | Center | Minimized objective |
|---|---|---|---|
| K-Means, `center="mean"` | `euclidean` | mean lower and upper bound | sum of squared distances |
| K-Means, `center="median"` | `hausdorff` | median midpoint and median half-width | sum of distances |
| K-Means, `center="median"` | `manhattan` | median lower and median upper bound | sum of distances |
| K-Medoids | every distance and similarity | a sample of the cluster | sum of distances |
| Fuzzy C-Means | `euclidean` | membership-weighted mean bounds | weighted sum of squared distances |
| Gaussian mixture | (no distance) | component mean of MidPoint / LogRange | likelihood |
| Spectral clustering | (no centers) | mean bounds, descriptive only | — |
| SOM | `euclidean` / `manhattan`, `hausdorff` / others | kernel-weighted mean / weighted median / a sample | kernel-weighted sum of (squared) distances |

With `center="auto"`, K-Means picks the exact center for `euclidean`, `hausdorff` and `manhattan`. In every other combination (K-Means or Fuzzy C-Means with a similarity, for example) the mean center is an approximation: the assignment step uses the chosen measure, but the center does not optimize it, and the objective can increase between iterations. Use K-Medoids when an exact method is needed with a similarity. Agglomerative clustering does not use centers to build the tree (its `centroids_` are only used by `predict`).

K-Means' `inertia_` is always the sum of squared distances; `objective_` is the criterion that was minimized (and used to choose the best of the `n_init` runs).

### Preprocessing tools (`preprocessing` module)

All preprocessing tools take and return an `IntervalData` object.

#### Data check

Before cleaning anything, `check_interval_data` (or `IntervalData.check`) lists every problem it finds. It only reports; the data are not changed.

```python
from interClusLib.preprocessing import check_interval_data

report = check_interval_data(raw, metric="jaccard")    # metric is optional
report.print()
report.ok                    # False if there is any error
report.get("inverted")       # the findings of one check, with the row labels
report.to_frame()            # all findings as a DataFrame
```

| Severity | Checks |
|---|---|
| error: fix before clustering | no `_lower`/`_upper` column pairs, a bound column without its partner, non-numeric bounds, missing bounds, infinite bounds, inverted intervals |
| warning: may distort the results | degenerate intervals (lower = upper), constant features, duplicate rows, rows with no usable bound, duplicate row labels, isolated outliers in midpoint or width, feature scales differing by more than 10×, overlap similarities that are 0 for most nearby samples |
| info | intervals inverted only within the tolerance, columns that look like bounds under another name (e.g. `LB_T1`/`UB_T1`), other ignored columns |

The checks are chosen to avoid false alarms in clustered data:

- **Outliers.** A midpoint or width is reported only if its modified z-score (Iglewicz & Hoaglin, 1993) is above 3.5 *and* it is isolated: more than one robust standard deviation away from all other values. With the z-score alone, whole clusters were flagged in 30 of 50 generated clustered data sets. With the isolation condition, 1 of 50 was flagged, and a planted 10-fold width and a shifted interval were found in all 50.
- **Saturation.** For overlap similarities, the check only looks at each sample's 10 nearest neighbors. In clustered data most pairs from different clusters do not overlap, which is harmless; the problem is when even nearby samples do not overlap.

#### Inverted intervals

```python
from interClusLib.preprocessing import InvertedIntervalHandler

handler = InvertedIntervalHandler()

results = handler.check_intervals(raw)
print(f"Found {results['total_inverted']} inverted intervals")

# action: 'swap', 'remove' (drop the row), 'set_nan' or 'ignore'
fixed = handler.fix_inverted_intervals(raw, action="swap")

# Or check, report and fix in one call
fixed = InvertedIntervalHandler.validate_and_fix(raw, action="swap", show_report=True)
```

An interval with lower > upper by no more than `tolerance` (default 1e-10) is treated as rounding noise. It is not counted as inverted, but every action except `ignore` sets both of its bounds to their mean, so no inverted interval is left behind. Rows with a missing or infinite bound are skipped. `remove` keeps the original index labels of the remaining rows.

#### Missing values

```python
from interClusLib.preprocessing import MissingValueImputer

imputer = MissingValueImputer()

results = imputer.check_missing_values(fixed)
print(f"Found {results['total_missing']} missing intervals")

imputed = imputer.fix_missing_values(fixed, action="fill_mean")

# Or check, report and fix in one call
imputed = MissingValueImputer.validate_and_fix(fixed, action="fill_mean", show_report=True)
```

Available actions:

| Action | What it does |
|---|---|
| `drop_rows` | Drop rows with a missing bound (default); the remaining rows keep their original index labels |
| `fill_mean`, `fill_median`, `fill_mode` | Use the mean / median / mode of the midpoints and widths of the complete intervals of the same feature. A missing interval gets `midpoint ± width/2`; a missing single bound gets the other bound ∓ width. The result is never inverted. The mode needs repeated values: for continuous data, where no value repeats, `fill_mode` warns and uses the median. |
| `fill_forward`, `fill_backward` | Forward / backward fill each bound column (meaningful only when the row order means something, e.g. time). A warning reports missing values left in the first / last rows |
| `fill_custom` | Fill with `fill_value` |
| `ignore` | Keep the missing values |

The column-wise actions (`fill_forward`, `fill_backward`, `fill_custom`) can create inverted intervals; a warning is issued when they do.

Infinite bounds (±inf) count as missing: they are reported by `check_missing_values` and replaced or dropped by every action except `ignore`. With `inplace=True`, both handlers modify and return the object passed in.

#### Normalization

```python
from interClusLib.preprocessing import MinMaxNormalizer, ZScoreNormalizer

data_minmax = MinMaxNormalizer(feature_range=(0, 1)).fit_transform(imputed)

z_score = ZScoreNormalizer()
data_z = z_score.fit_transform(imputed)
original = z_score.inverse_transform(data_z)
```

| Normalizer | Transform per feature | Keeps overlap-based similarities |
|---|---|---|
| `MinMaxNormalizer` | Both bounds scaled with the min and max over all bounds | Yes |
| `ZScoreNormalizer` | Both bounds mapped to `(x − mean) / std`, with mean and std of the midpoints | Yes |
| `RobustQuantileNormalizer` | Quantile-based scaling | See its docstring |
| `MidpointWidthNormalizer` | Midpoints and widths min-max scaled separately | No |

Normalizers compute their parameters on the bounds that are present, keep missing bounds missing, and refuse infinite or non-numeric bounds (impute them first). `transform` and `inverse_transform` raise an error for an interval feature that was not seen during `fit`, instead of leaving it unscaled.

`MinMaxNormalizer` and `ZScoreNormalizer` apply the same affine map to both bounds, so Jaccard, Dice, bidirectional and Hedjazi similarities are exactly the same before and after normalization. `MidpointWidthNormalizer` changes how much intervals overlap; avoid it when clustering with a similarity.

### Distances and similarities (`metric` module)

Distances (`DISTANCE_FUNCTIONS`): `"hausdorff"`, `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`.
Similarities in [0, 1] (`SIMILARITY_FUNCTIONS`): `"jaccard"`, `"dice"`, `"bidirectional_min"`, `"bidirectional_prod"`, `"hedjazi"`.

Each function accepts one interval `[lower, upper]`, one sample of shape `(n_dims, 2)`, or a batch of shape `(n_samples, n_dims, 2)` for each argument. It returns a scalar for two samples, a vector if one argument is a batch, and a matrix if both are.

```python
from interClusLib.metric import DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS
from interClusLib.metric import pairwise_distance, pairwise_similarity, cross_distance

hausdorff = DISTANCE_FUNCTIONS["hausdorff"]
jaccard = SIMILARITY_FUNCTIONS["jaccard"]

d = hausdorff(X[0], X[1])                 # scalar
s = jaccard(X[0], X)                      # vector, one value per sample

D = pairwise_distance(X, metric="euclidean")         # (n_samples, n_samples)
S = pairwise_similarity(X, metric="hedjazi")         # (n_samples, n_samples)
C = cross_distance(X, kmeans.centroids_, metric="hausdorff")   # (n_samples, n_clusters)
```

Similarities are computed per dimension and averaged over dimensions. Two identical degenerate intervals (points) have similarity 1.

### Evaluation indices (`evaluation` module)

```python
from interClusLib.evaluation import silhouette_score, davies_bouldin_index, EVALUATION

sil = silhouette_score(X, kmeans.labels_, metric="euclidean")
from interClusLib.evaluation import silhouette_samples
s_i = silhouette_samples(X, kmeans.labels_, metric="euclidean")   # one value per sample
db = davies_bouldin_index(X, kmeans.labels_, kmeans.centroids_, metric="euclidean")

# The same functions by name
ch = EVALUATION["calinski_harabasz"](data=X, labels=kmeans.labels_, centers=kmeans.centroids_, metric="euclidean")
```

`metric` accepts the same names as `distance_func`, or a callable together with `is_similarity`. Similarities are converted to distances as `1 − similarity`.

`silhouette_samples` gives the same values as scikit-learn's `silhouette_samples(D, labels, metric="precomputed")` on the library's distance matrix D, for every built-in distance and similarity (a sample alone in its cluster gets 0).

### Dimension reduction (`decomposition` module)

```python
from interClusLib.decomposition import IntervalPCA, distance_embedding

# Interval PCA: every sample becomes a rectangle on the principal plane
pca = IntervalPCA(n_components=2, method="vertices").fit(X)
rect = pca.transform(X)             # (n_samples, 2, 2): [lower, upper] on each component
pts = pca.transform_centers(X)      # projected midpoints
pca.explained_variance_ratio_, pca.correlations_

# 2-D map from any interval distance or similarity
coords, info = distance_embedding(X, metric="hausdorff", method="smacof")
info["stress1"], info["trustworthiness"]
```

**Interval PCA** (Cazes, Chouakria, Diday & Schektman, 1997). The principal axes are computed in one of two ways:

- `method="centers"`: from the midpoints.
- `method="vertices"`: from all 2^p vertices of the hyperrectangles. The vertices are never enumerated. Their covariance is the midpoint covariance plus the diagonal of the mean squared half-widths, so large p is no problem.

Each rectangle is then projected with interval arithmetic; the result is exactly the range of the projections of its vertices. These projected rectangles overstate a sample's spread along each axis, which is a known limitation of both methods.

`scale=True` (default) analyzes the correlation matrix. `vertex_weighting` decides how much each sample counts when some of its intervals are degenerate (lower = upper):

- `"vertex"` (default): every distinct vertex has the same weight, so such a sample counts less, as in R's RSDA.
- `"object"`: every sample has the same weight.

**Checked against RSDA 3.2.5** (`sym.pca` with `"centers"` and `"tops"`) on its `oils` and `facedata` data and on two aggregated data sets, one of them with 16 degenerate bounds. The projected rectangles agree to within 5e-14. On `facedata`, RSDA's own `"centers"` method stops with an error, so this one case has no reference.

**Distance embeddings** use the full n × n distance matrix of any library measure:

- `"classical"` (Torgerson MDS): deterministic. For the Euclidean distance it equals PCA of the flattened bounds. `info["negative_share"]` > 0 shows that the distance is not Euclidean.
- `"smacof"` (metric MDS, scikit-learn, started from the classical solution): preserves the distances better (lower `stress1`).
- `"tsne"`: preserves neighborhoods (highest `trustworthiness`). Distances between clusters and cluster sizes in a t-SNE plot are not meaningful, so no stress is reported.

In every embedding each sample becomes a point; interval widths only enter through the distances.

### Choosing the number of clusters (`model_selection` module)

```python
from interClusLib.model_selection import ElbowMethod, LMethod, GapStatistic

# Elbow method: point of maximum curvature of the distortion curve
elbow = ElbowMethod(min_clusters=2, max_clusters=10)
optimal_k_elbow = elbow.evaluate(metric_results["distortion"])

# L method
l_method = LMethod(min_clusters=2, max_clusters=10)
optimal_k_l = l_method.evaluate(metric_results["distortion"])

# Gap statistic (Tibshirani et al., 2001). It re-clusters the data and random reference data,
# so it needs the raw data and a clustering function (data, k) -> (labels, centers).
gap = GapStatistic(min_clusters=2, max_clusters=10, n_refs=10, random_state=0)
optimal_k_gap = gap.evaluate(
    eval_data=metric_results["distortion"],   # only its k values are used
    raw_data=X,
    cluster_func=kmeans.cluster_and_return,
)

print(f"Elbow: {optimal_k_elbow}, L method: {optimal_k_l}, Gap statistic: {optimal_k_gap}")
fig = elbow.plot()
```

### Visualization (`visualization` module)

All `visualize` methods are class methods and return the matplotlib figure and axes.

```python
from interClusLib.visualization import Interval2d, Interval3d, IntervalRadarChart, Dendrogram
from interClusLib.visualization import IntervalMidpointWidth, FuzzyMembershipPlot, IntervalSOMPlot
from interClusLib.visualization import SilhouettePlot, IntervalPCAPlot, DistanceEmbeddingPlot, HeatMap

fig, ax = Interval2d.visualize(intervals=X[:, :2], labels=kmeans.labels_, centroids=kmeans.centroids_[:, :2])
fig, ax = Interval3d.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_)   # first 3 dims
fig, ax = IntervalRadarChart.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_)

# Midpoint against width, one panel per feature: shows whether clusters differ in location or in spread
fig, axes = IntervalMidpointWidth.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_,
                                            feature_names=data.features)

# Memberships of a fitted Fuzzy C-Means model; samples with highest membership < threshold are marked
fig, ax, order = FuzzyMembershipPlot.visualize(fcm, threshold=0.6)

# Self-organizing map: U-matrix (dark = border between groups, numbers = samples per node),
# and every node's prototype as one bar per feature, scaled to the data range
fig, ax = IntervalSOMPlot.u_matrix(som)
fig, ax = IntervalSOMPlot.prototypes(som, feature_names=data.features)

# Silhouette plot (one bar per sample, grouped by cluster); takes the measure from the model
fig, ax, values = SilhouettePlot.visualize(model=kmeans)

# Interval PCA: rectangles on the principal plane, projected centroids, correlation circle
fig, axes, pca = IntervalPCAPlot.visualize(X, kmeans.labels_, centroids=kmeans.centroids_, method="vertices",
                                           feature_names=data.features)

# 2-D map of the clustering's distance matrix: method="classical", "smacof" or "tsne"
fig, ax, coords, info = DistanceEmbeddingPlot.visualize(model=kmeans, method="smacof")

# Dendrogram of a fitted agglomerative model
fig, ax, dendro = Dendrogram.visualize(agg.get_dendrogram_data(), truncate_mode="level", p=4)

# Heat map of a distance matrix; with labels, rows are grouped by cluster and the clusters outlined
fig, ax, order = HeatMap.visualize(pairwise_distance(X[:50], metric="hausdorff"), labels=kmeans.labels_[:50])
```

## Messages and logging

The library does not print progress messages. Problems that do not stop the computation (an empty cluster, an evaluation index that could not be computed for some k, an imputation that created inverted intervals) are reported with `warnings.warn`. Progress messages (iterations, convergence, how many values were filled or swapped) are logged at INFO level through the `logging` module, under the `interClusLib` logger. To see them:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

`summary()`, `info()` and the `print_report()` methods print on purpose.

## Examples

The `examples` directory contains Jupyter notebooks:

- `example_kmeans.ipynb`: preprocessing, Interval K-Means, evaluation indices and choosing k
- `example_fuzzycmeans.ipynb`: Interval Fuzzy C-Means
- `example_hierarchical.ipynb`: agglomerative clustering, dendrograms and plots

Example data sets (`interClusLib.datasets`, installed with the package):

- `load_china_temp()`: quarterly temperature intervals of Chinese weather stations, 899 station-years and 4 features (T1–T4), the ChinaTemp data of the R package MAINT.Data; a `GeoReg` column gives the region
- `load_china_modified()`: a 135-row sample of seasonal temperature intervals with missing values and inverted intervals added to demonstrate preprocessing
- `make_interval_blobs()`, `make_random_data()`: synthetic data with and without clusters

## Project Structure

```
InterClusLib/
├── src/
│   └── interClusLib/            # The package
│       ├── interval_data.py     # IntervalData
│       ├── clustering/          # Clustering algorithms (kmeans.py, kmedoids.py, som.py, ...)
│       ├── metric/              # Distances and similarities
│       ├── evaluation/          # Evaluation indices
│       ├── model_selection/     # Choosing k: elbow, L method, gap statistic
│       ├── preprocessing/       # Data check, inverted intervals, missing values, normalization
│       ├── decomposition/       # Interval PCA, MDS and t-SNE embeddings
│       ├── visualization/       # Plots
│       └── datasets/            # Example data sets and generators
├── tests/                       # Tests, one folder per subpackage
├── examples/                    # Example notebooks
├── pyproject.toml               # Package metadata and dependencies
├── README.md
└── LICENSE
```

The package is in `src/` (the "src layout"), so it can only be imported once it is installed: tests, notebooks and any application in this repository use the installed package, exactly as users do. Install it in editable mode (`pip install -e .`) so that changes to the source take effect without reinstalling.

Module names are lowercase (PEP 8). The old names (`interClusLib.IntervalData`, `interClusLib.clustering.IntervalKMeans`, `interClusLib.cluster_number_analysis`, `MissingValueImputor`, ...) still work but issue a `DeprecationWarning`; import from the subpackages instead, e.g. `from interClusLib.clustering import IntervalKMeans`.

## Running Tests

```bash
pip install -e ".[test]"     # once; the tests import the installed package
pytest
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- Project maintainer: Jiashu CHEN
- Project homepage: [GitHub](https://github.com/hchaenc/InterClusLib)
- Issues: [InterClusLib Issues](https://github.com/hchaenc/InterClusLib/issues)

## References

- Chavent, M., & Lechevallier, Y. (2002). Dynamical clustering of interval data: optimization of an adequacy criterion based on Hausdorff distance. In *Classification, Clustering, and Data Analysis* (pp. 53–60). Springer.
- de Souza, R. M. C. R., & de Carvalho, F. A. T. (2004). Clustering of interval data based on city-block distances. *Pattern Recognition Letters*, 25(3), 353–365.
- Brito, P., & Duarte Silva, A. P. (2012). Modelling interval data with Normal and Skew-Normal distributions. *Journal of Applied Statistics*, 39(1), 3–20.
- Brito, P., Duarte Silva, A. P., & Dias, J. G. (2015). Probabilistic clustering of interval data. *Intelligent Data Analysis*, 19(2), 293–313.
- Duarte Silva, A. P., & Brito, P. (2021). MAINT.Data: Modelling and analysing interval data in R. *The R Journal*, 13(2).
- Zelnik-Manor, L., & Perona, P. (2004). Self-tuning spectral clustering. *Advances in Neural Information Processing Systems*, 17.
- von Luxburg, U. (2007). A tutorial on spectral clustering. *Statistics and Computing*, 17(4), 395–416.
- Pełka, M., & Dudek, A. (2015). Fuzzy spectral clustering for interval-valued data. *Statistics in Transition new series*, 16(3), 301–319.
- de Carvalho, F. A. T., Bertrand, P., & Simões, E. C. (2016). Batch SOM algorithms for interval-valued data with automatic weighting of the variables. *Neurocomputing*, 182.
- Kohonen, T., & Somervuo, P. (1998). Self-organizing maps of symbol strings. *Neurocomputing*, 21, 19–30.
- El Golli, A., Conan-Guez, B., & Rossi, F. (2004). A self-organizing map for dissimilarity data. In *Classification, Clustering, and Data Mining Applications* (IFCS 2004). Springer.
- Pełka, M. (2016). A comparison study for spectral, ensemble and spectral-mean shift clustering approaches for interval-valued symbolic data. In A. Wilhelm & H. Kestler (Eds.), *Analysis of Large and Complex Data*. Springer.
- Cazes, P., Chouakria, A., Diday, E., & Schektman, Y. (1997). Extension de l'analyse en composantes principales à des données de type intervalle. *Revue de Statistique Appliquée*, 45(3), 5–24.
- Torgerson, W. S. (1952). Multidimensional scaling: I. Theory and method. *Psychometrika*, 17(4), 401–419.
- Kruskal, J. B. (1964). Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis. *Psychometrika*, 29(1), 1–27.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- Venna, J., & Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: an experimental study. In *ICANN 2001*. Springer.
- Iglewicz, B., & Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. ASQC Quality Press.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley.

- de Carvalho, F. A. T. (2007). Fuzzy c-means clustering methods for symbolic interval data. *Pattern Recognition Letters*, 28(4), 423–437.
- Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society: Series B*, 63(2), 411–423.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

## Acknowledgements

InterClusLib builds on NumPy, pandas, SciPy, scikit-learn and matplotlib.
