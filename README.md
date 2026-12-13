# InterClusLib

InterClusLib is a Python library for clustering and visualizing interval-valued data. It provides clustering algorithms, preprocessing tools, distance and similarity measures for intervals, evaluation indices, methods for choosing the number of clusters, and plots.

## Features

- Clustering algorithms for interval data: K-Means, Fuzzy C-Means (with optional adaptive weights) and agglomerative hierarchical clustering
- Preprocessing: handling of inverted intervals (lower > upper), missing-value imputation, normalization
- Interval distances (Hausdorff, Euclidean, Manhattan, Chebyshev, cosine) and similarities (Jaccard, Dice, bidirectional, Hedjazi)
- Evaluation indices: distortion, silhouette, Calinski-Harabasz, Davies-Bouldin, Dunn
- Choosing the number of clusters: Elbow method, L method, Gap statistic
- Visualization: 2D/3D interval plots, parallel coordinates, radar charts, dendrograms, heat maps

## Installation

Install the development version from source:

```bash
git clone https://github.com/hchaenc/InterClusLib.git
cd InterClusLib
pip install -e .
```

The package is not yet published on PyPI.

### Dependencies

Installed automatically by `pip install`:

- NumPy
- pandas
- SciPy
- scikit-learn (used by the L method)
- matplotlib
- seaborn (used by `HeatMap`)

The test suite is run with Python 3.12, NumPy 1.26, pandas 2.2, SciPy 1.13, scikit-learn 1.4, matplotlib 3.10 and seaborn 0.13.

## Data format

All algorithms work on a NumPy array of shape `(n_samples, n_dims, 2)`, where the last axis is `[lower, upper]`.

`IntervalData` wraps a pandas DataFrame whose interval columns are named `<feature>_lower` and `<feature>_upper` (case-insensitive). Other columns are kept but ignored. `get_intervals()` returns the array.

```python
from interClusLib.IntervalData import IntervalData

data = IntervalData.from_csv("examples/ChinaModified.csv")   # columns Season_1_lower, Season_1_upper, ...
data.summary()
X = data.get_intervals()                                     # shape (n_samples, 4, 2)

# Synthetic data for experiments
blobs = IntervalData.make_interval_blobs(n_samples=300, n_clusters=3, n_dims=4, random_state=0)
```

## Quick Start

Run from the repository root:

```python
from interClusLib.IntervalData import IntervalData
from interClusLib.preprocessing import InvertedIntervalHandler, MissingValueImputor, MinMaxNormalizer
from interClusLib.clustering import IntervalKMeans
from interClusLib.cluster_number_analysis import LMethod
from interClusLib.visualization import IntervalParallelCoordinates

# Load the example data (it contains inverted intervals and missing values on purpose)
raw = IntervalData.from_csv("examples/ChinaModified.csv")

# Preprocessing
data = InvertedIntervalHandler().fix_inverted_intervals(raw, action="swap")
data = MissingValueImputor().fix_missing_values(data, action="fill_mean")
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

#### Interval agglomerative clustering

```python
from interClusLib.clustering import IntervalAgglomerativeClustering

agg = IntervalAgglomerativeClustering(n_clusters=4, linkage="average", distance_func="jaccard")
agg.fit(X)

print(agg.labels_)
```

`linkage` is one of `"single"`, `"complete"`, `"average"` and `"ward"`. Ward linkage is only meaningful with `distance_func="euclidean"`; with other measures a warning is issued.

#### Cluster centers when using similarities

K-Means and Fuzzy C-Means always compute a cluster center as the (membership-weighted) mean of the lower bounds and the mean of the upper bounds. This mean minimizes the sum of squared Euclidean distances, so it is the exact center update only for `distance_func="euclidean"`. With any other distance (for example Hausdorff or Manhattan) or with a similarity (Jaccard, Dice, bidirectional, Hedjazi), it is an approximation: the assignment step uses the chosen measure, but the center is not the one that optimizes it, and the objective is not guaranteed to decrease at every iteration. Agglomerative clustering does not use centers to build the tree, so it has no such approximation (its `centroids_` are only used by `predict`).

### Preprocessing tools (`preprocessing` module)

All preprocessing tools take and return an `IntervalData` object.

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

#### Missing values

```python
from interClusLib.preprocessing import MissingValueImputor

imputor = MissingValueImputor()

results = imputor.check_missing_values(fixed)
print(f"Found {results['total_missing']} missing intervals")

imputed = imputor.fix_missing_values(fixed, action="fill_mean")

# Or check, report and fix in one call
imputed = MissingValueImputor.validate_and_fix(fixed, action="fill_mean", show_report=True)
```

Available actions:

| Action | What it does |
|---|---|
| `drop_rows` | Drop rows with a missing bound (default) |
| `fill_mean`, `fill_median`, `fill_mode` | Use the mean / median / mode of the midpoints and widths of the complete intervals of the same feature. A missing interval gets `midpoint ± width/2`; a missing single bound gets the other bound ∓ width. The result is never inverted. |
| `fill_forward`, `fill_backward` | Forward / backward fill each bound column |
| `fill_custom` | Fill with `fill_value` |
| `ignore` | Keep the missing values |

The column-wise actions (`fill_forward`, `fill_backward`, `fill_custom`) can create inverted intervals; a warning is issued when they do.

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
db = davies_bouldin_index(X, kmeans.labels_, kmeans.centroids_, metric="euclidean")

# The same functions by name
ch = EVALUATION["calinski_harabasz"](data=X, labels=kmeans.labels_, centers=kmeans.centroids_, metric="euclidean")
```

`metric` accepts the same names as `distance_func`, or a callable together with `is_similarity`. Similarities are converted to distances as `1 − similarity`.

### Choosing the number of clusters (`cluster_number_analysis` module)

```python
from interClusLib.cluster_number_analysis import ElbowMethod, LMethod, GapStatistic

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
from interClusLib.visualization.HeatMap import HeatMap

fig, ax = Interval2d.visualize(intervals=X[:, :2], labels=kmeans.labels_, centroids=kmeans.centroids_[:, :2])
fig, ax = Interval3d.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_)   # first 3 dims
fig, ax = IntervalRadarChart.visualize(intervals=X, labels=kmeans.labels_, centroids=kmeans.centroids_)

# Dendrogram of a fitted agglomerative model
fig, ax, dendro = Dendrogram.visualize(agg.get_dendrogram_data(), truncate_mode="level", p=4)

# Heat map of a distance matrix
HeatMap.draw_heat_map(pairwise_distance(X[:50], metric="hausdorff"))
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

and data sets:

- `ChinaModified.csv`: seasonal temperature intervals for Chinese weather stations, in the `<feature>_lower` / `<feature>_upper` format, with some inverted intervals and missing values added to demonstrate preprocessing
- `ChinaTemp.csv`: the original temperature data, with columns named `LB_T1` / `UB_T1`, ...; rename them to `T1_lower` / `T1_upper`, ... before loading it with `IntervalData`

## Project Structure

```
InterClusLib/
├── examples/                    # Example notebooks and data sets
├── interClusLib/                # Main package
│   ├── clustering/              # Clustering algorithms
│   ├── cluster_number_analysis/ # Elbow method, L method, Gap statistic
│   ├── evaluation/              # Evaluation indices
│   ├── metric/                  # Distances and similarities
│   ├── preprocessing/           # Inverted intervals, missing values, normalization
│   ├── visualization/           # Plots
│   └── IntervalData.py          # Interval data structure
├── tests/                       # Unit tests
├── setup.py                     # Installation script
├── README.md
└── LICENSE
```

## Running Tests

```bash
pip install pytest
pytest
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- Project maintainer: Jiashu CHEN
- Project homepage: [GitHub](https://github.com/hchaenc/InterClusLib)
- Issues: [InterClusLib Issues](https://github.com/hchaenc/InterClusLib/issues)

## References

- de Carvalho, F. A. T. (2007). Fuzzy c-means clustering methods for symbolic interval data. *Pattern Recognition Letters*, 28(4), 423–437.
- Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society: Series B*, 63(2), 411–423.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

## Acknowledgements

InterClusLib builds on NumPy, pandas, SciPy, scikit-learn, matplotlib and seaborn.
