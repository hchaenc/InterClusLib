"""
Interval Clustering Algorithms

This package provides various clustering algorithms designed specifically for
interval-valued data. Interval data is structured as arrays with shape (n_samples, n_dims, 2),
where the last dimension represents the lower and upper bounds of each interval.

Available algorithms:
- IntervalKMeans: K-means clustering adapted for interval data
- IntervalFuzzyCMeans: Fuzzy C-means clustering for interval data
- IntervalAgglomerativeClustering: Agglomerative hierarchical clustering for interval data
- IntervalKMedoids: K-medoids (PAM) clustering, exact for any distance or similarity
- IntervalGaussianMixture: Gaussian model-based clustering on MidPoint / LogRange (Brito et al., 2015)
- IntervalSpectralClustering: spectral clustering from an interval similarity or distance
- IntervalSOM: batch self-organizing map (de Carvalho et al., 2016) and dissimilarity SOM
"""

from .IntervalKMeans import IntervalKMeans
from .IntervalFuzzyCMeans import IntervalFuzzyCMeans
from .IntervalAgglomerativeClustering import IntervalAgglomerativeClustering
from .IntervalKMedoids import IntervalKMedoids
from .IntervalGaussianMixture import IntervalGaussianMixture
from .IntervalSpectralClustering import IntervalSpectralClustering
from .IntervalSOM import IntervalSOM
from .AbstractIntervalClustering import AbstractIntervalClustering

__all__ = [
    'IntervalKMeans',
    'IntervalFuzzyCMeans',
    'IntervalAgglomerativeClustering',
    'IntervalKMedoids',
    'IntervalGaussianMixture',
    'IntervalSpectralClustering',
    'IntervalSOM',
    'AbstractIntervalClustering'
]