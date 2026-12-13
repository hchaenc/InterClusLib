"""
Internal cluster validity measures for interval data.

Every measure takes the intervals, the labels and a distance or similarity (name or callable).
EVALUATION maps measure names (and aliases) to the functions; EVALUATION_MAXIMIZE says whether a
larger value is better.
"""
from .calinski_harabasz import calinski_harabasz_index
from .davies_bouldin import davies_bouldin_index
from .distortion import distortion_score
from .dunn import dunn_index
from .silhouette import silhouette_score, silhouette_samples

EVALUATION = {
    'distortion': distortion_score,              # within-cluster sum of distances (inertia)
    'silhouette': silhouette_score,
    'calinski_harabasz': calinski_harabasz_index,
    'davies_bouldin': davies_bouldin_index,
    'dunn': dunn_index,
    # aliases
    'inertia': distortion_score,
    'ch_index': calinski_harabasz_index,
    'db_index': davies_bouldin_index,
}

# True if a larger value means a better clustering
EVALUATION_MAXIMIZE = {
    'distortion': False,
    'silhouette': True,
    'calinski_harabasz': True,
    'davies_bouldin': False,
    'dunn': True,
    'inertia': False,
    'ch_index': True,
    'db_index': False,
}

__all__ = ['calinski_harabasz_index', 'davies_bouldin_index', 'distortion_score', 'dunn_index', 'silhouette_score',
           'silhouette_samples', 'EVALUATION', 'EVALUATION_MAXIMIZE']

# Old module names, still importable with a DeprecationWarning
from interClusLib._compat import deprecated_modules as _deprecated_modules  # noqa: E402

__getattr__ = _deprecated_modules(__name__, {
    'CalinskiHarabaszIndex': 'interClusLib.evaluation.calinski_harabasz',
    'DavisBouldinIndex': 'interClusLib.evaluation.davies_bouldin',
    'DistortionScore': 'interClusLib.evaluation.distortion',
    'DunnIndex': 'interClusLib.evaluation.dunn',
    'SilhouetteScore': 'interClusLib.evaluation.silhouette',
})
