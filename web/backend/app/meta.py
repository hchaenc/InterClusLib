"""What the library offers, described for the frontend's forms.

Parameter names and defaults are read from the library's signatures, so a new parameter shows up
in the web app without changes here. Only the choices of string parameters are listed by hand,
because the signatures do not carry them.
"""
import inspect

import interClusLib
from interClusLib import clustering, preprocessing, visualization
from interClusLib.clustering.agglomerative import IntervalAgglomerativeClustering
from interClusLib.clustering.gaussian_mixture import CONFIGURATIONS, COVARIANCE_TYPES
from interClusLib.evaluation import EVALUATION_MAXIMIZE
from interClusLib.metric import DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS
from interClusLib.preprocessing.inverted_interval_handler import InversionAction
from interClusLib.preprocessing.missing_value_imputer import MissingValueAction

ALGORITHMS = {
    'IntervalKMeans': clustering.IntervalKMeans,
    'IntervalFuzzyCMeans': clustering.IntervalFuzzyCMeans,
    'IntervalKMedoids': clustering.IntervalKMedoids,
    'IntervalAgglomerativeClustering': clustering.IntervalAgglomerativeClustering,
    'IntervalGaussianMixture': clustering.IntervalGaussianMixture,
    'IntervalSpectralClustering': clustering.IntervalSpectralClustering,
    'IntervalSOM': clustering.IntervalSOM,
}

NORMALIZERS = {
    'MinMaxNormalizer': preprocessing.MinMaxNormalizer,
    'ZScoreNormalizer': preprocessing.ZScoreNormalizer,
    'MidpointWidthNormalizer': preprocessing.MidpointWidthNormalizer,
    'RobustQuantileNormalizer': preprocessing.RobustQuantileNormalizer,
}

METRICS = ['silhouette', 'calinski_harabasz', 'davies_bouldin', 'dunn', 'distortion']

DISTANCES = [d for d in DISTANCE_FUNCTIONS if d != 'euclidean_optimized']
SIMILARITIES = list(SIMILARITY_FUNCTIONS)

CHOICES = {
    ('*', 'orientation'): ['top', 'bottom', 'left', 'right'],
    ('*', 'truncate_mode'): [None, 'lastp', 'level'],
    ('*', 'background'): ['u_matrix', 'hits', None],
    ('*', 'distance_func'): DISTANCES + SIMILARITIES,
    ('IntervalKMeans', 'init'): ['k-means++', 'random'],
    ('IntervalKMeans', 'center'): ['auto', 'mean', 'median'],
    ('IntervalKMedoids', 'method'): ['pam', 'alternate'],
    ('IntervalKMedoids', 'init'): ['k-medoids++', 'random'],
    ('IntervalAgglomerativeClustering', 'linkage'): list(IntervalAgglomerativeClustering._linkage_map),
    ('IntervalGaussianMixture', 'configuration'): list(CONFIGURATIONS),
    ('IntervalGaussianMixture', 'covariance_type'): list(COVARIANCE_TYPES),
    ('IntervalGaussianMixture', 'init'): ['mixed', 'kmeans', 'points', 'random'],
    ('IntervalGaussianMixture', 'distance_func'): DISTANCES,
    ('IntervalSpectralClustering', 'assign_labels'): ['kmeans', 'discretize', 'cluster_qr'],
    ('IntervalSOM', 'method'): ['auto', 'batch', 'medoid'],
    ('IntervalSOM', 'topology'): ['rectangular', 'hexagonal'],
    ('IntervalSOM', 'init'): ['pca', 'random'],
}

# Not shown as form fields: the app sets them itself.
HIDDEN = {'self', 'kwargs', 'is_similarity'}

# Figure name -> the library function that draws it.
FIGURES = {
    'Interval2d': visualization.Interval2d.visualize,
    'IntervalParallelCoordinates': visualization.IntervalParallelCoordinates.visualize,
    'IntervalRadarChart': visualization.IntervalRadarChart.visualize,
    'IntervalMidpointWidth': visualization.IntervalMidpointWidth.visualize,
    'SilhouettePlot': visualization.SilhouettePlot.visualize,
    'IntervalPCAPlot': visualization.IntervalPCAPlot.visualize,
    'HeatMap': visualization.HeatMap.visualize,
    'Dendrogram': visualization.Dendrogram.visualize,
    'FuzzyMembershipPlot': visualization.FuzzyMembershipPlot.visualize,
    'IntervalSOMPlot.u_matrix': visualization.IntervalSOMPlot.u_matrix,
    'IntervalSOMPlot.prototypes': visualization.IntervalSOMPlot.prototypes,
}
# Figures that need a particular fitted model; the others work for every run.
FIGURE_ALGORITHMS = {
    'Dendrogram': ['IntervalAgglomerativeClustering'],
    'FuzzyMembershipPlot': ['IntervalFuzzyCMeans', 'IntervalGaussianMixture'],
    'IntervalSOMPlot.u_matrix': ['IntervalSOM'],
    'IntervalSOMPlot.prototypes': ['IntervalSOM'],
}
# Arguments the server fills in from the run, never taken from the request.
FIGURE_DATA_ARGS = {'intervals', 'centroids', 'labels', 'metric', 'is_similarity', 'distances', 'model',
                    'pca', 'ax', 'feature_names', 'kwargs', 'cls', 'matrix', 'dendrogram_data', 'membership',
                    'som'}


def _kind(default, choices):
    if choices is not None:
        return 'select'
    if isinstance(default, bool):
        return 'bool'
    if isinstance(default, int):
        return 'int'
    if isinstance(default, float):
        return 'float'
    if isinstance(default, (tuple, list)):
        return 'tuple'
    if default is None:
        return 'optional'
    return 'text'


def _json_default(v):
    if v is inspect.Parameter.empty:
        return None
    if isinstance(v, tuple):
        return list(v)
    if hasattr(v, 'value'):  # Enum
        return v.value
    return v


def describe(func, owner='*', skip=()):
    params = []
    for name, p in inspect.signature(func).parameters.items():
        if name in HIDDEN or name in skip or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        choices = CHOICES.get((owner, name), CHOICES.get(('*', name)))
        default = _json_default(p.default)
        params.append({'name': name, 'default': default, 'kind': _kind(default, choices), 'choices': choices})
    return params


def algorithm_params(name):
    return describe(ALGORITHMS[name].__init__, owner=name)


def meta():
    return {
        'library_version': interClusLib.__version__,
        'algorithms': [{'name': n, 'params': algorithm_params(n),
                        'needs_k': 'n_clusters' in inspect.signature(c.__init__).parameters}
                       for n, c in ALGORITHMS.items()],
        'distances': DISTANCES,
        'similarities': SIMILARITIES,
        'normalizers': [{'name': n, 'params': describe(c.__init__)} for n, c in NORMALIZERS.items()],
        'missing_actions': [a.value for a in MissingValueAction],
        'inversion_actions': [a.value for a in InversionAction],
        'metrics': [{'name': m, 'maximize': EVALUATION_MAXIMIZE[m]} for m in METRICS],
        'figures': [{'name': n, 'params': describe(f, skip=FIGURE_DATA_ARGS), 'algorithms': FIGURE_ALGORITHMS.get(n)}
                    for n, f in FIGURES.items()],
    }
