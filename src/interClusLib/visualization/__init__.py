from .interval_2d import Interval2d
from .interval_3d import Interval3d
from .parallel_coordinates import IntervalParallelCoordinates
from .radar_chart import IntervalRadarChart
from .dendrogram_plot import Dendrogram
from .heatmap_plot import HeatMap
from .midpoint_width import IntervalMidpointWidth
from .membership_plot import FuzzyMembershipPlot
from .som_plot import IntervalSOMPlot
from .silhouette_plot import SilhouettePlot
from .pca_plot import IntervalPCAPlot
from .embedding_plot import DistanceEmbeddingPlot
from .base import AbstractIntervalVisualization

__all__ = ['Interval2d', 'Interval3d', 'IntervalParallelCoordinates', 'IntervalRadarChart', 'Dendrogram', 'HeatMap', 'AbstractIntervalVisualization',
           'IntervalMidpointWidth', 'FuzzyMembershipPlot', 'IntervalSOMPlot', 'SilhouettePlot', 'IntervalPCAPlot', 'DistanceEmbeddingPlot']

# Old module names, still importable with a DeprecationWarning
from interClusLib._compat import deprecated_modules as _deprecated_modules  # noqa: E402

__getattr__ = _deprecated_modules(__name__, {
    'AbstractIntervalVisualization': 'interClusLib.visualization.base',
    'Interval2d': 'interClusLib.visualization.interval_2d',
    'Interval3d': 'interClusLib.visualization.interval_3d',
    'IntervalParallelCoordinates': 'interClusLib.visualization.parallel_coordinates',
    'IntervalRadarChart': 'interClusLib.visualization.radar_chart',
    'Dendrogram': 'interClusLib.visualization.dendrogram_plot',
    'HeatMap': 'interClusLib.visualization.heatmap_plot',
    'IntervalMidpointWidth': 'interClusLib.visualization.midpoint_width',
    'FuzzyMembershipPlot': 'interClusLib.visualization.membership_plot',
    'IntervalSOMPlot': 'interClusLib.visualization.som_plot',
    'SilhouettePlot': 'interClusLib.visualization.silhouette_plot',
    'IntervalPCAPlot': 'interClusLib.visualization.pca_plot',
    'DistanceEmbeddingPlot': 'interClusLib.visualization.embedding_plot',
})
