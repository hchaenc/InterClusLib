"""The public API, and the old module paths and names that still work with a DeprecationWarning."""
import importlib
import subprocess
import sys

import pytest

import interClusLib


def test_top_level_api():
    assert isinstance(interClusLib.__version__, str)
    assert interClusLib.IntervalData.__module__ == "interClusLib.interval_data"
    assert interClusLib.clustering.IntervalKMeans.__name__ == "IntervalKMeans"   # subpackage loaded on use
    with pytest.raises(AttributeError):
        interClusLib.no_such_thing


def test_new_paths_do_not_warn():
    code = ("import warnings; warnings.simplefilter('error', DeprecationWarning)\n"
            "import interClusLib\n"
            "for p in ['clustering', 'metric', 'evaluation', 'model_selection', 'preprocessing', 'decomposition',"
            " 'visualization', 'datasets']:\n"
            "    __import__('interClusLib.' + p)\n")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("old, name, new", [
    ("interClusLib.IntervalData", "IntervalData", "interClusLib.interval_data"),
    ("interClusLib.clustering.IntervalKMeans", "IntervalKMeans", "interClusLib.clustering.kmeans"),
    ("interClusLib.clustering.AbstractIntervalClustering", "AbstractIntervalClustering", "interClusLib.clustering.base"),
    ("interClusLib.evaluation.DavisBouldinIndex", "davies_bouldin_index", "interClusLib.evaluation.davies_bouldin"),
    ("interClusLib.evaluation.SilhouetteScore", "silhouette_score", "interClusLib.evaluation.silhouette"),
    ("interClusLib.decomposition.IntervalPCA", "IntervalPCA", "interClusLib.decomposition.pca"),
    ("interClusLib.visualization.HeatMap", "HeatMap", "interClusLib.visualization.heatmap_plot"),
    ("interClusLib.visualization.AbstractIntervalVisualization", "AbstractIntervalVisualization",
     "interClusLib.visualization.base"),
    ("interClusLib.cluster_number_analysis.gap_statistic", "GapStatistic", "interClusLib.model_selection.gap_statistic"),
])
def test_old_module_paths_warn_and_return_the_same_object(old, name, new):
    module = importlib.import_module(old)
    with pytest.warns(DeprecationWarning, match="deprecated"):
        obj = getattr(module, name)
    assert obj is getattr(importlib.import_module(new), name)


def test_importing_an_old_path_does_not_shadow_the_class():
    importlib.import_module("interClusLib.clustering.IntervalKMeans")
    from interClusLib.clustering import IntervalKMeans
    assert isinstance(IntervalKMeans, type)


def test_old_submodule_as_attribute():
    from interClusLib.evaluation import SilhouetteScore
    with pytest.warns(DeprecationWarning):
        assert SilhouetteScore.silhouette_score is interClusLib.evaluation.silhouette_score


def test_old_package_and_class_names():
    code = ("import warnings\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    warnings.simplefilter('always')\n"
            "    from interClusLib.cluster_number_analysis import ElbowMethod\n"
            "from interClusLib.model_selection import ElbowMethod as E\n"
            "assert ElbowMethod is E\n"
            "assert any('model_selection' in str(m.message) for m in w)\n")
    subprocess.run([sys.executable, "-c", code], check=True)
    from interClusLib.preprocessing import MissingValueImputer, MissingValueImputor
    with pytest.warns(DeprecationWarning, match="MissingValueImputer"):
        imputer = MissingValueImputor()
    assert isinstance(imputer, MissingValueImputer)


def test_star_import_from_an_old_path():
    namespace = {}
    with pytest.warns(DeprecationWarning):
        exec("from interClusLib.IntervalData import *", namespace)
    assert namespace["IntervalData"] is interClusLib.IntervalData
