"""Helpers shared by the evaluation metrics."""
import numpy as np
from interClusLib.metric import SIMILARITY_FUNCTIONS, DISTANCE_FUNCTIONS


def resolve_metric(metric, is_similarity=False):
    """
    Turn a metric name or callable into ``(function, is_sim)``.

    Parameters
    ----------
    metric : str or callable
        A name from SIMILARITY_FUNCTIONS / DISTANCE_FUNCTIONS, or a custom function (a, b) -> float.
    is_similarity : bool, default=False
        Only used for a custom callable: True if it returns a similarity (converted to 1 - similarity),
        False if it returns a distance. Ignored for named metrics, whose kind is known.
    """
    if isinstance(metric, str):
        if metric in SIMILARITY_FUNCTIONS:
            return SIMILARITY_FUNCTIONS[metric], True
        if metric in DISTANCE_FUNCTIONS:
            return DISTANCE_FUNCTIONS[metric], False
        valid_metrics = ", ".join(list(SIMILARITY_FUNCTIONS.keys()) + list(DISTANCE_FUNCTIONS.keys()))
        raise ValueError(f"Invalid metric '{metric}'. Available options: {valid_metrics}")
    if not callable(metric):
        raise ValueError(f"metric must be a string or a callable, got {type(metric).__name__}")
    return metric, bool(is_similarity)


def align_centers(labels, centers):
    """
    Return ``(labels, centers)`` with labels relabelled to 0..k-1 and centers reordered to match.

    The library convention is that ``centers[c]`` is the center of label ``c``, so a label that is
    never used (an empty cluster) leaves a gap. Metrics that iterate over ``np.unique(labels)`` would
    otherwise pair the i-th used label with ``centers[i]`` and mix up clusters.

    If the labels cannot index ``centers`` (e.g. 1-based labels) but there is exactly one center per
    used label, the centers are assumed to be in the order of the sorted labels.
    """
    labels = np.asarray(labels)
    centers = np.asarray(centers)
    unique_labels = np.unique(labels)

    if np.issubdtype(unique_labels.dtype, np.integer) and unique_labels.min() >= 0 and unique_labels.max() < len(centers):
        centers = centers[unique_labels]
    elif len(centers) != len(unique_labels):
        raise ValueError(
            f"Cannot match {len(unique_labels)} cluster labels to {len(centers)} centers: "
            "labels must index centers (centers[c] is the center of label c)."
        )

    return np.searchsorted(unique_labels, labels), centers
