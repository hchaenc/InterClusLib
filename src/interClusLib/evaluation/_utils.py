"""Helpers shared by the evaluation metrics."""
import numpy as np
from interClusLib.metric import resolve_metric  # noqa: F401  (kept for code that imported it from here)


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
