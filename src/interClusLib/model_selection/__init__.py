"""
Choosing the number of clusters.

Each method takes the scores of clusterings for a range of k (e.g. from an evaluation measure in
interClusLib.evaluation) and picks a k: ElbowMethod, LMethod, GapStatistic, MaxMinClusterEvaluator.
"""
from .base import ClusterEvaluationMethod
from .elbow import ElbowMethod
from .l_method import LMethod
from .gap_statistic import GapStatistic
from .max_min import MaxMinClusterEvaluator

__all__ = ['ClusterEvaluationMethod', 'ElbowMethod', 'LMethod', 'GapStatistic', 'MaxMinClusterEvaluator']
