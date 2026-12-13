"""Tests for the batch paths added in step 5 (cdist distances, per-dimension similarities, distance_matrix)."""
import numpy as np
import pytest

from interClusLib.metric import DISTANCE_FUNCTIONS, SIMILARITY_FUNCTIONS, distance_matrix

rng = np.random.RandomState(0)
A = np.sort(rng.rand(30, 4, 2), axis=-1)
B = np.sort(rng.rand(20, 4, 2), axis=-1)
ALL = {**DISTANCE_FUNCTIONS, **SIMILARITY_FUNCTIONS}


@pytest.mark.parametrize("name", sorted(ALL))
def test_batch_matches_single_pairs(name):
    f = ALL[name]
    batch = f(A, B)
    assert batch.shape == (30, 20)
    for i, j in [(0, 0), (5, 7), (29, 19)]:
        assert batch[i, j] == pytest.approx(f(A[i], B[j]), abs=1e-12)
    np.testing.assert_allclose(f(A[3], B), batch[3], atol=1e-12)
    np.testing.assert_allclose(f(A, B[4]), batch[:, 4], atol=1e-12)


@pytest.mark.parametrize("name", sorted(ALL))
def test_one_dimensional_intervals(name):
    assert np.ndim(ALL[name]([0.0, 1.0], [0.5, 2.0])) == 0


def test_hausdorff_is_max_of_bound_differences():
    expected = np.abs(A[:, None] - B[None]).max(axis=-1).sum(axis=-1)
    np.testing.assert_allclose(DISTANCE_FUNCTIONS["hausdorff"](A, B), expected, atol=1e-12)


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        DISTANCE_FUNCTIONS["euclidean"](A, B[:, :3])
    with pytest.raises(ValueError):
        SIMILARITY_FUNCTIONS["jaccard"](A, B[:, :3])


def test_distance_matrix_converts_similarity():
    sim = SIMILARITY_FUNCTIONS["jaccard"]
    np.testing.assert_allclose(distance_matrix(sim, A, B, is_similarity=True), 1 - sim(A, B))
    np.testing.assert_allclose(distance_matrix(sim, A), sim(A, A))


def test_distance_matrix_falls_back_for_pair_only_functions():
    def pair_only(a, b):
        if np.ndim(a) != 2 or np.ndim(b) != 2:
            raise TypeError("one pair of samples only")
        return float(np.abs(a - b).sum())

    np.testing.assert_allclose(distance_matrix(pair_only, A, B), DISTANCE_FUNCTIONS["manhattan"](A, B))


def test_distance_matrix_does_not_hide_memory_errors():
    def out_of_memory(a, b):
        raise MemoryError

    with pytest.raises(MemoryError):
        distance_matrix(out_of_memory, A, B)
