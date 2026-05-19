"""Unit tests for the pure scoring core in ``doppl.confidence.scoring``."""

from __future__ import annotations

import numpy as np
import pytest

from doppl.confidence.scoring import (
    ConfidenceResult,
    aggregate,
    cosine_similarity_matrix,
    score_against_history,
    top_k,
)

# ---------------------------------------------------------------------------
# cosine_similarity_matrix
# ---------------------------------------------------------------------------


def test_cosine_orthogonal_vectors_have_zero_similarity() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0]], dtype=np.float32)
    out = cosine_similarity_matrix(a, b)
    np.testing.assert_allclose(out, np.array([[1.0], [0.0]]), atol=1e-7)


def test_cosine_identical_vectors_have_similarity_one() -> None:
    a = np.array([[0.3, 0.4, 0.5]], dtype=np.float32)
    out = cosine_similarity_matrix(a, a)
    np.testing.assert_allclose(out, np.array([[1.0]]), atol=1e-7)


def test_cosine_antiparallel_vectors_have_negative_one() -> None:
    a = np.array([[1.0, 0.0]], dtype=np.float32)
    b = np.array([[-1.0, 0.0]], dtype=np.float32)
    out = cosine_similarity_matrix(a, b)
    np.testing.assert_allclose(out, np.array([[-1.0]]), atol=1e-7)


def test_cosine_handles_zero_vector_without_nan() -> None:
    a = np.array([[0.0, 0.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0]], dtype=np.float32)
    out = cosine_similarity_matrix(a, b)
    assert not np.isnan(out).any()
    np.testing.assert_allclose(out, np.array([[0.0]]), atol=1e-12)


def test_cosine_is_scale_invariant() -> None:
    a = np.array([[2.0, 0.0]], dtype=np.float32)
    b = np.array([[5.0, 0.0]], dtype=np.float32)
    out = cosine_similarity_matrix(a, b)
    np.testing.assert_allclose(out, np.array([[1.0]]), atol=1e-7)


def test_cosine_raises_on_dim_mismatch() -> None:
    a = np.zeros((2, 3), dtype=np.float32)
    b = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        cosine_similarity_matrix(a, b)


def test_cosine_raises_on_wrong_ndim() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)  # 1-D
    b = np.array([[1.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        cosine_similarity_matrix(a, b)


# ---------------------------------------------------------------------------
# top_k
# ---------------------------------------------------------------------------


def test_top_k_returns_descending_order() -> None:
    sims = np.array([0.1, 0.9, 0.5], dtype=np.float32)
    idx, vals = top_k(sims, 2)
    np.testing.assert_array_equal(idx, np.array([1, 2]))
    np.testing.assert_allclose(vals, np.array([0.9, 0.5]), atol=1e-7)


def test_top_k_breaks_ties_by_lower_index_first() -> None:
    sims = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    idx, _ = top_k(sims, 2)
    np.testing.assert_array_equal(idx, np.array([0, 1]))


def test_top_k_with_k_larger_than_n_returns_all_sorted() -> None:
    sims = np.array([0.2, 0.7, 0.4], dtype=np.float32)
    idx, vals = top_k(sims, 10)
    assert len(idx) == 3
    assert list(vals) == sorted(vals.tolist(), reverse=True)


def test_top_k_empty_input_returns_empty_arrays() -> None:
    sims = np.array([], dtype=np.float32)
    idx, vals = top_k(sims, 5)
    assert idx.shape == (0,)
    assert vals.shape == (0,)


def test_top_k_k_zero_or_negative_raises() -> None:
    sims = np.array([0.1, 0.2], dtype=np.float32)
    with pytest.raises(ValueError):
        top_k(sims, 0)
    with pytest.raises(ValueError):
        top_k(sims, -1)


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def test_aggregate_topk_mean_returns_arithmetic_mean() -> None:
    arr = np.array([0.2, 0.4, 0.9], dtype=np.float64)
    assert aggregate(arr, "topk_mean") == pytest.approx(0.5)


def test_aggregate_max_returns_maximum() -> None:
    arr = np.array([0.2, 0.4, 0.9], dtype=np.float64)
    assert aggregate(arr, "max") == pytest.approx(0.9)


def test_aggregate_empty_returns_zero_for_both_methods() -> None:
    empty = np.array([], dtype=np.float64)
    assert aggregate(empty, "topk_mean") == 0.0
    assert aggregate(empty, "max") == 0.0


def test_aggregate_returns_python_float_not_numpy_scalar() -> None:
    arr = np.array([0.5, 0.5], dtype=np.float64)
    assert type(aggregate(arr, "topk_mean")) is float
    assert type(aggregate(arr, "max")) is float


# ---------------------------------------------------------------------------
# score_against_history
# ---------------------------------------------------------------------------


def test_score_returns_one_when_target_equals_one_history_item() -> None:
    target = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    hist = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    result = score_against_history(target, hist, ["q1"], ["text1"], k=1, method="topk_mean")
    assert isinstance(result, ConfidenceResult)
    assert result.score == pytest.approx(1.0, abs=1e-6)
    assert len(result.neighbors) == 1
    assert result.neighbors[0].question_id == "q1"


def test_score_empty_history_returns_zero_and_no_neighbors() -> None:
    target = np.array([1.0, 0.0], dtype=np.float32)
    hist = np.zeros((0, 2), dtype=np.float32)
    result = score_against_history(target, hist, [], [], k=5, method="topk_mean")
    assert result.score == 0.0
    assert result.neighbors == ()


def test_score_topk_mean_averages_only_top_k() -> None:
    # 4 history vectors aligned with the target axis but scaled to produce
    # specific cosine sims with the target [1,0].
    target = np.array([1.0, 0.0], dtype=np.float32)
    # cosines: 1.0, 0.9, 0.1, 0.0
    hist = np.array(
        [
            [1.0, 0.0],
            [0.9, np.sqrt(1 - 0.81)],
            [0.1, np.sqrt(1 - 0.01)],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    result = score_against_history(
        target,
        hist,
        ["a", "b", "c", "d"],
        ["ta", "tb", "tc", "td"],
        k=2,
        method="topk_mean",
    )
    assert result.score == pytest.approx(0.95, abs=1e-5)


def test_score_max_picks_the_maximum() -> None:
    target = np.array([1.0, 0.0], dtype=np.float32)
    hist = np.array(
        [
            [0.5, np.sqrt(1 - 0.25)],  # cos = 0.5
            [1.0, 0.0],  # cos = 1.0
            [0.2, np.sqrt(1 - 0.04)],  # cos = 0.2
        ],
        dtype=np.float32,
    )
    result = score_against_history(
        target, hist, ["a", "b", "c"], ["t", "t", "t"], k=2, method="max"
    )
    assert result.score == pytest.approx(1.0, abs=1e-6)


def test_score_neighbor_order_is_similarity_desc_then_id_asc() -> None:
    target = np.array([1.0, 0.0], dtype=np.float32)
    # Two history items both identical to target → tied sim 1.0.
    hist = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    result = score_against_history(
        target, hist, ["q_b", "q_a"], ["text_b", "text_a"], k=2, method="topk_mean"
    )
    assert [n.question_id for n in result.neighbors] == ["q_a", "q_b"]


def test_score_raises_on_history_id_length_mismatch() -> None:
    target = np.array([1.0, 0.0], dtype=np.float32)
    hist = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        score_against_history(target, hist, ["only_one"], ["t1", "t2"], k=1, method="max")


def test_score_raises_on_history_text_length_mismatch() -> None:
    target = np.array([1.0, 0.0], dtype=np.float32)
    hist = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        score_against_history(target, hist, ["a", "b"], ["only_one"], k=1, method="max")


def test_score_raises_on_target_dim_mismatch_with_history() -> None:
    target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    hist = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        score_against_history(target, hist, ["a", "b"], ["ta", "tb"], k=1, method="max")


def test_score_accepts_target_as_1d_or_2d_with_single_row() -> None:
    target_1d = np.array([1.0, 0.5], dtype=np.float32)
    target_2d = target_1d.reshape(1, 2)
    hist = np.array([[0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    ids = ["a", "b"]
    texts = ["ta", "tb"]
    r1 = score_against_history(target_1d, hist, ids, texts, k=2, method="topk_mean")
    r2 = score_against_history(target_2d, hist, ids, texts, k=2, method="topk_mean")
    assert r1.score == pytest.approx(r2.score, abs=1e-7)
    assert [n.question_id for n in r1.neighbors] == [n.question_id for n in r2.neighbors]
