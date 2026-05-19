"""Pure scoring core for confidence estimation.

This module is the functional core of ``doppl.confidence``: deterministic,
side-effect-free numpy math plus a pair of frozen dataclasses. It performs
no IO, never calls an embedder, and never touches the filesystem or network.
The internal ``_BaseScorer`` in :mod:`doppl.confidence.scorer` is the
imperative shell that wires an ``Embedder`` to these helpers.

Invariants:
    * All math runs in ``float64``; returned scalars are plain ``float``.
    * Zero-vector rows in cosine produce 0.0 similarity, never NaN.
    * Neighbor ordering is deterministic: similarity descending, with ties
      broken by ``question_id`` ascending (lexicographic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Aggregator = Literal["topk_mean", "max"]


@dataclass(frozen=True, slots=True)
class Neighbor:
    question_id: str
    question_text: str
    similarity: float


@dataclass(frozen=True, slots=True)
class ConfidenceResult:
    score: float
    neighbors: tuple[Neighbor, ...]


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between rows of ``a`` and rows of ``b``.

    Parameters
    ----------
    a:
        Array of shape ``(n, d)``.
    b:
        Array of shape ``(m, d)``.

    Returns
    -------
    np.ndarray
        Float64 array of shape ``(n, m)``. Zero-norm rows yield 0.0 against
        everything (no NaNs).

    Raises
    ------
    ValueError
        If either input is not 2-D, or trailing dimensions disagree.
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"cosine_similarity_matrix requires 2-D inputs; got a.ndim={a.ndim}, b.ndim={b.ndim}"
        )
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"cosine_similarity_matrix dimension mismatch: a.shape={a.shape}, b.shape={b.shape}"
        )

    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)

    a_norm = np.linalg.norm(a64, axis=1)
    b_norm = np.linalg.norm(b64, axis=1)

    # Avoid divide-by-zero: replace zero norms with 1, then zero out those rows/cols.
    a_safe = np.where(a_norm == 0.0, 1.0, a_norm)
    b_safe = np.where(b_norm == 0.0, 1.0, b_norm)

    a_unit = a64 / a_safe[:, None]
    b_unit = b64 / b_safe[:, None]

    sims = a_unit @ b_unit.T

    # Mask any pair involving a zero-vector row.
    a_zero = (a_norm == 0.0)[:, None]
    b_zero = (b_norm == 0.0)[None, :]
    if a_zero.any() or b_zero.any():
        sims = np.where(a_zero | b_zero, 0.0, sims)

    return sims


def top_k(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(indices, sims)`` for the ``k`` largest entries in ``sims``.

    Ties are broken by lower index first (stable sort). If ``k >= n`` all
    entries are returned in descending order. ``k`` must be ``>= 1``.
    """
    if k < 1:
        raise ValueError(f"top_k requires k >= 1; got k={k}")
    if sims.ndim != 1:
        raise ValueError(f"top_k requires a 1-D similarity vector; got ndim={sims.ndim}")

    n = sims.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    sims64 = sims.astype(np.float64, copy=False)
    order = np.argsort(-sims64, kind="stable")
    take = order[: min(k, n)]
    return take.astype(np.int64, copy=False), sims64[take]


def aggregate(top_sims: np.ndarray, method: Aggregator) -> float:
    """Reduce top-k similarities to a single Python ``float``.

    Empty input returns 0.0 for any supported method.
    """
    if top_sims.size == 0:
        return 0.0
    if method == "topk_mean":
        return float(np.mean(top_sims.astype(np.float64, copy=False)))
    if method == "max":
        return float(np.max(top_sims.astype(np.float64, copy=False)))
    raise ValueError(f"aggregate: unknown method {method!r}")


def score_against_history(
    target_vec: np.ndarray,
    history_vecs: np.ndarray,
    history_ids: list[str],
    history_texts: list[str],
    k: int,
    method: Aggregator,
) -> ConfidenceResult:
    """End-to-end pure scoring against a history of prior question vectors.

    ``target_vec`` may be ``(d,)`` or ``(1, d)``. ``history_vecs`` is ``(n, d)``.
    Returns ``ConfidenceResult(score=0.0, neighbors=())`` for empty history.
    Raises ``ValueError`` on any length or dimensional mismatch.
    """
    n = history_vecs.shape[0] if history_vecs.ndim == 2 else -1

    if len(history_ids) != n:
        raise ValueError(
            f"score_against_history: history_ids length {len(history_ids)} does not match "
            f"history_vecs rows {n}"
        )
    if len(history_texts) != n:
        raise ValueError(
            f"score_against_history: history_texts length {len(history_texts)} does not match "
            f"history_vecs rows {n}"
        )

    if n == 0:
        return ConfidenceResult(score=0.0, neighbors=())

    if target_vec.ndim == 1:
        target_2d = target_vec[None, :]
    elif target_vec.ndim == 2 and target_vec.shape[0] == 1:
        target_2d = target_vec
    else:
        raise ValueError(
            f"score_against_history: target_vec must be shape (d,) or (1, d); got {target_vec.shape}"
        )

    if target_2d.shape[1] != history_vecs.shape[1]:
        raise ValueError(
            f"score_against_history: target dim {target_2d.shape[1]} does not match "
            f"history dim {history_vecs.shape[1]}"
        )

    sim_row = cosine_similarity_matrix(target_2d, history_vecs)[0]
    idx, top_sims = top_k(sim_row, k)
    score = aggregate(top_sims, method)

    # Build neighbors: similarity desc (already from top_k), ties broken by id asc.
    # Apply the secondary id sort only as a tiebreaker within the slice.
    pairs = [
        (float(top_sims[j]), history_ids[int(idx[j])], history_texts[int(idx[j])])
        for j in range(len(idx))
    ]
    # Stable sort by id asc first, then by -sim (stable) so equal sims end up id-asc.
    pairs.sort(key=lambda p: p[1])
    pairs.sort(key=lambda p: -p[0])
    neighbors = tuple(
        Neighbor(question_id=qid, question_text=qt, similarity=s) for s, qid, qt in pairs
    )

    return ConfidenceResult(score=score, neighbors=neighbors)
