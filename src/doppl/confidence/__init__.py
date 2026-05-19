"""Confidence-scoring package.

Public surface:

* :class:`Confidence` -- the config dataclass handed to ``Simulator``.
* :class:`ConfidenceResult` -- frozen result struct used by lower-level
  helpers (kept for callers who want to use the pure core directly).

Most callers only ever touch :class:`Confidence`. The pure scoring math
lives in :mod:`doppl.confidence.scoring` for power-user access.
"""

from doppl.confidence.config import Confidence
from doppl.confidence.scoring import (
    ConfidenceResult,
    aggregate,
    cosine_similarity_matrix,
    score_against_history,
    top_k,
)

__all__ = [
    "Confidence",
    "ConfidenceResult",
    "aggregate",
    "cosine_similarity_matrix",
    "score_against_history",
    "top_k",
]
