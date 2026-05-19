"""Internal scoring helper used by ``Simulator``.

Owns the imperative "embed the base once, score each target" loop. The
caller-facing config is :class:`doppl.confidence.Confidence`; the math is
in :mod:`doppl.confidence.scoring`. This module is not re-exported and
should not be imported by user code.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from doppl.confidence.scoring import (
    Aggregator,
    aggregate,
    cosine_similarity_matrix,
    top_k,
)
from doppl.embeddings.base import Embedder


class _BaseScorer:
    """Holds embedded base vectors + texts; scores one target at a time.

    Target embeddings are memoised by text so the same question across
    many personas is embedded exactly once per ``Simulator.run`` lifetime.
    """

    __slots__ = (
        "embedder",
        "base_texts",
        "base_vecs",
        "k",
        "aggregator",
        "_target_cache",
    )

    def __init__(
        self,
        embedder: Embedder,
        base: Sequence[str],
        k: int,
        aggregator: Aggregator,
    ) -> None:
        self.embedder = embedder
        self.base_texts: tuple[str, ...] = tuple(base)
        self.k = k
        self.aggregator: Aggregator = aggregator
        if self.base_texts:
            self.base_vecs = embedder.embed(list(self.base_texts))
        else:
            self.base_vecs = np.zeros((0, 0), dtype=np.float32)
        self._target_cache: dict[str, np.ndarray] = {}

    def score(self, target_text: str) -> tuple[float, list[tuple[str, float]]]:
        """Return ``(score, neighbors)`` for one target string.

        Neighbors are ``(base_text, similarity)`` pairs, sorted by similarity
        descending with ties broken by base index ascending.
        """
        if self.base_vecs.shape[0] == 0:
            return 0.0, []

        cached = self._target_cache.get(target_text)
        if cached is None:
            cached = self.embedder.embed([target_text])[0]
            self._target_cache[target_text] = cached
        target_vec = cached

        sims = cosine_similarity_matrix(target_vec[None, :], self.base_vecs)[0]
        idx, top_sims = top_k(sims, self.k)
        score = aggregate(top_sims, self.aggregator)
        neighbors = [
            (self.base_texts[int(i)], float(s)) for i, s in zip(idx, top_sims)
        ]
        return score, neighbors
