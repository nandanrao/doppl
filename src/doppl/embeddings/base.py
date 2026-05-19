"""Embedder protocol for `doppl`.

Implementations map ``list[str]`` to an ``np.ndarray`` of shape
``(n, dim)`` and dtype ``float32``. Determinism for a given
``(model_id, input)`` pair is required so the Simulator's reproducibility
guarantee extends to the per-question confidence score.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Maps text to fixed-size dense vectors.

    Attributes:
        model_id: Stable identifier used as a cache-key component and
            recorded in the manifest. Must not include secrets.
        dim: Embedding dimension. May be ``0`` until the first successful
            ``embed`` call populates it lazily.
    """

    model_id: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float32 array, order preserved."""
        ...
