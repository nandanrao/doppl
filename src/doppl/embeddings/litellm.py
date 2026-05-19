"""Default `Embedder` implementation backed by LiteLLM.

Lazy-imports ``litellm`` at call time, mirroring
``doppl.simulator.providers``. Relies on the LiteLLM disk cache already
configured by ``Simulator.__init__`` via ``configure_litellm_cache`` for
on-disk memoisation — no caching layer is added here.
"""

from __future__ import annotations

import numpy as np


class LiteLLMEmbedder:
    """Embeds text via ``litellm.embedding``.

    The ``api_key`` is never included in ``model_id`` so manifests and
    cache keys remain safe to log.
    """

    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
        batch_size: int = 100,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.batch_size = batch_size
        self.timeout = timeout
        self.dim: int = 0

    @property
    def model_id(self) -> str:
        if self.api_base:
            return f"{self.model}@{self.api_base}"
        return self.model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)

        import litellm

        all_vecs: list[list[float]] = []
        observed_dim: int | None = None
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = litellm.embedding(
                model=self.model,
                input=batch,
                api_base=self.api_base,
                api_key=self.api_key,
                timeout=self.timeout,
            )
            vectors = [item["embedding"] for item in response.data]
            for vec in vectors:
                if observed_dim is None:
                    observed_dim = len(vec)
                elif len(vec) != observed_dim:
                    raise ValueError(
                        f"LiteLLMEmbedder model {self.model!r} returned inconsistent "
                        f"embedding dimensions: expected {observed_dim}, got {len(vec)}"
                    )
                all_vecs.append(vec)

        array = np.asarray(all_vecs, dtype=np.float32)
        self.dim = array.shape[1]
        return array
