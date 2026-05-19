"""Public confidence config.

A single frozen ``Confidence`` dataclass that bundles the three things a
caller actually has to decide:

* ``model`` -- which embedder to use (a model-id string for the default
  ``LiteLLMEmbedder``, or an ``Embedder`` instance for full control).
* ``base`` -- the shared list of question texts to compare new targets
  against. In Twin-2K-500, every persona answered the same wave 1-3
  survey, so the base is a single list, not a per-persona dict.
* ``k`` and ``aggregator`` -- the scoring algo knobs.

The simulator owns the embedding work end-to-end: it embeds ``base`` once
per ``run()``, embeds each unique target question text once (regardless
of persona count), and attaches ``confidence_score`` plus a
``top_k_neighbors`` JSON column to the result DataFrame. Callers don't
touch embedders.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from doppl.confidence.scoring import Aggregator
from doppl.embeddings.base import Embedder


@dataclass(frozen=True, slots=True)
class Confidence:
    """Confidence-scoring config for ``Simulator``.

    Attributes:
        model: Embedder model-id string (e.g. ``"openai/text-embedding-3-small"``)
            or an ``Embedder`` instance. Strings are wrapped in a
            ``LiteLLMEmbedder`` at run-time.
        base: Shared list of question texts -- the "library" each target is
            compared against. Order is preserved and used as the index space
            in ``top_k_neighbors``.
        k: Number of nearest base items kept and (for ``topk_mean``) averaged.
        aggregator: Reduction over the top-k similarities.
        embedder_api_base: Forwarded to ``LiteLLMEmbedder`` when ``model`` is
            a string. Ignored when ``model`` is already an ``Embedder``.
        embedder_api_key: Same -- forwarded for the string-model path only.
    """

    model: str | Embedder
    base: Sequence[str]
    k: int = 5
    aggregator: Aggregator = "topk_mean"
    name: str | None = None
    embedder_api_base: str | None = None
    embedder_api_key: str | None = None

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"Confidence.k must be >= 1, got {self.k}")
        if self.aggregator not in ("topk_mean", "max"):
            raise ValueError(
                f"Confidence.aggregator must be 'topk_mean' or 'max', "
                f"got {self.aggregator!r}"
            )
        if not isinstance(self.model, str) and not isinstance(self.model, Embedder):
            raise ValueError(
                "Confidence.model must be a model-id string or an Embedder; "
                f"got {type(self.model).__name__}"
            )
        for i, item in enumerate(self.base):
            if not isinstance(item, str):
                raise ValueError(
                    f"Confidence.base[{i}] must be str; got {type(item).__name__}"
                )

    @property
    def resolved_name(self) -> str:
        """User-supplied ``name`` if any, else ``f"{aggregator}_k{k}"``."""
        return self.name if self.name else f"{self.aggregator}_k{self.k}"

    def build_embedder(self) -> Embedder:
        """Return an ``Embedder`` instance.

        Strings are resolved to a default ``LiteLLMEmbedder``; passed
        embedders are returned as-is.
        """
        if isinstance(self.model, Embedder):
            return self.model
        from doppl.embeddings.litellm import LiteLLMEmbedder

        return LiteLLMEmbedder(
            self.model,
            api_base=self.embedder_api_base,
            api_key=self.embedder_api_key,
        )
