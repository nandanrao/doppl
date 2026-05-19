"""Validation harness for `Confidence` on Twin-2K-500 wave-4 retest items.

BLOCKED: this script cannot run yet — the Twin-2K-500 loader does not
exist. See examples/confidence_validation/README.md for the full plan
and the loader contract required to unblock.

The body below is the intended shape; the entrypoint deliberately
errors out rather than silently doing nothing.
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        type=int,
        default=100,
        help="Number of personas to evaluate (full-pass: 2058).",
    )
    parser.add_argument(
        "--chat-model",
        default="openai/gpt-4o-mini",
        help="Chat model passed to Simulator.",
    )
    args = parser.parse_args()

    # Manual smoke test for the embedding wiring — no Twin-2K data needed.
    if os.environ.get("DOPPL_LIVE_EMBEDDINGS") == "1":
        return _live_smoke()

    print(
        "Validation harness is blocked on the Twin-2K-500 loader "
        "(see examples/confidence_validation/README.md).\n"
        f"Requested sample={args.sample}, chat_model={args.chat_model}.",
        file=sys.stderr,
    )
    return 2


def _live_smoke() -> int:
    """Confirms the embedding path is wired end-to-end. Cosine self-sim ≈ 1."""
    import numpy as np

    from doppl.embeddings import LiteLLMEmbedder

    emb = LiteLLMEmbedder("openai/text-embedding-3-small")
    vecs = emb.embed(["cat", "cat", "submarine"])
    assert vecs.shape == (3, emb.dim)
    assert np.isfinite(vecs).all()
    a, b, c = vecs[0], vecs[1], vecs[2]
    cos_aa = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    cos_ac = float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c)))
    print(f"cos(cat, cat)       = {cos_aa:.4f}")
    print(f"cos(cat, submarine) = {cos_ac:.4f}")
    assert cos_aa > 0.999, f"identical-text self-similarity too low: {cos_aa}"
    assert cos_ac < cos_aa, "distinct concepts should embed less similarly than identical ones"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
