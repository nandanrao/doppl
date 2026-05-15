"""Formatter functions: DataFrame -> list[Persona].

Each formatter takes a DataFrame, an id column, and the content columns to
render. Rendering style is the only thing that varies between formatters.

If the persona text is already pre-formatted (e.g. HuggingFace Twin-2K-500's
``persona_summary``), skip the formatter and build ``Persona`` objects
directly.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

from doppl.personas.base import Persona

if TYPE_CHECKING:
    import pandas as pd


def _check_cols(df: pd.DataFrame, id_col: str, cols: Sequence[str]) -> None:
    missing = [c for c in (id_col, *cols) if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from DataFrame: {missing}")


def text_qa(df: pd.DataFrame, id_col: str, cols: Sequence[str]) -> list[Persona]:
    """Render each row as ``Q: <col>\\nA: <value>`` blocks, in the column order given.

    Toubia et al. Online Appendix A2.1 best-performing persona format.
    """
    _check_cols(df, id_col, cols)
    personas: list[Persona] = []
    for _, row in df.iterrows():
        blocks = [f"Q: {c}\nA: {row[c]}" for c in cols]
        personas.append(Persona(id=str(row[id_col]), text="\n\n".join(blocks)))
    return personas


def json_dump(df: pd.DataFrame, id_col: str, cols: Sequence[str]) -> list[Persona]:
    """Render each row as a JSON object of ``{col: value}``."""
    _check_cols(df, id_col, cols)
    personas: list[Persona] = []
    for _, row in df.iterrows():
        payload = {c: row[c] for c in cols}
        personas.append(
            Persona(id=str(row[id_col]), text=json.dumps(payload, default=str, indent=2))
        )
    return personas
