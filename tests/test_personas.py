from __future__ import annotations

import json

import pandas as pd
import pytest

from doppl import Persona, json_dump, text_qa


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"rid": "R001", "age": 30, "gender": "F"},
            {"rid": "R002", "age": 45, "gender": "M"},
        ]
    )


# ---------- Persona dataclass ----------


def test_persona_constructs_with_id_and_text():
    p = Persona(id="X", text="hello")
    assert p.id == "X"
    assert p.text == "hello"


# ---------- text_qa ----------


def test_text_qa_returns_one_persona_per_row(df: pd.DataFrame):
    personas = text_qa(df, id_col="rid", cols=["age", "gender"])
    assert len(personas) == 2
    assert all(isinstance(p, Persona) for p in personas)
    assert [p.id for p in personas] == ["R001", "R002"]


def test_text_qa_renders_q_a_blocks_in_column_order(df: pd.DataFrame):
    [p] = text_qa(df.head(1), id_col="rid", cols=["age", "gender"])
    assert p.text == "Q: age\nA: 30\n\nQ: gender\nA: F"


def test_text_qa_respects_column_order(df: pd.DataFrame):
    [a] = text_qa(df.head(1), id_col="rid", cols=["age", "gender"])
    [b] = text_qa(df.head(1), id_col="rid", cols=["gender", "age"])
    assert a.text != b.text
    assert b.text.startswith("Q: gender")


def test_text_qa_missing_column_raises(df: pd.DataFrame):
    with pytest.raises(KeyError, match="missing"):
        text_qa(df, id_col="rid", cols=["age", "nope"])


def test_text_qa_missing_id_col_raises(df: pd.DataFrame):
    with pytest.raises(KeyError, match="missing"):
        text_qa(df, id_col="not_there", cols=["age"])


def test_text_qa_stringifies_non_string_ids():
    df = pd.DataFrame([{"rid": 42, "x": "v"}])
    [p] = text_qa(df, id_col="rid", cols=["x"])
    assert p.id == "42"
    assert isinstance(p.id, str)


# ---------- json_dump ----------


def test_json_dump_returns_valid_json(df: pd.DataFrame):
    [p] = json_dump(df.head(1), id_col="rid", cols=["age", "gender"])
    parsed = json.loads(p.text)
    assert parsed == {"age": 30, "gender": "F"}


def test_json_dump_only_includes_requested_cols(df: pd.DataFrame):
    [p] = json_dump(df.head(1), id_col="rid", cols=["age"])
    parsed = json.loads(p.text)
    assert parsed == {"age": 30}
    assert "gender" not in parsed


def test_json_dump_missing_column_raises(df: pd.DataFrame):
    with pytest.raises(KeyError, match="missing"):
        json_dump(df, id_col="rid", cols=["nope"])
