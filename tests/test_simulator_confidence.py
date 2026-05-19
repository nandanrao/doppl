"""Simulator + Confidence integration.

The simulator is responsible for embedding the shared base once per
``run()``, scoring each unique question, attaching ``confidence_score``
and ``top_k_neighbors`` columns, and recording embedder + algo extras
in the manifest. These tests pin that contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from doppl import Persona, text_qa
from doppl.confidence import Confidence
from doppl.questions.base import QuestionBank
from doppl.simulator.core import Simulator
from doppl.simulator.providers import LLMClient


class _StubAnswer:
    def __init__(self, code: str) -> None:
        self.answer = code


class _StubClient(LLMClient):
    async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
        parsed = response_model(answer="A")
        return parsed, {
            "cost_usd": 0.0,
            "latency_ms": 1.0,
            "raw_text": "A",
            "prompt_tokens": 1,
            "completion_tokens": 1,
        }


class _StubEmbedder:
    """Deterministic 4-dim embedder driven by a fixed text -> vector map.

    Records every call so tests can assert on batching / dedup behaviour.
    """

    model_id = "stub/embedder"
    dim = 4

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            if t not in self._vectors:
                raise KeyError(f"stub embedder has no vector for {t!r}")
            out[i] = self._vectors[t]
        return out


def _personas(n: int = 3) -> list[Persona]:
    df = pd.DataFrame([{"respondent_id": f"R{i}", "age": 20 + i} for i in range(n)])
    return text_qa(df, id_col="respondent_id", cols=["age"])


def _questions() -> QuestionBank:
    return QuestionBank.from_list(
        [
            {
                "id": "media",
                "kind": "multiple_choice",
                "text": "Do you trust mainstream media?",
                "options": [{"code": "A", "label": "Yes"}, {"code": "B", "label": "No"}],
            },
            {
                "id": "exercise",
                "kind": "multiple_choice",
                "text": "Do you exercise daily?",
                "options": [{"code": "A", "label": "Yes"}, {"code": "B", "label": "No"}],
            },
        ]
    )


def test_confidence_column_appears_when_config_set(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "How often do you use the internet?": [1, 0, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],   # matches base[0] exactly
            "Do you exercise daily?": [0, 1, 0, 0],            # orthogonal
        }
    )
    confidence = Confidence(
        model=embedder,
        base=["How often do you use the internet?"],
        k=1,
        aggregator="topk_mean",
    )
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    df = sim.run(_personas(2), _questions(), show_progress=False)

    assert "confidence_score" in df.columns
    assert "top_k_neighbors" in df.columns
    # media question is identical to the base item -> cosine 1.0
    media = df[df["question_id"] == "media"]["confidence_score"].iloc[0]
    assert media == pytest.approx(1.0)
    # exercise is orthogonal -> 0.0
    exercise = df[df["question_id"] == "exercise"]["confidence_score"].iloc[0]
    assert exercise == pytest.approx(0.0)


def test_confidence_score_is_identical_across_personas(tmp_path: Path) -> None:
    """Base is shared, so the same question has the same score for every persona."""
    embedder = _StubEmbedder(
        {
            "a base question": [1, 0, 0, 0],
            "Do you trust mainstream media?": [0.5, 0.5, 0, 0],
            "Do you exercise daily?": [0, 0, 1, 0],
        }
    )
    confidence = Confidence(model=embedder, base=["a base question"], k=1)
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    df = sim.run(_personas(3), _questions(), show_progress=False)

    for qid in ("media", "exercise"):
        scores = df[df["question_id"] == qid]["confidence_score"].unique()
        assert len(scores) == 1, f"expected one unique score for {qid}, got {scores}"


def test_each_unique_target_embedded_once_regardless_of_persona_count(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "b": [1, 0, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0, 1, 0, 0],
        }
    )
    confidence = Confidence(model=embedder, base=["b"], k=1)
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    sim.run(_personas(5), _questions(), show_progress=False)

    # One call for the base, one per unique target. Five personas must not
    # multiply target embedding work.
    all_texts = [t for batch in embedder.calls for t in batch]
    assert all_texts.count("Do you trust mainstream media?") == 1
    assert all_texts.count("Do you exercise daily?") == 1
    assert all_texts.count("b") == 1


def test_top_k_neighbors_is_text_keyed_json(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "near": [1, 0, 0, 0],
            "far": [0, 1, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0, 1, 0, 0],
        }
    )
    confidence = Confidence(model=embedder, base=["near", "far"], k=2)
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    df = sim.run(_personas(1), _questions(), show_progress=False)

    media_neighbors = json.loads(df[df["question_id"] == "media"]["top_k_neighbors"].iloc[0])
    assert [n["text"] for n in media_neighbors] == ["near", "far"]
    assert media_neighbors[0]["similarity"] == pytest.approx(1.0)
    assert media_neighbors[1]["similarity"] == pytest.approx(0.0)


def test_manifest_extras_record_embedder_and_algo(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "x": [1, 0, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0, 1, 0, 0],
        }
    )
    confidence = Confidence(model=embedder, base=["x"], k=3, aggregator="max")
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    sim.run(_personas(1), _questions(), show_progress=False)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    extras = manifest["extras"]
    assert extras["embedder_model_id"] == "stub/embedder"
    assert extras["embedder_dim"] == 4
    assert extras["confidence_k"] == 3
    assert extras["confidence_aggregator"] == "max"
    assert extras["confidence_base_size"] == 1


def test_no_confidence_columns_when_config_absent(tmp_path: Path) -> None:
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient())
    df = sim.run(_personas(2), _questions(), show_progress=False)
    assert "confidence_score" not in df.columns
    assert "top_k_neighbors" not in df.columns


def test_confidence_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be >= 1"):
        Confidence(model="stub", base=["a"], k=0)


def test_confidence_rejects_invalid_aggregator() -> None:
    with pytest.raises(ValueError, match="aggregator"):
        Confidence(model="stub", base=["a"], aggregator="median")  # type: ignore[arg-type]


def test_confidence_rejects_non_str_base() -> None:
    with pytest.raises(ValueError, match=r"base\[0\] must be str"):
        Confidence(model="stub", base=[("id", "text")])  # type: ignore[list-item]


def test_list_of_confidence_emits_named_columns(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "near": [1, 0, 0, 0],
            "far": [0, 1, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0.5, 0.5, 0, 0],
        }
    )
    confidence = [
        Confidence(model=embedder, base=["near", "far"], k=2, aggregator="topk_mean", name="mean_k2"),
        Confidence(model=embedder, base=["near", "far"], k=1, aggregator="max", name="max_k1"),
    ]
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    df = sim.run(_personas(1), _questions(), show_progress=False)

    # Bare confidence_score column is gone; named columns appear.
    assert "confidence_score" not in df.columns
    assert {
        "confidence_score__mean_k2",
        "confidence_score__max_k1",
        "top_k_neighbors__mean_k2",
        "top_k_neighbors__max_k1",
    }.issubset(df.columns)

    # media exactly matches "near"; exercise is at 0.5 to both.
    media = df[df["question_id"] == "media"].iloc[0]
    assert media["confidence_score__mean_k2"] == pytest.approx(0.5)  # mean of (1.0, 0.0)
    assert media["confidence_score__max_k1"] == pytest.approx(1.0)   # max of (1.0,)

    exercise = df[df["question_id"] == "exercise"].iloc[0]
    # cosine: (0.5*1 + 0.5*0)/(sqrt(0.5)*1) = 0.5/0.707 ≈ 0.7071 for each base item
    assert exercise["confidence_score__mean_k2"] == pytest.approx(0.7071, abs=1e-3)
    assert exercise["confidence_score__max_k1"] == pytest.approx(0.7071, abs=1e-3)


def test_list_of_confidence_rejects_duplicate_names(tmp_path: Path) -> None:
    embedder = _StubEmbedder({"a": [1, 0, 0, 0]})
    with pytest.raises(ValueError, match="unique names"):
        Simulator(
            model="stub",
            cache_dir=tmp_path,
            client=_StubClient(),
            confidence=[
                Confidence(model=embedder, base=["a"], k=1, name="same"),
                Confidence(model=embedder, base=["a"], k=2, name="same"),
            ],
        )


def test_list_of_confidence_auto_names_from_aggregator_and_k(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "a": [1, 0, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0, 1, 0, 0],
        }
    )
    confidence = [
        Confidence(model=embedder, base=["a"], k=3, aggregator="topk_mean"),
        Confidence(model=embedder, base=["a"], k=1, aggregator="max"),
    ]
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    df = sim.run(_personas(1), _questions(), show_progress=False)
    assert "confidence_score__topk_mean_k3" in df.columns
    assert "confidence_score__max_k1" in df.columns


def test_multi_confidence_manifest_extras(tmp_path: Path) -> None:
    embedder = _StubEmbedder(
        {
            "a": [1, 0, 0, 0],
            "Do you trust mainstream media?": [1, 0, 0, 0],
            "Do you exercise daily?": [0, 1, 0, 0],
        }
    )
    confidence = [
        Confidence(model=embedder, base=["a"], k=3, aggregator="topk_mean", name="m3"),
        Confidence(model=embedder, base=["a"], k=1, aggregator="max", name="x1"),
    ]
    sim = Simulator(model="stub", cache_dir=tmp_path, client=_StubClient(), confidence=confidence)
    sim.run(_personas(1), _questions(), show_progress=False)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    rows = manifest["extras"]["confidence"]
    assert [r["name"] for r in rows] == ["m3", "x1"]
    assert [r["k"] for r in rows] == [3, 1]
    assert [r["aggregator"] for r in rows] == ["topk_mean", "max"]
