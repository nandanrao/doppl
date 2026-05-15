from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from doppl import Persona, text_qa
from doppl.questions.base import QuestionBank
from doppl.simulator.core import Simulator
from doppl.simulator.providers import LLMClient


class _StubAnswer:
    def __init__(self, code: str) -> None:
        self.answer = code


class _StubClient(LLMClient):
    """Matches a fragment of the question text to choose a reply."""

    def __init__(self, replies: dict[str, str]) -> None:
        super().__init__()
        self._replies = replies
        self.call_count = 0

    async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
        self.call_count += 1
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        code = "A"
        for fragment, reply in self._replies.items():
            if fragment in user:
                code = reply
                break
        parsed = response_model(answer=code)
        meta = {
            "cost_usd": 0.0001,
            "latency_ms": 12.5,
            "raw_text": code,
            "prompt_tokens": 10,
            "completion_tokens": 3,
        }
        return parsed, meta


def _personas() -> list[Persona]:
    df = pd.DataFrame(
        [
            {"respondent_id": "R001", "age": 30, "gender": "F"},
            {"respondent_id": "R002", "age": 45, "gender": "M"},
            {"respondent_id": "R003", "age": 25, "gender": "F"},
        ]
    )
    return text_qa(df, id_col="respondent_id", cols=["age", "gender"])


def _questions() -> QuestionBank:
    return QuestionBank.from_list(
        [
            {
                "id": "vote_likely",
                "kind": "multiple_choice",
                "text": "Will you vote in the next election?",
                "options": [
                    {"code": "A", "label": "Yes"},
                    {"code": "B", "label": "No"},
                ],
            },
            {
                "id": "trust_media",
                "kind": "multiple_choice",
                "text": "Do you trust mainstream media?",
                "options": [
                    {"code": "A", "label": "Yes"},
                    {"code": "B", "label": "No"},
                ],
            },
        ]
    )


def test_simulator_run_returns_one_row_per_persona_question(tmp_path: Path) -> None:
    personas = _personas()
    questions = _questions()
    client = _StubClient({"vote": "A", "trust": "B"})

    sim = Simulator(
        model="stub/test-model",
        cache_dir=tmp_path,
        concurrency=4,
        client=client,
    )
    df = sim.run(personas, questions, show_progress=False)

    assert len(df) == 6
    assert set(df.columns) == {
        "respondent_id",
        "question_id",
        "raw_answer",
        "parsed_answer",
        "parse_ok",
        "cost_usd",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
    }
    assert df["parse_ok"].all()
    assert (df["prompt_tokens"] == 10).all()
    assert (df["completion_tokens"] == 3).all()
    assert client.call_count == 6

    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["model"] == "stub/test-model"
    assert manifest["question_bank_hash"]


def test_simulator_does_not_cache_at_doppl_layer(tmp_path: Path) -> None:
    """Caching is LiteLLM's responsibility; doppl adds no second-level cache.

    With an injected stub client (which bypasses LiteLLM entirely), every run
    must call the client afresh — confirming we didn't accidentally reintroduce
    a doppl-side cache layer.
    """
    personas = _personas()
    questions = _questions()
    client = _StubClient({"vote": "A", "trust": "B"})

    sim = Simulator(model="stub/test-model", cache_dir=tmp_path, client=client)
    sim.run(personas, questions, show_progress=False)
    assert client.call_count == 6

    sim2 = Simulator(model="stub/test-model", cache_dir=tmp_path, client=client)
    sim2.run(personas, questions, show_progress=False)
    assert client.call_count == 12


def test_simulator_handles_client_errors_gracefully(tmp_path: Path) -> None:
    class _FailingClient(LLMClient):
        async def acomplete_structured(self, **kwargs):
            raise RuntimeError("boom")

    personas = _personas()
    questions = _questions()
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_FailingClient(), max_retries=1)
    df = sim.run(personas, questions, show_progress=False)
    assert len(df) == 6
    assert (~df["parse_ok"]).all()
    assert df["raw_answer"].str.startswith("<error").all()


def test_simulator_respects_concurrency_cap(tmp_path: Path) -> None:
    import asyncio

    class _ProbeClient(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.in_flight = 0
            self.max_in_flight = 0

        async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            await asyncio.sleep(0.01)
            self.in_flight -= 1
            return response_model(answer="A"), {"cost_usd": 0.0, "latency_ms": 1.0, "raw_text": "A"}

    client = _ProbeClient()
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=client, concurrency=2)
    sim.run(_personas(), _questions(), show_progress=False)
    assert client.max_in_flight <= 2
    assert client.max_in_flight >= 1


def test_simulator_result_is_sorted_by_id(tmp_path: Path) -> None:
    client = _StubClient({"vote": "A", "trust": "B"})
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=client, concurrency=8)
    df = sim.run(_personas(), _questions(), show_progress=False)
    rid = list(df["respondent_id"])
    qid = list(df["question_id"])
    assert rid == sorted(rid)
    pairs = list(zip(rid, qid, strict=False))
    assert pairs == sorted(pairs)


def test_simulator_custom_system_prompt_threaded_through(tmp_path: Path) -> None:
    seen: list[str] = []

    class _SysCaptureClient(LLMClient):
        async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
            seen.append(next(m["content"] for m in messages if m["role"] == "system"))
            return response_model(answer="A"), {"cost_usd": 0.0, "latency_ms": 1.0, "raw_text": "A"}

    sim = Simulator(
        model="stub/x",
        cache_dir=tmp_path,
        client=_SysCaptureClient(),
        system_prompt="CUSTOM-SYS",
    )
    sim.run(_personas(), _questions(), show_progress=False)
    assert all(s == "CUSTOM-SYS" for s in seen)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    # template_hash with the default differs from one with our override
    default_sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_SysCaptureClient())
    assert manifest["prompt_template_hash"] != default_sim._template_hash


def test_simulator_manifest_aggregates_cost_and_extras(tmp_path: Path) -> None:
    class _CostClient(LLMClient):
        async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
            return response_model(answer="A"), {
                "cost_usd": 0.5,
                "latency_ms": 1.0,
                "raw_text": "A",
                "prompt_tokens": 7,
                "completion_tokens": 2,
            }

    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_CostClient(), concurrency=3, temperature=0.7)
    sim.run(_personas(), _questions(), show_progress=False)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["cost_usd"] == pytest.approx(0.5 * 6)
    assert manifest["prompt_tokens"] == 7 * 6
    assert manifest["completion_tokens"] == 2 * 6
    assert manifest["extras"]["n_personas"] == 3
    assert manifest["extras"]["n_questions"] == 2
    assert manifest["extras"]["concurrency"] == 3
    assert manifest["extras"]["temperature"] == 0.7


def test_simulator_passes_temperature_to_client(tmp_path: Path) -> None:
    seen: list[float] = []

    class _TempCaptureClient(LLMClient):
        async def acomplete_structured(self, model, messages, response_model, temperature, max_retries=3):
            seen.append(temperature)
            return response_model(answer="A"), {"cost_usd": 0.0, "latency_ms": 1.0, "raw_text": "A"}

    Simulator(
        model="stub/x", cache_dir=tmp_path, client=_TempCaptureClient(), temperature=0.42
    ).run(_personas(), _questions(), show_progress=False)
    assert seen and all(t == 0.42 for t in seen)


def test_simulator_with_empty_personas_returns_empty_df(tmp_path: Path) -> None:
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_StubClient({}))
    df = sim.run([], _questions(), show_progress=False)
    assert len(df) == 0
    assert list(df.columns) == [
        "respondent_id",
        "question_id",
        "raw_answer",
        "parsed_answer",
        "parse_ok",
        "cost_usd",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
    ]


def test_simulator_concurrency_floor_of_one(tmp_path: Path) -> None:
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_StubClient({}), concurrency=0)
    assert sim.concurrency == 1


def test_simulator_show_progress_true_does_not_crash(tmp_path: Path) -> None:
    sim = Simulator(model="stub/x", cache_dir=tmp_path, client=_StubClient({}))
    df = sim.run(_personas(), _questions(), show_progress=True)
    assert len(df) == 6
