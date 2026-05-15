from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from doppl.simulator import providers
from doppl.simulator.providers import LLMClient, configure_litellm_cache


@pytest.fixture(autouse=True)
def _reset_cache_state():
    """Reset the module-level cache marker and litellm.cache between tests."""
    providers._CACHE_CONFIGURED.clear()
    import litellm

    prev = getattr(litellm, "cache", None)
    yield
    providers._CACHE_CONFIGURED.clear()
    litellm.cache = prev


@pytest.fixture
def fast_retry(mocker):
    """Disable tenacity's exponential backoff so retry tests don't sleep."""
    import tenacity

    mocker.patch.object(tenacity, "wait_exponential", lambda **kw: tenacity.wait_none())


class _Answer(BaseModel):
    answer: str


def _fake_completion(
    content: str = "A",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> Any:
    """Build a fake LiteLLM completion object with the shape providers.py reads."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    completion = MagicMock()
    completion.choices = [choice]
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    completion.usage = usage
    return completion


def _inject_fake_client(llm: LLMClient, parsed: BaseModel, completion: Any) -> AsyncMock:
    """Pre-populate ``llm._client`` with a fake whose create_with_completion is
    an AsyncMock returning ``(parsed, completion)``. Returns the mock for assertions."""
    create = AsyncMock(return_value=(parsed, completion))
    fake = MagicMock()
    fake.chat.completions.create_with_completion = create
    llm._client = fake
    return create


# ---------- configure_litellm_cache ----------


def test_configure_cache_sets_litellm_cache_and_creates_dir(tmp_path: Path) -> None:
    import litellm

    target = tmp_path / "doesnt_exist_yet"
    configure_litellm_cache(target)
    assert target.exists()
    assert litellm.cache is not None


def test_configure_cache_is_idempotent_for_same_dir(tmp_path: Path, mocker) -> None:
    import litellm
    from litellm.caching.caching import Cache

    spy = mocker.spy(Cache, "__init__")
    configure_litellm_cache(tmp_path)
    first_cache = litellm.cache
    configure_litellm_cache(tmp_path)
    assert litellm.cache is first_cache
    assert spy.call_count == 1


def test_configure_cache_reconfigures_for_different_dir(tmp_path: Path) -> None:
    import litellm

    a = tmp_path / "a"
    b = tmp_path / "b"
    configure_litellm_cache(a)
    first = litellm.cache
    configure_litellm_cache(b)
    assert litellm.cache is not first


# ---------- LLMClient.acomplete_structured ----------


async def test_acomplete_structured_happy_path(mocker) -> None:
    llm = LLMClient()
    create = _inject_fake_client(llm, _Answer(answer="A"), _fake_completion("A"))
    mocker.patch("litellm.completion_cost", return_value=0.0042)

    parsed, meta = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.3,
        max_retries=1,
    )

    assert parsed.answer == "A"
    assert meta["cost_usd"] == pytest.approx(0.0042)
    assert meta["raw_text"] == "A"
    assert meta["latency_ms"] >= 0.0

    kwargs = create.call_args.kwargs
    assert kwargs["model"] == "m"
    assert kwargs["temperature"] == 0.3
    assert kwargs["response_model"] is _Answer
    assert kwargs["caching"] is True


async def test_acomplete_structured_records_token_usage(mocker) -> None:
    llm = LLMClient()
    _inject_fake_client(
        llm,
        _Answer(answer="A"),
        _fake_completion("A", prompt_tokens=42, completion_tokens=7),
    )
    mocker.patch("litellm.completion_cost", return_value=0.0)

    _, meta = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.0,
        max_retries=1,
    )
    assert meta["prompt_tokens"] == 42
    assert meta["completion_tokens"] == 7


async def test_acomplete_structured_tokens_default_to_zero_without_usage(mocker) -> None:
    llm = LLMClient()
    completion = MagicMock()
    msg = MagicMock()
    msg.content = "A"
    choice = MagicMock()
    choice.message = msg
    completion.choices = [choice]
    completion.usage = None
    _inject_fake_client(llm, _Answer(answer="A"), completion)
    mocker.patch("litellm.completion_cost", return_value=0.0)

    _, meta = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.0,
        max_retries=1,
    )
    assert meta["prompt_tokens"] == 0
    assert meta["completion_tokens"] == 0


async def test_acomplete_structured_cost_falls_back_to_zero(mocker) -> None:
    llm = LLMClient()
    _inject_fake_client(llm, _Answer(answer="A"), _fake_completion("A"))
    mocker.patch("litellm.completion_cost", side_effect=RuntimeError("no pricing"))

    _, meta = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.0,
        max_retries=1,
    )
    assert meta["cost_usd"] == 0.0


async def test_acomplete_structured_raw_text_empty_when_no_choices(mocker) -> None:
    llm = LLMClient()
    bad_completion = MagicMock()
    bad_completion.choices = []  # IndexError when accessed
    _inject_fake_client(llm, _Answer(answer="A"), bad_completion)
    mocker.patch("litellm.completion_cost", return_value=0.0)

    _, meta = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.0,
        max_retries=1,
    )
    assert meta["raw_text"] == ""


async def test_acomplete_structured_retries_then_succeeds(fast_retry, mocker) -> None:
    llm = LLMClient()
    create = AsyncMock(
        side_effect=[
            RuntimeError("transient 1"),
            RuntimeError("transient 2"),
            (_Answer(answer="A"), _fake_completion("A")),
        ]
    )
    fake = MagicMock()
    fake.chat.completions.create_with_completion = create
    llm._client = fake
    mocker.patch("litellm.completion_cost", return_value=0.0)

    parsed, _ = await llm.acomplete_structured(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        response_model=_Answer,
        temperature=0.0,
        max_retries=3,
    )
    assert parsed.answer == "A"
    assert create.call_count == 3


async def test_acomplete_structured_raises_after_max_retries(fast_retry) -> None:
    llm = LLMClient()
    create = AsyncMock(side_effect=RuntimeError("always fails"))
    fake = MagicMock()
    fake.chat.completions.create_with_completion = create
    llm._client = fake

    with pytest.raises(RuntimeError, match="always fails"):
        await llm.acomplete_structured(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            response_model=_Answer,
            temperature=0.0,
            max_retries=2,
        )
    assert create.call_count == 2


# ---------- live smoke test (opt-in only) ----------


@pytest.mark.slow
@pytest.mark.skipif(
    "DOPPL_LIVE_LLM" not in os.environ,
    reason="set DOPPL_LIVE_LLM=1 and provide an API key to run the live smoke test",
)
async def test_live_smoke_openrouter() -> None:  # pragma: no cover - network
    llm = LLMClient()
    parsed, meta = await llm.acomplete_structured(
        model=os.environ.get("DOPPL_LIVE_MODEL", "openrouter/openai/gpt-4o-mini"),
        messages=[
            {"role": "system", "content": "Reply with exactly the letter A."},
            {"role": "user", "content": "Say A."},
        ],
        response_model=_Answer,
        temperature=0.0,
        max_retries=2,
    )
    assert parsed.answer
    assert meta["latency_ms"] > 0
