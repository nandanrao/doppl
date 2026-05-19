from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from doppl.embeddings import LiteLLMEmbedder


def _fake_embedding_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(data=[{"embedding": v} for v in vectors])


def test_embed_returns_float32_2d_array_with_correct_shape(mocker):
    mocker.patch(
        "litellm.embedding",
        return_value=_fake_embedding_response([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
    )
    emb = LiteLLMEmbedder("openai/text-embedding-3-small")
    out = emb.embed(["a", "b"])
    assert out.dtype == np.float32
    assert out.shape == (2, 4)
    np.testing.assert_allclose(
        out, np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], dtype=np.float32)
    )


def test_embed_sets_dim_lazily_after_first_call(mocker):
    mocker.patch(
        "litellm.embedding",
        return_value=_fake_embedding_response([[1.0, 2.0, 3.0, 4.0]]),
    )
    emb = LiteLLMEmbedder("openai/x")
    assert emb.dim == 0
    emb.embed(["hello"])
    assert emb.dim == 4


def test_embed_empty_list_returns_empty_array_without_calling_litellm(mocker):
    spy = mocker.patch("litellm.embedding")
    emb = LiteLLMEmbedder("openai/x")
    out = emb.embed([])
    assert spy.call_count == 0
    assert out.shape == (0, 0)
    assert out.dtype == np.float32


def test_embed_batches_inputs_according_to_batch_size(mocker):
    def _side_effect(*, model, input, api_base, api_key, timeout):
        return _fake_embedding_response([[float(len(t)), 0.0] for t in input])

    spy = mocker.patch("litellm.embedding", side_effect=_side_effect)
    emb = LiteLLMEmbedder("openai/x", batch_size=2)
    emb.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert spy.call_count == 3
    calls = spy.call_args_list
    assert calls[0].kwargs["input"] == ["a", "bb"]
    assert calls[1].kwargs["input"] == ["ccc", "dddd"]
    assert calls[2].kwargs["input"] == ["eeeee"]


def test_embed_preserves_order_across_batches(mocker):
    mapping = {
        "a": [1.0, 0.0, 0.0, 0.0],
        "b": [0.0, 1.0, 0.0, 0.0],
        "c": [0.0, 0.0, 1.0, 0.0],
        "d": [0.0, 0.0, 0.0, 1.0],
        "e": [1.0, 1.0, 0.0, 0.0],
    }

    def _side_effect(*, model, input, api_base, api_key, timeout):
        return _fake_embedding_response([mapping[t] for t in input])

    mocker.patch("litellm.embedding", side_effect=_side_effect)
    emb = LiteLLMEmbedder("openai/x", batch_size=2)
    inputs = ["a", "b", "c", "d", "e"]
    out = emb.embed(inputs)
    expected = np.array([mapping[t] for t in inputs], dtype=np.float32)
    np.testing.assert_array_equal(out, expected)


def test_embed_raises_on_inconsistent_dim_across_batches(mocker):
    responses = [
        _fake_embedding_response([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
        _fake_embedding_response([[1.0, 2.0, 3.0]]),
    ]
    mocker.patch("litellm.embedding", side_effect=responses)
    emb = LiteLLMEmbedder("openai/weird-model", batch_size=2)
    with pytest.raises(ValueError) as exc:
        emb.embed(["a", "b", "c"])
    assert "openai/weird-model" in str(exc.value)


def test_model_id_includes_api_base_when_set():
    emb = LiteLLMEmbedder("m", api_base="https://x")
    assert emb.model_id == "m@https://x"


def test_model_id_is_just_model_when_no_api_base():
    emb = LiteLLMEmbedder("m")
    assert emb.model_id == "m"


def test_model_id_never_contains_api_key():
    emb = LiteLLMEmbedder("m", api_base="https://x", api_key="SECRET")
    assert "SECRET" not in emb.model_id


def test_embed_passes_api_base_and_api_key_and_timeout_to_litellm(mocker):
    spy = mocker.patch(
        "litellm.embedding",
        return_value=_fake_embedding_response([[0.1, 0.2]]),
    )
    emb = LiteLLMEmbedder(
        "openai/x",
        api_base="https://example.test/v1",
        api_key="KEY123",
        timeout=12.5,
    )
    emb.embed(["hi"])
    kwargs = spy.call_args.kwargs
    assert kwargs["model"] == "openai/x"
    assert kwargs["api_base"] == "https://example.test/v1"
    assert kwargs["api_key"] == "KEY123"
    assert kwargs["timeout"] == 12.5
    assert kwargs["input"] == ["hi"]


def test_embed_propagates_litellm_errors(mocker):
    mocker.patch("litellm.embedding", side_effect=RuntimeError("boom"))
    emb = LiteLLMEmbedder("openai/x")
    with pytest.raises(RuntimeError, match="boom"):
        emb.embed(["hi"])
