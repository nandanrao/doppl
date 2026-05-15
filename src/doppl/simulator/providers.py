from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_CACHE_CONFIGURED: dict[str, str] = {}


def configure_litellm_cache(cache_dir: str | os.PathLike) -> None:
    """Enable LiteLLM's on-disk response cache, idempotently per directory.

    Re-runs against the same (model, messages, temperature) become free without
    any custom hashing — LiteLLM keys on the request payload.
    """
    path = str(Path(cache_dir).resolve())
    if _CACHE_CONFIGURED.get("dir") == path:
        return
    import litellm
    from litellm.caching.caching import Cache

    Path(path).mkdir(parents=True, exist_ok=True)
    litellm.cache = Cache(type="disk", disk_cache_dir=path)
    _CACHE_CONFIGURED["dir"] = path


class LLMClient:
    __slots__ = ("_client",)

    def __init__(self) -> None:
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import instructor
            import litellm

            self._client = instructor.from_litellm(litellm.acompletion)
        return self._client

    async def acomplete_structured(
        self,
        model: str,
        messages: list[dict],
        response_model: type[BaseModel],
        temperature: float,
        max_retries: int = 3,
    ) -> tuple[BaseModel, dict]:
        import litellm
        from tenacity import (
            AsyncRetrying,
            retry_if_exception_type,
            stop_after_attempt,
            wait_exponential,
        )

        client = self._get_client()

        async def _call() -> tuple[BaseModel, dict]:
            t0 = time.perf_counter()
            parsed, completion = await client.chat.completions.create_with_completion(
                model=model,
                messages=messages,
                response_model=response_model,
                temperature=temperature,
                caching=True,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            cost_usd = 0.0
            try:
                cost_usd = float(litellm.completion_cost(completion_response=completion) or 0.0)
            except Exception:
                cost_usd = 0.0
            raw_text = ""
            try:
                raw_text = completion.choices[0].message.content or ""
            except Exception:
                raw_text = ""
            prompt_tokens = 0
            completion_tokens = 0
            try:
                usage = getattr(completion, "usage", None)
                if usage is not None:
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            except Exception:
                prompt_tokens = 0
                completion_tokens = 0
            meta = {
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
                "raw_text": raw_text,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            return parsed, meta

        retry_exc: tuple[type[BaseException], ...]
        try:
            retry_exc = (litellm.exceptions.RateLimitError, Exception)
        except Exception:
            retry_exc = (Exception,)

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max(1, max_retries)),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception_type(retry_exc),
            reraise=True,
        ):
            with attempt:
                return await _call()
        raise RuntimeError("unreachable")
