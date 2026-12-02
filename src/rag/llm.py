"""OpenAI-compatible LLM client (Ollama by default) with an on-disk cache keyed by prompt hash.

Every call needs an explicit temperature and max_tokens. Identical requests are served from
``data/cache/llm_cache.jsonl`` so notebooks can be re-executed without re-running the model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from rag.paths import CACHE

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b-instruct"
CACHE_PATH = CACHE / "llm_cache.jsonl"

Message = dict[str, str]
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool
    key: str


def prompt_hash(
    model: str,
    messages: Sequence[Message],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    json_mode: bool,
) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "json": json_mode,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        cache_path: Path = CACHE_PATH,
        timeout_s: float = 300.0,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.cache_path = cache_path
        self.max_retries = max_retries
        self._client = OpenAI(base_url=base_url, api_key="ollama", timeout=timeout_s, max_retries=0)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self._load_cache()
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cache_hits": 0}

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec

    def _store(self, rec: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._cache[rec["key"]] = rec
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = 42,
        json_mode: bool = False,
    ) -> LLMResponse:
        key = prompt_hash(self.model, messages, temperature, max_tokens, seed, json_mode)
        hit = self._cache.get(key)
        if hit is not None:
            self.usage["cache_hits"] += 1
            return LLMResponse(
                hit["text"],
                hit["prompt_tokens"],
                hit["completion_tokens"],
                hit["latency_s"],
                True,
                key,
            )
        text, p_tok, c_tok, latency = self._call(messages, temperature, max_tokens, seed, json_mode)
        rec = {
            "key": key,
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "messages": list(messages),
            "text": text,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "latency_s": latency,
        }
        self._store(rec)
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += p_tok
        self.usage["completion_tokens"] += c_tok
        return LLMResponse(text, p_tok, c_tok, latency, False, key)

    def _call(
        self,
        messages: Sequence[Message],
        temperature: float,
        max_tokens: int,
        seed: int | None,
        json_mode: bool,
    ) -> tuple[str, int, int, float]:
        kwargs: dict = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(self.max_retries):
            start = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            ) as exc:
                wait = 2**attempt
                log.warning("LLM call failed (%s), retry in %ss", type(exc).__name__, wait)
                time.sleep(wait)
                continue
            latency = time.perf_counter() - start
            usage = resp.usage
            return (
                resp.choices[0].message.content or "",
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
                latency,
            )
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts")
