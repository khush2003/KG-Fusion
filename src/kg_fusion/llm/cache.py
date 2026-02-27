"""Disk-based caching layer for LLM responses."""

from __future__ import annotations

import hashlib
import json

import structlog
from diskcache import Cache

logger = structlog.get_logger(__name__)


class LLMCache:
    """Persistent cache for LLM completions, keyed by prompt + model + temperature."""

    def __init__(self, cache_dir: str) -> None:
        self._cache = Cache(cache_dir)

    @staticmethod
    def _make_key(messages: list[dict[str, str]], model: str, temperature: float) -> str:
        """Create a deterministic SHA-256 key from the request parameters."""
        payload = json.dumps(
            {"messages": messages, "model": model, "temperature": temperature},
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(
        self, messages: list[dict[str, str]], model: str, temperature: float
    ) -> str | None:
        """Return the cached response, or ``None`` on a cache miss."""
        key = self._make_key(messages, model, temperature)
        value = self._cache.get(key)
        if value is not None:
            logger.debug("cache_hit", key=key[:12])
            return value  # type: ignore[return-value]
        logger.debug("cache_miss", key=key[:12])
        return None

    def set(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        response: str,
    ) -> None:
        """Store a response in the cache."""
        key = self._make_key(messages, model, temperature)
        self._cache.set(key, response)
        logger.debug("cache_set", key=key[:12])

    def close(self) -> None:
        """Close the underlying disk cache."""
        self._cache.close()
