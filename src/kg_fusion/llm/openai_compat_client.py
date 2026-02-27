"""OpenAI-compatible LLM client (works with OpenAI, OpenRouter, Ollama, etc.)."""

from __future__ import annotations

import asyncio
import os

import structlog
from openai import AsyncOpenAI

from kg_fusion.core.config import LLMConfig
from kg_fusion.llm.base import LLMClient

logger = structlog.get_logger(__name__)


class OpenAICompatClient(LLMClient):
    """LLM client using the OpenAI Python SDK with a configurable base URL."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        api_key = os.environ.get(config.api_key_env, "not-needed")
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=api_key,
            timeout=config.timeout,
        )
        self._semaphore = asyncio.Semaphore(config.concurrent_requests)

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Send a single chat completion request and return the content string."""
        model = kwargs.pop("model", self.config.model)
        temperature = kwargs.pop("temperature", self.config.temperature)
        max_tokens = kwargs.pop("max_tokens", self.config.max_tokens)

        logger.debug(
            "llm_complete_start",
            model=model,
            num_messages=len(messages),
        )

        try:
            response = await self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        except asyncio.TimeoutError:
            logger.error("llm_complete_timeout", model=model, timeout=self.config.timeout)
            raise
        except Exception:
            logger.exception("llm_complete_error", model=model)
            raise

        content = response.choices[0].message.content or ""
        logger.debug(
            "llm_complete_done",
            model=model,
            response_length=len(content),
        )
        return content

    async def complete_batch(
        self, message_batches: list[list[dict[str, str]]], **kwargs
    ) -> list[str]:
        """Process multiple completions concurrently with semaphore-based throttling."""
        logger.info(
            "llm_batch_start",
            batch_size=len(message_batches),
            concurrent_limit=self.config.concurrent_requests,
        )

        async def _limited_complete(messages: list[dict[str, str]]) -> str:
            async with self._semaphore:
                return await self.complete(messages, **kwargs)

        tasks = [_limited_complete(batch) for batch in message_batches]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Re-raise the first exception encountered, if any.
        outputs: list[str] = []
        for idx, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.error("llm_batch_item_failed", index=idx, error=str(result))
                raise result
            outputs.append(result)

        logger.info("llm_batch_done", batch_size=len(outputs))
        return outputs
