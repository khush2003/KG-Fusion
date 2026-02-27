"""LangChain-based LLM client with raw invoke, manual JSON cleaning, and API key rotation."""

from __future__ import annotations

import asyncio
import json
import os
import re

import structlog

from kg_fusion.core.config import LLMConfig
from kg_fusion.llm.base import LLMClient

logger = structlog.get_logger(__name__)


# -- Client ------------------------------------------------------------------

def _detect_provider(base_url: str) -> str:
    """Detect provider from base_url."""
    url = base_url.lower()
    if "generativelanguage.googleapis.com" in url:
        return "google"
    if "localhost" in url or "127.0.0.1" in url:
        return "ollama"
    return "openai"


def _build_chat_model(config: LLMConfig, api_key: str | None = None):
    """Build the appropriate LangChain chat model (raw, no structured output)."""
    provider = _detect_provider(config.base_url)
    if api_key is None:
        api_key = os.environ.get(config.api_key_env, "not-needed")

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=api_key,
            temperature=config.temperature,
            max_output_tokens=config.max_tokens,
        )
    else:
        from langchain_openai import ChatOpenAI

        kwargs = dict(
            base_url=config.base_url,
            model=config.model,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )
        if provider == "ollama" and config.num_ctx > 0:
            kwargs["extra_body"] = {"options": {"num_ctx": config.num_ctx}}
        return ChatOpenAI(**kwargs)


def _clean_json_response(text: str) -> str:
    """Extract and clean JSON from raw LLM text.

    Handles markdown code fences, trailing empty dicts ``{}``, and
    other common LLM quirks.  Returns a clean JSON string.
    """
    # Strip markdown code fences.
    code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if code_block:
        text = code_block.group(1)

    # Find the outermost JSON object.
    start = text.find("{")
    if start == -1:
        return text.strip()
    end = text.rfind("}")
    if end == -1 or end <= start:
        return text.strip()
    raw_json = text[start : end + 1]

    # Try to parse and clean up empty dicts in alignment arrays.
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        # Response may be truncated (LLM hit max tokens).
        # Try closing unclosed brackets/braces.
        data = _try_close_truncated_json(raw_json)
        if data is None:
            return raw_json

    for key in ("entity_alignments", "relation_alignments"):
        if key in data and isinstance(data[key], list):
            data[key] = [
                item for item in data[key]
                if isinstance(item, dict) and any(v for v in item.values())
            ]
    return json.dumps(data, ensure_ascii=False, indent=2)


def _try_close_truncated_json(text: str) -> dict | None:
    """Attempt to close a truncated JSON object by balancing brackets.

    Finds the last complete item in each array, then closes all open
    brackets and braces.
    """
    # Truncate to the last complete object in an array: find last "},".
    last_complete = text.rfind("},")
    if last_complete == -1:
        last_complete = text.rfind("}")
    if last_complete == -1:
        return None

    fragment = text[: last_complete + 1]

    # Count unbalanced openers.
    open_brackets = fragment.count("[") - fragment.count("]")
    open_braces = fragment.count("{") - fragment.count("}")

    suffix = "]" * max(0, open_brackets) + "}" * max(0, open_braces)
    try:
        return json.loads(fragment + suffix)
    except json.JSONDecodeError:
        return None


class LangChainClient(LLMClient):
    """LLM client with raw invoke, manual JSON cleaning, retries, and API key rotation."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._provider = _detect_provider(config.base_url)

        # Build list of API keys for rotation.
        self._api_keys: list[str] = []
        primary = os.environ.get(config.api_key_env, "")
        if primary:
            self._api_keys.append(primary)
        for env_name in config.api_key_envs:
            key = os.environ.get(env_name, "")
            if key and key not in self._api_keys:
                self._api_keys.append(key)
        if not self._api_keys:
            self._api_keys.append("not-needed")

        # Build a raw chat model per API key (no structured output wrapper).
        self._models: list = []
        for key in self._api_keys:
            model = _build_chat_model(config, api_key=key)
            self._models.append(model)

        self._current_key_idx = 0
        self._key_lock = asyncio.Lock()

        logger.info(
            "langchain_client_init",
            provider=self._provider,
            model=config.model,
            base_url=config.base_url,
            num_api_keys=len(self._api_keys),
        )

    def _get_model(self):
        """Get the current raw chat model."""
        return self._models[self._current_key_idx]

    async def _rotate_key(self) -> bool:
        """Rotate to the next API key. Returns False if all keys exhausted."""
        async with self._key_lock:
            next_idx = (self._current_key_idx + 1) % len(self._api_keys)
            if next_idx == self._current_key_idx and len(self._api_keys) == 1:
                return False
            self._current_key_idx = next_idx
            logger.warning(
                "api_key_rotated",
                new_key_index=next_idx,
                total_keys=len(self._api_keys),
            )
            return True

    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Send messages and return cleaned JSON string."""
        from langchain_core.messages import HumanMessage, SystemMessage

        lc_messages = []
        for msg in messages:
            if msg["role"] == "system":
                lc_messages.append(SystemMessage(content=msg["content"]))
            else:
                lc_messages.append(HumanMessage(content=msg["content"]))

        logger.debug(
            "llm_complete_start",
            model=self.config.model,
            num_messages=len(messages),
        )

        max_retries = 3 * len(self._api_keys)
        keys_tried: set[int] = set()

        for attempt in range(max_retries):
            try:
                model = self._get_model()
                ai_message = await model.ainvoke(lc_messages)
                raw_text = ai_message.content
                response_json = _clean_json_response(raw_text)

                logger.debug(
                    "llm_complete_done",
                    model=self.config.model,
                    response_length=len(response_json),
                    key_index=self._current_key_idx,
                )
                return response_json
            except Exception as e:
                err_str = str(e).lower()
                is_rate_limit = "429" in err_str or "rate" in err_str or "quota" in err_str or "resource_exhausted" in err_str
                is_timeout = "timeout" in err_str or "timed out" in err_str

                if is_rate_limit:
                    keys_tried.add(self._current_key_idx)
                    rotated = await self._rotate_key()
                    if rotated and self._current_key_idx not in keys_tried:
                        logger.warning("rate_limited_rotating", attempt=attempt + 1, new_key=self._current_key_idx)
                        await asyncio.sleep(2)
                        continue
                    keys_tried.clear()
                    wait = 2 ** (attempt // len(self._api_keys)) * 10
                    wait = min(wait, 120)
                    logger.warning("rate_limited_backoff", attempt=attempt + 1, wait=wait)
                    await asyncio.sleep(wait)
                    continue

                if is_timeout and attempt < max_retries - 1:
                    wait = 2 ** attempt * 5
                    wait = min(wait, 60)
                    logger.warning("llm_timeout_retry", attempt=attempt + 1, wait=wait)
                    await asyncio.sleep(wait)
                    continue

                logger.exception("llm_complete_error", model=self.config.model, attempt=attempt)
                raise

    async def complete_batch(
        self, message_batches: list[list[dict[str, str]]], **kwargs
    ) -> list[str]:
        """Process multiple completions concurrently with semaphore throttling."""
        logger.info(
            "llm_batch_start",
            batch_size=len(message_batches),
            concurrent_limit=self.config.concurrent_requests,
        )
        semaphore = asyncio.Semaphore(self.config.concurrent_requests)

        async def _limited_complete(messages: list[dict[str, str]]) -> str:
            async with semaphore:
                return await self.complete(messages, **kwargs)

        tasks = [_limited_complete(batch) for batch in message_batches]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        outputs: list[str] = []
        for idx, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.error("llm_batch_item_failed", index=idx, error=str(result))
                raise result
            outputs.append(result)

        logger.info("llm_batch_done", batch_size=len(outputs))
        return outputs
