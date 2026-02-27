"""Abstract base class for LLM clients."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Interface for language-model completion backends."""

    @abstractmethod
    async def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Send messages and get completion text."""
        ...

    @abstractmethod
    async def complete_batch(
        self, message_batches: list[list[dict[str, str]]], **kwargs
    ) -> list[str]:
        """Process multiple completions concurrently."""
        ...
