"""LLM client interfaces."""

from kg_fusion.llm.base import LLMClient
from kg_fusion.llm.cache import LLMCache
from kg_fusion.llm.openai_compat_client import OpenAICompatClient

__all__ = ["LLMClient", "OpenAICompatClient", "LLMCache"]

try:
    from kg_fusion.llm.langchain_client import LangChainClient
    __all__.append("LangChainClient")
except ImportError:
    pass
