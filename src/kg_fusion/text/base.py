"""Abstract base class for converting knowledge graph triples to text."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kg_fusion.core.knowledge_graph import Triple


class TextConverter(ABC):
    """Converts knowledge graph triples into textual representations."""

    @abstractmethod
    def triple_to_text(self, triple: Triple) -> str:
        """Convert a single triple to its text representation."""
        ...

    @abstractmethod
    def batch_to_text(self, triples: list[Triple], graph_name: str = "") -> str:
        """Convert a batch of triples to a combined text block."""
        ...
