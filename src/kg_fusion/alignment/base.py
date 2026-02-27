"""Abstract base class for alignment strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kg_fusion.core.alignment import AlignmentMap
from kg_fusion.core.knowledge_graph import KnowledgeGraph


class AlignmentStrategy(ABC):
    """Interface for discovering entity and relation alignments between two KGs."""

    @abstractmethod
    async def align(
        self, graph_a: KnowledgeGraph, graph_b: KnowledgeGraph
    ) -> AlignmentMap:
        """Align entities and relations across *graph_a* and *graph_b*.

        Returns an :class:`AlignmentMap` containing all discovered
        entity and relation alignment pairs.
        """
        ...
