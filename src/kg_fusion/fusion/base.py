"""Abstract base class for graph fusion strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kg_fusion.core.alignment import AlignmentMap
from kg_fusion.core.knowledge_graph import KnowledgeGraph


class FusionStrategy(ABC):
    """Base class that all fusion strategies must implement."""

    @abstractmethod
    def fuse(
        self,
        graph_a: KnowledgeGraph,
        graph_b: KnowledgeGraph,
        alignment: AlignmentMap,
    ) -> KnowledgeGraph:
        """Fuse two knowledge graphs using the provided alignment.

        Parameters
        ----------
        graph_a:
            First (source) knowledge graph.
        graph_b:
            Second (target) knowledge graph.
        alignment:
            Entity and relation alignments between the two graphs.

        Returns
        -------
        KnowledgeGraph
            A new, merged knowledge graph.
        """
        ...
