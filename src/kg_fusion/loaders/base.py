"""Abstract base class for knowledge graph loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from kg_fusion.core.knowledge_graph import KnowledgeGraph


class KGLoader(ABC):
    """Base class that every dataset loader must implement."""

    @abstractmethod
    def load_graph(self, path: Path, graph_name: str = "") -> KnowledgeGraph:
        """Load a knowledge graph from a directory.

        Parameters
        ----------
        path:
            Path to the dataset directory.
        graph_name:
            Human-readable name assigned to the graph.

        Returns
        -------
        KnowledgeGraph
            The populated knowledge graph.
        """
        ...

    @abstractmethod
    def load_ground_truth(self, path: Path) -> list[tuple[str, str]]:
        """Load ground truth entity alignment pairs.

        Parameters
        ----------
        path:
            Path to the dataset directory.

        Returns
        -------
        list[tuple[str, str]]
            Pairs of ``(source_entity_id, target_entity_id)``.
        """
        ...
