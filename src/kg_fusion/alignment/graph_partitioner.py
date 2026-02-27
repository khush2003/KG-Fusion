"""Partition a knowledge graph's triples into manageable batches."""

from __future__ import annotations

import random
from collections import defaultdict, deque

import structlog

from kg_fusion.core.config import PartitionConfig
from kg_fusion.core.knowledge_graph import KnowledgeGraph, Triple

logger = structlog.get_logger(__name__)


class GraphPartitioner:
    """Split a :class:`KnowledgeGraph` into batches of triples.

    Supports three partitioning strategies controlled by
    :pyattr:`PartitionConfig.strategy`:

    * **random** -- shuffle triples and cut into equal-sized chunks.
    * **entity_centric** -- group triples by head entity so each batch
      contains complete entity neighbourhoods.
    * **connected_component** -- find connected components via BFS and
      emit one batch per component (large components are sub-split).
    """

    def __init__(self, config: PartitionConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def partition(self, graph: KnowledgeGraph) -> list[list[Triple]]:
        """Return *graph*'s triples split into batches."""
        strategy = self._config.strategy
        batch_size = self._config.batch_size

        if strategy == "random":
            return self._random(graph.triples, batch_size)
        if strategy == "entity_centric":
            return self._entity_centric(graph, batch_size)
        if strategy == "connected_component":
            return self._connected_component(graph, batch_size)

        raise ValueError(f"Unknown partitioning strategy: {strategy!r}")

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _random(triples: list[Triple], batch_size: int) -> list[list[Triple]]:
        """Shuffle triples and split into equal-sized chunks."""
        shuffled = list(triples)
        random.shuffle(shuffled)
        return [
            shuffled[i : i + batch_size]
            for i in range(0, len(shuffled), batch_size)
        ]

    @staticmethod
    def _entity_centric(graph: KnowledgeGraph, batch_size: int) -> list[list[Triple]]:
        """Group triples by head entity, packing entity groups into batches.

        Each batch contains all triples for a set of entities, ensuring the
        LLM sees complete entity neighbourhoods.  No single entity group will
        be split across batches (unless the group itself exceeds *batch_size*,
        in which case it becomes its own batch).
        """
        # Build head-entity -> triples mapping.
        entity_groups: dict[str, list[Triple]] = defaultdict(list)
        for triple in graph.triples:
            entity_groups[triple.head.id].append(triple)

        batches: list[list[Triple]] = []
        current_batch: list[Triple] = []

        for _entity_id, group_triples in entity_groups.items():
            # If adding this group would exceed the limit, flush the
            # current batch first (unless it is empty).
            if current_batch and len(current_batch) + len(group_triples) > batch_size:
                batches.append(current_batch)
                current_batch = []

            # If the group itself is larger than batch_size, emit it as
            # one (or more) standalone batches.
            if len(group_triples) > batch_size:
                for i in range(0, len(group_triples), batch_size):
                    batches.append(group_triples[i : i + batch_size])
            else:
                current_batch.extend(group_triples)

        if current_batch:
            batches.append(current_batch)

        return batches

    @staticmethod
    def _connected_component(
        graph: KnowledgeGraph, batch_size: int
    ) -> list[list[Triple]]:
        """Find connected components via BFS and return each as a batch.

        Triples are treated as undirected edges between their head and tail
        entities.  Large components that exceed *batch_size* are sub-split
        into chunks of at most *batch_size* triples.
        """
        # Build adjacency list (undirected) from entities.
        adj: dict[str, set[str]] = defaultdict(set)
        entity_triples: dict[str, list[Triple]] = defaultdict(list)

        for triple in graph.triples:
            h, t = triple.head.id, triple.tail.id
            adj[h].add(t)
            adj[t].add(h)
            entity_triples[h].append(triple)

        visited: set[str] = set()
        batches: list[list[Triple]] = []

        for start in adj:
            if start in visited:
                continue

            # BFS to collect the full component.
            component_entities: list[str] = []
            queue: deque[str] = deque([start])
            visited.add(start)

            while queue:
                node = queue.popleft()
                component_entities.append(node)
                for neighbour in adj[node]:
                    if neighbour not in visited:
                        visited.add(neighbour)
                        queue.append(neighbour)

            # Gather all triples whose head belongs to this component.
            component_triples: list[Triple] = []
            seen_triples: set[int] = set()
            for eid in component_entities:
                for triple in entity_triples[eid]:
                    tid = id(triple)
                    if tid not in seen_triples:
                        seen_triples.add(tid)
                        component_triples.append(triple)

            # Sub-split large components.
            if len(component_triples) <= batch_size:
                batches.append(component_triples)
            else:
                for i in range(0, len(component_triples), batch_size):
                    batches.append(component_triples[i : i + batch_size])

        return batches
