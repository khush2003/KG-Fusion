"""Core knowledge graph data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator


@dataclass(frozen=True)
class Entity:
    id: str
    label: str
    source_graph: str = ""

    def __str__(self) -> str:
        return self.label or self.id


@dataclass(frozen=True)
class Relation:
    id: str
    label: str
    source_graph: str = ""

    def __str__(self) -> str:
        return self.label or self.id


@dataclass(frozen=True)
class Triple:
    head: Entity
    relation: Relation
    tail: Entity

    def __str__(self) -> str:
        return f"{self.head} {self.relation} {self.tail}"


class KnowledgeGraph:
    """A knowledge graph with entity/relation dictionaries and triple list."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.entities: dict[str, Entity] = {}
        self.relations: dict[str, Relation] = {}
        self.triples: list[Triple] = []
        self._head_index: dict[str, list[int]] = {}
        self._tail_index: dict[str, list[int]] = {}
        self._relation_index: dict[str, list[int]] = {}

    def add_entity(self, entity: Entity) -> None:
        self.entities[entity.id] = entity

    def add_relation(self, relation: Relation) -> None:
        self.relations[relation.id] = relation

    def add_triple(self, triple: Triple) -> None:
        idx = len(self.triples)
        self.triples.append(triple)
        self._head_index.setdefault(triple.head.id, []).append(idx)
        self._tail_index.setdefault(triple.tail.id, []).append(idx)
        self._relation_index.setdefault(triple.relation.id, []).append(idx)
        # Auto-register entities/relations
        if triple.head.id not in self.entities:
            self.entities[triple.head.id] = triple.head
        if triple.tail.id not in self.entities:
            self.entities[triple.tail.id] = triple.tail
        if triple.relation.id not in self.relations:
            self.relations[triple.relation.id] = triple.relation

    def get_entity_triples(self, entity_id: str) -> list[Triple]:
        """Get all triples involving an entity (as head or tail)."""
        indices = set()
        indices.update(self._head_index.get(entity_id, []))
        indices.update(self._tail_index.get(entity_id, []))
        return [self.triples[i] for i in sorted(indices)]

    def get_neighborhood(self, entity_id: str, hops: int = 1) -> list[Triple]:
        """Get triples within N hops of an entity."""
        visited_entities: set[str] = {entity_id}
        collected_indices: set[int] = set()

        frontier = {entity_id}
        for _ in range(hops):
            next_frontier: set[str] = set()
            for eid in frontier:
                for idx in self._head_index.get(eid, []):
                    collected_indices.add(idx)
                    tail_id = self.triples[idx].tail.id
                    if tail_id not in visited_entities:
                        next_frontier.add(tail_id)
                for idx in self._tail_index.get(eid, []):
                    collected_indices.add(idx)
                    head_id = self.triples[idx].head.id
                    if head_id not in visited_entities:
                        next_frontier.add(head_id)
            visited_entities.update(next_frontier)
            frontier = next_frontier

        return [self.triples[i] for i in sorted(collected_indices)]

    def subgraph(self, entity_ids: set[str]) -> KnowledgeGraph:
        """Extract a subgraph containing only specified entities."""
        sg = KnowledgeGraph(name=f"{self.name}_sub")
        for triple in self.triples:
            if triple.head.id in entity_ids or triple.tail.id in entity_ids:
                sg.add_triple(triple)
        return sg

    def statistics(self) -> dict:
        return {
            "name": self.name,
            "num_entities": len(self.entities),
            "num_relations": len(self.relations),
            "num_triples": len(self.triples),
        }

    def __len__(self) -> int:
        return len(self.triples)

    def __iter__(self) -> Iterator[Triple]:
        return iter(self.triples)

    def __repr__(self) -> str:
        stats = self.statistics()
        return (
            f"KnowledgeGraph(name={self.name!r}, "
            f"entities={stats['num_entities']}, "
            f"relations={stats['num_relations']}, "
            f"triples={stats['num_triples']})"
        )
