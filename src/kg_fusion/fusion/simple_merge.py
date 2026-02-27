"""Simple merge fusion strategy."""

from __future__ import annotations

import structlog

from kg_fusion.core.alignment import AlignmentMap, AlignmentPair
from kg_fusion.core.knowledge_graph import Entity, KnowledgeGraph, Relation, Triple
from kg_fusion.fusion.base import FusionStrategy

logger = structlog.get_logger(__name__)


class SimpleMergeFusion(FusionStrategy):
    """Merge two graphs by unifying aligned entities/relations and copying all triples.

    Aligned entities receive a combined label (e.g. ``"Beijing/北京"``).  Triples
    from the second graph are remapped so that aligned IDs point to their
    unified counterparts in the merged graph.  Provenance is preserved via each
    entity's ``source_graph`` field.
    """

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_resolved_relation_map(alignment: AlignmentMap) -> dict[str, str]:
        """Resolve relation alignments the same way entities are resolved."""
        best: dict[str, AlignmentPair] = {}
        for pair in alignment.relation_alignments:
            existing = best.get(pair.source_id)
            if existing is None or pair.confidence > existing.confidence:
                best[pair.source_id] = pair
        return {src: p.target_id for src, p in best.items()}

    @staticmethod
    def _combined_label(label_a: str, label_b: str) -> str:
        """Combine two labels, avoiding duplication."""
        if label_a == label_b:
            return label_a
        return f"{label_a}/{label_b}"

    # ------------------------------------------------------------------
    # main logic
    # ------------------------------------------------------------------

    def fuse(
        self,
        graph_a: KnowledgeGraph,
        graph_b: KnowledgeGraph,
        alignment: AlignmentMap,
    ) -> KnowledgeGraph:
        entity_map = alignment.get_resolved_entity_map()       # source_id -> target_id
        relation_map = self._build_resolved_relation_map(alignment)

        merged = KnowledgeGraph(name=f"{graph_a.name}+{graph_b.name}")

        # Reverse maps: target_id -> source_id (for label merging)
        entity_rev: dict[str, str] = {v: k for k, v in entity_map.items()}
        relation_rev: dict[str, str] = {v: k for k, v in relation_map.items()}

        # ----------------------------------------------------------
        # 1. Copy all entities from graph_a
        # ----------------------------------------------------------
        for eid, entity in graph_a.entities.items():
            merged.add_entity(entity)

        # ----------------------------------------------------------
        # 2. Copy entities from graph_b, unifying aligned ones
        # ----------------------------------------------------------
        for eid, entity in graph_b.entities.items():
            if eid in entity_rev:
                # This target entity is aligned with a source entity
                source_id = entity_rev[eid]
                source_entity = graph_a.entities.get(source_id)
                label = (
                    self._combined_label(source_entity.label, entity.label)
                    if source_entity
                    else entity.label
                )
                unified = Entity(
                    id=entity.id,
                    label=label,
                    source_graph=entity.source_graph,
                )
                merged.add_entity(unified)
            elif eid not in merged.entities:
                merged.add_entity(entity)

        # ----------------------------------------------------------
        # 3. Copy all relations from graph_a
        # ----------------------------------------------------------
        for rid, relation in graph_a.relations.items():
            merged.add_relation(relation)

        # ----------------------------------------------------------
        # 4. Copy relations from graph_b, unifying aligned ones
        # ----------------------------------------------------------
        for rid, relation in graph_b.relations.items():
            if rid in relation_rev:
                source_id = relation_rev[rid]
                source_relation = graph_a.relations.get(source_id)
                label = (
                    self._combined_label(source_relation.label, relation.label)
                    if source_relation
                    else relation.label
                )
                unified = Relation(
                    id=relation.id,
                    label=label,
                    source_graph=relation.source_graph,
                )
                merged.add_relation(unified)
            elif rid not in merged.relations:
                merged.add_relation(relation)

        # ----------------------------------------------------------
        # 5. Copy all triples from graph_a
        # ----------------------------------------------------------
        for triple in graph_a.triples:
            merged.add_triple(triple)

        # ----------------------------------------------------------
        # 6. Copy triples from graph_b, remapping aligned IDs
        # ----------------------------------------------------------
        remapped_count = 0
        for triple in graph_b.triples:
            head = self._resolve_entity(triple.head, entity_map, merged)
            tail = self._resolve_entity(triple.tail, entity_map, merged)
            rel = self._resolve_relation(triple.relation, relation_map, merged)

            if (
                head.id != triple.head.id
                or tail.id != triple.tail.id
                or rel.id != triple.relation.id
            ):
                remapped_count += 1

            merged.add_triple(Triple(head=head, relation=rel, tail=tail))

        logger.info(
            "fusion.simple_merge.complete",
            graph_a=graph_a.name,
            graph_b=graph_b.name,
            entity_alignments=len(entity_map),
            relation_alignments=len(relation_map),
            remapped_triples=remapped_count,
            **merged.statistics(),
        )
        return merged

    # ------------------------------------------------------------------
    # resolution helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_entity(
        entity: Entity,
        entity_map: dict[str, str],
        merged: KnowledgeGraph,
    ) -> Entity:
        """Return the unified entity if *entity* is a source of an alignment."""
        target_id = entity_map.get(entity.id)
        if target_id is not None and target_id in merged.entities:
            return merged.entities[target_id]
        return entity

    @staticmethod
    def _resolve_relation(
        relation: Relation,
        relation_map: dict[str, str],
        merged: KnowledgeGraph,
    ) -> Relation:
        target_id = relation_map.get(relation.id)
        if target_id is not None and target_id in merged.relations:
            return merged.relations[target_id]
        return relation
