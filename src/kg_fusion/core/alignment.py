"""Alignment data structures for entity/relation mappings."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AlignmentPair:
    source_id: str
    target_id: str
    confidence: float = 1.0
    reason: str = ""
    source_label: str = ""
    target_label: str = ""

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "confidence": self.confidence,
            "reason": self.reason,
            "source_label": self.source_label,
            "target_label": self.target_label,
        }

    @classmethod
    def from_dict(cls, d: dict) -> AlignmentPair:
        return cls(
            source_id=d["source_id"],
            target_id=d["target_id"],
            confidence=d.get("confidence", 1.0),
            reason=d.get("reason", ""),
            source_label=d.get("source_label", ""),
            target_label=d.get("target_label", ""),
        )


class AlignmentMap:
    """Accumulated entity and relation alignments with conflict resolution."""

    def __init__(self) -> None:
        self.entity_alignments: list[AlignmentPair] = []
        self.relation_alignments: list[AlignmentPair] = []
        self._entity_map: dict[str, list[AlignmentPair]] = {}
        self._relation_map: dict[str, list[AlignmentPair]] = {}

    def add_entity_alignment(self, pair: AlignmentPair) -> None:
        self.entity_alignments.append(pair)
        self._entity_map.setdefault(pair.source_id, []).append(pair)

    def add_relation_alignment(self, pair: AlignmentPair) -> None:
        self.relation_alignments.append(pair)
        self._relation_map.setdefault(pair.source_id, []).append(pair)

    def get_entity_mapping(self, source_id: str) -> AlignmentPair | None:
        """Get best entity mapping for a source entity (highest confidence)."""
        candidates = self._entity_map.get(source_id, [])
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.confidence)

    def get_relation_mapping(self, source_id: str) -> AlignmentPair | None:
        candidates = self._relation_map.get(source_id, [])
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.confidence)

    def resolve_conflicts(self) -> AlignmentMap:
        """Create a new AlignmentMap keeping only the highest-confidence mapping per source."""
        resolved = AlignmentMap()
        seen_entities: dict[str, AlignmentPair] = {}
        for pair in self.entity_alignments:
            existing = seen_entities.get(pair.source_id)
            if existing is None or pair.confidence > existing.confidence:
                seen_entities[pair.source_id] = pair
        for pair in seen_entities.values():
            resolved.add_entity_alignment(pair)

        seen_relations: dict[str, AlignmentPair] = {}
        for pair in self.relation_alignments:
            existing = seen_relations.get(pair.source_id)
            if existing is None or pair.confidence > existing.confidence:
                seen_relations[pair.source_id] = pair
        for pair in seen_relations.values():
            resolved.add_relation_alignment(pair)

        return resolved

    def get_resolved_entity_map(self) -> dict[str, str]:
        """Return source_id → target_id dict with conflicts resolved."""
        best: dict[str, AlignmentPair] = {}
        for pair in self.entity_alignments:
            existing = best.get(pair.source_id)
            if existing is None or pair.confidence > existing.confidence:
                best[pair.source_id] = pair
        return {src: p.target_id for src, p in best.items()}

    def merge(self, other: AlignmentMap) -> None:
        """Merge another AlignmentMap into this one."""
        for pair in other.entity_alignments:
            self.add_entity_alignment(pair)
        for pair in other.relation_alignments:
            self.add_relation_alignment(pair)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "entity_alignments": [p.to_dict() for p in self.entity_alignments],
            "relation_alignments": [p.to_dict() for p in self.relation_alignments],
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> AlignmentMap:
        data = json.loads(path.read_text(encoding="utf-8"))
        amap = cls()
        for d in data.get("entity_alignments", []):
            amap.add_entity_alignment(AlignmentPair.from_dict(d))
        for d in data.get("relation_alignments", []):
            amap.add_relation_alignment(AlignmentPair.from_dict(d))
        return amap

    def statistics(self) -> dict:
        return {
            "num_entity_alignments": len(self.entity_alignments),
            "num_relation_alignments": len(self.relation_alignments),
            "unique_source_entities": len(self._entity_map),
            "unique_source_relations": len(self._relation_map),
        }

    def __repr__(self) -> str:
        stats = self.statistics()
        return (
            f"AlignmentMap(entities={stats['num_entity_alignments']}, "
            f"relations={stats['num_relation_alignments']})"
        )
