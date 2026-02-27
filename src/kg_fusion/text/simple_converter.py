"""Simple text converter that produces plain-text triple representations."""

from __future__ import annotations

from kg_fusion.core.knowledge_graph import Triple
from kg_fusion.text.base import TextConverter


class SimpleTextConverter(TextConverter):
    """Converts triples to simple ``head relation tail`` text lines."""

    def triple_to_text(self, triple: Triple) -> str:
        """Return ``"head_label relation_label tail_label"``."""
        return f"{triple.head.label} {triple.relation.label} {triple.tail.label}"

    def batch_to_text(self, triples: list[Triple], graph_name: str = "") -> str:
        """Return newline-joined triple texts, each prefixed with ``"- "``.

        If *graph_name* is provided, a header line is prepended.
        """
        lines: list[str] = []
        if graph_name:
            lines.append(f"Graph: {graph_name}")
        for triple in triples:
            lines.append(f"- {self.triple_to_text(triple)}")
        return "\n".join(lines)
