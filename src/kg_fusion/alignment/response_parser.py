"""Parse LLM alignment responses into structured AlignmentPair objects."""

from __future__ import annotations

import json
import re

import structlog

from kg_fusion.core.alignment import AlignmentPair

logger = structlog.get_logger(__name__)

# Pattern to extract JSON from markdown fenced code blocks.
_CODE_BLOCK_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL
)


class ResponseParser:
    """Extract entity and relation alignments from raw LLM text.

    The parser is lenient: it handles JSON wrapped in markdown code
    fences, bare JSON arrays or objects, and objects with explicit
    ``entity_alignments`` / ``relation_alignments`` keys.  When the
    response is malformed it attempts partial extraction and logs
    warnings via :mod:`structlog`.

    Parsed items are returned as :class:`AlignmentPair` instances.
    Because the LLM operates on textual labels (not internal IDs), the
    parser stores whatever the LLM provides in **both** the ``source_id``
    / ``target_id`` *and* ``source_label`` / ``target_label`` fields.
    The caller is responsible for resolving labels to real graph IDs.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(
        self,
        response: str,
        graph_a_name: str,
        graph_b_name: str,
    ) -> tuple[list[AlignmentPair], list[AlignmentPair]]:
        """Parse *response* into entity and relation alignment lists.

        Returns ``(entity_alignments, relation_alignments)``.
        """
        json_obj = self._extract_json(response)

        if json_obj is None:
            logger.warning(
                "response_parse_failed",
                reason="no valid JSON found in response",
                response_preview=response[:200],
            )
            return [], []

        return self._interpret(json_obj, graph_a_name, graph_b_name)

    # ------------------------------------------------------------------
    # JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json(text: str) -> dict | list | None:
        """Try several strategies to pull JSON from *text*."""
        # 1. Try markdown code-block extraction.
        match = _CODE_BLOCK_RE.search(text)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # 2. Try parsing the whole response as JSON.
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 3. Try to find the first '{' or '[' and parse from there.
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = text.find(start_char)
            if start == -1:
                continue
            end = text.rfind(end_char)
            if end == -1 or end <= start:
                continue
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

        # 4. Try closing truncated JSON (LLM hit max tokens).
        start = text.find("{")
        if start != -1:
            fragment = text[start:]
            # Find the last complete item boundary.
            last_complete = fragment.rfind("},")
            if last_complete == -1:
                last_complete = fragment.rfind("}")
            if last_complete != -1:
                truncated = fragment[: last_complete + 1]
                open_brackets = truncated.count("[") - truncated.count("]")
                open_braces = truncated.count("{") - truncated.count("}")
                suffix = "]" * max(0, open_brackets) + "}" * max(0, open_braces)
                try:
                    return json.loads(truncated + suffix)
                except json.JSONDecodeError:
                    pass

        return None

    # ------------------------------------------------------------------
    # Interpretation of parsed JSON
    # ------------------------------------------------------------------

    def _interpret(
        self,
        data: dict | list,
        graph_a_name: str,
        graph_b_name: str,
    ) -> tuple[list[AlignmentPair], list[AlignmentPair]]:
        """Convert parsed JSON into alignment pair lists."""
        entity_alignments: list[AlignmentPair] = []
        relation_alignments: list[AlignmentPair] = []

        if isinstance(data, dict):
            # Structured response with explicit keys.
            raw_entities = data.get("entity_alignments", [])
            raw_relations = data.get("relation_alignments", [])

            if not isinstance(raw_entities, list):
                logger.warning("unexpected_entity_alignments_type", type=type(raw_entities).__name__)
                raw_entities = []
            if not isinstance(raw_relations, list):
                logger.warning("unexpected_relation_alignments_type", type=type(raw_relations).__name__)
                raw_relations = []

            # If the dict has neither key, it might be a single alignment item.
            if not raw_entities and not raw_relations:
                pair = self._parse_entity_item(data, graph_a_name, graph_b_name)
                if pair is not None:
                    entity_alignments.append(pair)
                    return entity_alignments, relation_alignments

            for item in raw_entities:
                pair = self._parse_entity_item(item, graph_a_name, graph_b_name)
                if pair is not None:
                    entity_alignments.append(pair)

            for item in raw_relations:
                pair = self._parse_relation_item(item, graph_a_name, graph_b_name)
                if pair is not None:
                    relation_alignments.append(pair)

        elif isinstance(data, list):
            # Flat list -- assume entity alignments unless items have
            # a ``relation_a`` / ``relation_b`` key.
            for item in data:
                if not isinstance(item, dict):
                    logger.warning("skipping_non_dict_item", item=item)
                    continue

                if "relation_a" in item or "relation_b" in item:
                    pair = self._parse_relation_item(item, graph_a_name, graph_b_name)
                    if pair is not None:
                        relation_alignments.append(pair)
                else:
                    pair = self._parse_entity_item(item, graph_a_name, graph_b_name)
                    if pair is not None:
                        entity_alignments.append(pair)

        return entity_alignments, relation_alignments

    # ------------------------------------------------------------------
    # Item-level parsers
    # ------------------------------------------------------------------

    def _parse_entity_item(
        self, item: dict, graph_a_name: str, graph_b_name: str
    ) -> AlignmentPair | None:
        """Parse a single entity alignment dict into an :class:`AlignmentPair`.

        Accepts several key naming conventions the LLM might use:
        ``entity_a`` / ``entity_b``, ``source`` / ``target``,
        ``entity_1`` / ``entity_2``, ``source_entity`` / ``target_entity``.
        """
        if not isinstance(item, dict):
            logger.warning("entity_item_not_dict", item=item)
            return None

        source = self._pick_key(
            item,
            "entity_a", "source", "entity_1", "source_entity", "name_a",
        )
        target = self._pick_key(
            item,
            "entity_b", "target", "entity_2", "target_entity", "name_b",
        )

        if source is None or target is None:
            logger.warning(
                "entity_item_missing_keys",
                keys=list(item.keys()),
                graph_a=graph_a_name,
                graph_b=graph_b_name,
            )
            return None

        source_str = str(source)
        target_str = str(target)
        confidence = self._parse_confidence(item.get("confidence", 1.0))
        reason = str(item.get("reason", ""))

        return AlignmentPair(
            source_id=source_str,
            target_id=target_str,
            confidence=confidence,
            reason=reason,
            source_label=source_str,
            target_label=target_str,
        )

    def _parse_relation_item(
        self, item: dict, graph_a_name: str, graph_b_name: str
    ) -> AlignmentPair | None:
        """Parse a single relation alignment dict."""
        if not isinstance(item, dict):
            logger.warning("relation_item_not_dict", item=item)
            return None

        source = self._pick_key(
            item,
            "relation_a", "source", "relation_1", "source_relation", "name_a",
        )
        target = self._pick_key(
            item,
            "relation_b", "target", "relation_2", "target_relation", "name_b",
        )

        if source is None or target is None:
            logger.warning(
                "relation_item_missing_keys",
                keys=list(item.keys()),
                graph_a=graph_a_name,
                graph_b=graph_b_name,
            )
            return None

        source_str = str(source)
        target_str = str(target)
        confidence = self._parse_confidence(item.get("confidence", 1.0))
        reason = str(item.get("reason", ""))

        return AlignmentPair(
            source_id=source_str,
            target_id=target_str,
            confidence=confidence,
            reason=reason,
            source_label=source_str,
            target_label=target_str,
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_key(d: dict, *candidates: str) -> str | None:
        """Return the value of the first key found in *d*."""
        for key in candidates:
            if key in d:
                return d[key]
        return None

    @staticmethod
    def _parse_confidence(value: object) -> float:
        """Coerce *value* to a float in [0, 1], falling back to 1.0."""
        try:
            conf = float(value)  # type: ignore[arg-type]
            return max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            return 1.0
