"""Batch-pair alignment strategy using an LLM backend."""

from __future__ import annotations

import asyncio
import itertools
import json
import random
import time
from pathlib import Path

import structlog
from tqdm import tqdm

from kg_fusion.alignment.base import AlignmentStrategy
from kg_fusion.alignment.graph_partitioner import GraphPartitioner
from kg_fusion.alignment.prompt_builder import PromptBuilder
from kg_fusion.alignment.response_parser import ResponseParser
from kg_fusion.core.alignment import AlignmentMap, AlignmentPair
from kg_fusion.core.config import PartitionConfig
from kg_fusion.core.knowledge_graph import KnowledgeGraph, Triple
from kg_fusion.llm.base import LLMClient
from kg_fusion.llm.cache import LLMCache
from kg_fusion.text.base import TextConverter

logger = structlog.get_logger(__name__)


class BatchPairAligner(AlignmentStrategy):
    """Align two knowledge graphs by comparing batches of triples via an LLM.

    Processes batch pairs **one at a time** (or with bounded concurrency),
    checkpointing after each successful LLM call so progress survives crashes.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        text_converter: TextConverter,
        prompt_builder: PromptBuilder,
        response_parser: ResponseParser,
        graph_partitioner: GraphPartitioner,
        partition_config: PartitionConfig,
        cache: LLMCache | None = None,
        debug_callback=None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self._llm = llm_client
        self._text = text_converter
        self._prompt = prompt_builder
        self._parser = response_parser
        self._partitioner = graph_partitioner
        self._partition_config = partition_config
        self._cache = cache
        self._debug = debug_callback
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _checkpoint_path(self) -> Path | None:
        if self._checkpoint_dir is None:
            return None
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return self._checkpoint_dir / "alignment_checkpoint.jsonl"

    def _load_checkpoint(self) -> dict[int, str]:
        """Load previously completed responses keyed by pair index."""
        path = self._checkpoint_path()
        if path is None or not path.exists():
            return {}
        completed: dict[int, str] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                completed[entry["pair_index"]] = entry["response"]
        logger.info("checkpoint_loaded", resumed_pairs=len(completed))
        return completed

    def _save_checkpoint_entry(self, pair_index: int, response: str) -> None:
        path = self._checkpoint_path()
        if path is None:
            return
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"pair_index": pair_index, "response": response}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # AlignmentStrategy interface
    # ------------------------------------------------------------------

    async def align(
        self, graph_a: KnowledgeGraph, graph_b: KnowledgeGraph
    ) -> AlignmentMap:
        """Discover alignments between *graph_a* and *graph_b*."""
        logger.info(
            "alignment_start",
            graph_a=graph_a.name,
            graph_b=graph_b.name,
            strategy=self._partition_config.strategy,
        )

        # 1. Partition both graphs.
        batches_a = self._partitioner.partition(graph_a)
        batches_b = self._partitioner.partition(graph_b)

        logger.info(
            "partitioning_complete",
            batches_a=len(batches_a),
            batches_b=len(batches_b),
        )

        # 2. Build batch-pair index list.
        batch_pairs = self._select_batch_pairs(len(batches_a), len(batches_b))

        logger.info("batch_pairs_selected", count=len(batch_pairs))

        # 3. Build label -> ID lookup dicts for resolution later.
        entity_lookup_a = self._build_entity_lookup(graph_a)
        entity_lookup_b = self._build_entity_lookup(graph_b)
        relation_lookup_a = self._build_relation_lookup(graph_a)
        relation_lookup_b = self._build_relation_lookup(graph_b)

        # 4. Load checkpoint (already completed pairs from a previous run).
        checkpoint_responses = self._load_checkpoint()

        # 5. Process batch pairs with bounded concurrency and error tolerance.
        alignment_map = AlignmentMap()
        responses: dict[int, str] = {}
        errors = 0
        skipped = 0
        _lock = asyncio.Lock()

        pbar = tqdm(total=len(batch_pairs), desc="Aligning batch pairs")

        # Pre-fill from checkpoint.
        for idx in list(checkpoint_responses):
            responses[idx] = checkpoint_responses[idx]
            pbar.update(1)
        pbar.set_postfix(done=len(responses), errors=errors, resumed=len(checkpoint_responses))

        # Build work items for uncompleted pairs.
        work_items: list[tuple[int, int, int, list[dict[str, str]]]] = []
        for idx, (i, j) in enumerate(batch_pairs):
            if idx in checkpoint_responses:
                continue
            text_a = self._text.batch_to_text(batches_a[i], graph_a.name)
            text_b = self._text.batch_to_text(batches_b[j], graph_b.name)
            messages = self._prompt.build(
                graph_a_text=text_a,
                graph_b_text=text_b,
                graph_a_name=graph_a.name,
                graph_b_name=graph_b.name,
            )
            # Check LLM cache.
            if self._cache is not None:
                cached = self._cache.get(messages, model="", temperature=0.0)
                if cached is not None:
                    responses[idx] = cached
                    self._save_checkpoint_entry(idx, cached)
                    pbar.update(1)
                    pbar.set_postfix(done=len(responses), errors=errors)
                    continue
            work_items.append((idx, i, j, messages))

        logger.info(
            "work_items",
            total=len(batch_pairs),
            from_checkpoint=len(checkpoint_responses),
            from_cache=len(responses) - len(checkpoint_responses),
            to_process=len(work_items),
        )

        # Process with bounded concurrency.
        semaphore = asyncio.Semaphore(self._llm.config.concurrent_requests)

        async def _process_one(idx: int, i: int, j: int, messages: list[dict[str, str]]) -> None:
            nonlocal errors, skipped
            async with semaphore:
                t0 = time.time()
                try:
                    response = await self._llm.complete(messages)
                except Exception as e:
                    async with _lock:
                        errors += 1
                        skipped += 1
                    logger.warning(
                        "batch_pair_error",
                        pair_index=idx,
                        batch_a=i,
                        batch_b=j,
                        error=str(e)[:200],
                        errors_so_far=errors,
                    )
                    pbar.update(1)
                    pbar.set_postfix(done=len(responses), errors=errors, skipped=skipped)
                    return
                elapsed = time.time() - t0

                async with _lock:
                    responses[idx] = response
                    self._save_checkpoint_entry(idx, response)
                    if self._cache is not None:
                        self._cache.set(messages, model="", temperature=0.0, response=response)

                logger.debug(
                    "batch_pair_llm_done",
                    pair_index=idx,
                    batch_a=i,
                    batch_b=j,
                    elapsed=round(elapsed, 1),
                    progress=f"{len(responses)}/{len(batch_pairs)}",
                )
                pbar.update(1)
                pbar.set_postfix(done=len(responses), errors=errors, skipped=skipped)

        tasks = [_process_one(idx, i, j, msgs) for idx, i, j, msgs in work_items]
        await asyncio.gather(*tasks)

        pbar.close()

        logger.info(
            "llm_calls_complete",
            total=len(batch_pairs),
            successful=len(responses),
            errors=errors,
        )

        # 6. Parse all responses and accumulate alignments.
        for idx in range(len(batch_pairs)):
            if idx not in responses:
                continue

            response = responses[idx]
            if not response:
                continue
            i, j = batch_pairs[idx]

            entity_pairs, relation_pairs = self._parser.parse(
                response,
                graph_a_name=graph_a.name,
                graph_b_name=graph_b.name,
            )

            # Debug: log full input/output for each batch pair
            if self._debug is not None:
                self._debug({
                    "event": "batch_pair_result",
                    "pair_index": idx,
                    "batch_a": i,
                    "batch_b": j,
                    "response": response,
                    "entity_alignments_found": len(entity_pairs),
                    "relation_alignments_found": len(relation_pairs),
                    "entity_alignments": [
                        {"source": p.source_label, "target": p.target_label, "confidence": p.confidence}
                        for p in entity_pairs
                    ],
                })

            # Resolve labels to IDs and add to the map.
            for pair in entity_pairs:
                resolved = self._resolve_entity_pair(
                    pair, entity_lookup_a, entity_lookup_b
                )
                if resolved is not None:
                    alignment_map.add_entity_alignment(resolved)

            for pair in relation_pairs:
                resolved = self._resolve_relation_pair(
                    pair, relation_lookup_a, relation_lookup_b
                )
                if resolved is not None:
                    alignment_map.add_relation_alignment(resolved)

        logger.info(
            "alignment_complete",
            entity_alignments=len(alignment_map.entity_alignments),
            relation_alignments=len(alignment_map.relation_alignments),
        )

        return alignment_map

    # ------------------------------------------------------------------
    # Batch-pair selection
    # ------------------------------------------------------------------

    def _select_batch_pairs(
        self, num_a: int, num_b: int
    ) -> list[tuple[int, int]]:
        """Generate the list of (batch_a_index, batch_b_index) pairs."""
        all_pairs = list(itertools.product(range(num_a), range(num_b)))

        if self._partition_config.pair_selection == "sampled":
            k = max(1, int(len(all_pairs) * self._partition_config.sample_ratio))
            if k < len(all_pairs):
                all_pairs = random.sample(all_pairs, k)
            logger.debug("sampled_pairs", total_possible=num_a * num_b, sampled=len(all_pairs))

        return all_pairs

    # ------------------------------------------------------------------
    # Label -> ID lookup construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_entity_lookup(graph: KnowledgeGraph) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for entity_id, entity in graph.entities.items():
            lookup[entity.label.lower()] = entity_id
            lookup[entity_id.lower()] = entity_id
        return lookup

    @staticmethod
    def _build_relation_lookup(graph: KnowledgeGraph) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for relation_id, relation in graph.relations.items():
            lookup[relation.label.lower()] = relation_id
            lookup[relation_id.lower()] = relation_id
        return lookup

    # ------------------------------------------------------------------
    # Label -> ID resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_entity_pair(
        pair: AlignmentPair,
        lookup_a: dict[str, str],
        lookup_b: dict[str, str],
    ) -> AlignmentPair | None:
        source_key = pair.source_label.lower()
        target_key = pair.target_label.lower()

        resolved_source = lookup_a.get(source_key)
        resolved_target = lookup_b.get(target_key)

        if resolved_source is None:
            logger.warning("entity_label_not_found", label=pair.source_label, graph="a")
            return None
        if resolved_target is None:
            logger.warning("entity_label_not_found", label=pair.target_label, graph="b")
            return None

        return AlignmentPair(
            source_id=resolved_source,
            target_id=resolved_target,
            confidence=pair.confidence,
            reason=pair.reason,
            source_label=pair.source_label,
            target_label=pair.target_label,
        )

    @staticmethod
    def _resolve_relation_pair(
        pair: AlignmentPair,
        lookup_a: dict[str, str],
        lookup_b: dict[str, str],
    ) -> AlignmentPair | None:
        source_key = pair.source_label.lower()
        target_key = pair.target_label.lower()

        resolved_source = lookup_a.get(source_key)
        resolved_target = lookup_b.get(target_key)

        if resolved_source is None:
            logger.warning("relation_label_not_found", label=pair.source_label, graph="a")
            return None
        if resolved_target is None:
            logger.warning("relation_label_not_found", label=pair.target_label, graph="b")
            return None

        return AlignmentPair(
            source_id=resolved_source,
            target_id=resolved_target,
            confidence=pair.confidence,
            reason=pair.reason,
            source_label=pair.source_label,
            target_label=pair.target_label,
        )
