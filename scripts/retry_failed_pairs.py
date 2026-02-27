"""Retry failed/missing batch pairs from a completed pipeline run.

Reads the checkpoint file to find which pair indices are missing,
rebuilds the prompts for those pairs using the same partitioning,
calls the LLM with raw invoke (no structured output), and appends
successful results to the checkpoint.

Usage:
    python scripts/retry_failed_pairs.py --config configs/experiments/dbp15k_zh_en.yaml
    python scripts/retry_failed_pairs.py --config configs/experiments/dbp15k_zh_en.yaml --max-retries 2
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import time
from pathlib import Path

import structlog
from tqdm import tqdm

structlog.configure(
    processors=[
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO+
)
log = structlog.get_logger()


def main():
    parser = argparse.ArgumentParser(description="Retry failed batch pairs")
    parser.add_argument("--config", required=True, help="Experiment config YAML")
    parser.add_argument("--max-retries", type=int, default=2, help="Max retries per pair")
    parser.add_argument("--concurrent", type=int, default=0, help="Override concurrent requests (0=use config)")
    args = parser.parse_args()

    asyncio.run(_run(args))


async def _run(args):
    from kg_fusion.core.config import PipelineConfig
    from kg_fusion.core.knowledge_graph import KnowledgeGraph
    from kg_fusion.alignment.graph_partitioner import GraphPartitioner
    from kg_fusion.alignment.prompt_builder import PromptBuilder
    from kg_fusion.text.simple_converter import SimpleTextConverter
    from kg_fusion.loaders.registry import get_loader
    from kg_fusion.llm.cache import LLMCache

    # Load config.
    config = PipelineConfig.from_yaml(args.config)
    results_dir = Path(config.results_dir)
    checkpoint_path = results_dir / "checkpoints" / "alignment_checkpoint.jsonl"

    if not checkpoint_path.exists():
        log.error("no_checkpoint", path=str(checkpoint_path))
        return

    # Load completed pair indices from checkpoint.
    completed: set[int] = set()
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            completed.add(entry["pair_index"])
    log.info("checkpoint_loaded", completed=len(completed))

    # Load graphs to rebuild prompts.
    graph_cfg = config.graphs[0]
    loader = get_loader(graph_cfg.format)

    if graph_cfg.format == "dbp15k":
        from kg_fusion.loaders.dbp15k_loader import DBP15KLoader
        assert isinstance(loader, DBP15KLoader)
        g1, g2, _ = loader.load_pair(
            Path(graph_cfg.path),
            split=graph_cfg.split,
            use_full_ground_truth=config.evaluation.use_full_ground_truth,
        )
        g1_name = graph_cfg.name or "graph_1"
        g2_name = graph_cfg.name or "graph_2"
        g1.name = g1_name
        g2.name = g2_name
        graphs = [g1, g2]
    else:
        raise NotImplementedError("Retry only supports dbp15k format currently")

    graph_a, graph_b = graphs[0], graphs[1]

    # Rebuild partitions (deterministic given same config).
    partitioner = GraphPartitioner(config.partition)
    batches_a = partitioner.partition(graph_a)
    batches_b = partitioner.partition(graph_b)

    # Rebuild batch pair list.
    all_pairs = list(itertools.product(range(len(batches_a)), range(len(batches_b))))
    if config.partition.pair_selection == "sampled":
        import random
        k = max(1, int(len(all_pairs) * config.partition.sample_ratio))
        if k < len(all_pairs):
            all_pairs = random.sample(all_pairs, k)

    total_pairs = len(all_pairs)
    missing = [idx for idx in range(total_pairs) if idx not in completed]
    log.info("pairs_to_retry", total=total_pairs, completed=len(completed), missing=len(missing))

    if not missing:
        log.info("all_pairs_complete")
        return

    # Build LLM client and helpers.
    from kg_fusion.llm.langchain_client import LangChainClient
    llm_client = LangChainClient(config.llm)
    text_converter = SimpleTextConverter()
    prompt_builder = PromptBuilder(config.prompt.template_path)
    cache = LLMCache(config.cache_dir)

    concurrent = args.concurrent if args.concurrent > 0 else config.llm.concurrent_requests
    semaphore = asyncio.Semaphore(concurrent)
    lock = asyncio.Lock()

    # Build prompts for missing pairs.
    work_items: list[tuple[int, int, int, list[dict[str, str]]]] = []
    cache_hits = 0
    for idx in missing:
        i, j = all_pairs[idx]
        text_a = text_converter.batch_to_text(batches_a[i], graph_a.name)
        text_b = text_converter.batch_to_text(batches_b[j], graph_b.name)
        messages = prompt_builder.build(
            graph_a_text=text_a,
            graph_b_text=text_b,
            graph_a_name=graph_a.name,
            graph_b_name=graph_b.name,
        )
        # Check cache first.
        cached = cache.get(messages, model="", temperature=0.0)
        if cached is not None:
            # Write to checkpoint immediately.
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"pair_index": idx, "response": cached}, ensure_ascii=False) + "\n")
            cache_hits += 1
            continue
        work_items.append((idx, i, j, messages))

    log.info("work_plan", cache_hits=cache_hits, to_call=len(work_items))

    if not work_items:
        log.info("all_retries_resolved_from_cache")
        cache.close()
        return

    # Process with bounded concurrency.
    success = 0
    errors = 0
    max_retries = args.max_retries
    pbar = tqdm(total=len(work_items), desc="Retrying failed pairs")

    async def _process_one(idx: int, i: int, j: int, messages: list[dict[str, str]]) -> None:
        nonlocal success, errors
        async with semaphore:
            for attempt in range(max_retries):
                try:
                    response = await llm_client.complete(messages)
                    async with lock:
                        with checkpoint_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"pair_index": idx, "response": response}, ensure_ascii=False) + "\n")
                        cache.set(messages, model="", temperature=0.0, response=response)
                        success += 1
                    log.debug("retry_success", pair_index=idx, batch_a=i, batch_b=j, attempt=attempt + 1)
                    pbar.update(1)
                    pbar.set_postfix(ok=success, err=errors)
                    return
                except Exception as e:
                    if attempt < max_retries - 1:
                        log.warning("retry_attempt_failed", pair_index=idx, attempt=attempt + 1, error=str(e)[:150])
                        await asyncio.sleep(5 * (attempt + 1))
                    else:
                        async with lock:
                            errors += 1
                        log.error("retry_exhausted", pair_index=idx, error=str(e)[:200])
                        pbar.update(1)
                        pbar.set_postfix(ok=success, err=errors)

    tasks = [_process_one(idx, i, j, msgs) for idx, i, j, msgs in work_items]
    await asyncio.gather(*tasks)
    pbar.close()

    cache.close()
    log.info("retry_complete", success=success, errors=errors, cache_hits=cache_hits)


if __name__ == "__main__":
    main()
