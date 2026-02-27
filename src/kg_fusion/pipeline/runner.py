"""Pipeline orchestrator for N-graph iterative fusion."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import structlog

from kg_fusion.alignment.batch_pair_aligner import BatchPairAligner
from kg_fusion.alignment.graph_partitioner import GraphPartitioner
from kg_fusion.alignment.prompt_builder import PromptBuilder
from kg_fusion.alignment.response_parser import ResponseParser
from kg_fusion.core.alignment import AlignmentMap
from kg_fusion.core.config import PipelineConfig
from kg_fusion.core.knowledge_graph import KnowledgeGraph
from kg_fusion.evaluation.evaluator import Evaluator
from kg_fusion.fusion.simple_merge import SimpleMergeFusion
from kg_fusion.llm.cache import LLMCache
from kg_fusion.loaders.registry import get_loader
from kg_fusion.text.simple_converter import SimpleTextConverter

log = structlog.get_logger()


def _build_llm_client(config: PipelineConfig):
    """Build the appropriate LLM client based on config."""
    try:
        from kg_fusion.llm.langchain_client import LangChainClient
        return LangChainClient(config.llm)
    except ImportError:
        log.warning("langchain not available, falling back to openai_compat_client")
        from kg_fusion.llm.openai_compat_client import OpenAICompatClient
        return OpenAICompatClient(config.llm)


class PipelineRunner:
    """Full pipeline: Load → Partition → Align → Evaluate → Fuse → Repeat."""

    def __init__(self, config: PipelineConfig, debug: bool = False) -> None:
        self.config = config
        self.debug = debug
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._debug_log_path = self.results_dir / "debug_log.jsonl" if debug else None

    def _debug_write(self, entry: dict) -> None:
        """Append a debug entry to the JSONL log."""
        if self._debug_log_path is None:
            return
        with self._debug_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    async def run(self) -> dict:
        """Execute the full pipeline."""
        start_time = time.time()
        log.info("pipeline.start", name=self.config.name, num_graphs=len(self.config.graphs))

        if self.debug:
            log.info("pipeline.debug_mode", log_path=str(self._debug_log_path))
            self._debug_write({"event": "pipeline_start", "config": self.config.model_dump()})

        # Initialize components
        llm_client = _build_llm_client(self.config)
        cache = LLMCache(self.config.cache_dir)
        text_converter = SimpleTextConverter()
        partitioner = GraphPartitioner(self.config.partition)
        prompt_builder = PromptBuilder(self.config.prompt.template_path)
        response_parser = ResponseParser()
        evaluator = Evaluator(self.config.evaluation)

        aligner = BatchPairAligner(
            llm_client=llm_client,
            text_converter=text_converter,
            prompt_builder=prompt_builder,
            response_parser=response_parser,
            graph_partitioner=partitioner,
            partition_config=self.config.partition,
            cache=cache,
            debug_callback=self._debug_write if self.debug else None,
            checkpoint_dir=self.results_dir / "checkpoints",
        )

        fusion = SimpleMergeFusion()

        # Load all graphs
        graphs: list[KnowledgeGraph] = []
        ground_truths: list[list[tuple[str, str]]] = []

        for i, graph_cfg in enumerate(self.config.graphs):
            loader = get_loader(graph_cfg.format)
            path = Path(graph_cfg.path)

            if graph_cfg.format == "dbp15k":
                from kg_fusion.loaders.dbp15k_loader import DBP15KLoader

                assert isinstance(loader, DBP15KLoader)
                g1, g2, gt = loader.load_pair(
                    path,
                    split=graph_cfg.split,
                    use_full_ground_truth=self.config.evaluation.use_full_ground_truth,
                )
                g1_name = graph_cfg.name or f"graph_{i * 2 + 1}"
                g2_name = graph_cfg.name or f"graph_{i * 2 + 2}"
                g1 = _rename_graph(g1, g1_name)
                g2 = _rename_graph(g2, g2_name)
                graphs.extend([g1, g2])
                ground_truths.append(gt)
                log.info(
                    "pipeline.loaded_pair",
                    graph_1=g1.statistics(),
                    graph_2=g2.statistics(),
                    ground_truth_pairs=len(gt),
                )
            else:
                g = loader.load_graph(path, graph_name=graph_cfg.name or f"graph_{i}")
                graphs.append(g)
                gt = loader.load_ground_truth(path)
                ground_truths.append(gt)
                log.info("pipeline.loaded_graph", graph=g.statistics())

        if len(graphs) < 2:
            raise ValueError("Need at least 2 graphs for fusion")

        # Iterative pairwise fusion
        all_results: list[dict] = []
        combined = graphs[0]

        for step_idx in range(1, len(graphs)):
            next_graph = graphs[step_idx]
            gt_idx = (step_idx - 1) // 2 if self.config.graphs[0].format == "dbp15k" else step_idx - 1
            gt = ground_truths[min(gt_idx, len(ground_truths) - 1)] if ground_truths else []

            log.info(
                "pipeline.step",
                step=step_idx,
                graph_a=combined.name,
                graph_b=next_graph.name,
            )

            # Align
            log.info("pipeline.aligning")
            alignment_map = await aligner.align(combined, next_graph)
            log.info("pipeline.aligned", stats=alignment_map.statistics())

            # Evaluate
            step_results = {}
            if gt:
                log.info("pipeline.evaluating")
                step_results = evaluator.evaluate(alignment_map, gt)
                log.info("pipeline.evaluated", metrics=step_results)

                run_name = f"{self.config.name}_step{step_idx}"
                evaluator.save_results(step_results, alignment_map, self.results_dir, run_name)

            # Save alignment map
            alignment_path = self.results_dir / f"{self.config.name}_step{step_idx}_alignments.json"
            alignment_map.save(alignment_path)

            # Fuse
            log.info("pipeline.fusing")
            combined = fusion.fuse(combined, next_graph, alignment_map)
            log.info("pipeline.fused", stats=combined.statistics())

            all_results.append(
                {
                    "step": step_idx,
                    "graph_a": graphs[step_idx - 1].name if step_idx == 1 else f"combined_step{step_idx - 1}",
                    "graph_b": next_graph.name,
                    "alignment_stats": alignment_map.statistics(),
                    "metrics": step_results,
                    "fused_stats": combined.statistics(),
                }
            )

        elapsed = time.time() - start_time
        cache.close()

        summary = {
            "pipeline": self.config.name,
            "elapsed_seconds": round(elapsed, 2),
            "steps": all_results,
        }

        # Save summary
        summary_path = self.results_dir / f"{self.config.name}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("pipeline.complete", elapsed=round(elapsed, 2), summary_path=str(summary_path))

        if self.debug:
            self._debug_write({"event": "pipeline_complete", "summary": summary})
            log.info("pipeline.debug_log_saved", path=str(self._debug_log_path))

        return summary


def _rename_graph(graph: KnowledgeGraph, name: str) -> KnowledgeGraph:
    """Set the name of a graph (mutates in place)."""
    graph.name = name
    return graph
