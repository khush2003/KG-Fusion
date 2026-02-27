"""High-level evaluator that computes all alignment metrics."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from kg_fusion.core.alignment import AlignmentMap
from kg_fusion.core.config import EvaluationConfig
from kg_fusion.evaluation.metrics import (
    compute_f1,
    compute_hits_at_k,
    compute_mrr,
    compute_precision,
    compute_recall,
)

logger = structlog.get_logger(__name__)


class Evaluator:
    """Evaluate an :class:`AlignmentMap` against ground-truth pairs.

    Parameters
    ----------
    config:
        Evaluation configuration (defines which Hits@k values to report,
        etc.).
    """

    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        alignment_map: AlignmentMap,
        ground_truth: list[tuple[str, str]],
    ) -> dict:
        """Run all metrics and return a results dictionary.

        Parameters
        ----------
        alignment_map:
            The (possibly unresolved) alignment map produced by the
            alignment pipeline.
        ground_truth:
            List of ``(source_id, target_id)`` ground-truth pairs.

        Returns
        -------
        dict
            Keys include ``hits@{k}``, ``mrr``, ``precision``, ``recall``,
            ``f1``, and ``num_predicted`` / ``num_ground_truth``.
        """
        candidates = self._build_candidates(alignment_map)
        predicted = self._build_predicted(alignment_map)

        results: dict[str, object] = {}

        # Ranking metrics
        for k in self.config.hits_k:
            results[f"hits@{k}"] = compute_hits_at_k(candidates, ground_truth, k)
        results["mrr"] = compute_mrr(candidates, ground_truth)

        # Set-based metrics
        precision = compute_precision(predicted, ground_truth)
        recall = compute_recall(predicted, ground_truth)
        f1 = compute_f1(precision, recall)

        results["precision"] = precision
        results["recall"] = recall
        results["f1"] = f1

        # Counts
        results["num_predicted"] = len(predicted)
        results["num_ground_truth"] = len(ground_truth)

        logger.info("evaluation.complete", **{k: f"{v:.4f}" if isinstance(v, float) else v for k, v in results.items()})
        return results

    def save_results(
        self,
        results: dict,
        alignment_map: AlignmentMap,
        output_dir: Path,
        run_name: str,
    ) -> None:
        """Persist metrics and predicted alignments to *output_dir*.

        Creates two files:
        - ``{run_name}_metrics.json`` -- all computed metrics.
        - ``{run_name}_alignments.json`` -- the predicted alignment pairs.

        Parameters
        ----------
        results:
            The dictionary returned by :meth:`evaluate`.
        alignment_map:
            The alignment map that was evaluated.
        output_dir:
            Directory to write output files into (created if needed).
        run_name:
            Human-readable label used as file-name prefix.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # -- metrics --
        metrics_path = output_dir / f"{run_name}_metrics.json"
        metrics_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        # -- alignments --
        alignments_path = output_dir / f"{run_name}_alignments.json"
        alignment_data = {
            "entity_alignments": [p.to_dict() for p in alignment_map.entity_alignments],
            "relation_alignments": [p.to_dict() for p in alignment_map.relation_alignments],
        }
        alignments_path.write_text(
            json.dumps(alignment_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info(
            "evaluation.results_saved",
            metrics_path=str(metrics_path),
            alignments_path=str(alignments_path),
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_candidates(
        alignment_map: AlignmentMap,
    ) -> dict[str, list[tuple[str, float]]]:
        """Build a candidates dict from an AlignmentMap.

        For each source entity, collect all alignment targets sorted by
        confidence (descending).
        """
        candidates: dict[str, list[tuple[str, float]]] = {}
        for pair in alignment_map.entity_alignments:
            candidates.setdefault(pair.source_id, []).append(
                (pair.target_id, pair.confidence),
            )
        # Sort each candidate list by confidence descending
        for source_id in candidates:
            candidates[source_id].sort(key=lambda x: x[1], reverse=True)
        return candidates

    @staticmethod
    def _build_predicted(alignment_map: AlignmentMap) -> dict[str, str]:
        """Return the best (highest-confidence) prediction per source."""
        return alignment_map.get_resolved_entity_map()
