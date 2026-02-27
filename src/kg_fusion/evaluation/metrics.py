"""Evaluation metrics for entity alignment."""

from __future__ import annotations

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


# -----------------------------------------------------------------------
# Ranking metrics
# -----------------------------------------------------------------------

def compute_hits_at_k(
    candidates: dict[str, list[tuple[str, float]]],
    ground_truth: list[tuple[str, str]],
    k: int,
) -> float:
    """Compute Hits@k.

    Parameters
    ----------
    candidates:
        Mapping of *source_id* to a list of ``(target_id, confidence)``
        pairs **sorted by confidence descending**.
    ground_truth:
        List of ``(source_id, target_id)`` ground-truth pairs.
    k:
        The cut-off rank.

    Returns
    -------
    float
        Fraction of ground-truth pairs whose correct target appears in
        the top-*k* candidates for that source.
    """
    if not ground_truth:
        return 0.0

    hits = 0
    for source_id, target_id in ground_truth:
        cands = candidates.get(source_id, [])
        top_k_ids = [cid for cid, _ in cands[:k]]
        if target_id in top_k_ids:
            hits += 1

    return hits / len(ground_truth)


def compute_mrr(
    candidates: dict[str, list[tuple[str, float]]],
    ground_truth: list[tuple[str, str]],
) -> float:
    """Compute Mean Reciprocal Rank (MRR).

    For each ground-truth pair, find the rank of the correct target in the
    candidate list for that source and take 1/rank.  Average over all GT
    pairs.

    Parameters
    ----------
    candidates:
        Mapping of *source_id* to a list of ``(target_id, confidence)``
        pairs sorted by confidence descending.
    ground_truth:
        List of ``(source_id, target_id)`` ground-truth pairs.

    Returns
    -------
    float
        The mean reciprocal rank (0.0 if no GT pairs are found in
        candidates).
    """
    if not ground_truth:
        return 0.0

    reciprocal_ranks: list[float] = []
    for source_id, target_id in ground_truth:
        cands = candidates.get(source_id, [])
        rank: int | None = None
        for idx, (cid, _) in enumerate(cands, start=1):
            if cid == target_id:
                rank = idx
                break
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

    return float(np.mean(reciprocal_ranks))


# -----------------------------------------------------------------------
# Set-based metrics
# -----------------------------------------------------------------------

def compute_precision(
    predicted: dict[str, str],
    ground_truth: list[tuple[str, str]],
) -> float:
    """Precision: fraction of predicted pairs that are correct.

    Parameters
    ----------
    predicted:
        Mapping of *source_id* to predicted *target_id*.
    ground_truth:
        List of ``(source_id, target_id)`` ground-truth pairs.

    Returns
    -------
    float
        Precision value in [0, 1].  Returns 0.0 when *predicted* is empty.
    """
    if not predicted:
        return 0.0

    gt_set = set(ground_truth)
    correct = sum(1 for pair in predicted.items() if pair in gt_set)
    return correct / len(predicted)


def compute_recall(
    predicted: dict[str, str],
    ground_truth: list[tuple[str, str]],
) -> float:
    """Recall: fraction of ground-truth pairs that are predicted.

    Parameters
    ----------
    predicted:
        Mapping of *source_id* to predicted *target_id*.
    ground_truth:
        List of ``(source_id, target_id)`` ground-truth pairs.

    Returns
    -------
    float
        Recall value in [0, 1].  Returns 0.0 when *ground_truth* is empty.
    """
    if not ground_truth:
        return 0.0

    pred_set = set(predicted.items())
    correct = sum(1 for pair in ground_truth if pair in pred_set)
    return correct / len(ground_truth)


def compute_f1(precision: float, recall: float) -> float:
    """Standard F1 score from precision and recall.

    Returns 0.0 when both precision and recall are zero.
    """
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)
