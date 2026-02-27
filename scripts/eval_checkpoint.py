"""Evaluate checkpoint data against full ground truth.

Reports: Hits@k, Precision, Recall, F1, TP, FP, FN, confidence sweep.

Usage:
    python scripts/eval_checkpoint.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kg_fusion.alignment.response_parser import ResponseParser


def label_from_uri(uri: str) -> str:
    return unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")


def read_tsv(filepath: Path, ncols: int) -> list[tuple[str, ...]]:
    rows = []
    with filepath.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == ncols:
                rows.append(tuple(parts))
    return rows


def main() -> None:
    data_dir = Path("/root/KG_Fusion/data/raw/dbp15k/zh_en/0_3")
    ckpt_path = Path("/root/KG_Fusion/data/results/zh_en/checkpoints/alignment_checkpoint.jsonl")

    # ---- Label -> ID maps ----
    l2id1, l2id2 = {}, {}
    for eid, uri in read_tsv(data_dir / "ent_ids_1", 2):
        l2id1[label_from_uri(uri).lower()] = eid
    for eid, uri in read_tsv(data_dir / "ent_ids_2", 2):
        l2id2[label_from_uri(uri).lower()] = eid

    # ---- Ground truth (ref + sup = 15K) ----
    ref = read_tsv(data_dir / "ref_ent_ids", 2)
    sup = read_tsv(data_dir / "sup_ent_ids", 2)
    gt_set = set(ref + sup)
    # Build reverse map: for each source entity, what is the correct target?
    gt_by_source: dict[str, set[str]] = defaultdict(set)
    for s, t in gt_set:
        gt_by_source[s].add(t)

    print("Ground truth: %d pairs (ref=%d, sup=%d)" % (len(gt_set), len(ref), len(sup)))

    # ---- Parse checkpoint ----
    parser = ResponseParser()
    all_ents = []
    pair_count = 0
    null_responses = 0

    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            pair_count += 1
            resp = entry.get("response")
            if not resp:
                null_responses += 1
                continue
            ents, _ = parser.parse(resp, "z", "z")
            all_ents.extend(ents)

    print("Checkpoint: %d entries (%d null responses)" % (pair_count, null_responses))
    print("Raw entity alignments: %d" % len(all_ents))

    # ---- Resolve labels -> IDs ----
    resolved = []
    unres_a = unres_b = 0
    for ap in all_ents:
        sid = l2id1.get(ap.source_label.lower())
        tid = l2id2.get(ap.target_label.lower())
        if not sid:
            unres_a += 1
            continue
        if not tid:
            unres_b += 1
            continue
        resolved.append((sid, tid, ap.confidence))

    print("Resolved: %d, Unresolved A=%d B=%d" % (len(resolved), unres_a, unres_b))

    # ---- Deduplicate: keep highest confidence per pair ----
    best: dict[tuple[str, str], float] = {}
    for s, t, c in resolved:
        if (s, t) not in best or c > best[(s, t)]:
            best[(s, t)] = c

    pred = set(best.keys())
    tp = pred & gt_set
    fp = pred - gt_set
    fn = gt_set - pred

    prec = len(tp) / len(pred) if pred else 0
    rec = len(tp) / len(gt_set)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

    sep = "=" * 60
    print("\n" + sep)
    print("EVALUATION RESULTS  (%d/%d checkpoint entries)" % (pair_count, 768))
    print(sep)

    # ---- Basic metrics ----
    print("\n--- Classification Metrics ---")
    print("Unique Predictions : %d" % len(pred))
    print("True Positives     : %d" % len(tp))
    print("False Positives    : %d" % len(fp))
    print("False Negatives    : %d" % len(fn))
    print("Precision          : %.4f (%.1f%%)" % (prec, prec * 100))
    print("Recall             : %.4f (%.1f%%)" % (rec, rec * 100))
    print("F1 Score           : %.4f (%.1f%%)" % (f1, f1 * 100))

    # ---- Accuracy (Hits@k) ----
    # For each source entity that we predicted, check if the correct target
    # appears in the top-k predictions ranked by confidence.
    print("\n--- Hits@k (Entity Alignment Accuracy) ---")

    # Group predictions by source entity, sorted by confidence desc.
    preds_by_source: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (s, t), c in best.items():
        preds_by_source[s].append((t, c))
    for s in preds_by_source:
        preds_by_source[s].sort(key=lambda x: -x[1])

    # Only evaluate source entities that are in ground truth.
    gt_sources = set(s for s, _ in gt_set)
    # Sources we made predictions for that are also in GT.
    evaluated_sources = gt_sources & set(preds_by_source.keys())

    for k in [1, 5, 10]:
        hits = 0
        for src in evaluated_sources:
            top_k_targets = {t for t, _ in preds_by_source[src][:k]}
            if gt_by_source[src] & top_k_targets:
                hits += 1
        hits_at_k = hits / len(gt_sources) if gt_sources else 0
        hits_of_eval = hits / len(evaluated_sources) if evaluated_sources else 0
        print("Hits@%-3d: %d / %d = %.1f%%  (of predicted sources: %d / %d = %.1f%%)" % (
            k, hits, len(gt_sources), hits_at_k * 100,
            hits, len(evaluated_sources), hits_of_eval * 100))

    print("\nGT source entities: %d" % len(gt_sources))
    print("Predicted source entities: %d" % len(preds_by_source))
    print("Overlap (evaluated): %d" % len(evaluated_sources))

    # ---- Confidence distribution ----
    tc = [best[k] for k in tp]
    fc = [best[k] for k in fp]
    print("\n--- Confidence Distribution ---")
    if tc:
        print("TP: mean=%.3f  min=%.3f  max=%.3f" % (sum(tc)/len(tc), min(tc), max(tc)))
    if fc:
        print("FP: mean=%.3f  min=%.3f  max=%.3f" % (sum(fc)/len(fc), min(fc), max(fc)))

    # ---- Confidence threshold sweep ----
    print("\n--- Confidence Threshold Sweep ---")
    header = "%8s %8s %6s %6s %8s %8s %8s" % ("Thresh", "Pred", "TP", "FP", "Prec", "Rec", "F1")
    print(header)
    for th in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]:
        filt = {k: v for k, v in best.items() if v >= th}
        ps = set(filt.keys())
        tpt = ps & gt_set
        fpt = ps - gt_set
        p = len(tpt) / len(ps) if ps else 0
        r = len(tpt) / len(gt_set)
        f = 2 * p * r / (p + r) if (p + r) else 0
        print("%8.2f %8d %6d %6d %7.1f%% %7.1f%% %7.1f%%" % (
            th, len(ps), len(tpt), len(fpt), p * 100, r * 100, f * 100))


if __name__ == "__main__":
    main()
