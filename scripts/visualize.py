#!/usr/bin/env python3
"""CLI script for visualizing knowledge graphs and alignments.

Usage examples
--------------
Single graph::

    python scripts/visualize.py --config configs/experiments/dbp15k_zh_en.yaml \\
        --mode graph_a --output graph_a.png --max-nodes 80

Predicted alignment view::

    python scripts/visualize.py --config configs/experiments/dbp15k_zh_en.yaml \\
        --mode alignment --output alignment.png

2x2 comparison::

    python scripts/visualize.py --config configs/experiments/dbp15k_zh_en.yaml \\
        --mode comparison --output vis.png --max-nodes 60

Ground truth vs predicted::

    python scripts/visualize.py --config configs/experiments/dbp15k_zh_en.yaml \\
        --mode gt_vs_pred --output gt_vs_pred.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog
from dotenv import load_dotenv


def setup_logging() -> None:
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize knowledge graphs and alignments from a KG Fusion experiment.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML (e.g. configs/experiments/dbp15k_zh_en.yaml)",
    )
    parser.add_argument(
        "--defaults",
        type=str,
        default="configs/default.yaml",
        help="Path to default config YAML (merged with experiment config)",
    )
    parser.add_argument(
        "--no-defaults",
        action="store_true",
        help="Skip merging with default config",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["graph_a", "graph_b", "alignment", "comparison", "gt_vs_pred"],
        default="comparison",
        help="Visualization mode (default: comparison)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path (e.g. vis.png). If omitted, displays interactively.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=60,
        help="Maximum number of entity nodes per graph (default: 60)",
    )
    parser.add_argument(
        "--alignment-path",
        type=str,
        default=None,
        help=(
            "Explicit path to an alignment JSON file. "
            "If omitted, looks for the latest alignment file in the results directory."
        ),
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Pipeline step index for loading the alignment file (default: 1)",
    )

    args = parser.parse_args()

    load_dotenv()
    setup_logging()
    log = structlog.get_logger()

    # ---- Late imports so help text appears quickly ----
    from kg_fusion.core.alignment import AlignmentMap
    from kg_fusion.core.config import PipelineConfig
    from kg_fusion.fusion.simple_merge import SimpleMergeFusion
    from kg_fusion.loaders.registry import get_loader
    from kg_fusion.visualization import KGVisualizer

    # ---- Load config ----
    config_path = Path(args.config)
    if not config_path.exists():
        log.error("config.not_found", path=str(config_path))
        sys.exit(1)

    if args.no_defaults:
        config = PipelineConfig.from_yaml(config_path)
    else:
        defaults_path = Path(args.defaults)
        if defaults_path.exists():
            config = PipelineConfig.from_yaml_with_defaults(defaults_path, config_path)
        else:
            log.warning("defaults.not_found", path=str(defaults_path))
            config = PipelineConfig.from_yaml(config_path)

    log.info("config.loaded", name=config.name)

    # ---- Load graphs ----
    if not config.graphs:
        log.error("config.no_graphs", msg="No graphs defined in config")
        sys.exit(1)

    graph_cfg = config.graphs[0]
    loader = get_loader(graph_cfg.format)

    if graph_cfg.format == "dbp15k":
        from kg_fusion.loaders.dbp15k_loader import DBP15KLoader

        assert isinstance(loader, DBP15KLoader)
        data_path = Path(graph_cfg.path)
        kg_a, kg_b, ground_truth = loader.load_pair(data_path, split=graph_cfg.split)
        log.info(
            "graphs.loaded",
            graph_a=kg_a.statistics(),
            graph_b=kg_b.statistics(),
            ground_truth_pairs=len(ground_truth),
        )
    else:
        log.error("unsupported_format", format=graph_cfg.format,
                  msg="Only dbp15k format is currently supported for visualization")
        sys.exit(1)

    # ---- Load alignment map (if needed) ----
    alignment_map: AlignmentMap | None = None
    needs_alignment = args.mode in ("alignment", "comparison", "gt_vs_pred")

    if needs_alignment:
        alignment_path: Path | None = None

        if args.alignment_path:
            alignment_path = Path(args.alignment_path)
        else:
            # Auto-discover from results directory
            results_dir = Path(config.results_dir)
            candidate = results_dir / f"{config.name}_step{args.step}_alignments.json"
            if candidate.exists():
                alignment_path = candidate
            else:
                # Try to find any alignment file
                if results_dir.exists():
                    candidates = sorted(results_dir.glob("*_alignments.json"))
                    if candidates:
                        alignment_path = candidates[-1]
                        log.info("alignment.auto_discovered", path=str(alignment_path))

        if alignment_path and alignment_path.exists():
            alignment_map = AlignmentMap.load(alignment_path)
            log.info("alignment.loaded", path=str(alignment_path), stats=alignment_map.statistics())
        else:
            if args.mode in ("alignment", "gt_vs_pred"):
                log.error(
                    "alignment.not_found",
                    msg=(
                        "No alignment file found. Run the pipeline first, or "
                        "specify --alignment-path explicitly."
                    ),
                )
                sys.exit(1)
            else:
                log.warning("alignment.not_found", msg="No alignment file found; using empty alignment")
                alignment_map = AlignmentMap()

    # ---- Visualize ----
    viz = KGVisualizer()

    if args.mode == "graph_a":
        log.info("visualize.graph_a")
        viz.plot_graph(
            kg_a,
            max_nodes=args.max_nodes,
            output_path=args.output,
        )

    elif args.mode == "graph_b":
        log.info("visualize.graph_b")
        viz.plot_graph(
            kg_b,
            max_nodes=args.max_nodes,
            output_path=args.output,
        )

    elif args.mode == "alignment":
        assert alignment_map is not None
        log.info("visualize.alignment")
        viz.plot_alignment(
            kg_a, kg_b, alignment_map,
            max_nodes=args.max_nodes,
            output_path=args.output,
        )

    elif args.mode == "comparison":
        assert alignment_map is not None
        log.info("visualize.comparison")
        # Build fused graph for the bottom-right panel
        fusion = SimpleMergeFusion()
        fused_kg = fusion.fuse(kg_a, kg_b, alignment_map)
        log.info("fusion.complete", stats=fused_kg.statistics())

        viz.plot_comparison(
            kg_a, kg_b, fused_kg, alignment_map,
            ground_truth=ground_truth,
            max_nodes=args.max_nodes,
            output_path=args.output,
        )

    elif args.mode == "gt_vs_pred":
        assert alignment_map is not None
        log.info("visualize.gt_vs_pred")
        viz.plot_ground_truth_vs_predicted(
            kg_a, kg_b, alignment_map, ground_truth,
            max_nodes=args.max_nodes,
            output_path=args.output,
        )

    log.info("visualize.done", mode=args.mode, output=args.output or "interactive")


if __name__ == "__main__":
    main()
