#!/usr/bin/env python3
"""CLI entry point for running the KG Fusion pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import structlog
from dotenv import load_dotenv


def setup_logging(debug: bool = False) -> None:
    level = "DEBUG" if debug else "INFO"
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
    parser = argparse.ArgumentParser(description="Run KG Fusion pipeline")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML",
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
        "--debug",
        action="store_true",
        help="Enable debug mode: logs full prompts, responses, and results to debug_log.jsonl",
    )
    args = parser.parse_args()

    load_dotenv()
    setup_logging(debug=args.debug)
    log = structlog.get_logger()

    from kg_fusion.core.config import PipelineConfig
    from kg_fusion.pipeline.runner import PipelineRunner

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

    summary = asyncio.run(PipelineRunner(config, debug=args.debug).run())

    print("\n=== Pipeline Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
