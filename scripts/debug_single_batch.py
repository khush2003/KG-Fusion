#!/usr/bin/env python3
"""Debug script: run a single batch pair with streaming output."""

from __future__ import annotations

import asyncio
import os
import time
import sys

from dotenv import load_dotenv

load_dotenv()

from kg_fusion.core.config import PipelineConfig
from kg_fusion.loaders.dbp15k_loader import DBP15KLoader
from kg_fusion.text.simple_converter import SimpleTextConverter
from kg_fusion.alignment.graph_partitioner import GraphPartitioner
from kg_fusion.alignment.prompt_builder import PromptBuilder
from kg_fusion.alignment.response_parser import ResponseParser


async def stream_ollama(messages: list[dict[str, str]], config) -> str:
    """Stream response from Ollama token by token using raw httpx."""
    import httpx
    import json

    payload = {
        "model": config.model,
        "messages": messages,
        "stream": True,
        "temperature": config.temperature,
        "format": "json",
    }

    full_response = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(config.timeout)) as client:
        async with client.stream(
            "POST",
            f"{config.base_url.rstrip('/').replace('/v1', '')}/api/chat",
            json=payload,
        ) as resp:
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        print(token, end="", flush=True)
                        full_response += token
                except json.JSONDecodeError:
                    pass

    print()  # newline after stream
    return full_response


async def stream_openai_compat(messages: list[dict[str, str]], config) -> str:
    """Stream response using OpenAI-compatible API (works for Ollama /v1 too)."""
    from openai import AsyncOpenAI

    api_key = os.environ.get(config.api_key_env, "not-needed")
    client = AsyncOpenAI(
        base_url=config.base_url,
        api_key=api_key,
        timeout=config.timeout,
    )

    full_response = ""
    extra = {}
    if hasattr(config, "num_ctx") and config.num_ctx > 0:
        extra["extra_body"] = {"num_ctx": config.num_ctx}
    stream = await client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        stream=True,
        response_format={"type": "json_object"},
        **extra,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            print(delta.content, end="", flush=True)
            full_response += delta.content

    print()  # newline after stream
    return full_response


async def main() -> None:
    config = PipelineConfig.from_yaml_with_defaults(
        "configs/default.yaml",
        "configs/experiments/dbp15k_zh_en.yaml",
    )

    print("=== Loading graphs ===", flush=True)
    loader = DBP15KLoader()
    g1, g2, gt = loader.load_pair("data/raw/dbp15k/zh_en", split="0_3")
    print(f"Graph 1: {g1}")
    print(f"Graph 2: {g2}")
    print(f"Ground truth: {len(gt)} pairs")

    print("\n=== Partitioning ===", flush=True)
    partitioner = GraphPartitioner(config.partition)
    batches_a = partitioner.partition(g1)
    batches_b = partitioner.partition(g2)
    print(f"Batches A: {len(batches_a)} (sizes: {[len(b) for b in batches_a[:5]]}{'...' if len(batches_a) > 5 else ''})")
    print(f"Batches B: {len(batches_b)} (sizes: {[len(b) for b in batches_b[:5]]}{'...' if len(batches_b) > 5 else ''})")

    print("\n=== Building prompt for batch pair (0, 0) ===", flush=True)
    tc = SimpleTextConverter()
    text_a = tc.batch_to_text(batches_a[0], g1.name)
    text_b = tc.batch_to_text(batches_b[0], g2.name)
    print(f"Text A length: {len(text_a)} chars")
    print(f"Text B length: {len(text_b)} chars")

    pb = PromptBuilder(config.prompt.template_path)
    messages = pb.build(
        graph_a_text=text_a,
        graph_b_text=text_b,
        graph_a_name=g1.name,
        graph_b_name=g2.name,
    )

    total_prompt_chars = sum(len(m["content"]) for m in messages)
    approx_tokens = total_prompt_chars // 4
    print(f"Total prompt: {total_prompt_chars} chars (~{approx_tokens} tokens)")
    print(f"System msg: {len(messages[0]['content'])} chars")
    print(f"User msg: {len(messages[1]['content'])} chars")

    print("\n=== First 500 chars of user message ===", flush=True)
    print(messages[1]["content"][:500])
    print("...")

    print(f"\n=== Streaming from LLM ({config.llm.model} @ {config.llm.base_url}) ===", flush=True)
    print(f"max_tokens: {config.llm.max_tokens}, timeout: {config.llm.timeout}")

    t0 = time.time()
    print("\n--- Response stream ---", flush=True)
    try:
        response = await stream_openai_compat(messages, config.llm)
        elapsed = time.time() - t0
        print(f"\n=== Response received in {elapsed:.1f}s ({len(response)} chars) ===")

        print("\n=== Parsing response ===", flush=True)
        parser = ResponseParser()
        ent_pairs, rel_pairs = parser.parse(response, g1.name, g2.name)
        print(f"Entity alignments found: {len(ent_pairs)}")
        print(f"Relation alignments found: {len(rel_pairs)}")
        for p in ent_pairs[:10]:
            print(f"  {p.source_label} -> {p.target_label} (conf={p.confidence})")

    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n=== ERROR after {elapsed:.1f}s ===")
        print(f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
