"""Pydantic configuration models."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.1:8b"
    api_key_env: str = "OPENROUTER_API_KEY"
    api_key_envs: list[str] = Field(default_factory=list)  # Multiple API keys for rotation
    temperature: float = 0.0
    max_tokens: int = 4096
    concurrent_requests: int = 4
    timeout: float = 120.0
    num_ctx: int = 0  # Ollama context window size; 0 = use model default


class PartitionConfig(BaseModel):
    strategy: str = "entity_centric"  # random, entity_centric, connected_component
    batch_size: int = 50  # triplets per batch
    pair_selection: str = "exhaustive"  # exhaustive, sampled
    sample_ratio: float = 0.5  # fraction of pairs when sampled


class EvaluationConfig(BaseModel):
    hits_k: list[int] = Field(default_factory=lambda: [1, 5, 10])
    use_train_as_ground_truth: bool = False
    use_full_ground_truth: bool = False  # Use ref + sup (all 15K pairs) for evaluation


class GraphConfig(BaseModel):
    format: str = "dbp15k"
    path: str = ""
    name: str = ""
    split: str = "0_3"  # DBP15K standard split


class TextConfig(BaseModel):
    converter: str = "simple"  # simple
    include_ids: bool = False


class PromptConfig(BaseModel):
    template_path: str = "configs/prompts/alignment_v1.yaml"


class FusionConfig(BaseModel):
    strategy: str = "simple_merge"


class PipelineConfig(BaseModel):
    name: str = "default"
    graphs: list[GraphConfig] = Field(default_factory=list)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    partition: PartitionConfig = Field(default_factory=PartitionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    cache_dir: str = "data/cache"
    results_dir: str = "data/results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        import yaml

        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(**data)

    @classmethod
    def from_yaml_with_defaults(cls, default_path: str | Path, override_path: str | Path) -> PipelineConfig:
        """Load a default config and overlay experiment-specific overrides."""
        import yaml

        def deep_merge(base: dict, override: dict) -> dict:
            merged = base.copy()
            for key, value in override.items():
                if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                    merged[key] = deep_merge(merged[key], value)
                else:
                    merged[key] = value
            return merged

        base = yaml.safe_load(Path(default_path).read_text(encoding="utf-8")) or {}
        overrides = yaml.safe_load(Path(override_path).read_text(encoding="utf-8")) or {}
        merged = deep_merge(base, overrides)
        return cls(**merged)
