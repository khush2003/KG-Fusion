"""Core data models for KG Fusion."""

from kg_fusion.core.alignment import AlignmentMap, AlignmentPair
from kg_fusion.core.config import LLMConfig, PartitionConfig, PipelineConfig
from kg_fusion.core.knowledge_graph import Entity, KnowledgeGraph, Relation, Triple

__all__ = [
    "Entity",
    "Relation",
    "Triple",
    "KnowledgeGraph",
    "AlignmentPair",
    "AlignmentMap",
    "LLMConfig",
    "PartitionConfig",
    "PipelineConfig",
]
