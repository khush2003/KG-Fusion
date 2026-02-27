"""Graph fusion strategies."""

from kg_fusion.fusion.base import FusionStrategy
from kg_fusion.fusion.simple_merge import SimpleMergeFusion

__all__ = ["FusionStrategy", "SimpleMergeFusion"]
