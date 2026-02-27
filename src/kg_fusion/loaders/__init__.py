"""Knowledge graph loaders."""

from kg_fusion.loaders.base import KGLoader
from kg_fusion.loaders.dbp15k_loader import DBP15KLoader
from kg_fusion.loaders.registry import get_loader

__all__ = ["KGLoader", "DBP15KLoader", "get_loader"]
