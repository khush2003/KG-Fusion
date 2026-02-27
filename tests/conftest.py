"""Shared test fixtures."""

import pytest

from kg_fusion.core.knowledge_graph import Entity, KnowledgeGraph, Relation, Triple


@pytest.fixture
def sample_kg_a() -> KnowledgeGraph:
    """A small Chinese-style KG for testing."""
    kg = KnowledgeGraph(name="graph_a")
    e1 = Entity(id="e_a_1", label="北京", source_graph="graph_a")
    e2 = Entity(id="e_a_2", label="中国", source_graph="graph_a")
    e3 = Entity(id="e_a_3", label="华北", source_graph="graph_a")
    r1 = Relation(id="r_a_1", label="首都", source_graph="graph_a")
    r2 = Relation(id="r_a_2", label="位于", source_graph="graph_a")
    kg.add_triple(Triple(head=e1, relation=r1, tail=e2))
    kg.add_triple(Triple(head=e1, relation=r2, tail=e3))
    return kg


@pytest.fixture
def sample_kg_b() -> KnowledgeGraph:
    """A small English KG for testing."""
    kg = KnowledgeGraph(name="graph_b")
    e1 = Entity(id="e_b_1", label="Beijing", source_graph="graph_b")
    e2 = Entity(id="e_b_2", label="China", source_graph="graph_b")
    e3 = Entity(id="e_b_3", label="North_China", source_graph="graph_b")
    r1 = Relation(id="r_b_1", label="capital_of", source_graph="graph_b")
    r2 = Relation(id="r_b_2", label="located_in", source_graph="graph_b")
    kg.add_triple(Triple(head=e1, relation=r1, tail=e2))
    kg.add_triple(Triple(head=e1, relation=r2, tail=e3))
    return kg


@pytest.fixture
def ground_truth_alignments() -> list[tuple[str, str]]:
    """Ground truth entity alignment pairs."""
    return [
        ("e_a_1", "e_b_1"),  # 北京 = Beijing
        ("e_a_2", "e_b_2"),  # 中国 = China
        ("e_a_3", "e_b_3"),  # 华北 = North_China
    ]
