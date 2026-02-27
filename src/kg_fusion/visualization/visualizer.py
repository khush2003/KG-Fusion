"""Visualization utilities for knowledge graphs and entity alignments.

Uses networkx for graph layout computation and matplotlib for rendering.
All public methods accept an ``output_path`` parameter: when provided, the
figure is saved to that path; otherwise :func:`matplotlib.pyplot.show` is
called so it appears in an interactive window.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import structlog

from kg_fusion.core.alignment import AlignmentMap, AlignmentPair
from kg_fusion.core.knowledge_graph import KnowledgeGraph

log = structlog.get_logger()

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
_GRAPH_A_COLOR = "#4A90D9"  # blue
_GRAPH_B_COLOR = "#D94A4A"  # red
_FUSED_COLOR = "#7B4AD9"  # purple
_CORRECT_COLOR = "#2ECC71"  # green
_WRONG_COLOR = "#E74C3C"  # red
_MISSED_COLOR = "#F39C12"  # orange / yellow
_ALIGNMENT_COLOR = "#27AE60"  # green for alignment edges
_DEFAULT_NODE_SIZE = 300
_ALIGNMENT_EDGE_WIDTH = 1.5
_EDGE_FONT_SIZE = 6
_NODE_FONT_SIZE = 7
_TITLE_FONT_SIZE = 14
_MAX_LABEL_LEN = 20


def _truncate(label: str, max_len: int = _MAX_LABEL_LEN) -> str:
    """Truncate a label and append ellipsis if it exceeds *max_len*."""
    if len(label) <= max_len:
        return label
    return label[: max_len - 1] + "\u2026"


# ---------------------------------------------------------------------------
# Subgraph sampling
# ---------------------------------------------------------------------------

def _entity_ids_in_alignments(alignment_map: AlignmentMap) -> Set[str]:
    """Collect all entity IDs referenced in entity alignments."""
    ids: Set[str] = set()
    for pair in alignment_map.entity_alignments:
        ids.add(pair.source_id)
        ids.add(pair.target_id)
    return ids


def _entity_ids_in_gt(ground_truth: List[Tuple[str, str]]) -> Set[str]:
    """Collect all entity IDs referenced in ground truth pairs."""
    ids: Set[str] = set()
    for src, tgt in ground_truth:
        ids.add(src)
        ids.add(tgt)
    return ids


def _sample_connected_subgraph(
    kg: KnowledgeGraph,
    seed_ids: Set[str],
    max_nodes: int,
) -> KnowledgeGraph:
    """Sample a connected subgraph from *kg* centred on *seed_ids*.

    Strategy
    --------
    1. Start from *seed_ids* that actually exist in *kg*.
    2. BFS-expand one hop at a time until we reach *max_nodes* entities.
    3. If no seed_ids intersect with the graph, pick a random entity as seed.
    4. Return the subgraph induced by the collected entity set.
    """
    available_seeds = seed_ids & set(kg.entities.keys())
    if not available_seeds:
        # Fall back to a random entity
        if not kg.entities:
            return KnowledgeGraph(name=kg.name + "_sample")
        available_seeds = {random.choice(list(kg.entities.keys()))}

    collected: Set[str] = set()
    queue: deque[str] = deque()

    # Seed the BFS
    for eid in available_seeds:
        if len(collected) >= max_nodes:
            break
        if eid not in collected:
            collected.add(eid)
            queue.append(eid)

    # BFS expansion
    while queue and len(collected) < max_nodes:
        current = queue.popleft()
        for triple in kg.get_entity_triples(current):
            for neighbour_id in (triple.head.id, triple.tail.id):
                if neighbour_id not in collected:
                    collected.add(neighbour_id)
                    queue.append(neighbour_id)
                    if len(collected) >= max_nodes:
                        break
            if len(collected) >= max_nodes:
                break

    return kg.subgraph(collected)


def _maybe_sample(
    kg: KnowledgeGraph,
    max_nodes: int,
    seed_ids: Optional[Set[str]] = None,
) -> KnowledgeGraph:
    """Return *kg* if small enough, otherwise sample a subgraph."""
    if len(kg.entities) <= max_nodes:
        return kg
    log.info(
        "visualization.sampling",
        graph=kg.name,
        original_entities=len(kg.entities),
        max_nodes=max_nodes,
    )
    return _sample_connected_subgraph(kg, seed_ids or set(), max_nodes)


# ---------------------------------------------------------------------------
# NetworkX helpers
# ---------------------------------------------------------------------------

def _kg_to_nx(kg: KnowledgeGraph) -> nx.DiGraph:
    """Convert a KnowledgeGraph into a networkx directed graph."""
    G = nx.DiGraph()
    for eid, entity in kg.entities.items():
        G.add_node(eid, label=_truncate(entity.label or eid), source_graph=entity.source_graph)
    for triple in kg.triples:
        # Only add edge if both endpoints are in the graph
        if triple.head.id in G and triple.tail.id in G:
            G.add_edge(
                triple.head.id,
                triple.tail.id,
                label=_truncate(triple.relation.label or triple.relation.id, 15),
            )
    return G


def _node_colors(G: nx.DiGraph, default_color: str = _GRAPH_A_COLOR) -> List[str]:
    """Return a list of colours for nodes based on their source_graph attribute."""
    colors: List[str] = []
    # Build a colour map from distinct source_graph values
    source_graphs: List[str] = []
    for _, data in G.nodes(data=True):
        sg = data.get("source_graph", "")
        if sg and sg not in source_graphs:
            source_graphs.append(sg)

    palette = [_GRAPH_A_COLOR, _GRAPH_B_COLOR, _FUSED_COLOR, "#F39C12", "#1ABC9C"]
    sg_color_map: Dict[str, str] = {}
    for i, sg in enumerate(source_graphs):
        sg_color_map[sg] = palette[i % len(palette)]

    for _, data in G.nodes(data=True):
        sg = data.get("source_graph", "")
        colors.append(sg_color_map.get(sg, default_color))
    return colors


def _draw_graph(
    ax: plt.Axes,
    G: nx.DiGraph,
    pos: Optional[Dict[str, Tuple[float, float]]] = None,
    node_color: Optional[List[str]] = None,
    node_size: int = _DEFAULT_NODE_SIZE,
    title: str = "",
    draw_edge_labels: bool = True,
) -> Dict[str, Tuple[float, float]]:
    """Draw a networkx graph on a matplotlib Axes and return positions."""
    if pos is None:
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)

    if node_color is None:
        node_color = _node_colors(G)

    labels = nx.get_node_attributes(G, "label")

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=node_size, node_color=node_color, alpha=0.85,
        edgecolors="#333333", linewidths=0.5,
    )
    nx.draw_networkx_labels(
        G, pos, labels=labels, ax=ax, font_size=_NODE_FONT_SIZE, font_weight="bold",
    )
    nx.draw_networkx_edges(
        G, pos, ax=ax, edge_color="#999999", alpha=0.6, arrows=True,
        arrowsize=10, connectionstyle="arc3,rad=0.1",
    )

    if draw_edge_labels and len(G.edges) <= 150:
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(
            G, pos, edge_labels=edge_labels, ax=ax, font_size=_EDGE_FONT_SIZE,
            font_color="#666666",
        )

    if title:
        ax.set_title(title, fontsize=_TITLE_FONT_SIZE, fontweight="bold", pad=10)
    ax.set_axis_off()
    return pos


# ---------------------------------------------------------------------------
# Dual-layout helper
# ---------------------------------------------------------------------------

def _dual_layout(
    G_a: nx.DiGraph,
    G_b: nx.DiGraph,
    separation: float = 3.0,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
    """Compute spring layouts for two graphs, placing A on the left and B on the right.

    Returns separate position dicts for each graph, shifted so they do not overlap.
    """
    pos_a = nx.spring_layout(G_a, k=1.5, iterations=50, seed=42)
    pos_b = nx.spring_layout(G_b, k=1.5, iterations=50, seed=123)

    # Shift graph A to the left and graph B to the right
    for node in pos_a:
        x, y = pos_a[node]
        pos_a[node] = (x - separation, y)
    for node in pos_b:
        x, y = pos_b[node]
        pos_b[node] = (x + separation, y)

    return pos_a, pos_b


# ---------------------------------------------------------------------------
# KGVisualizer
# ---------------------------------------------------------------------------

class KGVisualizer:
    """Visualize knowledge graphs and alignments using matplotlib and networkx."""

    def plot_graph(
        self,
        kg: KnowledgeGraph,
        title: str = "",
        max_nodes: int = 100,
        output_path: Optional[str] = None,
        figsize: Tuple[float, float] = (16, 12),
    ) -> None:
        """Plot a single knowledge graph as a network diagram.

        Nodes represent entities (coloured by ``source_graph``) and directed
        edges represent relations.  If the graph exceeds *max_nodes* entities,
        a connected subgraph is sampled.

        Parameters
        ----------
        kg:
            The knowledge graph to visualise.
        title:
            Figure title.  Defaults to the graph name and statistics.
        max_nodes:
            Maximum number of entity nodes to display.
        output_path:
            If provided, save the figure to this path instead of showing it.
        figsize:
            Matplotlib figure size ``(width, height)`` in inches.
        """
        sampled = _maybe_sample(kg, max_nodes)
        G = _kg_to_nx(sampled)

        if not title:
            stats = sampled.statistics()
            title = (
                f"{kg.name}  ({stats['num_entities']} entities, "
                f"{stats['num_relations']} relations, {stats['num_triples']} triples)"
            )

        fig, ax = plt.subplots(1, 1, figsize=figsize)
        _draw_graph(ax, G, title=title)

        # Legend for source graphs
        source_graphs: List[str] = []
        for _, data in G.nodes(data=True):
            sg = data.get("source_graph", "")
            if sg and sg not in source_graphs:
                source_graphs.append(sg)
        palette = [_GRAPH_A_COLOR, _GRAPH_B_COLOR, _FUSED_COLOR, "#F39C12", "#1ABC9C"]
        legend_handles = []
        for i, sg in enumerate(source_graphs):
            legend_handles.append(mpatches.Patch(color=palette[i % len(palette)], label=sg))
        if legend_handles:
            ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

        plt.tight_layout()
        self._save_or_show(fig, output_path)

    def plot_alignment(
        self,
        kg_a: KnowledgeGraph,
        kg_b: KnowledgeGraph,
        alignment_map: AlignmentMap,
        title: str = "",
        max_nodes: int = 80,
        output_path: Optional[str] = None,
        figsize: Tuple[float, float] = (20, 14),
    ) -> None:
        """Plot two KGs side by side with alignment edges between them.

        Graph A appears on the left (blue) and Graph B on the right (red).
        Dashed green lines connect aligned entity pairs, annotated with their
        confidence score.

        Parameters
        ----------
        kg_a:
            Source knowledge graph (shown on the left).
        kg_b:
            Target knowledge graph (shown on the right).
        alignment_map:
            Predicted entity alignments between the two graphs.
        title:
            Figure title.
        max_nodes:
            Maximum nodes per graph.
        output_path:
            If provided, save figure to this path.
        figsize:
            Figure size.
        """
        aligned_ids = _entity_ids_in_alignments(alignment_map)
        sampled_a = _maybe_sample(kg_a, max_nodes, seed_ids=aligned_ids)
        sampled_b = _maybe_sample(kg_b, max_nodes, seed_ids=aligned_ids)

        G_a = _kg_to_nx(sampled_a)
        G_b = _kg_to_nx(sampled_b)

        if not title:
            title = f"Alignment: {kg_a.name} <-> {kg_b.name}"

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        # Compute dual layout
        pos_a, pos_b = _dual_layout(G_a, G_b)

        # Draw both graphs
        _draw_graph(ax, G_a, pos=pos_a, node_color=[_GRAPH_A_COLOR] * len(G_a), title="")
        _draw_graph(ax, G_b, pos=pos_b, node_color=[_GRAPH_B_COLOR] * len(G_b), title="")

        # Draw alignment edges
        a_node_set = set(G_a.nodes())
        b_node_set = set(G_b.nodes())

        for pair in alignment_map.entity_alignments:
            src = pair.source_id
            tgt = pair.target_id
            if src in a_node_set and tgt in b_node_set:
                x0, y0 = pos_a[src]
                x1, y1 = pos_b[tgt]
                ax.annotate(
                    "",
                    xy=(x1, y1),
                    xytext=(x0, y0),
                    arrowprops=dict(
                        arrowstyle="-",
                        color=_ALIGNMENT_COLOR,
                        lw=_ALIGNMENT_EDGE_WIDTH,
                        linestyle="dashed",
                        alpha=0.7,
                    ),
                )
                # Confidence label at midpoint
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                ax.text(
                    mx, my, f"{pair.confidence:.2f}",
                    fontsize=_EDGE_FONT_SIZE, color=_ALIGNMENT_COLOR,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=_ALIGNMENT_COLOR, alpha=0.8),
                )

        ax.set_title(title, fontsize=_TITLE_FONT_SIZE, fontweight="bold", pad=10)

        # Legend
        legend_handles = [
            mpatches.Patch(color=_GRAPH_A_COLOR, label=kg_a.name),
            mpatches.Patch(color=_GRAPH_B_COLOR, label=kg_b.name),
            mpatches.Patch(color=_ALIGNMENT_COLOR, label="Alignment"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)

        plt.tight_layout()
        self._save_or_show(fig, output_path)

    def plot_comparison(
        self,
        kg_a: KnowledgeGraph,
        kg_b: KnowledgeGraph,
        fused_kg: KnowledgeGraph,
        alignment_map: AlignmentMap,
        ground_truth: Optional[List[Tuple[str, str]]] = None,
        output_path: Optional[str] = None,
        max_nodes: int = 60,
        figsize: Tuple[float, float] = (24, 18),
    ) -> None:
        """Create a 2x2 comparison figure.

        Top-left:     Graph A alone
        Top-right:    Graph B alone
        Bottom-left:  Side-by-side with predicted alignments
        Bottom-right: Side-by-side with ground truth alignments (if provided),
                      or the fused graph otherwise.

        Parameters
        ----------
        kg_a:
            Source knowledge graph.
        kg_b:
            Target knowledge graph.
        fused_kg:
            The fused knowledge graph.
        alignment_map:
            Predicted alignments.
        ground_truth:
            Ground truth alignment pairs ``(source_id, target_id)``.
        output_path:
            If provided, save figure to this path.
        max_nodes:
            Maximum nodes per individual graph view.
        figsize:
            Figure size.
        """
        aligned_ids = _entity_ids_in_alignments(alignment_map)
        gt_ids = _entity_ids_in_gt(ground_truth) if ground_truth else set()
        seed_ids = aligned_ids | gt_ids

        sampled_a = _maybe_sample(kg_a, max_nodes, seed_ids=seed_ids)
        sampled_b = _maybe_sample(kg_b, max_nodes, seed_ids=seed_ids)
        sampled_fused = _maybe_sample(fused_kg, max_nodes * 2, seed_ids=seed_ids)

        G_a = _kg_to_nx(sampled_a)
        G_b = _kg_to_nx(sampled_b)

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # ---- Top-left: Graph A ----
        stats_a = sampled_a.statistics()
        _draw_graph(
            axes[0, 0], G_a,
            node_color=[_GRAPH_A_COLOR] * len(G_a),
            title=f"{kg_a.name}  ({stats_a['num_entities']}E, {stats_a['num_triples']}T)",
        )

        # ---- Top-right: Graph B ----
        stats_b = sampled_b.statistics()
        _draw_graph(
            axes[0, 1], G_b,
            node_color=[_GRAPH_B_COLOR] * len(G_b),
            title=f"{kg_b.name}  ({stats_b['num_entities']}E, {stats_b['num_triples']}T)",
        )

        # ---- Bottom-left: Predicted alignment side-by-side ----
        self._draw_alignment_subplot(
            axes[1, 0], G_a, G_b,
            sampled_a, sampled_b,
            alignment_map.entity_alignments,
            kg_a.name, kg_b.name,
            title="Predicted Alignments",
            edge_color=_ALIGNMENT_COLOR,
        )

        # ---- Bottom-right: GT alignment or fused ----
        if ground_truth:
            gt_pairs = self._gt_to_alignment_pairs(ground_truth, sampled_a, sampled_b)
            self._draw_alignment_subplot(
                axes[1, 1], G_a, G_b,
                sampled_a, sampled_b,
                gt_pairs,
                kg_a.name, kg_b.name,
                title="Ground Truth Alignments",
                edge_color="#F39C12",
            )
        else:
            G_fused = _kg_to_nx(sampled_fused)
            stats_f = sampled_fused.statistics()
            _draw_graph(
                axes[1, 1], G_fused,
                title=f"Fused  ({stats_f['num_entities']}E, {stats_f['num_triples']}T)",
            )

        fig.suptitle(
            f"KG Fusion Comparison: {kg_a.name} + {kg_b.name}",
            fontsize=_TITLE_FONT_SIZE + 2, fontweight="bold", y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self._save_or_show(fig, output_path)

    def plot_ground_truth_vs_predicted(
        self,
        kg_a: KnowledgeGraph,
        kg_b: KnowledgeGraph,
        alignment_map: AlignmentMap,
        ground_truth: List[Tuple[str, str]],
        max_nodes: int = 60,
        output_path: Optional[str] = None,
        figsize: Tuple[float, float] = (24, 12),
    ) -> None:
        """Side-by-side comparison of predicted vs ground truth alignments.

        Left panel shows predicted alignments, right panel shows ground truth.
        Correct predictions are drawn in green, wrong predictions in red, and
        missed ground truth pairs in orange dashed.

        Parameters
        ----------
        kg_a:
            Source knowledge graph.
        kg_b:
            Target knowledge graph.
        alignment_map:
            Predicted entity alignments.
        ground_truth:
            Ground truth pairs ``(source_id, target_id)``.
        max_nodes:
            Maximum nodes per graph.
        output_path:
            If provided, save figure to this path.
        figsize:
            Figure size.
        """
        aligned_ids = _entity_ids_in_alignments(alignment_map)
        gt_ids = _entity_ids_in_gt(ground_truth)
        seed_ids = aligned_ids | gt_ids

        sampled_a = _maybe_sample(kg_a, max_nodes, seed_ids=seed_ids)
        sampled_b = _maybe_sample(kg_b, max_nodes, seed_ids=seed_ids)

        G_a = _kg_to_nx(sampled_a)
        G_b = _kg_to_nx(sampled_b)

        a_node_set = set(G_a.nodes())
        b_node_set = set(G_b.nodes())

        # Build ground truth set for quick lookup
        gt_set: Set[Tuple[str, str]] = set(ground_truth)

        # Classify predicted pairs
        predicted_map = alignment_map.get_resolved_entity_map()
        correct_pairs: List[Tuple[str, str, float]] = []
        wrong_pairs: List[Tuple[str, str, float]] = []
        for pair in alignment_map.entity_alignments:
            # Only consider the best mapping per source (resolved)
            if predicted_map.get(pair.source_id) != pair.target_id:
                continue
            if (pair.source_id, pair.target_id) in gt_set:
                correct_pairs.append((pair.source_id, pair.target_id, pair.confidence))
            else:
                wrong_pairs.append((pair.source_id, pair.target_id, pair.confidence))

        # Find missed GT pairs (in GT but not in resolved predictions)
        predicted_set = set(predicted_map.items())
        missed_pairs: List[Tuple[str, str]] = [
            (src, tgt) for src, tgt in ground_truth if (src, tgt) not in predicted_set
        ]

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Shared layout for consistency
        pos_a, pos_b = _dual_layout(G_a, G_b)

        # ---- Left panel: Predicted ----
        ax_pred = axes[0]
        _draw_graph(ax_pred, G_a, pos=pos_a, node_color=[_GRAPH_A_COLOR] * len(G_a), title="")
        _draw_graph(ax_pred, G_b, pos=pos_b, node_color=[_GRAPH_B_COLOR] * len(G_b), title="")

        # Correct predictions in green
        for src, tgt, conf in correct_pairs:
            self._draw_alignment_line(ax_pred, pos_a, pos_b, src, tgt, a_node_set, b_node_set,
                                      color=_CORRECT_COLOR, label=f"{conf:.2f}")
        # Wrong predictions in red
        for src, tgt, conf in wrong_pairs:
            self._draw_alignment_line(ax_pred, pos_a, pos_b, src, tgt, a_node_set, b_node_set,
                                      color=_WRONG_COLOR, label=f"{conf:.2f}")

        n_correct = len([1 for s, t, _ in correct_pairs if s in a_node_set and t in b_node_set])
        n_wrong = len([1 for s, t, _ in wrong_pairs if s in a_node_set and t in b_node_set])
        ax_pred.set_title(
            f"Predicted Alignments  (correct: {n_correct}, wrong: {n_wrong})",
            fontsize=_TITLE_FONT_SIZE, fontweight="bold", pad=10,
        )

        legend_pred = [
            mpatches.Patch(color=_GRAPH_A_COLOR, label=kg_a.name),
            mpatches.Patch(color=_GRAPH_B_COLOR, label=kg_b.name),
            mpatches.Patch(color=_CORRECT_COLOR, label="Correct"),
            mpatches.Patch(color=_WRONG_COLOR, label="Wrong"),
        ]
        ax_pred.legend(handles=legend_pred, loc="upper left", fontsize=9)

        # ---- Right panel: Ground Truth ----
        ax_gt = axes[1]
        _draw_graph(ax_gt, G_a, pos=pos_a, node_color=[_GRAPH_A_COLOR] * len(G_a), title="")
        _draw_graph(ax_gt, G_b, pos=pos_b, node_color=[_GRAPH_B_COLOR] * len(G_b), title="")

        # All GT pairs
        visible_gt = 0
        for src, tgt in ground_truth:
            if src in a_node_set and tgt in b_node_set:
                visible_gt += 1
                # Colour by whether predicted correctly or missed
                if (src, tgt) in predicted_set:
                    color = _CORRECT_COLOR
                    style = "dashed"
                else:
                    color = _MISSED_COLOR
                    style = "dashed"
                self._draw_alignment_line(
                    ax_gt, pos_a, pos_b, src, tgt, a_node_set, b_node_set,
                    color=color, linestyle=style,
                )

        n_missed_visible = len([
            1 for s, t in missed_pairs if s in a_node_set and t in b_node_set
        ])
        ax_gt.set_title(
            f"Ground Truth  (visible: {visible_gt}, missed by model: {n_missed_visible})",
            fontsize=_TITLE_FONT_SIZE, fontweight="bold", pad=10,
        )

        legend_gt = [
            mpatches.Patch(color=_GRAPH_A_COLOR, label=kg_a.name),
            mpatches.Patch(color=_GRAPH_B_COLOR, label=kg_b.name),
            mpatches.Patch(color=_CORRECT_COLOR, label="Predicted correctly"),
            mpatches.Patch(color=_MISSED_COLOR, label="Missed (not predicted)"),
        ]
        ax_gt.legend(handles=legend_gt, loc="upper left", fontsize=9)

        fig.suptitle(
            f"Predicted vs Ground Truth: {kg_a.name} <-> {kg_b.name}",
            fontsize=_TITLE_FONT_SIZE + 2, fontweight="bold", y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self._save_or_show(fig, output_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_or_show(fig: plt.Figure, output_path: Optional[str]) -> None:
        """Save figure to *output_path* or display interactively."""
        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            log.info("visualization.saved", path=output_path)
            plt.close(fig)
        else:
            plt.show()

    @staticmethod
    def _draw_alignment_line(
        ax: plt.Axes,
        pos_a: Dict[str, Tuple[float, float]],
        pos_b: Dict[str, Tuple[float, float]],
        src: str,
        tgt: str,
        a_nodes: Set[str],
        b_nodes: Set[str],
        color: str = _ALIGNMENT_COLOR,
        label: Optional[str] = None,
        linestyle: str = "dashed",
    ) -> None:
        """Draw a single alignment line between two positioned nodes."""
        if src not in a_nodes or tgt not in b_nodes:
            return
        if src not in pos_a or tgt not in pos_b:
            return

        x0, y0 = pos_a[src]
        x1, y1 = pos_b[tgt]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-",
                color=color,
                lw=_ALIGNMENT_EDGE_WIDTH,
                linestyle=linestyle,
                alpha=0.7,
            ),
        )
        if label:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(
                mx, my, label,
                fontsize=_EDGE_FONT_SIZE, color=color,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, alpha=0.8),
            )

    def _draw_alignment_subplot(
        self,
        ax: plt.Axes,
        G_a: nx.DiGraph,
        G_b: nx.DiGraph,
        sampled_a: KnowledgeGraph,
        sampled_b: KnowledgeGraph,
        alignment_pairs: List[AlignmentPair],
        name_a: str,
        name_b: str,
        title: str = "",
        edge_color: str = _ALIGNMENT_COLOR,
    ) -> None:
        """Draw a side-by-side alignment view on a single subplot Axes."""
        pos_a, pos_b = _dual_layout(G_a, G_b)

        _draw_graph(ax, G_a, pos=pos_a, node_color=[_GRAPH_A_COLOR] * len(G_a), title="")
        _draw_graph(ax, G_b, pos=pos_b, node_color=[_GRAPH_B_COLOR] * len(G_b), title="")

        a_node_set = set(G_a.nodes())
        b_node_set = set(G_b.nodes())

        n_visible = 0
        for pair in alignment_pairs:
            if pair.source_id in a_node_set and pair.target_id in b_node_set:
                n_visible += 1
                self._draw_alignment_line(
                    ax, pos_a, pos_b, pair.source_id, pair.target_id,
                    a_node_set, b_node_set, color=edge_color,
                )

        if title:
            ax.set_title(
                f"{title}  ({n_visible} visible)",
                fontsize=_TITLE_FONT_SIZE, fontweight="bold", pad=10,
            )

        legend_handles = [
            mpatches.Patch(color=_GRAPH_A_COLOR, label=name_a),
            mpatches.Patch(color=_GRAPH_B_COLOR, label=name_b),
            mpatches.Patch(color=edge_color, label="Alignment"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", fontsize=8)

    @staticmethod
    def _gt_to_alignment_pairs(
        ground_truth: List[Tuple[str, str]],
        sampled_a: KnowledgeGraph,
        sampled_b: KnowledgeGraph,
    ) -> List[AlignmentPair]:
        """Convert ground truth tuples to AlignmentPair objects for drawing."""
        a_entities = set(sampled_a.entities.keys())
        b_entities = set(sampled_b.entities.keys())
        pairs: List[AlignmentPair] = []
        for src, tgt in ground_truth:
            if src in a_entities and tgt in b_entities:
                src_label = sampled_a.entities[src].label if src in sampled_a.entities else ""
                tgt_label = sampled_b.entities[tgt].label if tgt in sampled_b.entities else ""
                pairs.append(AlignmentPair(
                    source_id=src,
                    target_id=tgt,
                    confidence=1.0,
                    reason="ground_truth",
                    source_label=src_label,
                    target_label=tgt_label,
                ))
        return pairs
