"""Loader for the DBP15K entity alignment benchmark dataset.

DBP15K contains cross-lingual knowledge graphs extracted from DBpedia
for three language pairs: zh-en, ja-en, and fr-en.  Each language pair
directory stores entity/relation ID mappings, triple files, and
train/test alignment splits.

Expected directory layout (JAPE format)::

    dbp15k/
      zh_en/
        s_triples              # URI<TAB>URI<TAB>URI (source graph)
        t_triples              # URI<TAB>URI<TAB>URI (target graph)
        s_labels               # URI<TAB>native_label<TAB>translated_label
        t_labels               # URI<TAB>native_label<TAB>translated_label
        ent_ILLs               # entity interlanguage links
        rel_ILLs               # relation interlanguage links
        0_3/                   # split directory
          ent_ids_1            # id<TAB>URI  (graph 1 entities)
          ent_ids_2            # id<TAB>URI  (graph 2 entities)
          rel_ids_1            # id<TAB>URI  (graph 1 relations)
          rel_ids_2            # id<TAB>URI  (graph 2 relations)
          triples_1            # head_id<TAB>tail_id<TAB>rel_id
          triples_2            # head_id<TAB>tail_id<TAB>rel_id
          ref_ent_ids          # test alignment pairs  id1<TAB>id2
          sup_ent_ids          # train alignment pairs id1<TAB>id2
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import unquote

from kg_fusion.core.knowledge_graph import Entity, KnowledgeGraph, Relation, Triple
from kg_fusion.loaders.base import KGLoader

logger = logging.getLogger(__name__)


def _label_from_uri(uri: str) -> str:
    """Extract a human-readable label from a DBpedia URI.

    Takes the last path segment and replaces underscores with spaces.
    Handles percent-encoded characters via :func:`urllib.parse.unquote`.
    """
    fragment = uri.rsplit("/", 1)[-1]
    fragment = unquote(fragment)
    return fragment.replace("_", " ")


def _read_id_map(filepath: Path) -> dict[str, str]:
    """Read a tab-separated ``id<TAB>URI`` file and return ``{id: URI}``."""
    mapping: dict[str, str] = {}
    with filepath.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            mapping[parts[0]] = parts[1]
    return mapping


def _read_triples(filepath: Path) -> list[tuple[str, str, str]]:
    """Read a tab-separated triple file.

    The JAPE DBP15K format is ``head_id<TAB>rel_id<TAB>tail_id``.

    Returns
    -------
    list[tuple[str, str, str]]
        Tuples of ``(head_id, rel_id, tail_id)``.
    """
    triples: list[tuple[str, str, str]] = []
    with filepath.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def _read_alignment_pairs(filepath: Path) -> list[tuple[str, str]]:
    """Read a tab-separated alignment file (``id1<TAB>id2``)."""
    pairs: list[tuple[str, str]] = []
    with filepath.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            pairs.append((parts[0], parts[1]))
    return pairs


def _find_data_dir(path: Path, split: str) -> Path:
    """Locate the directory containing ent_ids / triples / etc.

    In the JAPE distribution these files live inside the split
    subdirectory (e.g. ``zh_en/0_3/ent_ids_1``).  Some re-packaged
    versions place them directly in the language-pair directory.
    """
    split_dir = path / split
    if (split_dir / "ent_ids_1").exists():
        return split_dir
    if (path / "ent_ids_1").exists():
        return path
    raise FileNotFoundError(
        f"Cannot find ent_ids_1 in {path} or {split_dir}. "
        f"Contents of {path}: {[p.name for p in path.iterdir()]}"
    )


class DBP15KLoader(KGLoader):
    """Loader for the DBP15K cross-lingual entity alignment dataset."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_graph(
        self,
        path: Path,
        graph_name: str = "",
        *,
        graph_index: int = 1,
        split: str = "0_3",
    ) -> KnowledgeGraph:
        """Load a single knowledge graph from the dataset.

        Parameters
        ----------
        path:
            Path to a language-pair directory (e.g. ``data/raw/dbp15k/zh_en``).
        graph_name:
            Name for the resulting graph.  Defaults to ``"<dir>_<index>"``.
        graph_index:
            ``1`` for the source-language graph, ``2`` for the target-language
            graph.
        split:
            Subdirectory containing the ID-based files (default ``"0_3"``).

        Returns
        -------
        KnowledgeGraph
        """
        path = Path(path)
        if graph_index not in (1, 2):
            raise ValueError(f"graph_index must be 1 or 2, got {graph_index}")

        if not graph_name:
            graph_name = f"{path.name}_{graph_index}"

        data_dir = _find_data_dir(path, split)
        return self._build_graph(data_dir, graph_index, graph_name)

    def load_ground_truth(
        self,
        path: Path,
        split: str = "0_3",
    ) -> list[tuple[str, str]]:
        """Load test-set ground truth alignment pairs.

        Parameters
        ----------
        path:
            Path to a language-pair directory.
        split:
            Subdirectory containing the alignment files (default ``"0_3"``).

        Returns
        -------
        list[tuple[str, str]]
            Pairs of ``(entity_id_graph1, entity_id_graph2)``.
        """
        path = Path(path)
        data_dir = _find_data_dir(path, split)
        return _read_alignment_pairs(data_dir / "ref_ent_ids")

    def load_pair(
        self,
        path: Path,
        split: str = "0_3",
        use_full_ground_truth: bool = False,
    ) -> tuple[KnowledgeGraph, KnowledgeGraph, list[tuple[str, str]]]:
        """Load both graphs and their ground truth alignments at once.

        Parameters
        ----------
        path:
            Path to a language-pair directory (e.g. ``data/raw/dbp15k/zh_en``).
        split:
            Subdirectory containing the alignment files (default ``"0_3"``).
        use_full_ground_truth:
            If True, load both ref_ent_ids (test) AND sup_ent_ids (train)
            for a complete ground truth (all 15K pairs). Default: False
            (only test set).

        Returns
        -------
        tuple[KnowledgeGraph, KnowledgeGraph, list[tuple[str, str]]]
            ``(graph_1, graph_2, ground_truth_pairs)``
        """
        path = Path(path)
        dir_name = path.name
        data_dir = _find_data_dir(path, split)

        graph_1 = self._build_graph(data_dir, 1, f"{dir_name}_1")
        graph_2 = self._build_graph(data_dir, 2, f"{dir_name}_2")
        ground_truth = _read_alignment_pairs(data_dir / "ref_ent_ids")
        if use_full_ground_truth:
            train_pairs = _read_alignment_pairs(data_dir / "sup_ent_ids")
            ground_truth = ground_truth + train_pairs

        logger.info(
            "Loaded pair from %s: %s, %s, %d ground truth pairs (full=%s)",
            path,
            graph_1,
            graph_2,
            len(ground_truth),
            use_full_ground_truth,
        )

        return graph_1, graph_2, ground_truth

    def load_train_pairs(
        self,
        path: Path,
        split: str = "0_3",
    ) -> list[tuple[str, str]]:
        """Load the training (supervision) alignment pairs.

        Parameters
        ----------
        path:
            Path to a language-pair directory.
        split:
            Subdirectory containing the alignment files.

        Returns
        -------
        list[tuple[str, str]]
        """
        path = Path(path)
        data_dir = _find_data_dir(path, split)
        return _read_alignment_pairs(data_dir / "sup_ent_ids")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_graph(
        self,
        data_dir: Path,
        index: int,
        graph_name: str,
    ) -> KnowledgeGraph:
        """Construct a :class:`KnowledgeGraph` from the raw files.

        Parameters
        ----------
        data_dir:
            Directory containing ent_ids_*, rel_ids_*, triples_* files.
        """
        ent_map = _read_id_map(data_dir / f"ent_ids_{index}")
        rel_map = _read_id_map(data_dir / f"rel_ids_{index}")
        raw_triples = _read_triples(data_dir / f"triples_{index}")

        kg = KnowledgeGraph(name=graph_name)

        # Register entities
        entities: dict[str, Entity] = {}
        for eid, uri in ent_map.items():
            entity = Entity(id=eid, label=_label_from_uri(uri), source_graph=graph_name)
            entities[eid] = entity
            kg.add_entity(entity)

        # Register relations
        relations: dict[str, Relation] = {}
        for rid, uri in rel_map.items():
            relation = Relation(id=rid, label=_label_from_uri(uri), source_graph=graph_name)
            relations[rid] = relation
            kg.add_relation(relation)

        # Add triples (file format: head_id  rel_id  tail_id)
        skipped = 0
        for head_id, rel_id, tail_id in raw_triples:
            head = entities.get(head_id)
            tail = entities.get(tail_id)
            rel = relations.get(rel_id)

            if head is None or tail is None or rel is None:
                skipped += 1
                continue

            kg.add_triple(Triple(head=head, relation=rel, tail=tail))

        if skipped:
            logger.warning(
                "%s: skipped %d triples with unknown entity/relation IDs",
                graph_name,
                skipped,
            )

        logger.info("Loaded %s", kg)
        return kg
