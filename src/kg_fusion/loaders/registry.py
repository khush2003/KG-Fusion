"""Simple format-to-loader registry."""

from __future__ import annotations

from kg_fusion.loaders.base import KGLoader
from kg_fusion.loaders.dbp15k_loader import DBP15KLoader

_LOADERS: dict[str, type[KGLoader]] = {
    "dbp15k": DBP15KLoader,
}


def get_loader(format_name: str) -> KGLoader:
    """Instantiate and return a loader for the given format name.

    Parameters
    ----------
    format_name:
        Key that identifies the dataset format (e.g. ``"dbp15k"``).

    Returns
    -------
    KGLoader
        A fresh loader instance.

    Raises
    ------
    ValueError
        If *format_name* is not registered.
    """
    cls = _LOADERS.get(format_name)
    if cls is None:
        raise ValueError(
            f"Unknown format: {format_name!r}. "
            f"Available: {list(_LOADERS.keys())}"
        )
    return cls()


def register_loader(format_name: str, loader_cls: type[KGLoader]) -> None:
    """Register a new loader class under *format_name*.

    Parameters
    ----------
    format_name:
        Key used to look up the loader later.
    loader_cls:
        A concrete subclass of :class:`KGLoader`.
    """
    _LOADERS[format_name] = loader_cls
