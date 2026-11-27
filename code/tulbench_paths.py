"""Standalone, environment-configurable dataset path resolver for TULBench & GCN-TULHOR.

Supports explicit environment overrides (`TSAS_DATA_ROOT`, `TSAS_ARCHIVE_ROOT`,
`TSAS_STBERT_ROOT`, `TSAS_HO_ROOT`, `TSAS_MILES_ROOT`, `TSAS_DEV_DATA_ROOT`) and
clean sibling/local archive auto-discovery without hardcoding user or cluster paths.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent


def _iter_search_roots() -> list[Path]:
    roots: list[Path] = []
    env_data = os.environ.get("TSAS_DATA_ROOT")
    if env_data:
        roots.append(Path(env_data))
    local_data = REPO_ROOT / "data"
    if local_data.is_dir():
        roots.append(local_data)
    parent = REPO_ROOT.parent
    if parent.is_dir():
        roots.append(parent)
        try:
            for child in sorted(parent.iterdir()):
                if child.is_dir() and child != REPO_ROOT and not child.name.startswith("."):
                    roots.append(child)
        except OSError:
            pass
    return roots


def _find_subpath(rel_candidates: tuple[str, ...]) -> Optional[Path]:
    for root in _iter_search_roots():
        for rel in rel_candidates:
            cand = root / rel if rel else root
            if cand.exists():
                return cand
    return None


@lru_cache(maxsize=1)
def get_precision_archive_root() -> Path:
    env = os.environ.get("TSAS_ARCHIVE_ROOT") or os.environ.get("TSAS_BACKBONES_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(("tsas_route_precision_2026", "archive/tsas_route_precision_2026"))
    if found is not None:
        return found
    return REPO_ROOT / "data" / "tsas_route_precision_2026"


@lru_cache(maxsize=1)
def get_backbones_archive_root() -> Path:
    env = os.environ.get("TSAS_BACKBONES_ARCHIVE_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(("tsas_route_backbones_2026", "archive/tsas_route_backbones_2026"))
    if found is not None:
        return found
    return get_precision_archive_root()


@lru_cache(maxsize=1)
def get_dev_archive_root() -> Path:
    env = os.environ.get("TSAS_DEV_DATA_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(("tsas_gcn_development_2026", "archive/tsas_gcn_development_2026"))
    if found is not None:
        return found
    return REPO_ROOT / "data" / "tsas_gcn_development_2026"


@lru_cache(maxsize=1)
def get_stbert_dataset_root() -> Path:
    env = os.environ.get("TSAS_STBERT_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(
        (
            "ST-BERT/dataset",
            "TULHOR-main/TULHOR/ST-BERT/dataset",
            "data/TULHOR-main/TULHOR/ST-BERT/dataset",
        )
    )
    if found is not None:
        return found
    return REPO_ROOT / "data" / "ST-BERT" / "dataset"


@lru_cache(maxsize=1)
def get_tulhor_checkin_root() -> Path:
    env = os.environ.get("TSAS_CHECKIN_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(
        (
            "TULHOR/dataset",
            "TULHOR-main/TULHOR/dataset",
            "data/TULHOR-main/TULHOR/dataset",
        )
    )
    if found is not None:
        return found
    return get_stbert_dataset_root()


@lru_cache(maxsize=1)
def get_point2hex_dataset_root() -> Path:
    env = os.environ.get("TSAS_POINT2HEX_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(
        (
            "point2hex-master/dataset/7879595",
            "data/point2hex-master/dataset/7879595",
        )
    )
    if found is not None:
        return found
    return REPO_ROOT / "data" / "point2hex"


@lru_cache(maxsize=1)
def get_ho_archive_root() -> Path:
    env = os.environ.get("TSAS_HO_ROOT")
    if env:
        return Path(env)
    found = _find_subpath(("ho_tdrive", "data/ho_tdrive"))
    if found is not None:
        return found.parent
    return REPO_ROOT / "data"


@lru_cache(maxsize=1)
def get_miles_upstream_root() -> Path:
    env = os.environ.get("TSAS_MILES_UPSTREAM")
    if env:
        return Path(env)
    cand = get_precision_archive_root() / "campaign" / "miles" / "private" / "upstream"
    if cand.exists():
        return cand
    return REPO_ROOT / "data" / "miles_upstream"


def ensure_optional_deps() -> None:
    """Ensure h3 and gensim resolve automatically when bundled in archive _deps."""
    import importlib.util
    import sys

    if importlib.util.find_spec("h3") is not None and importlib.util.find_spec("gensim") is not None:
        return
    arch = get_precision_archive_root()
    for rel in ("experiments/core/_deps", "experiments/external/deps"):
        cand = arch / rel
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))


ensure_optional_deps()

