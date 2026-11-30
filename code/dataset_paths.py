"""Standalone, environment-configurable dataset path resolver for TULBench & GCN-TULHOR.

DATA_ROOT defaults to the repository's data directory. Source-specific overrides
such as ARCHIVE_ROOT, STBERT_ROOT and MILES_UPSTREAM take precedence.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent


def _env_path(name: str) -> Optional[Path]:
    # Accept the underscored names used by earlier checkouts.
    value = os.environ.get(name) or os.environ.get(f"_{name}")
    return Path(value).expanduser() if value else None


def _data_root() -> Path:
    return _env_path("DATA_ROOT") or REPO_ROOT / "data"


def get_gcn_results_dir() -> Path:
    # The original streaming runner also accepted a leading space in the name.
    return _env_path("GCN_RESULTS_DIR") or Path(
        os.environ.get(" _GCN_RESULTS_DIR") or REPO_ROOT / "results" / "gcn_tulhor"
    )


def _iter_search_roots() -> list[Path]:
    roots = [_data_root()]
    local_data = REPO_ROOT / "data"
    if local_data != roots[0] and local_data.is_dir():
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
    env = _env_path("ARCHIVE_ROOT") or _env_path("BACKBONES_ROOT")
    if env:
        return env
    data_root = _data_root()
    if (data_root / "campaign").is_dir():
        return data_root
    found = _find_subpath(("_route_precision_2026", "archive/_route_precision_2026"))
    if found is not None:
        return found
    return data_root / "_route_precision_2026"


@lru_cache(maxsize=1)
def get_backbones_archive_root() -> Path:
    env = _env_path("BACKBONES_ARCHIVE_ROOT")
    if env:
        return env
    found = _find_subpath(("_route_backbones_2026", "archive/_route_backbones_2026"))
    if found is not None:
        return found
    return get_precision_archive_root()


@lru_cache(maxsize=1)
def get_dev_archive_root() -> Path:
    env = _env_path("DEV_DATA_ROOT")
    if env:
        return env
    found = _find_subpath(("_gcn_development_2026", "archive/_gcn_development_2026"))
    if found is not None:
        return found
    return _data_root() / "_gcn_development_2026"


@lru_cache(maxsize=1)
def get_stbert_dataset_root() -> Path:
    env = _env_path("STBERT_ROOT")
    if env:
        return env
    found = _find_subpath(
        (
            "ST-BERT/dataset",
            "TULHOR-main/TULHOR/ST-BERT/dataset",
            "data/TULHOR-main/TULHOR/ST-BERT/dataset",
        )
    )
    if found is not None:
        return found
    return _data_root() / "ST-BERT" / "dataset"


@lru_cache(maxsize=1)
def get_tulhor_checkin_root() -> Path:
    env = _env_path("CHECKIN_ROOT")
    if env:
        return env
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
    env = _env_path("POINT2HEX_ROOT")
    if env:
        return env
    found = _find_subpath(
        (
            "point2hex-master/dataset/7879595",
            "data/point2hex-master/dataset/7879595",
        )
    )
    if found is not None:
        return found
    return _data_root() / "point2hex"


@lru_cache(maxsize=1)
def get_ho_archive_root() -> Path:
    env = _env_path("HO_ROOT")
    if env:
        return env
    found = _find_subpath(("ho_tdrive", "data/ho_tdrive"))
    if found is not None:
        return found.parent
    return _data_root()


@lru_cache(maxsize=1)
def get_miles_upstream_root() -> Path:
    env = _env_path("MILES_UPSTREAM")
    if env:
        return env
    cand = get_precision_archive_root() / "campaign" / "miles" / "private" / "upstream"
    if cand.exists():
        return cand
    return _data_root() / "miles_upstream"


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

