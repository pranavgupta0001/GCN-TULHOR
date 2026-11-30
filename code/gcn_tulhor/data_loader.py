"""Leak-free, checksum-verified data loader for all GCN-TULHOR & TULBench evaluation tracks.

Strictly READ-ONLY on upstream archives; never exposes `test` rows when `allow_test=False`.
Never embeds cluster paths into returned provenance dictionaries (stores logical IDs + SHA-256 only).
"""
from __future__ import annotations

import ast
import collections
import csv
import hashlib
import json
import os
import random
import sys
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code"))
from tulbench_paths import (  # noqa: E402
    get_dev_archive_root,
    get_ho_archive_root,
    get_point2hex_dataset_root,
    get_precision_archive_root,
    get_stbert_dataset_root,
    get_tulhor_checkin_root,
)
import h3  # noqa: E402

DEFAULT_BACKBONES_ROOT = get_precision_archive_root()
DEFAULT_STBERT_ROOT = get_stbert_dataset_root()
DEFAULT_CHECKIN_ROOT = get_tulhor_checkin_root()
DEFAULT_DEV_ROOT = get_dev_archive_root()
DEFAULT_POINT2HEX_ROOT = get_point2hex_dataset_root()
DEFAULT_HO_ROOT = get_ho_archive_root()

PUBLIC_TOKYO_R7_SHA256 = "6c5cabc4f71b536b9c5fbfd09d3dc0a3e739271a25219119cd2e41fcca4632f2"

PAIRED_PRIMARY = ("nyc108_later", "tky108_later")
PAIRED_GENERALIZATION = (
    "nyc126_later",
    "tky335_later",
    "gowalla_houston_bridge",
    "nyc108_common_r7",
    "nyc108_common_r8",
    "nyc108_common_r9",
    "tky108_common_r7",
    "tky108_common_r8",
    "tky108_common_r9",
    "nyc108_bridge",
    "tky108_bridge",
)
GLOBAL_CUTOFF_SPECS = {
    "nyc108_global_cutoff": ("nyc108_later", "2012-08-18", "2012-11-17"),
    "tky108_global_cutoff": ("tky108_later", "2012-11-17", "2012-12-12"),
}


@dataclass
class TrajectoryRecord:
    row_id: str
    user: str
    label: int
    split: str  # 'train' | 'val' | 'test'
    visits: List[str]
    route: Optional[List[str]] = None
    visits_fine: Optional[List[str]] = None
    pois: Optional[List[str]] = None
    categories: Optional[List[str]] = None
    clock_seconds: Optional[List[int]] = None
    weekday: Optional[int] = None
    date_str: Optional[str] = None
    source_row: int = -1


@dataclass
class DatasetBundle:
    condition: str
    track: str
    users: List[str]
    train: List[TrajectoryRecord]
    val: List[TrajectoryRecord]
    test: List[TrajectoryRecord]
    has_route: bool
    has_fine_visits: bool
    has_rich_context: bool
    provenance: Dict[str, object]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@lru_cache(maxsize=65536)
def _parse_utc_date(ts: str) -> str:
    dt = datetime.strptime(ts, "%a %b %d %H:%M:%S %z %Y")
    return dt.date().isoformat()


@lru_cache(maxsize=65536)
def _h3_parent8(cell: str) -> str:
    return h3.cell_to_parent(cell, 8)


def transform_channels(
    input_mode: str,
    visits: List[str],
    route: Optional[List[str]],
    row_id: str,
) -> Tuple[List[str], Optional[List[str]]]:
    """Apply controlled channel ablations identically across train/val/test."""
    if input_mode == "vr":
        return visits, route
    if input_mode in ("v", "visits_only"):
        return visits, None
    if input_mode in ("r", "routes_only"):
        if route is None:
            raise ValueError(f"routes_only requested but dataset has no route for {row_id}")
        return route, None
    if input_mode == "vv":
        if route is None:
            raise ValueError(f"vv length control requires paired route for {row_id}")
        length = max(len(visits), len(route))
        aux = [visits[i * len(visits) // length] for i in range(length)]
        return visits, aux
    if input_mode == "shuffle":
        if route is None:
            raise ValueError(f"shuffle control requires paired route for {row_id}")
        seed = int.from_bytes(
            hashlib.sha256(("endpoint-shuffle-v1/" + row_id).encode()).digest()[:8],
            "big",
        )
        if len(route) > 2:
            inside = list(route[1:-1])
            random.Random(seed).shuffle(inside)
            shuf = [route[0], *inside, route[-1]]
        else:
            shuf = list(route)
        return visits, shuf
    if input_mode == "endpoints":
        if route is None:
            raise ValueError(f"endpoints control requires paired route for {row_id}")
        anchors = [visits[0], visits[-1]] if len(visits) > 1 else visits
        return anchors, route
    raise ValueError(f"Unknown input_mode: {input_mode}")


def _subsample_train_history(train_records: List[TrajectoryRecord], max_train_days: Optional[int]) -> List[TrajectoryRecord]:
    if max_train_days is None or max_train_days <= 0:
        return train_records
    by_user: Dict[int, List[TrajectoryRecord]] = collections.defaultdict(list)
    for rec in train_records:
        by_user[rec.label].append(rec)
    kept_ids = set()
    for _, recs in by_user.items():
        # Preserve the most recent k chronological training days per user
        recs_sorted = sorted(recs, key=lambda r: (r.date_str or "", r.source_row, r.row_id))
        for r in recs_sorted[-max_train_days:]:
            kept_ids.add(r.row_id)
    return [r for r in train_records if r.row_id in kept_ids]


def _load_paired_tsv(
    obs_path: Path,
    rt_path: Path,
    condition: str,
    input_mode: str,
    allow_test: bool,
    dates_path: Optional[Path] = None,
    max_train_days: Optional[int] = None,
) -> DatasetBundle:
    obs_rows = _read_tsv(obs_path)
    rt_rows = _read_tsv(rt_path)
    if len(obs_rows) != len(rt_rows):
        raise ValueError(f"Mismatched row counts for {condition}")

    dmap = {}
    if dates_path is not None and dates_path.is_file():
        dmap = {r["row_id"]: r["date"] for r in _read_tsv(dates_path)}

    users = sorted({r["user"] for r in obs_rows if r["split"] == "train"})
    label_map = {u: i for i, u in enumerate(users)}
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}

    for v_row, r_row in zip(obs_rows, rt_rows):
        for k in ("row_id", "user", "split", "source_row"):
            if v_row[k] != r_row[k]:
                raise ValueError(f"Row mismatch on {k} in {condition}")
        role = v_row["split"]
        if role == "test" and not allow_test:
            continue
        visits_raw = v_row["sequence"].split()[:300]
        route_raw = r_row["sequence"].split()[:300]
        v_seq, r_seq = transform_channels(input_mode, visits_raw, route_raw, v_row["row_id"])
        splits[role].append(
            TrajectoryRecord(
                row_id=v_row["row_id"],
                user=v_row["user"],
                label=label_map[v_row["user"]],
                split=role,
                visits=v_seq,
                route=r_seq,
                date_str=dmap.get(v_row["row_id"]),
                source_row=int(v_row["source_row"]),
            )
        )

    splits["train"] = _subsample_train_history(splits["train"], max_train_days)
    cond_out = f"{condition}_k{max_train_days}" if max_train_days else condition

    return DatasetBundle(
        condition=cond_out,
        track="spatial_paired",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=splits["train"][0].route is not None,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={
            "condition": cond_out,
            "input_mode": input_mode,
            "max_train_days": max_train_days,
            "observed_sha256": sha256_file(obs_path),
            "routed_sha256": sha256_file(rt_path),
        },
    )


def _load_public_tokyo_r7(input_mode: str, allow_test: bool) -> DatasetBundle:
    cand1 = DEFAULT_CHECKIN_ROOT / "ST-BERT TKY/hex7/tky_hex7_train+test_108_users.csv"
    src = cand1 if cand1.is_file() else (DEFAULT_DEV_ROOT / "campaign/data/private/public_tokyo_r7/tky_hex7_train+test_108_users.csv")
    src_sha = sha256_file(src)
    if src_sha != PUBLIC_TOKYO_R7_SHA256:
        raise ValueError(f"Public Tokyo R7 SHA256 mismatch: {src_sha}")
    with src.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    users = sorted({r["user"] for r in raw})
    label_map = {u: i for i, u in enumerate(users)}
    days = collections.defaultdict(list)
    for i, row in enumerate(raw):
        timestamps = [datetime.strptime(t, "%a %b %d %H:%M:%S %z %Y") for t in ast.literal_eval(row["time_full"])]
        if not timestamps or any(t.utcoffset() != timedelta(0) for t in timestamps):
            raise ValueError(f"Non-UTC timestamp at row {i}")
        days[row["user"]].append((timestamps[0].date().isoformat(), i))
    roles: Dict[int, str] = {}
    day_by_row: Dict[int, str] = {}
    for user in users:
        ordered = sorted(days[user])
        n_test = max(1, round(0.2 * len(ordered)))
        n_val = max(1, round(0.1 * len(ordered)))
        for role, grp in (
            ("train", ordered[: -n_test - n_val]),
            ("val", ordered[-n_test - n_val : -n_test]),
            ("test", ordered[-n_test:]),
        ):
            for d_iso, idx in grp:
                roles[idx] = role
                day_by_row[idx] = d_iso

    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
    for i, orig in enumerate(raw):
        role = roles[i]
        if role == "test" and not allow_test:
            continue
        v_raw = orig["h3"].split()[:300]
        r_raw = orig["id"].split()[:300]
        rid = f"tky108_public_r7_{i}"
        v_seq, r_seq = transform_channels(input_mode, v_raw, r_raw, rid)
        splits[role].append(
            TrajectoryRecord(
                row_id=rid,
                user=orig["user"],
                label=label_map[orig["user"]],
                split=role,
                visits=v_seq,
                route=r_seq,
                date_str=day_by_row[i],
                source_row=i,
            )
        )
    return DatasetBundle(
        condition="tky108_public_r7_later",
        track="spatial_paired",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=splits["train"][0].route is not None,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={
            "condition": "tky108_public_r7_later",
            "input_mode": input_mode,
            "public_source_sha256": src_sha,
            "h3_resolution": 7,
        },
    )


def _load_global_calendar_cutoff(
    condition: str,
    input_mode: str,
    allow_test: bool,
    backbones_root: Path,
) -> DatasetBundle:
    base_cond, d_val, d_test = GLOBAL_CUTOFF_SPECS[condition]
    obs_path = backbones_root / "campaign/fusion/private/views" / base_cond / "observed.tsv"
    rt_path = backbones_root / "campaign/fusion/private/views" / base_cond / "routed.tsv"
    dts_path = backbones_root / "campaign/generalization/private/dates" / f"{base_cond}.tsv"
    obs_rows = _read_tsv(obs_path)
    rt_rows = _read_tsv(rt_path)
    dmap = {r["row_id"]: r["date"] for r in _read_tsv(dts_path)}

    u_train = {r["user"] for r in obs_rows if dmap[r["row_id"]] < d_val}
    u_test = {r["user"] for r in obs_rows if dmap[r["row_id"]] >= d_test}
    users = sorted(u_train & u_test)
    label_map = {u: i for i, u in enumerate(users)}
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}

    for v_row, r_row in zip(obs_rows, rt_rows):
        if v_row["user"] not in label_map:
            continue
        dt = dmap[v_row["row_id"]]
        role = "train" if dt < d_val else ("val" if dt < d_test else "test")
        if role == "test" and not allow_test:
            continue
        v_seq, r_seq = transform_channels(
            input_mode,
            v_row["sequence"].split()[:300],
            r_row["sequence"].split()[:300],
            v_row["row_id"],
        )
        splits[role].append(
            TrajectoryRecord(
                row_id=v_row["row_id"],
                user=v_row["user"],
                label=label_map[v_row["user"]],
                split=role,
                visits=v_seq,
                route=r_seq,
                date_str=dt,
                source_row=int(v_row["source_row"]),
            )
        )

    assert max(r.date_str for r in splits["train"]) < min(r.date_str for r in splits["val"])
    if allow_test:
        assert max(r.date_str for r in splits["val"]) < min(r.date_str for r in splits["test"])

    return DatasetBundle(
        condition=condition,
        track="spatial_paired",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=splits["train"][0].route is not None,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={
            "condition": condition,
            "input_mode": input_mode,
            "val_cutoff": d_val,
            "test_cutoff": d_test,
            "observed_sha256": sha256_file(obs_path),
            "routed_sha256": sha256_file(rt_path),
            "dates_sha256": sha256_file(dts_path),
        },
    )


def _load_rich_context(
    condition: str,
    input_mode: str,
    allow_test: bool,
    backbones_root: Path,
    stbert_root: Path,
) -> DatasetBundle:
    """Load chronological (`nyc108_rich`, `tky108_rich`) or supplied (`*_supplied_rich`) rich context."""
    is_supplied = condition.endswith("_supplied_rich")
    city = condition.replace("_supplied_rich", "").replace("_rich", "")
    prefix = city[:3]
    if is_supplied:
        obs_path = backbones_root / "data" / f"{city}_observed.tsv"
        rt_path = backbones_root / "data" / f"{city}_routed.tsv"
    else:
        base_cond = f"{city}_later"
        obs_path = backbones_root / "campaign/fusion/private/views" / base_cond / "observed.tsv"
        rt_path = backbones_root / "campaign/fusion/private/views" / base_cond / "routed.tsv"

    csv_path = stbert_root / f"ST-BERT {prefix.upper()}/hex8/{prefix}_hex8_train+test_108_users.csv"
    obs_rows = _read_tsv(obs_path)
    rt_rows = _read_tsv(rt_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        raw_csv = list(csv.DictReader(f))

    if len(obs_rows) != len(raw_csv):
        raise ValueError(f"Source CSV length mismatch for {condition}")

    users = sorted({r["user"] for r in obs_rows if r["split"] == "train"})
    label_map = {u: i for i, u in enumerate(users)}
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
    dates_check: Dict[Tuple[str, str], List[str]] = collections.defaultdict(list)

    for v_row, r_row in zip(obs_rows, rt_rows):
        role = v_row["split"]
        s_idx = int(v_row["source_row"])
        orig = raw_csv[s_idx]
        if orig["user"] != v_row["user"]:
            raise ValueError(f"User mismatch at source_row {s_idx}")
        date_iso = _parse_utc_date(ast.literal_eval(orig["time_full"])[0])
        dates_check[(v_row["user"], role)].append(date_iso)

        if role == "test" and not allow_test:
            continue

        visits_raw = v_row["sequence"].split()[:300]
        route_raw = r_row["sequence"].split()[:300]
        finer_h3 = orig["h3"].split()[: len(visits_raw)]
        has_res9 = bool(finer_h3 and h3.get_resolution(finer_h3[0]) == 9)

        pois = orig["poi"].split()[: len(visits_raw)]
        cats = orig["category"].split()[: len(visits_raw)]
        times_parsed = [tuple(map(int, t.split(":"))) for t in orig["time"].split()[: len(visits_raw)]]
        clock_sec = [3600 * h + 60 * m + s for h, m, s in times_parsed]
        wkday = int(orig["weekday"]) % 7

        if not (len(pois) == len(cats) == len(clock_sec) == len(visits_raw)):
            raise ValueError(f"Aligned attribute length mismatch on {v_row['row_id']}")

        v_seq, r_seq = transform_channels(input_mode, visits_raw, route_raw, v_row["row_id"])
        splits[role].append(
            TrajectoryRecord(
                row_id=v_row["row_id"],
                user=v_row["user"],
                label=label_map[v_row["user"]],
                split=role,
                visits=v_seq,
                route=r_seq,
                visits_fine=finer_h3 if (has_res9 and input_mode not in ("r", "routes_only")) else None,
                pois=pois,
                categories=cats,
                clock_seconds=clock_sec,
                weekday=wkday,
                date_str=date_iso,
                source_row=s_idx,
            )
        )

    if not is_supplied:
        for u in users:
            if not (max(dates_check[(u, "train")]) < min(dates_check[(u, "val")])):
                raise ValueError(f"Chronology violation train/val for {u}")
            if allow_test and not (max(dates_check[(u, "val")]) < min(dates_check[(u, "test")])):
                raise ValueError(f"Chronology violation val/test for {u}")

    return DatasetBundle(
        condition=condition,
        track="rich_context",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=splits["train"][0].route is not None,
        has_fine_visits=splits["train"][0].visits_fine is not None,
        has_rich_context=True,
        provenance={
            "condition": condition,
            "input_mode": input_mode,
            "observed_sha256": sha256_file(obs_path),
            "routed_sha256": sha256_file(rt_path),
            "source_csv_sha256": sha256_file(csv_path),
        },
    )


def _load_precision_nyc(
    cohort: str,
    arm: str,
    allow_test: bool,
    backbones_root: Path,
    stbert_root: Path,
) -> DatasetBundle:
    """Load NYC res-8 + res-9 visit precision cohorts matching campaign/precision/protocol.json."""
    proto_path = backbones_root / "campaign/precision/protocol.json"
    if proto_path.is_file():
        proto = json.loads(proto_path.read_text())
        proto_sha = sha256_file(proto_path)
    else:
        import gzip
        mf_path = REPO_ROOT / "splits" / "benchmark_splits.json.gz"
        with gzip.open(mf_path, "rt", encoding="utf-8") as gz_f:
            proto = json.load(gz_f)["precision_protocol"]
        proto_sha = sha256_file(mf_path)
    nyc_dir = stbert_root / "ST-BERT NYC/hex8"

    excluded = set()
    if cohort == "nyc126_prec":
        p108 = nyc_dir / proto["cohorts"]["nyc108"]["source"]
        with p108.open(newline="", encoding="utf-8-sig") as f:
            excluded = {r["user"] for r in csv.DictReader(f)}
        spec = proto["cohorts"]["nyc126"]
    elif cohort == "nyc108_prec":
        spec = proto["cohorts"]["nyc108"]
    else:
        raise ValueError(cohort)

    src_path = nyc_dir / spec["source"]
    if sha256_file(src_path) != spec["source_sha256"]:
        raise ValueError(f"SHA256 mismatch on {spec['source']}")

    raw_items = []
    by_user = collections.defaultdict(list)
    with src_path.open(newline="", encoding="utf-8-sig") as f:
        for index, raw in enumerate(csv.DictReader(f)):
            person = raw["user"]
            if person in excluded:
                continue
            finer = raw["h3"].split()[:300]
            route = raw["id"].split()[:300]
            times = ast.literal_eval(raw["time_full"])
            day = _parse_utc_date(times[0])
            rid = f"{spec['row_prefix']}_{index}"
            by_user[person].append((day, len(raw_items)))
            raw_items.append(
                {
                    "row_id": rid,
                    "user": person,
                    "index": index,
                    "date": day,
                    "v9": finer,
                    "v8": [_h3_parent8(c) for c in finer],
                    "r8": route,
                }
            )

    for dated in by_user.values():
        dated.sort()
        n = len(dated)
        ntest, nval = max(1, round(0.2 * n)), max(1, round(0.1 * n))
        groups = (
            dated[: n - nval - ntest],
            dated[n - nval - ntest : n - ntest],
            dated[n - ntest :],
        )
        for role, subset in zip(("train", "val", "test"), groups):
            for _, idx in subset:
                raw_items[idx]["split"] = role

    users = sorted(by_user.keys())
    label_map = {u: i for i, u in enumerate(users)}
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
    use_fine = arm in ("fine", "fine_route")
    use_route = arm in ("coarse_route", "fine_route")

    for r in raw_items:
        role = r["split"]
        if role == "test" and not allow_test:
            continue
        splits[role].append(
            TrajectoryRecord(
                row_id=r["row_id"],
                user=r["user"],
                label=label_map[r["user"]],
                split=role,
                visits=r["v8"],
                route=r["r8"] if use_route else None,
                visits_fine=r["v9"] if use_fine else None,
                date_str=r["date"],
                source_row=r["index"],
            )
        )

    return DatasetBundle(
        condition=f"{cohort}_{arm}",
        track="precision",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=use_route,
        has_fine_visits=use_fine,
        has_rich_context=False,
        provenance={
            "condition": cohort,
            "arm": arm,
            "protocol_sha256": proto_sha,
            "source_sha256": spec["source_sha256"],
        },
    )


def _load_single_or_supplied(
    condition: str,
    input_mode: str,
    allow_test: bool,
    backbones_root: Path,
) -> DatasetBundle:
    if condition == "geolife_gps":
        tsv_path = backbones_root / "data/geolife_gps.tsv"
        rows = _read_tsv(tsv_path)
        users = sorted({r["user"] for r in rows if r["split"] == "train"})
        label_map = {u: i for i, u in enumerate(users)}
        splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
        for r in rows:
            role = r["split"]
            if role == "test" and not allow_test:
                continue
            splits[role].append(
                TrajectoryRecord(
                    row_id=r["row_id"],
                    user=r["user"],
                    label=label_map[r["user"]],
                    split=role,
                    visits=r["sequence"].split()[:300],
                    route=None,
                    source_row=int(r["source_row"]),
                )
            )
        return DatasetBundle(
            condition="geolife_gps",
            track="spatial_single",
            users=users,
            train=splits["train"],
            val=splits["val"],
            test=splits["test"],
            has_route=False,
            has_fine_visits=False,
            has_rich_context=False,
            provenance={"condition": "geolife_gps", "data_sha256": sha256_file(tsv_path)},
        )

    if condition in ("nyc108_supplied", "tky108_supplied"):
        prefix = condition.split("_")[0]
        obs_path = backbones_root / "data" / f"{prefix}_observed.tsv"
        rt_path = backbones_root / "data" / f"{prefix}_routed.tsv"
        return _load_paired_tsv(obs_path, rt_path, condition, input_mode, allow_test)

    raise ValueError(f"Unsupported single/supplied condition: {condition}")


def _load_sealed_benchmark(
    dataset: str,
    split_seed: int,
    allow_test: bool,
    backbones_root: Path,
) -> DatasetBundle:
    ds_key = "rome"
    folder = backbones_root / "campaign/benchmarks/private/data" / f"{ds_key}_s{split_seed}_r1"
    meta = json.loads((folder / "meta.json").read_text())
    with np.load(folder / "vocab.npz", allow_pickle=False) as v:
        itos = [str(x) for x in v["itos"]]

    users = [str(i) for i in range(meta["n_users"])]
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}

    roles_to_load = ("train", "val", "test") if allow_test else ("train", "val")
    for role in roles_to_load:
        part_path = folder / f"{role}.npz"
        if sha256_file(part_path) != meta["parts"][role]:
            raise ValueError(f"Corrupted partition hash for {dataset} {role}")
        with np.load(part_path, allow_pickle=False) as z:
            tokens = z["tokens"]
            offsets = z["offsets"]
            labels = z["labels"]
            rids = z["rid"]
        for i in range(len(labels)):
            tok_slice = tokens[offsets[i] : offsets[i + 1]]
            seq = [itos[int(t)] if int(t) >= 4 else "UNK_CELL" for t in tok_slice[:300]]
            lbl = int(labels[i])
            splits[role].append(
                TrajectoryRecord(
                    row_id=str(int(rids[i])),
                    user=str(lbl),
                    label=lbl,
                    split=role,
                    visits=seq,
                    route=None,
                    source_row=int(rids[i]),
                )
            )

    return DatasetBundle(
        condition=f"{dataset}_s{split_seed}",
        track="spatial_single",
        users=users,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=False,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={
            "condition": dataset,
            "split_seed": split_seed,
            "split_hash": meta["split_hash"],
            "vocab_sha256": meta["vocab_sha256"],
        },
    )


def _load_roster_scale_ho(
    condition: str,  # 'nyc_roster_108' | 'nyc_roster_335' | 'nyc_roster_800' | 'nyc_roster_1082' | 'tdrive_9489'
    split_seed: int,
    allow_test: bool,
) -> DatasetBundle:
    """Load Foursquare-NYC (108..1,082 users) or Beijing T-Drive (9,489 taxis) higher-order scaling cohorts."""
    if condition.startswith("nyc_roster_"):
        target_users = int(condition.removeprefix("nyc_roster_"))
        csv_path = DEFAULT_POINT2HEX_ROOT / "ho_foursquare-nyc/ho_nycFourSquare_res8.csv"
        user_col = "user_id"
        max_len = 300
    elif condition == "tdrive_9489":
        target_users = 0  # all eligible taxis (>= 5 trajectories)
        csv_path = DEFAULT_HO_ROOT / "ho_tdrive/ho_tdrive_res8.csv"
        user_col = "taxi_id"
        max_len = 512
    else:
        raise ValueError(condition)

    by_user: Dict[str, List[Tuple[int, List[str]]]] = collections.defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            uid = (row.get(user_col) or "").strip()
            traj_str = (row.get("higher_order_trajectory") or "").strip()
            if not uid or not traj_str:
                continue
            cells = traj_str.split()[:max_len]
            if cells:
                by_user[uid].append((idx, cells))

    def _u_key(u: str):
        return (0, int(u), "") if u.isdigit() else (1, 0, u)

    eligible = sorted((u for u, items in by_user.items() if len(items) >= 5), key=_u_key)
    if target_users > 0:
        ranked = sorted(eligible, key=lambda u: (-len(by_user[u]), _u_key(u)))
        chosen = sorted(ranked[:target_users], key=_u_key)
    else:
        chosen = eligible

    label_map = {u: i for i, u in enumerate(chosen)}
    splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
    for u in chosen:
        items = by_user[u]
        n = len(items)
        n_test = max(1, (2 * n + 5) // 10)
        n_val = max(1, (2 * n + 10) // 20)
        rng = np.random.default_rng([split_seed, 2, zlib.crc32(u.encode())])
        perm = rng.permutation(n)
        te_idx = perm[:n_test]
        va_idx = perm[n_test : n_test + n_val]
        tr_idx = perm[n_test + n_val :]
        for role, p_idxs in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
            if role == "test" and not allow_test:
                continue
            for pi in sorted(p_idxs):
                row_i, cells = items[int(pi)]
                splits[role].append(
                    TrajectoryRecord(
                        row_id=f"{condition}_s{split_seed}_{row_i}",
                        user=u,
                        label=label_map[u],
                        split=role,
                        visits=cells,
                        route=None,
                        source_row=row_i,
                    )
                )

    return DatasetBundle(
        condition=f"{condition}_s{split_seed}",
        track="roster_scaling",
        users=chosen,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        has_route=False,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={
            "condition": condition,
            "split_seed": split_seed,
            "users": len(chosen),
            "source_file": csv_path.name,
        },
    )


def load_dataset(
    condition: str,
    input_mode: str = "vr",
    allow_test: bool = False,
    split_seed: int = 0,
    precision_arm: str = "fine_route",
    max_train_days: Optional[int] = None,
    backbones_root: Path = DEFAULT_BACKBONES_ROOT,
    stbert_root: Path = DEFAULT_STBERT_ROOT,
) -> DatasetBundle:
    """Master entry point for all GCN-TULHOR & TULBench benchmarks."""
    if condition in PAIRED_PRIMARY:
        base = backbones_root / "campaign/fusion/private/views" / condition
        dts = backbones_root / "campaign/generalization/private/dates" / f"{condition}.tsv"
        return _load_paired_tsv(
            base / "observed.tsv",
            base / "routed.tsv",
            condition,
            input_mode,
            allow_test,
            dates_path=dts,
            max_train_days=max_train_days,
        )
    if condition in PAIRED_GENERALIZATION:
        base = backbones_root / "campaign/generalization/views" / condition
        dts = backbones_root / "campaign/generalization/private/dates" / f"{condition}.tsv"
        return _load_paired_tsv(
            base / "observed.tsv",
            base / "routed.tsv",
            condition,
            input_mode,
            allow_test,
            dates_path=dts,
            max_train_days=max_train_days,
        )
    if condition == "tky108_public_r7_later":
        return _load_public_tokyo_r7(input_mode, allow_test)
    if condition in GLOBAL_CUTOFF_SPECS:
        return _load_global_calendar_cutoff(condition, input_mode, allow_test, backbones_root)
    if condition in ("nyc108_rich", "tky108_rich", "nyc108_supplied_rich", "tky108_supplied_rich"):
        return _load_rich_context(condition, input_mode, allow_test, backbones_root, stbert_root)
    if condition in ("nyc108_prec", "nyc126_prec"):
        return _load_precision_nyc(condition, precision_arm, allow_test, backbones_root, stbert_root)
    if condition in ("geolife_gps", "nyc108_supplied", "tky108_supplied"):
        return _load_single_or_supplied(condition, input_mode, allow_test, backbones_root)
    if condition == "rome_taxi":
        return _load_sealed_benchmark(condition, split_seed, allow_test, backbones_root)
    if condition.startswith("nyc_roster_") or condition == "tdrive_9489":
        return _load_roster_scale_ho(condition, split_seed, allow_test)
    raise ValueError(f"Unknown dataset condition: {condition}")
