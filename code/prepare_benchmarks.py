#!/usr/bin/env python3
"""Materialize SHA-256-verified TULBench & GCN-TULHOR benchmark splits from public archives.

Reads public upstream archives under `DATA_ROOT` (default `./data/`):
  - TULHOR check-in H3 CSVs (`ST-BERT NYC/TKY/hex{7,8,9}/*.csv`)
  - Point2Hex Zenodo CSVs (`ho_geolife/ho_geolife_res8.csv`, `ho_rome/ho_rome_res8.csv`)
  - Optional Gowalla Houston check-ins (`gowalla-all.csv` + SNAP `loc-gowalla_totalCheckins.txt.gz`)
plus the zero-coordinate row-index manifest `splits/benchmark_splits.json.gz`, and writes
the local `.tsv`, `.npz`, and `protocol.json` split views consumed by `data_loader.py`.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
csv.field_size_limit(32 * 1024 * 1024)

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))
from tulbench_paths import (  # noqa: E402
    get_point2hex_dataset_root,
    get_stbert_dataset_root,
)
import h3  # noqa: E402

FIELDS = ("row_id", "user", "split", "sequence", "source_row")
DATE_FIELDS = ("row_id", "user", "date", "split")
CAP = 300
ROLE_DECODE = {"t": "train", "v": "val", "e": "test"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_manifest() -> dict:
    manifest_path = REPO_ROOT / "splits" / "benchmark_splits.json.gz"
    with gzip.open(manifest_path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_tsv_atomic(path: Path, fieldnames: Tuple[str, ...], rows: Iterable[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return sha256_file(path)


@lru_cache(maxsize=262144)
def _utc_day(ts: str) -> str:
    dt = datetime.strptime(ts, "%a %b %d %H:%M:%S %z %Y")
    if dt.utcoffset() != timedelta(0):
        raise ValueError(f"Expected UTC timestamp, got {ts}")
    return dt.date().isoformat()


@lru_cache(maxsize=524288)
def _h3_parent(cell: str, res: int) -> str:
    return h3.cell_to_parent(cell, res)


def _midpoint_cell(a: str, b: str) -> str:
    (lat1, lon1), (lat2, lon2) = h3.cell_to_latlng(a), h3.cell_to_latlng(b)
    r1, c1 = math.radians(lat1), math.radians(lon1)
    r2, c2 = math.radians(lat2), math.radians(lon2)
    x = math.cos(r1) * math.cos(c1) + math.cos(r2) * math.cos(c2)
    y = math.cos(r1) * math.sin(c1) + math.cos(r2) * math.sin(c2)
    z = math.sin(r1) + math.sin(r2)
    return h3.latlng_to_cell(
        math.degrees(math.atan2(z, math.hypot(x, y))),
        math.degrees(math.atan2(y, x)),
        h3.get_resolution(a),
    )


@lru_cache(maxsize=262144)
def _chord_cells(a: str, b: str) -> Tuple[str, ...]:
    try:
        return tuple(h3.grid_path_cells(a, b))
    except h3.H3BaseException:
        mid = _midpoint_cell(a, b)
        left = _chord_cells(a, mid)
        right = _chord_cells(mid, b)
        return left + right[1:]


def _bridge_sequence(obs: Tuple[str, ...]) -> Tuple[str, ...]:
    seq = [obs[0]]
    for a, b in pairwise(obs):
        if a == b:
            seq.append(b)
        else:
            seq.extend(_chord_cells(a, b)[1:])
    return tuple(seq)


def _chronological_roles(keys: Iterable[Tuple[str, str]]) -> Dict[Tuple[str, str], str]:
    by_user: Dict[str, List[str]] = collections.defaultdict(list)
    for user, day in keys:
        by_user[user].append(day)
    roles: Dict[Tuple[str, str], str] = {}
    for user, days in by_user.items():
        days.sort()
        n_test = max(1, round(0.2 * len(days)))
        n_val = max(1, round(0.1 * len(days)))
        for role, grp in (
            ("train", days[: -n_test - n_val]),
            ("val", days[-n_test - n_val : -n_test]),
            ("test", days[-n_test:]),
        ):
            for d in grp:
                roles[(user, d)] = role
    return roles


def _load_city_archive(stbert_root: Path, city: str, res: int = 8, roster: str = "108") -> Tuple[Path, Dict[Tuple[str, str], dict], List[dict]]:
    csv_path = stbert_root / f"ST-BERT {city.upper()}/hex{res}/{city}_hex{res}_train+test_{roster}_users.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    records: Dict[Tuple[str, str], dict] = {}
    for i, r in enumerate(raw):
        times = tuple(ast.literal_eval(r["time_full"]))
        day = _utc_day(times[0])
        records[(r["user"], day)] = {
            "user": r["user"],
            "day": day,
            "i": i,
            "ts": times,
            "obs": tuple(r["h3"].split()),
            "route": tuple(r["id"].split()),
        }
    return csv_path, records, raw


def _write_paired_views(
    out_dir: Path,
    name: str,
    records: Dict[Tuple[str, str], dict],
    roles: Dict[Tuple[str, str], str],
    res: int,
    row_prefix: str | None = None,
    use_bridge: bool = False,
    dates_out: Path | None = None,
) -> Tuple[str, str]:
    obs_rows, rtd_rows, dt_rows = [], [], []
    pfx = row_prefix or name
    for key, r in sorted(records.items(), key=lambda item: item[1]["i"]):
        if key not in roles:
            continue
        split = roles[key]
        obs = tuple(_h3_parent(c, res) for c in r["obs"])
        rtd = _bridge_sequence(obs) if use_bridge else r["route"]
        rid = f"{pfx}_{r['i']}"
        obs_rows.append({"row_id": rid, "user": r["user"], "split": split, "sequence": " ".join(obs[:CAP]), "source_row": r["i"]})
        rtd_rows.append({"row_id": rid, "user": r["user"], "split": split, "sequence": " ".join(rtd[:CAP]), "source_row": r["i"]})
        dt_rows.append({"row_id": rid, "user": r["user"], "date": r["day"], "split": split})
    h_obs = write_tsv_atomic(out_dir / "observed.tsv", FIELDS, obs_rows)
    h_rtd = write_tsv_atomic(out_dir / "routed.tsv", FIELDS, rtd_rows)
    if dates_out is not None:
        write_tsv_atomic(dates_out, DATE_FIELDS, dt_rows)
    return h_obs, h_rtd


def prepare_foursquare_cohorts(out_root: Path, stbert_root: Path, manifest: dict) -> List[str]:
    done: List[str] = []
    # Write clean multi-scale precision protocol metadata
    proto_path = out_root / "campaign" / "precision" / "protocol.json"
    proto_path.parent.mkdir(parents=True, exist_ok=True)
    proto_path.write_text(json.dumps(manifest["precision_protocol"], indent=2) + "\n", encoding="utf-8")

    for city, comp_n in (("nyc", 126), ("tky", 335)):
        p108, primary, raw108 = _load_city_archive(stbert_root, city, 8, "108")
        if not p108.is_file():
            continue
        exp_sha = manifest["upstream_sha256"][p108.name]
        if sha256_file(p108) != exp_sha:
            raise ValueError(f"Upstream SHA-256 mismatch on {p108}")

        # 1. Primary chronological later-day split (`nyc108_later`, `tky108_later`)
        c_lat = f"{city}108_later"
        roles_108 = _chronological_roles(primary.keys())
        h_o, h_r = _write_paired_views(
            out_root / "campaign/fusion/private/views" / c_lat,
            c_lat,
            primary,
            roles_108,
            res=8,
            row_prefix=f"{city}108",
            dates_out=out_root / "campaign/generalization/private/dates" / f"{c_lat}.tsv",
        )
        assert h_o == manifest["expected_view_sha256"][c_lat]["observed"], f"Hash mismatch {c_lat} observed"
        assert h_r == manifest["expected_view_sha256"][c_lat]["routed"], f"Hash mismatch {c_lat} routed"
        done.append(c_lat)

        # 2. Deterministic H3 bridge (`nyc108_bridge`, `tky108_bridge`)
        c_br = f"{city}108_bridge"
        _write_paired_views(
            out_root / "campaign/generalization/views" / c_br,
            c_br,
            primary,
            roles_108,
            res=8,
            row_prefix=f"{city}108",
            use_bridge=True,
        )
        done.append(c_br)

        # 3. Legacy supplied compatibility split (`data/{city}108_{observed,routed}.tsv`)
        sup_codes = manifest["supplied"][f"{city}108"]
        sup_obs, sup_rtd = [], []
        for i, r in enumerate(raw108):
            role = ROLE_DECODE[sup_codes[i]]
            obs8 = [_h3_parent(c, 8) for c in r["h3"].split()[:CAP]]
            rtd8 = r["id"].split()[:CAP]
            rid = f"{city}108_{i}"
            sup_obs.append({"row_id": rid, "user": r["user"], "split": role, "sequence": " ".join(obs8), "source_row": i})
            sup_rtd.append({"row_id": rid, "user": r["user"], "split": role, "sequence": " ".join(rtd8), "source_row": i})
        hs_o = write_tsv_atomic(out_root / "data" / f"{city}108_observed.tsv", FIELDS, sup_obs)
        hs_r = write_tsv_atomic(out_root / "data" / f"{city}108_routed.tsv", FIELDS, sup_rtd)
        assert hs_o == manifest["expected_view_sha256"][f"{city}108_supplied"]["observed"]
        assert hs_r == manifest["expected_view_sha256"][f"{city}108_supplied"]["routed"]
        done.append(f"{city}108_supplied")

        # 4. Disjoint full-set complement (`nyc126_later`, `tky335_later`)
        p_full = stbert_root / f"ST-BERT {city.upper()}/hex8/{city}_hex8_train+test_full_set_users.csv"
        if p_full.is_file():
            _, full_recs, _ = _load_city_archive(stbert_root, city, 8, "full_set")
            pri_users = {u for u, _ in primary}
            comp_recs = {k: v for k, v in full_recs.items() if k[0] not in pri_users}
            c_comp = f"{city}{comp_n}_later"
            hc_o, hc_r = _write_paired_views(
                out_root / "campaign/generalization/views" / c_comp,
                c_comp,
                comp_recs,
                _chronological_roles(comp_recs.keys()),
                res=8,
                dates_out=out_root / "campaign/generalization/private/dates" / f"{c_comp}.tsv",
            )
            assert hc_o == manifest["expected_view_sha256"][c_comp]["observed"]
            assert hc_r == manifest["expected_view_sha256"][c_comp]["routed"]
            done.append(c_comp)

        # 5. Common multi-resolution R7/R8/R9 (`{city}108_common_r{7,8,9}`)
        res_files = {res: stbert_root / f"ST-BERT {city.upper()}/hex{res}/{city}_hex{res}_train+test_full_set_users.csv" for res in (7, 8, 9)}
        if all(fp.is_file() for fp in res_files.values()):
            ds_by_res = {res: _load_city_archive(stbert_root, city, res, "full_set")[1] for res in (7, 8, 9)}
            matched = {k for k, r in primary.items() if all(k in ds and ds[k]["ts"] == r["ts"] for ds in ds_by_res.values())}
            roles_common = _chronological_roles(matched)
            for res, ds in ds_by_res.items():
                recs_r = {k: dict(ds[k], i=primary[k]["i"]) for k in matched}
                c_res = f"{city}108_common_r{res}"
                _write_paired_views(
                    out_root / "campaign/generalization/views" / c_res,
                    c_res,
                    recs_r,
                    roles_common,
                    res=res,
                    row_prefix=f"{city}108",
                )
                done.append(c_res)
    return done


def prepare_point2hex_gps_cohorts(out_root: Path, p2h_root: Path, manifest: dict) -> List[str]:
    done: List[str] = []
    # 1. GeoLife GPS-42 (`data/geolife_gps.tsv`)
    gl_csv = p2h_root / "ho_geolife/ho_geolife_res8.csv"
    if gl_csv.is_file():
        assert sha256_file(gl_csv) == manifest["upstream_sha256"]["ho_geolife_res8.csv"]
        with gl_csv.open(newline="", encoding="utf-8-sig") as f:
            gl_raw = list(csv.DictReader(f))
        gl_rows = []
        for src_idx, code in manifest["geolife_gps"]:
            raw_r = gl_raw[int(src_idx)]
            seq = " ".join(raw_r["higher_order_trajectory"].split()[:CAP])
            gl_rows.append({
                "row_id": f"geolife_{int(src_idx)}",
                "user": raw_r["user_id"].strip(),
                "split": ROLE_DECODE[code],
                "sequence": seq,
                "source_row": int(src_idx),
            })
        h_gl = write_tsv_atomic(out_root / "data/geolife_gps.tsv", FIELDS, gl_rows)
        assert h_gl == manifest["expected_view_sha256"]["geolife_gps"]
        done.append("geolife_gps")

    # 2. 5-Split Rome Taxi-308 (`campaign/benchmarks/private/data/rome_s{0..4}_r1/`)
    rm_csv = p2h_root / "ho_rome/ho_rome_res8.csv"
    if rm_csv.is_file():
        src_sha = sha256_file(rm_csv)
        assert src_sha == manifest["upstream_sha256"]["ho_rome_res8.csv"]
        with rm_csv.open(newline="", encoding="utf-8-sig") as f:
            rm_raw = list(csv.DictReader(f))

        for seed_str, spec in sorted(manifest["rome_taxi"].items(), key=lambda kv: int(kv[0])):
            all_rids = [*spec["train"], *spec["val"], *spec["test"]]
            taxis = sorted({rm_raw[r]["taxi_id"].strip() for r in all_rids}, key=int)
            label_map = {t: i for i, t in enumerate(taxis)}

            # Build strictly training-seen + 1-ring H3 vocabulary
            seen_cells = sorted({
                c
                for r in spec["train"]
                for c in rm_raw[r]["higher_order_trajectory"].split()[:512]
            })
            seen_set = set(seen_cells)
            ring1_cells = sorted({
                nb
                for c in seen_cells
                if h3.is_valid_cell(c)
                for nb in h3.grid_disk(c, 1)
                if nb not in seen_set
            })
            itos = ["[PAD]", "[CLS]", "[MASK]", "[UNK]", *seen_cells, *ring1_cells]
            stoi = {tok: idx for idx, tok in enumerate(itos)}
            kinds = np.array([0, 0, 0, 0, *([1] * len(seen_cells)), *([4] * len(ring1_cells))], dtype=np.int8)

            d_out = out_root / "campaign/benchmarks/private/data" / f"rome_s{seed_str}_r1"
            d_out.mkdir(parents=True, exist_ok=True)
            np.savez(d_out / "vocab.npz", itos=np.asarray(itos), kind=kinds)

            parts_sha = {}
            for role in ("train", "val", "test"):
                rids = np.asarray(spec[role], dtype=np.int64)
                tok_lists = [
                    [stoi.get(c, 3) for c in rm_raw[int(r)]["higher_order_trajectory"].split()[:512]]
                    for r in rids
                ]
                lens = [len(x) for x in tok_lists]
                offsets = np.cumsum([0, *lens], dtype=np.int64)
                tokens = np.asarray([t for seq in tok_lists for t in seq], dtype=np.int32)
                labels = np.asarray([label_map[rm_raw[int(r)]["taxi_id"].strip()] for r in rids], dtype=np.int64)
                part_file = d_out / f"{role}.npz"
                np.savez(part_file, tokens=tokens, offsets=offsets, labels=labels, rid=rids)
                parts_sha[role] = sha256_file(part_file)

            meta = {
                "dataset": "rome",
                "seed": int(seed_str),
                "n_users": len(taxis),
                "split_hash": spec["split_hash"],
                "source_sha256": src_sha,
                "vocab_sha256": sha256_file(d_out / "vocab.npz"),
                "parts": parts_sha,
            }
            (d_out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            done.append(f"rome_s{seed_str}_r1")
    return done


def prepare_gowalla_houston(out_root: Path, data_root: Path, manifest: dict) -> List[str]:
    gw_csv = data_root / "gowalla" / "gowalla-all.csv"
    snap_gz = data_root / "gowalla" / "loc-gowalla_totalCheckins.txt.gz"
    if not (gw_csv.is_file() and snap_gz.is_file()):
        return []
    assert sha256_file(gw_csv) == manifest["upstream_sha256"]["gowalla-all.csv"]
    assert sha256_file(snap_gz) == manifest["upstream_sha256"]["loc-gowalla_totalCheckins.txt.gz"]

    with gw_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    keys = {(r["GPSTime"].replace(" ", "T") + "Z", r["poi1"]) for r in rows}
    candidates = collections.defaultdict(list)
    with gzip.open(snap_gz, "rt", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if (r[1], r[4]) in keys:
                candidates[(r[1], r[4])].append((r[0], float(r[2]), float(r[3])))

    possibilities = []
    owner_cands = {}
    for r in rows:
        key = (r["GPSTime"].replace(" ", "T") + "Z", r["poi1"])
        who = {
            uid: (lat, lon)
            for uid, lat, lon in candidates[key]
            if abs(lat - float(r["Lon"])) < 1e-6 and abs(lon - float(r["Lat"])) < 1e-6
        }
        uid = r["ObjectID"]
        if uid not in owner_cands:
            owner_cands[uid] = set(who)
        else:
            owner_cands[uid].intersection_update(who)
        possibilities.append(who)
    owners = {u: next(iter(v)) for u, v in owner_cands.items()}

    daily = collections.defaultdict(list)
    for i, (r, who) in enumerate(zip(rows, possibilities)):
        lat, lon = who[owners[r["ObjectID"]]]
        daily[(r["ObjectID"], r["GPSTime"][:10])].append((r["GPSTime"], i, h3.latlng_to_cell(lat, lon, 8)))
    days = {k: v for k, v in daily.items() if len(v) >= 3}
    active = collections.Counter(k[0] for k in days)
    eligible = {k: v for k, v in days.items() if active[k[0]] >= 5}
    records = {
        k: {"i": i, "user": k[0], "day": k[1], "obs": tuple(x[2] for x in sorted(v)), "route": ()}
        for i, (k, v) in enumerate(sorted(eligible.items()))
    }
    h_o, h_r = _write_paired_views(
        out_root / "campaign/generalization/views/gowalla_houston_bridge",
        "gowalla_houston_bridge",
        records,
        _chronological_roles(records.keys()),
        res=8,
        use_bridge=True,
    )
    assert h_o == manifest["expected_view_sha256"]["gowalla_houston_bridge"]["observed"]
    assert h_r == manifest["expected_view_sha256"]["gowalla_houston_bridge"]["routed"]
    return ["gowalla_houston_bridge"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out_root",
        type=Path,
        default=Path(os.environ.get("ARCHIVE_ROOT") or os.environ.get("DATA_ROOT") or (REPO_ROOT / "data")),
        help="Destination directory where prepared split views will be written (defaults to DATA_ROOT).",
    )
    args = parser.parse_args()

    manifest = load_split_manifest()
    stbert_root = get_stbert_dataset_root()
    p2h_root = get_point2hex_dataset_root()
    data_root = Path(os.environ.get("DATA_ROOT") or (REPO_ROOT / "data"))

    built = []
    if stbert_root.is_dir():
        built.extend(prepare_foursquare_cohorts(args.out_root, stbert_root, manifest))
    if p2h_root.is_dir():
        built.extend(prepare_point2hex_gps_cohorts(args.out_root, p2h_root, manifest))
    built.extend(prepare_gowalla_houston(args.out_root, data_root, manifest))

    if not built:
        print(f"No upstream archives found under {data_root}; place TULHOR / Point2Hex CSVs first.", file=sys.stderr)
        raise SystemExit(1)
    print(f"Prepared and SHA-256 verified {len(built)} benchmark split views under {args.out_root}: {', '.join(built)}")


if __name__ == "__main__":
    main()
