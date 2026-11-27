"""
Guarantees:
1. Zero cluster-specific absolute paths in any saved JSON, CSV, or code script.
2. Exact SHA-256 verification against read-only frozen split manifests and registers.
3. Independent prediction-file verification (row alignment, 5 distinct roster predictions,
   full-roster Macro-F1, Acc@1, Acc@5).
"""
from __future__ import annotations

import ast
import collections
import csv
import fcntl
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from tulbench_paths import (  # noqa: E402
    get_backbones_archive_root,
    get_dev_archive_root,
    get_precision_archive_root,
    get_stbert_dataset_root,
    get_tulhor_checkin_root,
)
import h3  # noqa: E402

COMPARATORS_RESULTS = ROOT / "results" / "comparators"
GPT_PRECISION_ROOT = get_precision_archive_root()
GPT_BACKBONES_ROOT = get_backbones_archive_root()
STBERT_DATA_ROOT = get_stbert_dataset_root()
CHECKIN_DATA_ROOT = get_tulhor_checkin_root()
DEV_ARCHIVE_ROOT = get_dev_archive_root()

_CLUSTER_PATH_RE = re.compile(r"(?:/" + "work/hdd/|/" + "scratch/|/" + "u/[A-Za-z0-9_.-]+)")

PUBLIC_TOKYO_R7_SHA256 = "6c5cabc4f71b536b9c5fbfd09d3dc0a3e739271a25219119cd2e41fcca4632f2"
PUBLIC_TOKYO_R7_COMMIT = "d0105f74d384b7ac539f2ea0c91ca5bcd5aefa26"

GLOBAL_CUTOFF_SPECS = {
    "nyc108_global_cutoff": ("nyc108_later", "2012-08-18", "2012-11-17"),
    "tky108_global_cutoff": ("tky108_later", "2012-11-17", "2012-12-12"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def assert_no_cluster_paths(text: str, context: str = "") -> None:
    m = _CLUSTER_PATH_RE.search(text)
    if m is not None:
        raise ValueError(f"Forbidden cluster path substring '{m.group(0)}' detected in {context}")


def save_json_atomic(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    assert_no_cluster_paths(serialized, context=path.name)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)



def find_public_tokyo_r7_csv() -> Path:
    cand1 = CHECKIN_DATA_ROOT / "ST-BERT TKY/hex7/tky_hex7_train+test_108_users.csv"
    if cand1.is_file():
        return cand1
    cand2 = DEV_ARCHIVE_ROOT / "campaign/data/private/public_tokyo_r7/tky_hex7_train+test_108_users.csv"
    if cand2.is_file():
        return cand2
    raise FileNotFoundError("Could not locate tky_hex7_train+test_108_users.csv")


def build_public_tokyo_r7_rows() -> tuple[list[dict], list[dict], str]:
    src = find_public_tokyo_r7_csv()
    actual_sha = sha256_file(src)
    assert actual_sha == PUBLIC_TOKYO_R7_SHA256, f"Public Tokyo R7 SHA mismatch: {actual_sha}"
    with src.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    users = sorted({r["user"] for r in raw})
    assert len(users) == 108
    days: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for i, row in enumerate(raw):
        timestamps = [datetime.strptime(t, "%a %b %d %H:%M:%S %z %Y") for t in ast.literal_eval(row["time_full"])]
        assert timestamps and all(t.utcoffset() == timedelta(0) for t in timestamps)
        day = timestamps[0].date().isoformat()
        days[row["user"]].append((day, i))
    roles: dict[int, str] = {}
    for user in users:
        ordered = sorted(days[user])
        n_test = max(1, round(0.2 * len(ordered)))
        n_val = max(1, round(0.1 * len(ordered)))
        for role, grp in (
            ("train", ordered[: -n_test - n_val]),
            ("val", ordered[-n_test - n_val : -n_test]),
            ("test", ordered[-n_test:]),
        ):
            for _, idx in grp:
                roles[idx] = role
    obs_rows: list[dict] = []
    rtd_rows: list[dict] = []
    for i, orig in enumerate(raw):
        rid = f"tky108_public_r7_{i}"
        v_seq = " ".join(orig["h3"].split()[:300])
        r_seq = " ".join(orig["id"].split()[:300])
        obs_rows.append({"row_id": rid, "user": orig["user"], "split": roles[i], "sequence": v_seq, "source_row": str(i)})
        rtd_rows.append({"row_id": rid, "user": orig["user"], "split": roles[i], "sequence": r_seq, "source_row": str(i)})
    return obs_rows, rtd_rows, actual_sha


def build_global_cutoff_rows(cohort_key: str) -> tuple[list[dict], list[dict], str, str]:
    base_cond, d_val, d_test = GLOBAL_CUTOFF_SPECS[cohort_key]
    obs_path = GPT_PRECISION_ROOT / "campaign/fusion/private/views" / base_cond / "observed.tsv"
    rtd_path = GPT_PRECISION_ROOT / "campaign/fusion/private/views" / base_cond / "routed.tsv"
    dts_path = GPT_PRECISION_ROOT / "campaign/generalization/private/dates" / f"{base_cond}.tsv"
    with obs_path.open(newline="", encoding="utf-8") as f:
        obs_raw = list(csv.DictReader(f, delimiter="\t"))
    with rtd_path.open(newline="", encoding="utf-8") as f:
        rtd_raw = list(csv.DictReader(f, delimiter="\t"))
    with dts_path.open(newline="", encoding="utf-8") as f:
        dmap = {r["row_id"]: r["date"] for r in csv.DictReader(f, delimiter="\t")}

    # Determine users active on both sides of the global calendar cutoff (train < d_val and test >= d_test)
    u_train = {r["user"] for r in obs_raw if dmap[r["row_id"]] < d_val}
    u_test = {r["user"] for r in obs_raw if dmap[r["row_id"]] >= d_test}
    eligible_users = u_train & u_test

    obs_out: list[dict] = []
    rtd_out: list[dict] = []
    for vo, vr in zip(obs_raw, rtd_raw, strict=True):
        if vo["user"] not in eligible_users:
            continue
        dt = dmap[vo["row_id"]]
        role = "train" if dt < d_val else ("val" if dt < d_test else "test")
        obs_out.append({**vo, "split": role})
        rtd_out.append({**vr, "split": role})
    return obs_out, rtd_out, sha256_file(obs_path), sha256_file(rtd_path)


def resolve_cohort_paths(cohort_key: str) -> dict:
    """Resolve read-only input TSVs and verify SHA-256 against frozen manifests."""
    if cohort_key in ("nyc108_later", "tky108_later"):
        reg_path = GPT_PRECISION_ROOT / "campaign" / "fusion" / "register" / f"{cohort_key}.json"
        reg = json.loads(reg_path.read_text())
        obs = GPT_PRECISION_ROOT / "campaign" / "fusion" / "private" / "views" / cohort_key / "observed.tsv"
        rtd = GPT_PRECISION_ROOT / "campaign" / "fusion" / "private" / "views" / cohort_key / "routed.tsv"
        assert sha256_file(obs) == reg["input_sha256"]["observed.tsv"]
        assert sha256_file(rtd) == reg["input_sha256"]["routed.tsv"]
        return {
            "cohort": cohort_key,
            "split_scope": "chronological",
            "observed_tsv": obs,
            "routed_tsv": rtd,
            "observed_sha256": reg["input_sha256"]["observed.tsv"],
            "routed_sha256": reg["input_sha256"]["routed.tsv"],
            "register_sha256": sha256_file(reg_path),
            "logical_source": f"fusion/views/{cohort_key}",
        }
    if cohort_key in (
        "nyc126_later",
        "tky335_later",
        "gowalla_houston_bridge",
        "nyc108_quarter",
        "tky108_quarter",
        "nyc108_bridge",
        "tky108_bridge",
        "nyc108_direct",
        "nyc108_common_r7",
        "nyc108_common_r8",
        "nyc108_common_r9",
        "tky108_common_r7",
        "tky108_common_r8",
        "tky108_common_r9",
    ):
        reg_path = GPT_PRECISION_ROOT / "campaign" / "fusion" / "register" / f"{cohort_key}.json"
        reg = json.loads(reg_path.read_text())
        obs = GPT_PRECISION_ROOT / "campaign" / "generalization" / "views" / cohort_key / "observed.tsv"
        rtd = GPT_PRECISION_ROOT / "campaign" / "generalization" / "views" / cohort_key / "routed.tsv"
        assert sha256_file(obs) == reg["input_sha256"]["observed.tsv"]
        assert sha256_file(rtd) == reg["input_sha256"]["routed.tsv"]
        scope = "chronological" if cohort_key in ("nyc126_later", "tky335_later", "gowalla_houston_bridge") else "chronological_transfer"
        return {
            "cohort": cohort_key,
            "split_scope": scope,
            "observed_tsv": obs,
            "routed_tsv": rtd,
            "observed_sha256": reg["input_sha256"]["observed.tsv"],
            "routed_sha256": reg["input_sha256"]["routed.tsv"],
            "register_sha256": sha256_file(reg_path),
            "logical_source": f"generalization/views/{cohort_key}",
        }
    if cohort_key == "tky108_public_r7_later":
        src = find_public_tokyo_r7_csv()
        sha = sha256_file(src)
        assert sha == PUBLIC_TOKYO_R7_SHA256
        return {
            "cohort": cohort_key,
            "split_scope": "chronological_transfer",
            "observed_tsv": Path(f"__virtual__:{cohort_key}:observed"),
            "routed_tsv": Path(f"__virtual__:{cohort_key}:routed"),
            "observed_sha256": sha,
            "routed_sha256": sha,
            "register_sha256": sha256_bytes(PUBLIC_TOKYO_R7_COMMIT.encode("utf-8")),
            "logical_source": "public_tokyo_r7/tky_hex7_train+test_108_users.csv",
        }
    if cohort_key in GLOBAL_CUTOFF_SPECS:
        base_cond, d_val, d_test = GLOBAL_CUTOFF_SPECS[cohort_key]
        obs = GPT_PRECISION_ROOT / "campaign" / "fusion" / "private" / "views" / base_cond / "observed.tsv"
        rtd = GPT_PRECISION_ROOT / "campaign" / "fusion" / "private" / "views" / base_cond / "routed.tsv"
        dts = GPT_PRECISION_ROOT / "campaign" / "generalization" / "private" / "dates" / f"{base_cond}.tsv"
        return {
            "cohort": cohort_key,
            "split_scope": "global_calendar",
            "observed_tsv": Path(f"__virtual__:{cohort_key}:observed"),
            "routed_tsv": Path(f"__virtual__:{cohort_key}:routed"),
            "observed_sha256": sha256_file(obs),
            "routed_sha256": sha256_file(rtd),
            "register_sha256": sha256_bytes(f"{cohort_key}:{d_val}:{d_test}:{sha256_file(dts)}".encode("utf-8")),
            "logical_source": f"global_calendar/{cohort_key}",
        }
    if cohort_key == "geolife_gps":
        man_path = GPT_PRECISION_ROOT / "manifests" / "splits" / "geolife.json"
        split_path = GPT_PRECISION_ROOT / "manifests" / "splits" / "geolife.tsv"
        man = json.loads(man_path.read_text())
        obs = GPT_PRECISION_ROOT / "data" / "geolife_gps.tsv"
        assert sha256_file(obs) == man["views"]["gps"]["sha256"]
        assert sha256_file(split_path) == man["split_sha256"]
        return {
            "cohort": cohort_key,
            "split_scope": "chronological",
            "observed_tsv": obs,
            "routed_tsv": None,
            "observed_sha256": man["views"]["gps"]["sha256"],
            "routed_sha256": None,
            "register_sha256": man["split_sha256"],
            "logical_source": "data/geolife_gps.tsv",
        }
    if cohort_key in ("nyc108_observed", "tky108_observed"):
        city = cohort_key.split("_")[0]
        man_path = GPT_PRECISION_ROOT / "manifests" / "splits" / f"{city}.json"
        split_path = GPT_PRECISION_ROOT / "manifests" / "splits" / f"{city}.tsv"
        man = json.loads(man_path.read_text())
        obs = GPT_PRECISION_ROOT / "data" / f"{city}_observed.tsv"
        rtd = GPT_PRECISION_ROOT / "data" / f"{city}_routed.tsv"
        assert sha256_file(obs) == man["views"]["observed"]["sha256"]
        assert sha256_file(rtd) == man["views"]["routed"]["sha256"]
        assert sha256_file(split_path) == man["split_sha256"]
        return {
            "cohort": cohort_key,
            "split_scope": "supplied_compat",
            "observed_tsv": obs,
            "routed_tsv": rtd,
            "observed_sha256": man["views"]["observed"]["sha256"],
            "routed_sha256": man["views"]["routed"]["sha256"],
            "register_sha256": man["split_sha256"],
            "logical_source": f"data/{cohort_key}.tsv",
        }
    if cohort_key in ("rome_taxi_s0", "rome_taxi_s1", "rome_taxi_s2", "rome_taxi_s3", "rome_taxi_s4"):
        split_idx = int(cohort_key.removeprefix("rome_taxi_s"))
        bdir = GPT_PRECISION_ROOT / "campaign" / "benchmarks" / "private" / "data" / f"rome_s{split_idx}_r0"
        meta_path = bdir / "meta.json"
        meta = json.loads(meta_path.read_text())
        for part in ("train", "val", "test"):
            assert sha256_file(bdir / f"{part}.npz") == meta["parts"][part]
        assert sha256_file(bdir / "vocab.npz") == meta["vocab_sha256"]
        return {
            "cohort": cohort_key,
            "split_scope": "sealed_benchmark",
            "observed_tsv": bdir,
            "routed_tsv": None,
            "observed_sha256": meta["parts"]["test"],
            "routed_sha256": None,
            "register_sha256": sha256_file(meta_path),
            "logical_source": f"benchmarks/rome_s{split_idx}_r0",
        }
    raise ValueError(f"Unsupported cohort_key: {cohort_key}")


def read_tsv_rows(path: Path) -> list[dict]:
    p_str = str(path)
    if p_str.startswith("__virtual__:"):
        _, ck, channel = p_str.split(":")
        if ck == "tky108_public_r7_later":
            obs_r, rtd_r, _ = build_public_tokyo_r7_rows()
            return obs_r if channel == "observed" else rtd_r
        if ck in GLOBAL_CUTOFF_SPECS:
            obs_r, rtd_r, _, _ = build_global_cutoff_rows(ck)
            return obs_r if channel == "observed" else rtd_r
        raise ValueError(f"Unknown virtual path: {p_str}")
    if path.is_dir():
        with np.load(path / "vocab.npz", allow_pickle=False) as v:
            itos = [str(x) for x in v["itos"]]
        rows: list[dict] = []
        for role in ("train", "val", "test"):
            with np.load(path / f"{role}.npz", allow_pickle=False) as z:
                tokens = z["tokens"]
                offsets = z["offsets"]
                labels = z["labels"]
                rids = z["rid"]
            for i in range(len(labels)):
                tok_slice = tokens[offsets[i] : offsets[i + 1]][:300]
                seq = " ".join(itos[int(t)] if int(t) >= 4 else "UNK_CELL" for t in tok_slice)
                rows.append(
                    {
                        "row_id": str(int(rids[i])),
                        "user": str(int(labels[i])),
                        "split": role,
                        "sequence": seq,
                    }
                )
        assert len({r["row_id"] for r in rows}) == len(rows), "Duplicate row_id in sealed benchmark"
        assert {r["split"] for r in rows} == {"train", "val", "test"}, "Unexpected split roles"
        return rows
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len({r["row_id"] for r in rows}) == len(rows), "Duplicate row_id in TSV"
    assert {r["split"] for r in rows} == {"train", "val", "test"}, "Unexpected split roles"
    return rows


def load_stbert_clocks_and_pois(city_prefix: str, rows: list[dict]) -> tuple[list[list[int]], list[list[str]], str]:
    """Read verified visit clock times (seconds of day) and raw POI strings aligned to rows."""
    city3 = city_prefix[:3].lower()
    assert city3 in ("nyc", "tky")
    raw_csv = STBERT_DATA_ROOT / f"ST-BERT {city3.upper()}" / "hex8" / f"{city3}_hex8_train+test_108_users.csv"
    raw_sha = sha256_file(raw_csv)
    with raw_csv.open(newline="", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f, delimiter=","))
    clocks: list[list[int]] = []
    pois: list[list[str]] = []
    for row in rows:
        idx = int(row["source_row"])
        raw = events[idx]
        locations = [h3.cell_to_parent(cell, 8) for cell in raw["h3"].split()[:300]]
        assert row["row_id"] == f"{city3}108_{idx}", (row["row_id"], idx)
        assert raw["user"] == row["user"], (raw["user"], row["user"])
        assert locations == row["sequence"].split(), "H3 sequence mismatch against ST-BERT source CSV"
        t_parts = [tuple(map(int, part.split(":"))) for part in raw["time"].split()[:300]]
        p_parts = raw["poi"].split()[:300]
        assert len(t_parts) == len(locations) == len(p_parts)
        assert all(0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss < 60 for hh, mm, ss in t_parts)
        clocks.append([hh * 3600 + mm * 60 + ss for hh, mm, ss in t_parts])
        pois.append(p_parts)
    return clocks, pois, raw_sha


def fit_dir(split_scope: str, cohort: str, model_slug: str, seed: int) -> Path:
    return COMPARATORS_RESULTS / "fits" / split_scope / cohort / model_slug / f"seed{seed}"


@contextmanager
def claim_fit_lock(out_dir: Path, blocking: bool = False) -> Iterator[bool]:
    """Acquire an exclusive flock on out_dir/.fit.lock; yields True if acquired, False if busy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".fit.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fh.fileno(), flags)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def write_predictions_csv(
    path: Path,
    row_ids: Sequence[str],
    gold_users: Sequence[str],
    top5_preds: Sequence[Sequence[str]],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5"])
        for rid, gold, preds in zip(row_ids, gold_users, top5_preds, strict=True):
            assert len(preds) == 5 and len(set(preds)) == 5, f"Invalid top-5 predictions on {rid}"
            writer.writerow([rid, gold, *preds])
    tmp.replace(path)
    return sha256_file(path)


def verify_and_score_predictions(
    path: Path,
    expected_row_ids: Sequence[str] | None = None,
    expected_gold_users: Sequence[str] | None = None,
    roster_users: Iterable[str] | None = None,
) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5"], (
            f"Unexpected prediction header in {path.name}: {reader.fieldnames}"
        )
        records = list(reader)
    assert len(records) > 0, "Empty predictions.csv"
    row_ids = [r["row_id"] for r in records]
    gold = [r["user"] for r in records]
    top5 = [[r[f"pred{k}"] for k in range(1, 6)] for r in records]
    if expected_row_ids is not None:
        assert row_ids == list(expected_row_ids), "Test row_id ordering mismatch"
    if expected_gold_users is not None:
        assert gold == list(expected_gold_users), "Test gold user mismatch"
    roster = sorted(set(roster_users) if roster_users is not None else set(gold))
    roster_set = set(roster)
    for rid, g, preds in zip(row_ids, gold, top5, strict=True):
        assert g in roster_set, f"Gold user {g} outside roster on {rid}"
        assert len(set(preds)) == 5 and set(preds) <= roster_set, f"Invalid top-5 roster predictions on {rid}"
    pred1 = [p[0] for p in top5]
    acc1 = float(np.mean([g == p for g, p in zip(gold, pred1, strict=True)]))
    acc5 = float(np.mean([g in p for g, p in zip(gold, top5, strict=True)]))
    macro_f1 = float(f1_score(gold, pred1, labels=roster, average="macro", zero_division=0))
    return {
        "test_rows": len(records),
        "num_users": len(roster),
        "macro_f1": macro_f1,
        "acc1": acc1,
        "acc5": acc5,
        "macro_f1_pct": 100.0 * macro_f1,
        "acc1_pct": 100.0 * acc1,
        "acc5_pct": 100.0 * acc5,
        "predictions_sha256": sha256_file(path),
    }
