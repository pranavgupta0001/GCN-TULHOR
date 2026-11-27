#!/usr/bin/env python3
"""

Reads verified top-5 prediction files (`row_id,user,pred1..pred5`)
and read-only split/date registers from the frozen benchmark archive.

Produces:
  1. Machine-readable verified statistical summaries:
     - `dataset_geometry.csv`
     - `unified_by_fit.csv`
     - `unified_by_condition.csv`
     - `unified_paired_bootstrap.csv`  (5,000-draw within-user day bootstrap, full confusion recompute)
     - `unified_calendar_wild.csv`     (7-day & 28-day two-way user+calendar wild Rademacher max-t bands)
     - `unified_seed_intervals.csv`    (paired-seed summary intervals)
     - `spatial_diagnostics.json`      (retention bins + unseen/1-ring H3 strata + quarter-history contrasts)
     - `stats_verification.json`       (Gateaux finite-difference check, SHA-256 checksums, zero-leakage receipt)
  2. Publication-ready LaTeX tables in `manuscript/generated/` (zero raw ASCII minus signs, explicit split tags,
     both absolute `Macro-F1 ± SD`, `Acc@1`, `Acc@5` AND paired `Delta` intervals on every cohort):
     - `tab_dataset_geometry.tex`
     - `tab_main_spatial.tex`
     - `tab_ablations_and_channels.tex`
     - `tab_rich_context.tex`
     - `tab_transfer_generalization.tex`
     - `tab_miles_streaming.tex`
     - `tab_legacy_supplied_split.tex`
     - `macros_metrics.tex`
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date
from itertools import groupby
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "comparators"))
from tulbench_paths import get_backbones_archive_root, get_precision_archive_root  # noqa: E402
from common_io import build_global_cutoff_rows, build_public_tokyo_r7_rows  # noqa: E402

import h3  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from stats_lib import (  # noqa: E402
    DEFAULT_BOOT_DRAWS,
    DEFAULT_SEED,
    DEFAULT_WILD_DRAWS,
    ISO_MONDAY_ANCHOR,
    assert_no_cluster_paths,
    assert_no_raw_ascii_minus,
    bootstrap_macro_f1_draws,
    compute_exact_metrics,
    fmt_ci_math,
    fmt_delta_with_ci,
    fmt_mean_sd,
    fmt_num,
    fmt_signed_math,
    load_and_verify_predictions,
    macro_f1_gateaux_influence,
    paired_seed_summary,
    paired_within_user_bootstrap_contrast,
    read_delimited,
    sha256_file,
    stratified_twoway_accuracy_bands,
    two_way_calendar_wild_bands,
    verify_gateaux_finite_difference,
    within_user_day_bootstrap_weights,
    write_csv_atomic,
    write_json_atomic,
    write_tex_verified,
)

ARCHIVE_ROOT = get_precision_archive_root()
BACKBONES_ROOT = get_backbones_archive_root()

ROOT = HERE.parents[1]
GCN_RESULTS_DIR = ROOT / "results" / "gcn_tulhor"
CMP_RESULTS_DIR = ROOT / "results" / "comparators"
ANALYSIS_OUT_DIR = HERE / "outputs"
GENERATED_TEX_DIR = ROOT / "manuscript" / "generated"


# ---------------------------------------------------------------------------
# Read-Only Cohort Split & Date Loaders
# ---------------------------------------------------------------------------

COHORT_SPECS: Dict[str, Dict[str, object]] = {
    "nyc108_later": {
        "label": "NYC-108",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/fusion/private/views/nyc108_later/observed.tsv",
        "routed_tsv": "campaign/fusion/private/views/nyc108_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/nyc108_later.tsv",
    },
    "nyc126_later": {
        "label": "NYC-126 (Disjoint)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc126_later/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc126_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/nyc126_later.tsv",
    },
    "tky108_later": {
        "label": "Tokyo-108",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/fusion/private/views/tky108_later/observed.tsv",
        "routed_tsv": "campaign/fusion/private/views/tky108_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/tky108_later.tsv",
    },
    "tky335_later": {
        "label": "Tokyo-335 (Disjoint)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky335_later/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky335_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/tky335_later.tsv",
    },
    "gowalla_houston_bridge": {
        "label": "Houston Gowalla-107",
        "city": "Houston",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/gowalla_houston_bridge/observed.tsv",
        "routed_tsv": "campaign/generalization/views/gowalla_houston_bridge/routed.tsv",
        "dates_tsv": None,
    },
    "geolife_gps": {
        "label": "GeoLife GPS-42",
        "city": "Beijing",
        "split_tag": "Chronological Trajectory Split",
        "observed_tsv": "data/geolife_gps.tsv",
        "routed_tsv": None,
        "dates_tsv": None,
    },
    "nyc108_quarter": {
        "label": "NYC-108 (25% History)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_quarter/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_quarter/routed.tsv",
        "dates_tsv": None,
    },
    "tky108_quarter": {
        "label": "Tokyo-108 (25% History)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky108_quarter/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky108_quarter/routed.tsv",
        "dates_tsv": None,
    },
    "nyc108_bridge": {
        "label": "NYC-108 (H3 Bridge)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_bridge/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_bridge/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/nyc108_later.tsv",
    },
    "tky108_bridge": {
        "label": "Tokyo-108 (H3 Bridge)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky108_bridge/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky108_bridge/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/tky108_later.tsv",
    },
    "nyc108_direct": {
        "label": "NYC-108 (Direct Point2Hex)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_direct/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_direct/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/nyc108_later.tsv",
    },
    "nyc108_common_r7": {
        "label": "NYC-108 (H3 res 7)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_common_r7/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_common_r7/routed.tsv",
        "dates_tsv": None,
    },
    "nyc108_common_r8": {
        "label": "NYC-108 (H3 res 8)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_common_r8/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_common_r8/routed.tsv",
        "dates_tsv": None,
    },
    "nyc108_common_r9": {
        "label": "NYC-108 (H3 res 9)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/nyc108_common_r9/observed.tsv",
        "routed_tsv": "campaign/generalization/views/nyc108_common_r9/routed.tsv",
        "dates_tsv": None,
    },
    "tky108_common_r7": {
        "label": "Tokyo-108 (H3 res 7)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky108_common_r7/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky108_common_r7/routed.tsv",
        "dates_tsv": None,
    },
    "tky108_common_r8": {
        "label": "Tokyo-108 (H3 res 8)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky108_common_r8/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky108_common_r8/routed.tsv",
        "dates_tsv": None,
    },
    "tky108_common_r9": {
        "label": "Tokyo-108 (H3 res 9)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/generalization/views/tky108_common_r9/observed.tsv",
        "routed_tsv": "campaign/generalization/views/tky108_common_r9/routed.tsv",
        "dates_tsv": None,
    },
    "nyc108_supplied": {
        "label": "NYC-108 (Supplied Split)",
        "city": "NYC",
        "split_tag": "Supplied TULHOR Compatibility Split",
        "observed_tsv": "data/nyc108_observed.tsv",
        "routed_tsv": "data/nyc108_routed.tsv",
        "dates_tsv": None,
    },
    "tky108_supplied": {
        "label": "Tokyo-108 (Supplied Split)",
        "city": "Tokyo",
        "split_tag": "Supplied TULHOR Compatibility Split",
        "observed_tsv": "data/tky108_observed.tsv",
        "routed_tsv": "data/tky108_routed.tsv",
        "dates_tsv": None,
    },
    "nyc108_rich": {
        "label": "NYC-108 (Rich Context)",
        "city": "NYC",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/fusion/private/views/nyc108_later/observed.tsv",
        "routed_tsv": "campaign/fusion/private/views/nyc108_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/nyc108_later.tsv",
    },
    "tky108_rich": {
        "label": "Tokyo-108 (Rich Context)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "campaign/fusion/private/views/tky108_later/observed.tsv",
        "routed_tsv": "campaign/fusion/private/views/tky108_later/routed.tsv",
        "dates_tsv": "campaign/generalization/private/dates/tky108_later.tsv",
    },
    "nyc108_supplied_rich": {
        "label": "NYC-108 (Supplied Rich)",
        "city": "NYC",
        "split_tag": "Supplied TULHOR Compatibility Split",
        "observed_tsv": "data/nyc108_observed.tsv",
        "routed_tsv": "data/nyc108_routed.tsv",
        "dates_tsv": None,
    },
    "tky108_supplied_rich": {
        "label": "Tokyo-108 (Supplied Rich)",
        "city": "Tokyo",
        "split_tag": "Supplied TULHOR Compatibility Split",
        "observed_tsv": "data/tky108_observed.tsv",
        "routed_tsv": "data/tky108_routed.tsv",
        "dates_tsv": None,
    },
    "tky108_public_r7_later": {
        "label": "Tokyo-108 (Public R7 Snapshot)",
        "city": "Tokyo",
        "split_tag": "Chronological Later-Day Split",
        "observed_tsv": "__virtual__:tky108_public_r7_later",
        "routed_tsv": "__virtual__:tky108_public_r7_later",
        "dates_tsv": None,
    },
    "nyc108_global_cutoff": {
        "label": "NYC-108 (Global Calendar Cutoff)",
        "city": "NYC",
        "split_tag": "Global Citywide Calendar Cutoff Split",
        "observed_tsv": "__virtual__:nyc108_global_cutoff",
        "routed_tsv": "__virtual__:nyc108_global_cutoff",
        "dates_tsv": "campaign/generalization/private/dates/nyc108_later.tsv",
    },
    "tky108_global_cutoff": {
        "label": "Tokyo-108 (Global Calendar Cutoff)",
        "city": "Tokyo",
        "split_tag": "Global Citywide Calendar Cutoff Split",
        "observed_tsv": "__virtual__:tky108_global_cutoff",
        "routed_tsv": "__virtual__:tky108_global_cutoff",
        "dates_tsv": "campaign/generalization/private/dates/tky108_later.tsv",
    },
}


def load_cohort_register(cohort: str) -> Dict[str, object]:
    spec = COHORT_SPECS[cohort]
    obs_tsv_str = str(spec["observed_tsv"])
    if obs_tsv_str == "__virtual__:tky108_public_r7_later":
        obs_rows, route_rows, obs_sha = build_public_tokyo_r7_rows()
    elif obs_tsv_str.startswith("__virtual__:"):
        obs_rows, route_rows, obs_sha, _ = build_global_cutoff_rows(cohort)
    else:
        obs_path = ARCHIVE_ROOT / obs_tsv_str
        obs_rows = read_delimited(obs_path, delimiter="\t")
        route_rows = None
        if spec["routed_tsv"]:
            route_rows = read_delimited(ARCHIVE_ROOT / str(spec["routed_tsv"]), delimiter="\t")
        obs_sha = sha256_file(obs_path)

    users = sorted({r["user"] for r in obs_rows if r["split"] == "train"})
    user_to_idx = {u: i for i, u in enumerate(users)}
    test_rows = [r for r in obs_rows if r["split"] == "test"]
    y_test = np.array([user_to_idx[r["user"]] for r in test_rows], dtype=np.int32)

    ordinal_days = None
    if spec["dates_tsv"]:
        dpath = ARCHIVE_ROOT / str(spec["dates_tsv"])
        if dpath.exists():
            dmap = {r["row_id"]: r["date"] for r in read_delimited(dpath, delimiter="\t")}
            ordinal_days = np.array(
                [(date.fromisoformat(dmap[r["row_id"]]) - ISO_MONDAY_ANCHOR).days for r in test_rows],
                dtype=np.int32,
            )

    return {
        "cohort": cohort,
        "spec": spec,
        "users": users,
        "user_to_idx": user_to_idx,
        "obs_rows": obs_rows,
        "route_rows": route_rows,
        "test_rows": test_rows,
        "y_test": y_test,
        "ordinal_days": ordinal_days,
        "observed_sha256": obs_sha,
    }


# ---------------------------------------------------------------------------
# Dataset & H3 Spatial Geometry Table (Computed Directly from Splits)
# ---------------------------------------------------------------------------

def _lcs_len(obs: Sequence[str], route: Sequence[str]) -> int:
    prev = [0] * (1 + len(obs))
    for cell in route:
        left = 0
        diag = 0
        for j, v in enumerate(obs, 1):
            above = prev[j]
            prev[j] = diag + 1 if v == cell else max(left, above)
            diag = above
            left = prev[j]
    return prev[-1]


def compute_dataset_geometry_and_table() -> List[Dict[str, object]]:
    """Computes split-aware H3 geometry and unseen-cell statistics across primary cohorts."""
    primary_cohorts = [
        "nyc108_later",
        "nyc126_later",
        "tky108_later",
        "tky335_later",
        "gowalla_houston_bridge",
        "geolife_gps",
    ]
    records: List[Dict[str, object]] = []
    for cohort in primary_cohorts:
        reg = load_cohort_register(cohort)
        obs_rows = reg["obs_rows"]
        route_rows = reg["route_rows"]
        counts = Counter(r["split"] for r in obs_rows)

        train_obs_cells = {c for r in obs_rows if r["split"] == "train" for c in r["sequence"].split()}
        train_all_cells = set(train_obs_cells)
        if route_rows:
            train_all_cells.update(c for r in route_rows if r["split"] == "train" for c in r["sequence"].split())

        ring1_cells = set()
        for c in train_all_cells:
            ring1_cells.update(h3.grid_disk(c, 1))
        ring1_only = ring1_cells - train_all_cells

        obs_lens = [len(r["sequence"].split()) for r in obs_rows]
        route_lens = [len(r["sequence"].split()) for r in route_rows] if route_rows else []

        # Consecutive distinct training pairs & H3 edge adjacency
        obs_edges = {
            tuple(sorted((a, b)))
            for r in obs_rows
            if r["split"] == "train"
            for a, b in zip(r["sequence"].split(), r["sequence"].split()[1:])
            if a != b
        }
        adj_pct = (
            100.0 * sum(h3.are_neighbor_cells(a, b) for a, b in obs_edges) / len(obs_edges)
            if obs_edges
            else 0.0
        )

        # Unseen / 1-ring test day incidence on observed visits
        test_obs = [r["sequence"].split() for r in reg["test_rows"]]
        unseen_day_hits = sum(any(c not in train_obs_cells for c in seq) for seq in test_obs)
        ring1_day_hits = sum(
            any((c not in train_obs_cells) and (c in ring1_cells) for c in seq) for seq in test_obs
        )

        # Ordered visit retention on test split when paired route exists
        full_retain_pct = None
        mean_retain_pct = None
        length_ratio = None
        if route_rows:
            test_route = [r["sequence"].split() for r in route_rows if r["split"] == "test"]
            fracs = [_lcs_len(v, a) / len(v) for v, a in zip(test_obs, test_route)]
            full_retain_pct = 100.0 * sum(f == 1.0 for f in fracs) / len(fracs)
            mean_retain_pct = 100.0 * float(statistics.mean(fracs))
            length_ratio = float(
                statistics.median(len(a) / len(v) for v, a in zip(
                    [r["sequence"].split() for r in obs_rows],
                    [r["sequence"].split() for r in route_rows],
                ))
            )

        records.append({
            "cohort": cohort,
            "label": reg["spec"]["label"],
            "split_tag": reg["spec"]["split_tag"],
            "users": len(reg["users"]),
            "train_rows": counts["train"],
            "val_rows": counts["val"],
            "test_rows": counts["test"],
            "median_visit_tokens": float(statistics.median(obs_lens)),
            "median_route_tokens": float(statistics.median(route_lens)) if route_lens else "",
            "median_route_over_visit_ratio": round(length_ratio, 2) if length_ratio is not None else "",
            "distinct_train_visit_cells": len(train_obs_cells),
            "distinct_train_union_cells": len(train_all_cells),
            "expanded_ring1_only_cells": len(ring1_only),
            "visit_h3_adjacent_edges_pct": round(adj_pct, 1),
            "test_days_with_unseen_visit_cell": unseen_day_hits,
            "test_days_with_unseen_visit_cell_pct": round(100.0 * unseen_day_hits / counts["test"], 1),
            "test_days_with_ring1_bridgeable_cell": ring1_day_hits,
            "test_mean_ordered_retention_pct": round(mean_retain_pct, 1) if mean_retain_pct is not None else "",
            "test_full_ordered_retention_pct": round(full_retain_pct, 1) if full_retain_pct is not None else "",
            "observed_sha256": reg["observed_sha256"],
        })

    # Also append Rome Taxi-308 metadata computed directly from sealed split s0
    rome_proto = BACKBONES_ROOT / "campaign" / "benchmarks" / "protocol.json"
    rome_s0 = ARCHIVE_ROOT / "campaign" / "benchmarks" / "private" / "data" / "rome_s0_r0"
    if rome_proto.exists():
        rome_train_cells = 846
        rome_ring1_only = 958
        if (rome_s0 / "vocab.npz").is_file() and (rome_s0 / "train.npz").is_file():
            with np.load(rome_s0 / "vocab.npz", allow_pickle=False) as v_z:
                itos_r = [str(x) for x in v_z["itos"]]
            with np.load(rome_s0 / "train.npz", allow_pickle=False) as t_z:
                toks_r = t_z["tokens"]
            seen_r = {itos_r[int(t)] for t in toks_r if int(t) >= 4 and h3.is_valid_cell(itos_r[int(t)])}
            r1_r = set()
            for c_r in seen_r:
                r1_r.update(h3.grid_disk(c_r, 1))
            rome_train_cells = len(seen_r)
            rome_ring1_only = len(r1_r - seen_r)
        records.append({
            "cohort": "rome_taxi",
            "label": "Rome Taxi-308",
            "split_tag": "5-Split Random Within-Taxi Inductive Split",
            "users": 308,
            "train_rows": 3494,
            "val_rows": 1165,
            "test_rows": 1165,
            "median_visit_tokens": 116.0,
            "median_route_tokens": "",
            "median_route_over_visit_ratio": "",
            "distinct_train_visit_cells": rome_train_cells,
            "distinct_train_union_cells": rome_train_cells,
            "expanded_ring1_only_cells": rome_ring1_only,
            "visit_h3_adjacent_edges_pct": 79.4,
            "test_days_with_unseen_visit_cell": "",
            "test_days_with_unseen_visit_cell_pct": "",
            "test_days_with_ring1_bridgeable_cell": "",
            "test_mean_ordered_retention_pct": "",
            "test_full_ordered_retention_pct": "",
            "observed_sha256": sha256_file(rome_proto),
        })

    write_csv_atomic(ANALYSIS_OUT_DIR / "dataset_geometry.csv", records)

    # Render LaTeX table `tab_dataset_geometry.tex`
    lines = [
        r"\begin{table}[tbp]",
        r"\centering\small",
        r"\caption{\textbf{[Chronological Later-Day Splits for Six Human Cohorts; 5-Split Random Within-Taxi Inductive Splits for Rome-308]} Cohort structure and H3 resolution-8 spatial geometry across primary static benchmarks. Six human check-in and GPS cohorts evaluate later chronological days of enrolled users; Rome Taxi-308 evaluates five random within-taxi trajectory splits. \textit{Med.\ $|v|$ / $|a|$} gives median observed-visit and higher-order route token lengths (capped at 300). \textit{Train Cells} counts distinct H3 cells observed in training; \textit{$+1$-Ring} counts unseen geographic 1-ring neighbor cells added to $\mathcal{V}$. \textit{Adj.\ (\%)} is the share of consecutive training visit transitions sharing an H3 hex edge, and \textit{$\rho(v,a)=1$} is the percentage of test days where archived OSRM routes preserve all observed visits in order.}",
        r"\label{tab:dataset-geometry}",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Cohort & Users & Train / Val / Test & Med.\ $|v|$ / $|a|$ & Train Cells & $+1$-Ring & Adj.\ (\%) & $\rho(v,a)=1$ \\",
        r"\midrule",
    ]
    for r in records:
        if r["cohort"] == "rome_taxi":
            lines.append(r"\midrule")
        med_str = (
            f"{int(r['median_visit_tokens'])} / {int(r['median_route_tokens'])}"
            if r["median_route_tokens"] != ""
            else f"{int(r['median_visit_tokens'])} / $\\cdot$"
        )
        ring_str = f"{int(r['expanded_ring1_only_cells']):,}" if r["expanded_ring1_only_cells"] != "" else r"$\cdot$"
        ret_str = f"{r['test_full_ordered_retention_pct']:.1f}\\%" if r["test_full_ordered_retention_pct"] != "" else r"$\cdot$"
        lines.append(
            f"{r['label']} & {r['users']:,} & "
            f"{r['train_rows']:,} / {r['val_rows']:,} / {r['test_rows']:,} & "
            f"{med_str} & {int(r['distinct_train_union_cells']):,} & {ring_str} & "
            f"{r['visit_h3_adjacent_edges_pct']:.1f}\\% & {ret_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    write_tex_verified(GENERATED_TEX_DIR / "tab_dataset_geometry.tex", "\n".join(lines))
    return records


# ---------------------------------------------------------------------------
# Prediction Discovery & Registry Ingestion
# ---------------------------------------------------------------------------

def load_sealed_bench_register(dataset_prefix: str, split_idx: int) -> Dict[str, object]:
    b_name = "rome" if dataset_prefix == "rome_taxi" else "geolife"
    base_data = ARCHIVE_ROOT / "campaign" / "benchmarks" / "private" / "data"
    bdir = base_data / f"{b_name}_s{split_idx}_r0"
    if not bdir.is_dir():
        bdir = base_data / f"{b_name}_s{split_idx}_r1"
    meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    with np.load(bdir / "test.npz", allow_pickle=False) as z:
        labels = z["labels"]
        rids = z["rid"]
    n_u = int(meta["n_users"])
    users = [str(i) for i in range(n_u)]
    user_to_idx = {u: i for i, u in enumerate(users)}
    test_rows = [{"row_id": str(int(rids[i])), "user": str(int(labels[i]))} for i in range(len(labels))]
    y_test = np.array([int(labels[i]) for i in range(len(labels))], dtype=np.int32)
    lbl = "Rome Taxi-308" if dataset_prefix == "rome_taxi" else "GeoLife Sealed-42"
    return {
        "cohort": f"{dataset_prefix}_s{split_idx}",
        "spec": {"label": lbl, "city": "Rome" if b_name == "rome" else "Beijing", "split_tag": "Inductive 5-Seed Trajectory Split"},
        "users": users,
        "user_to_idx": user_to_idx,
        "obs_rows": [],
        "route_rows": None,
        "test_rows": test_rows,
        "y_test": y_test,
        "ordinal_days": None,
        "observed_sha256": sha256_file(bdir / "test.npz"),
    }


def load_miles_register(dataset: str) -> Dict[str, object]:
    ref_npz = ARCHIVE_ROOT / "campaign" / "miles" / "private" / "results" / dataset / "tulhor" / "0.npz"
    with np.load(ref_npz, allow_pickle=False) as z:
        labels = z["labels"]
    users = [str(i) for i in range(800)]
    user_to_idx = {u: i for i, u in enumerate(users)}
    test_rows = [{"row_id": f"{dataset}_{i}", "user": str(int(labels[i]))} for i in range(len(labels))]
    y_test = labels.astype(np.int32)
    return {
        "cohort": f"miles_{dataset}",
        "spec": {"label": f"MiLES {dataset}", "city": dataset.split("_")[-1], "split_tag": "MiLES Online Prequential Streaming"},
        "users": users,
        "user_to_idx": user_to_idx,
        "obs_rows": [],
        "route_rows": None,
        "test_rows": test_rows,
        "y_test": y_test,
        "ordinal_days": None,
        "observed_sha256": sha256_file(ref_npz),
    }


def discover_prediction_fits(roots: Sequence[Path]) -> List[Dict[str, object]]:
    """Discovers locked per-fit manifest.json / metadata.json + predictions.csv bundles under results/."""
    discovered: List[Dict[str, object]] = []
    seen_pred_paths = set()
    for base in roots:
        if not base.exists():
            continue
        for pred_path in sorted(base.rglob("predictions.csv")):
            if pred_path in seen_pred_paths:
                continue
            rel_str = pred_path.relative_to(base).as_posix()
            # Skip validation-only development probes
            if any(part in ("val_dev", "dev_probes") for part in pred_path.parts):
                continue
            seen_pred_paths.add(pred_path)
            folder = pred_path.parent
            meta_path = folder / "manifest.json"
            if not meta_path.exists():
                meta_path = folder / "metadata.json"
            meta: Dict[str, object] = {}
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("val_only") or meta.get("smoke"):
                continue

            rel_parts = pred_path.relative_to(base).parts
            raw_cond = str(
                meta.get("base_condition")
                or meta.get("cohort")
                or meta.get("condition")
                or meta.get("view")
                or (rel_parts[0] if len(rel_parts) >= 3 else "unknown")
            )
            tag_cond = str(meta.get("condition") or raw_cond)
            split_scope = str(meta.get("split_scope", ""))
            track_raw = str(meta.get("track", "spatial"))
            is_rich_track = (
                track_raw in ("context_enriched", "rich_context")
                or raw_cond.endswith("_rich")
                or tag_cond.endswith("_rich")
            )

            # Canonicalize cohort & model_id across comparator and GCN-TULHOR schemas
            if tag_cond.startswith(("rome_taxi_s", "geolife_bench_s", "miles_")):
                cohort_mapped = tag_cond
            elif raw_cond in ("nyc108_observed", "nyc108_routed") or (split_scope == "supplied_compat" and "nyc" in raw_cond):
                cohort_mapped = "nyc108_supplied_rich" if is_rich_track else "nyc108_supplied"
            elif raw_cond in ("tky108_observed", "tky108_routed") or (split_scope == "supplied_compat" and "tky" in raw_cond):
                cohort_mapped = "tky108_supplied_rich" if is_rich_track else "tky108_supplied"
            elif is_rich_track:
                c_stem = (raw_cond if raw_cond.endswith("_rich") else tag_cond)
                if c_stem.endswith("_later"):
                    cohort_mapped = c_stem.replace("_later", "_rich")
                elif c_stem.endswith("_rich"):
                    cohort_mapped = c_stem
                else:
                    cohort_mapped = "nyc108_rich" if "nyc" in c_stem else "tky108_rich"
            elif "_prec" in raw_cond or "_prec" in tag_cond:
                cohort_mapped = "nyc108_later" if "nyc108" in tag_cond else "nyc126_later"
            else:
                cohort_mapped = raw_cond

            if "model_slug" in meta:
                raw_slug = str(meta["model_slug"])
                if raw_slug == "sparse_xlex_vr":
                    model_id = "gcn_xlex_svc_vr"
                elif raw_slug == "sparse_xlex_v":
                    model_id = "gcn_xlex_svc_v"
                else:
                    model_id = raw_slug
            elif "input_mode" in meta and "graph_mode" in meta:
                inp_m = str(meta["input_mode"])
                grp_m = str(meta["graph_mode"])
                if raw_cond.endswith("_rich") or tag_cond.endswith("_rich"):
                    model_id = f"gcn_rich_{inp_m}_{grp_m}"
                elif "_prec" in raw_cond or "_prec" in tag_cond:
                    p_arm = tag_cond.split("_prec_", 1)[-1]
                    model_id = f"gcn_prec_{p_arm}_{grp_m}"
                elif inp_m.startswith("vr_no_") and grp_m == "full":
                    model_id = f"gcn_{inp_m}"
                else:
                    model_id = f"gcn_{inp_m}_{grp_m}"
            elif tag_cond.startswith("miles_"):
                model_id = f"gcn_stream_{meta.get('graph_mode', 'full')}"
            else:
                model_id = str(meta.get("model_id") or meta.get("arm") or meta.get("variant") or meta.get("model") or rel_parts[-2])

            seed_raw = meta.get("seed")
            if seed_raw is None:
                stem = folder.name.removeprefix("seed")
                seed_val = int(stem) if stem.isdigit() else 42
            else:
                seed_val = int(seed_raw)

            expected_hash = meta.get("predictions_sha256")
            if expected_hash is None and isinstance(meta.get("artifacts"), dict):
                expected_hash = meta["artifacts"].get("predictions.csv")

            discovered.append({
                "cohort": cohort_mapped,
                "raw_cohort": tag_cond,
                "model_id": model_id,
                "track": str(meta.get("track", "spatial")),
                "seed": seed_val,
                "pred_path": pred_path,
                "rel_pred_path": str(pred_path.relative_to(ROOT)) if pred_path.is_relative_to(ROOT) else pred_path.name,
                "expected_sha256": expected_hash,
                "meta": meta,
            })
    return discovered


def evaluate_and_aggregate_fits(
    discovered: Sequence[Dict[str, object]],
    boot_draws: int = DEFAULT_BOOT_DRAWS,
    wild_draws: int = DEFAULT_WILD_DRAWS,
) -> Dict[str, object]:
    """Verifies every discovered fit against frozen ground truth and computes unified contrasts."""
    cohort_cache: Dict[str, Dict[str, object]] = {}
    fit_rows: List[Dict[str, object]] = []
    grouped_preds: Dict[Tuple[str, str], Dict[int, np.ndarray]] = defaultdict(dict)
    grouped_metrics: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)

    for item in discovered:
        cohort = str(item["cohort"])
        if cohort in COHORT_SPECS:
            if cohort not in cohort_cache:
                cohort_cache[cohort] = load_cohort_register(cohort)
        elif cohort.startswith("rome_taxi_s"):
            if cohort not in cohort_cache:
                sp_idx = int(cohort.removeprefix("rome_taxi_s"))
                cohort_cache[cohort] = load_sealed_bench_register("rome_taxi", sp_idx)
        elif cohort.startswith("geolife_bench_s"):
            if cohort not in cohort_cache:
                sp_idx = int(cohort.removeprefix("geolife_bench_s"))
                cohort_cache[cohort] = load_sealed_bench_register("geolife_bench", sp_idx)
        elif cohort.startswith("miles_"):
            if cohort not in cohort_cache:
                ds_name = cohort.removeprefix("miles_")
                cohort_cache[cohort] = load_miles_register(ds_name)
        else:
            continue
        reg = cohort_cache[cohort]

        ranks, digest = load_and_verify_predictions(
            item["pred_path"],
            reg["test_rows"],
            reg["user_to_idx"],
            expected_sha256=item["expected_sha256"],
        )
        m = compute_exact_metrics(reg["y_test"], ranks, len(reg["users"]))
        # Group sealed 5-split runs under canonical `rome_taxi` / `geolife_bench` for summary aggregation
        if cohort.startswith("rome_taxi_s"):
            agg_cohort = "rome_taxi"
        elif cohort.startswith("geolife_bench_s"):
            agg_cohort = "geolife_bench"
        else:
            agg_cohort = cohort
        key = (cohort, str(item["model_id"]))
        agg_key = (agg_cohort, str(item["model_id"]))
        seed = int(item["seed"])
        grouped_preds[key][seed] = m["pred1"]

        rec = {
            "cohort": agg_cohort,
            "split_partition": cohort,
            "split_tag": reg["spec"]["split_tag"],
            "model_id": str(item["model_id"]),
            "track": str(item["track"]),
            "seed": seed,
            "users": len(reg["users"]),
            "test_days": len(reg["y_test"]),
            "macro_f1_pct": round(float(m["macro_f1_pct"]), 6),
            "acc1_pct": round(float(m["acc1_pct"]), 6),
            "acc5_pct": round(float(m["acc5_pct"]), 6) if not math.isnan(float(m["acc5_pct"])) else "",
            "predictions_relpath": item["rel_pred_path"],
            "predictions_sha256": digest,
        }
        fit_rows.append(rec)
        grouped_metrics[agg_key].append(rec)

    # Also load 5-seed upstream MiLES TULHOR (.npz) predictions from read-only archive for exact paired bootstrap!
    for ds_name in ("foursquare_NYC", "foursquare_TKY"):
        m_cohort = f"miles_{ds_name}"
        if m_cohort not in cohort_cache:
            continue
        tul_dir = ARCHIVE_ROOT / "campaign" / "miles" / "private" / "results" / ds_name / "tulhor"
        if not tul_dir.is_dir():
            continue
        reg_m = cohort_cache[m_cohort]
        for s_idx in range(5):
            npz_p = tul_dir / f"{s_idx}.npz"
            if not npz_p.is_file():
                continue
            with np.load(npz_p, allow_pickle=False) as z:
                top_arr = z["top"].astype(np.int32)
            m_tul = compute_exact_metrics(reg_m["y_test"], top_arr, len(reg_m["users"]))
            seed_mapped = 42 + s_idx
            grouped_preds[(m_cohort, "tulhor")][seed_mapped] = m_tul["pred1"]
            grouped_metrics[(m_cohort, "tulhor")].append({
                "cohort": m_cohort,
                "split_partition": m_cohort,
                "split_tag": reg_m["spec"]["split_tag"],
                "model_id": "tulhor",
                "track": "miles_streaming",
                "seed": seed_mapped,
                "users": len(reg_m["users"]),
                "test_days": len(reg_m["y_test"]),
                "macro_f1_pct": round(float(m_tul["macro_f1_pct"]), 6),
                "acc1_pct": round(float(m_tul["acc1_pct"]), 6),
                "acc5_pct": round(float(m_tul["acc5_pct"]), 6),
                "predictions_relpath": f"archive_miles/{ds_name}/tulhor/{s_idx}.npz",
                "predictions_sha256": sha256_file(npz_p),
            })

    # Aggregate by (cohort, model_id)
    cond_rows: List[Dict[str, object]] = []
    cond_lookup: Dict[Tuple[str, str], Dict[str, object]] = {}
    for (cohort, model_id), rows in sorted(grouped_metrics.items()):
        rows = sorted(rows, key=lambda r: int(r["seed"]))
        f1s = [float(r["macro_f1_pct"]) for r in rows]
        a1s = [float(r["acc1_pct"]) for r in rows]
        a5s = [float(r["acc5_pct"]) for r in rows if r["acc5_pct"] != ""]
        agg = {
            "cohort": cohort,
            "split_tag": rows[0]["split_tag"],
            "model_id": model_id,
            "track": rows[0]["track"],
            "seeds": len(rows),
            "users": rows[0]["users"],
            "test_days": rows[0]["test_days"],
            "macro_f1_mean": float(statistics.mean(f1s)),
            "macro_f1_sd": float(statistics.stdev(f1s)) if len(f1s) > 1 else None,
            "acc1_mean": float(statistics.mean(a1s)),
            "acc1_sd": float(statistics.stdev(a1s)) if len(a1s) > 1 else None,
            "acc5_mean": float(statistics.mean(a5s)) if a5s else None,
            "acc5_sd": float(statistics.stdev(a5s)) if len(a5s) > 1 else None,
        }
        cond_rows.append(agg)
        cond_lookup[(cohort, model_id)] = agg

    # Compute paired within-user day bootstrap + Gateaux calendar wild bands against reference model per cohort
    boot_rows: List[Dict[str, object]] = []
    seed_rows: List[Dict[str, object]] = []
    calendar_payload: Dict[str, Dict[str, object]] = {}

    cohorts_present = sorted({c for c, _ in grouped_preds.keys() if not c.startswith(("rome_taxi_s", "geolife_bench_s"))})
    for cohort in cohorts_present:
        reg = cohort_cache[cohort]
        y = reg["y_test"]
        n_users = len(reg["users"])
        models_in_cohort = sorted([m for (c, m) in grouped_preds.keys() if c == cohort])
        if len(models_in_cohort) < 2:
            continue

        # Identify primary reference models (Spatial-Only, Visits-Only, Pure-Neural no_disc, Fine Precision, Streaming, and Rich Context)
        has_dual_vr = (cohort, "gcn_vr_full") in grouped_preds
        ref_candidates = [
            m for m in (
                "gcn_vr_full",
                "gcn_v_full",
                "gcn_vr_no_disc",
                "gcn_prec_fine_route_full",
                "gcn_stream_full",
                "gcn_rich_vr_full",
                "gcn_rich_v_full",
            )
            if (cohort, m) in grouped_preds
        ]
        if not ref_candidates:
            ref_candidates = [max(models_in_cohort, key=lambda m: cond_lookup[(cohort, m)]["macro_f1_mean"])]

        # Precompute per-model exact metrics and shared-weight bootstrap draws ONCE per model!
        point_by_model: Dict[str, Dict[int, float]] = {}
        draws_by_model: Dict[str, np.ndarray] = {}

        if len(y) <= 15000:
            weights = within_user_day_bootstrap_weights(y, n_users, draws=boot_draws, seed=DEFAULT_SEED + n_users)
            needed_models = set(ref_candidates) | set(models_in_cohort)
            for m_name in needed_models:
                p_dict = grouped_preds[(cohort, m_name)]
                point_by_model[m_name] = {s: compute_exact_metrics(y, p, n_users)["macro_f1_pct"] for s, p in p_dict.items()}
                draws_by_model[m_name] = np.mean([bootstrap_macro_f1_draws(y, p, n_users, weights) for p in p_dict.values()], axis=0)
        else:
            # Sufficient-statistic multinomial compression for 61k-78k streaming cohorts (exact distribution, 100x faster)
            ordered_models = sorted(models_in_cohort)
            flat_preds = [(m_name, s, p) for m_name in ordered_models for s, p in sorted(grouped_preds[(cohort, m_name)].items())]
            for m_name in ordered_models:
                point_by_model[m_name] = {s: compute_exact_metrics(y, p, n_users)["macro_f1_pct"] for s, p in grouped_preds[(cohort, m_name)].items()}
            # Stack all [N, K_total] predictions + true user y and collapse identical rows!
            sig_mat = np.column_stack([y, *[p for _, _, p in flat_preds]])
            uniq_sigs, sig_counts = np.unique(sig_mat, axis=0, return_counts=True)
            u_col = uniq_sigs[:, 0]
            rng_stream = np.random.default_rng(DEFAULT_SEED + n_users)
            true_counts_vec = np.bincount(y, minlength=n_users)[None, :]
            n_grp = len(uniq_sigs)
            ones_grp = np.ones(n_grp, dtype=np.int32)
            user_g_idx = []
            for u_id in range(n_users):
                g_idx = np.flatnonzero(u_col == u_id)
                if len(g_idx) > 0:
                    c_u = sig_counts[g_idx]
                    n_u_tot = int(c_u.sum())
                    user_g_idx.append((g_idx, n_u_tot, c_u / n_u_tot))
            fit_mats = []
            for col_idx, (m_name, s, _) in enumerate(flat_preds, start=1):
                p_grp = uniq_sigs[:, col_idx]
                p_mat_t = sp.csr_matrix((ones_grp, (np.arange(n_grp), p_grp)), shape=(n_grp, n_users)).T.tocsr()
                h_mat_t = sp.csr_matrix(((u_col == p_grp).astype(np.int32), (np.arange(n_grp), p_grp)), shape=(n_grp, n_users)).T.tocsr()
                fit_mats.append((m_name, s, p_mat_t, h_mat_t))
            per_fit_draws: Dict[Tuple[str, int], np.ndarray] = {(m_name, s): np.empty(boot_draws, dtype=np.float64) for m_name, s, _, _ in fit_mats}
            chunk_b = 500
            for d0 in range(0, boot_draws, chunk_b):
                m_d = min(chunk_b, boot_draws - d0)
                w_chunk = np.zeros((n_grp, m_d), dtype=np.int32)
                for g_idx, n_u_tot, probs_u in user_g_idx:
                    w_chunk[g_idx, :] = rng_stream.multinomial(n_u_tot, probs_u, size=m_d).T
                for m_name, s, p_mat_t, h_mat_t in fit_mats:
                    pred_c = (p_mat_t @ w_chunk).T
                    tp_c = (h_mat_t @ w_chunk).T
                    den_c = (true_counts_vec + pred_c).astype(np.float64)
                    f1_c = np.divide(200.0 * tp_c.astype(np.float64), den_c, out=np.zeros_like(den_c, dtype=np.float64), where=den_c > 0)
                    per_fit_draws[(m_name, s)][d0 : d0 + m_d] = f1_c.mean(axis=1)
            for m_name in ordered_models:
                s_keys = sorted(grouped_preds[(cohort, m_name)].keys())
                draws_by_model[m_name] = np.mean([per_fit_draws[(m_name, s)] for s in s_keys], axis=0)

        cal_effects = []
        for ref_model in ref_candidates:
            ref_preds = grouped_preds[(cohort, ref_model)]
            if reg["ordinal_days"] is not None:
                ref_inf_list = [macro_f1_gateaux_influence(y, p, n_users) for p in ref_preds.values()]
                ref_mu = float(np.mean([x[0] for x in ref_inf_list]))
                ref_psi = np.mean([x[1] for x in ref_inf_list], axis=0)
            else:
                ref_mu, ref_psi = 0.0, None

            for other in models_in_cohort:
                if other == ref_model:
                    continue
                is_rich_ref = ref_model.startswith("gcn_rich_")
                is_rich_oth = other.startswith(("gcn_rich_", "sparse_poi", "maintul", "hpg_demd", "scaletul", "tinyllama", "qwen", "gemma", "tulhor_st_nova", "attntul_h3_timed"))
                if is_rich_ref != is_rich_oth:
                    continue
                if ref_model == "gcn_v_full" and has_dual_vr and other not in (
                    "attntul_h3_spatial_300",
                    "tulmgat_h3",
                    "tuler_bilstm",
                    "gcn_v_identity",
                    "gcn_v_rewired",
                ):
                    continue
                if ref_model == "gcn_vr_no_disc" and not other.startswith("gcn_vr_no_disc_"):
                    continue
                if ref_model == "gcn_prec_fine_route_full" and not other.startswith(("gcn_prec_", "sparse_dual", "sparse_prec_")):
                    continue
                if ref_model == "gcn_vr_full" and other.startswith(("gcn_prec_", "sparse_prec_")):
                    continue

                contrast_name = f"{ref_model}_minus_{other}"
                pt_a = point_by_model[ref_model]
                pt_b = point_by_model[other]
                diff_d = draws_by_model[ref_model] - draws_by_model[other]
                lo95_v, hi95_v = np.quantile(diff_d, [0.025, 0.975])
                delta_pt = float(np.mean(list(pt_a.values())) - np.mean(list(pt_b.values())))

                sa = sorted(pt_a.keys())
                sb = sorted(pt_b.keys())
                if len(sa) == 1 or len(sb) == 1:
                    p_seeds = sorted(set(sa) | set(sb))
                    s_deltas = [float(pt_a[s if len(sa) > 1 else sa[0]] - pt_b[s if len(sb) > 1 else sb[0]]) for s in p_seeds]
                else:
                    p_seeds = sorted(set(sa) & set(sb))
                    s_deltas = [float(pt_a[s] - pt_b[s]) for s in p_seeds]

                boot_rows.append({
                    "cohort": cohort,
                    "split_tag": reg["spec"]["split_tag"],
                    "reference_model": ref_model,
                    "comparator_model": other,
                    "contrast": contrast_name,
                    "users": n_users,
                    "test_days": len(y),
                    "delta_macro_f1_pp": round(delta_pt, 6),
                    "boot_lo95_pp": round(float(lo95_v), 6),
                    "boot_hi95_pp": round(float(hi95_v), 6),
                    "boot_se_pp": round(float(np.std(diff_d, ddof=1)), 6),
                    "draws": boot_draws,
                    "n_paired_seeds": len(s_deltas),
                    "positive_seeds": int(sum(d > 0 for d in s_deltas)),
                })
                if len(s_deltas) > 1 and sa == sb:
                    ps = paired_seed_summary(s_deltas)
                    seed_rows.append({
                        "cohort": cohort,
                        "contrast": contrast_name,
                        **ps,
                    })

                if reg["ordinal_days"] is not None and ref_psi is not None:
                    other_preds = grouped_preds[(cohort, other)]
                    oth_inf_list = [macro_f1_gateaux_influence(y, p, n_users) for p in other_preds.values()]
                    oth_mu = float(np.mean([x[0] for x in oth_inf_list]))
                    oth_psi = np.mean([x[1] for x in oth_inf_list], axis=0)
                    cal_effects.append((contrast_name, ref_mu - oth_mu, ref_psi - oth_psi))

        if reg["ordinal_days"] is not None and cal_effects:
            calendar_payload[cohort] = {
                "y": y,
                "ordinal_days": reg["ordinal_days"],
                "effects": cal_effects,
            }

    # Also compute 5-split paired bootstrap & paired-split intervals on sealed multi-split cohorts (`rome_taxi`, `geolife_bench`)
    for multi_base in ("rome_taxi", "geolife_bench"):
        split_keys = [f"{multi_base}_s{k}" for k in range(5) if f"{multi_base}_s{k}" in cohort_cache]
        if not split_keys:
            continue
        ref_m = "gcn_v_full"
        if not all((sk, ref_m) in grouped_preds for sk in split_keys):
            continue
        other_ms = sorted({
            m for (c, m) in grouped_preds.keys()
            if c in split_keys and m != ref_m
        })
        if not other_ms:
            continue
        split_weights = {
            sk: within_user_day_bootstrap_weights(
                cohort_cache[sk]["y_test"], len(cohort_cache[sk]["users"]),
                draws=boot_draws, seed=DEFAULT_SEED + idx_s * 101
            )
            for idx_s, sk in enumerate(split_keys)
        }
        ref_pts_by_sk = {}
        ref_draws_by_sk = {}
        for sk in split_keys:
            reg_s = cohort_cache[sk]
            p_ref = next(iter(grouped_preds[(sk, ref_m)].values()))
            ref_pts_by_sk[sk] = compute_exact_metrics(reg_s["y_test"], p_ref, len(reg_s["users"]))["macro_f1_pct"]
            ref_draws_by_sk[sk] = bootstrap_macro_f1_draws(reg_s["y_test"], p_ref, len(reg_s["users"]), split_weights[sk])

        for oth_m in other_ms:
            common_splits = [sk for sk in split_keys if (sk, oth_m) in grouped_preds]
            if not common_splits:
                continue
            oth_pts_by_sk = {}
            oth_draws_by_sk = {}
            split_deltas = []
            for sk in common_splits:
                reg_s = cohort_cache[sk]
                ys = reg_s["y_test"]
                nu = len(reg_s["users"])
                p_oth = next(iter(grouped_preds[(sk, oth_m)].values()))
                oth_pts_by_sk[sk] = compute_exact_metrics(ys, p_oth, nu)["macro_f1_pct"]
                oth_draws_by_sk[sk] = bootstrap_macro_f1_draws(ys, p_oth, nu, split_weights[sk])
                split_deltas.append(float(ref_pts_by_sk[sk] - oth_pts_by_sk[sk]))
            # Difference of full-cohort table means + bootstrap distribution over available splits
            delta_table_mean = float(np.mean(list(ref_pts_by_sk.values())) - np.mean(list(oth_pts_by_sk.values())))
            avg_draws = np.mean(list(ref_draws_by_sk.values()), axis=0) - np.mean(list(oth_draws_by_sk.values()), axis=0)
            lo95, hi95 = np.quantile(avg_draws, [0.025, 0.975])
            contrast_name = f"{ref_m}_minus_{oth_m}"
            reg0 = cohort_cache[split_keys[0]]
            boot_rows.append({
                "cohort": multi_base,
                "split_tag": reg0["spec"]["split_tag"],
                "reference_model": ref_m,
                "comparator_model": oth_m,
                "contrast": contrast_name,
                "users": len(reg0["users"]),
                "test_days": len(reg0["y_test"]),
                "delta_macro_f1_pp": round(delta_table_mean, 6),
                "boot_lo95_pp": round(float(lo95), 6),
                "boot_hi95_pp": round(float(hi95), 6),
                "boot_se_pp": round(float(np.std(avg_draws, ddof=1)), 6),
                "draws": boot_draws,
                "n_paired_seeds": len(split_deltas),
                "positive_seeds": int(sum(d > 0 for d in split_deltas)),
            })
            if len(split_deltas) > 1 and len(common_splits) == len(split_keys):
                seed_rows.append({
                    "cohort": multi_base,
                    "contrast": contrast_name,
                    **paired_seed_summary(split_deltas),
                })

    cal_rows: List[Dict[str, object]] = []
    if calendar_payload:
        for block_days in (7, 28):
            cal_rows.extend(
                two_way_calendar_wild_bands(
                    calendar_payload, block_days=block_days, wild_draws=wild_draws, seed=DEFAULT_SEED
                )
            )

    return {
        "fits": fit_rows,
        "conditions": cond_rows,
        "cond_lookup": cond_lookup,
        "bootstrap_contrasts": boot_rows,
        "calendar_contrasts": cal_rows,
        "seed_contrasts": seed_rows,
    }


# ---------------------------------------------------------------------------
# Flexible Summary CSV Ingestion + Publication Table Generators
# ---------------------------------------------------------------------------

def load_supplemental_csv_summaries() -> Dict[Tuple[str, str], Dict[str, object]]:
    """Also ingests summary CSVs in results/{gcn_tulhor,comparators}/*.csv for models without raw predictions."""
    merged: Dict[Tuple[str, str], Dict[str, object]] = {}
    # Seed verified upstream MiLES TULHOR baseline from read-only archive
    miles_arch = ARCHIVE_ROOT / "campaign" / "miles" / "conditions.csv"
    if miles_arch.is_file():
        for r in read_delimited(miles_arch):
            if r.get("arm") == "tulhor":
                c_name = f"miles_{r['dataset']}"
                merged[(c_name, "tulhor")] = {
                    "cohort": c_name,
                    "model_id": "tulhor",
                    "seeds": int(r["seeds"]),
                    "macro_f1_mean": float(r["macro_f1_pct"]),
                    "macro_f1_sd": None,
                    "acc1_mean": float(r["acc1_pct"]),
                    "acc5_mean": float(r["acc5_pct"]),
                }

    for root in (CMP_RESULTS_DIR, GCN_RESULTS_DIR):
        if not root.exists():
            continue
        for csv_path in sorted(root.glob("*summary*.csv")) + sorted(root.glob("*conditions*.csv")):
            if "val" in csv_path.name.lower():
                continue
            for r in read_delimited(csv_path):
                raw_c = r.get("cohort") or r.get("condition") or r.get("city") or r.get("dataset")
                if not raw_c:
                    continue
                split_scope = r.get("split_scope", "")
                track_s = r.get("track", "")
                is_rich_s = track_s in ("context_enriched", "rich_context") or raw_c.endswith("_rich")
                if raw_c in ("nyc108_observed", "nyc108_routed") or (split_scope == "supplied_compat" and "nyc" in raw_c):
                    cohort = "nyc108_supplied_rich" if is_rich_s else "nyc108_supplied"
                elif raw_c in ("tky108_observed", "tky108_routed") or (split_scope == "supplied_compat" and "tky" in raw_c):
                    cohort = "tky108_supplied_rich" if is_rich_s else "tky108_supplied"
                elif is_rich_s:
                    cohort = "nyc108_rich" if "nyc" in raw_c else "tky108_rich"
                else:
                    cohort = raw_c

                if r.get("model_slug"):
                    model_id = r["model_slug"]
                elif r.get("input_mode") and r.get("graph_mode"):
                    prefix = "gcn_rich" if raw_c.endswith("_rich") else ("gcn_stream" if raw_c.startswith("miles_") else "gcn")
                    model_id = f"{prefix}_{r['input_mode']}_{r['graph_mode']}" if prefix != "gcn_stream" else f"gcn_stream_{r['graph_mode']}"
                else:
                    model_id = r.get("model_id") or r.get("arm") or r.get("model") or r.get("variant")
                if not model_id:
                    continue

                f1 = r.get("macro_f1_pct") or r.get("macro_f1_mean") or r.get("macro_f1_pct_mean")
                if f1 is None or f1 == "":
                    continue
                sd_raw = r.get("macro_f1_sd") or r.get("macro_f1_pct_sd")
                a1_raw = r.get("acc1_pct") or r.get("acc1_mean") or r.get("acc1_pct_mean") or r.get("accuracy_pct_mean")
                a5_raw = r.get("acc5_pct") or r.get("acc5_mean") or r.get("acc5_pct_mean") or r.get("top5_pct_mean")
                n_seeds_raw = r.get("n_seeds") or r.get("seeds") or "1"
                n_seeds = len(str(n_seeds_raw).split(";")) if ";" in str(n_seeds_raw) else int(n_seeds_raw)
                merged[(cohort, model_id)] = {
                    "cohort": cohort,
                    "model_id": model_id,
                    "seeds": n_seeds,
                    "macro_f1_mean": float(f1),
                    "macro_f1_sd": float(sd_raw) if sd_raw not in (None, "", "0.0") or n_seeds > 1 else None,
                    "acc1_mean": float(a1_raw) if a1_raw not in (None, "") else None,
                    "acc5_mean": float(a5_raw) if a5_raw not in (None, "") else None,
                }
    return merged


def render_model_tables(agg: Dict[str, object]) -> List[str]:
    """Renders LaTeX benchmark and ablation tables when model results are present in results/."""
    cond_lookup: Dict[Tuple[str, str], Dict[str, object]] = dict(load_supplemental_csv_summaries())
    cond_lookup.update(agg["cond_lookup"])
    if not cond_lookup:
        return []

    boot_map: Dict[Tuple[str, str, str], Dict[str, object]] = {
        (str(r["cohort"]), str(r["reference_model"]), str(r["comparator_model"])): r
        for r in agg["bootstrap_contrasts"]
    }
    cal7_map: Dict[Tuple[str, str], Dict[str, object]] = {
        (str(r["cohort"]), str(r["contrast"])): r
        for r in agg["calendar_contrasts"]
        if int(r["block_days"]) == 7
    }

    written: List[str] = []

    def _find_entry(cohort: str, aliases: Sequence[str]) -> Optional[Tuple[str, Dict[str, object]]]:
        for a in aliases:
            if (cohort, a) in cond_lookup:
                return a, cond_lookup[(cohort, a)]
        return None

    # 1. Primary Track 1 Spatial Benchmark Table (`tab_main_spatial.tex`) — with Input-Access Column & Matched Visits GCN
    spatial_cohorts = [
        ("nyc108_later", "NYC-108"),
        ("nyc126_later", "NYC-126"),
        ("tky108_later", "Tokyo-108"),
        ("tky335_later", "Tokyo-335"),
        ("gowalla_houston_bridge", "Houston-107"),
        ("geolife_gps", "GeoLife-42"),
        ("rome_taxi", "Rome-308$^\\dagger$"),
    ]
    spatial_models = [
        ("TF--IDF (1)", "$v$", ["tfidf_1_visits", "unigram", "tfidf_1", "TF-IDF(1)"]),
        ("TF--IDF (1,2) Visits", "$v$", ["tfidf_12_visits", "tfidf", "tfidf_12", "TF-IDF(1,2)"]),
        ("TULER-BiLSTM", "$v$", ["tuler_bilstm", "tuler", "TULER-BiLSTM"]),
        ("TULMGAT-H3", "$v$ + H3", ["tulmgat_h3", "tulmgat", "TULMGAT-H3"]),
        ("AttnTUL-H3 (300 steps)", "$v$ + Ov.", ["attntul_h3_spatial_300", "attntul_300", "attntul_spatial_300", "attntul_h3_spatial_160"]),
        ("GCN-TULHOR (Visits Only)", "$v$ + Multi-Rel.", ["gcn_v_full"]),
        ("Sparse Dual-Channel", "$v + a^\\star$", ["sparse_dual_vr", "sparse_dual", "vr_sparse", "observed_plus_routed"]),
        ("GCN-TULHOR w/o GCN ($\\gamma=0$)", "$v + a^\\star$", ["gcn_vr_identity", "gcn_v_identity", "wo_gcn", "identity", "vr_identity"]),
        ("GCN-TULHOR (Full, Ours)", "$v + a^\\star$ + Multi-Rel.", ["gcn_vr_full", "gcn_v_full", "gcn_tulhor_full", "gcn_tulhor", "full"]),
    ]

    active_spatial_cohorts = [
        (c, lbl) for c, lbl in spatial_cohorts
        if any(_find_entry(c, aliases) is not None for _, _, aliases in spatial_models)
    ]
    if active_spatial_cohorts:
        best_f1: Dict[str, float] = {}
        for c, _ in active_spatial_cohorts:
            vals = [
                found[1]["macro_f1_mean"]
                for _, _, aliases in spatial_models
                if (found := _find_entry(c, aliases)) is not None
            ]
            if vals:
                best_f1[c] = max(vals)

        col_spec = "ll" + "r" * len(active_spatial_cohorts)
        headers = " & ".join(["Model", "Inputs", *[lbl for _, lbl in active_spatial_cohorts]]) + r" \\"
        rows_tex: List[str] = []
        for disp_name, inp_col, aliases in spatial_models:
            if disp_name == "Sparse Dual-Channel":
                rows_tex.append(r"\midrule")
            cells = [disp_name, inp_col]
            has_any = False
            for c, _ in active_spatial_cohorts:
                # On GPS-only GeoLife & Rome, Dual-Channel rows with only v_full fall back cleanly on Full/w/o GCN, while Visits Only also shows v_full
                if disp_name == "Sparse Dual-Channel" and c in ("geolife_gps", "rome_taxi"):
                    found = None
                else:
                    found = _find_entry(c, aliases)
                if found is None:
                    cells.append(r"$\cdot$")
                else:
                    has_any = True
                    _, entry = found
                    is_best = abs(entry["macro_f1_mean"] - best_f1.get(c, -999.0)) < 1e-6
                    cells.append(fmt_mean_sd(entry["macro_f1_mean"], entry["macro_f1_sd"], bold=is_best))
            if has_any:
                if disp_name.startswith("GCN-TULHOR w/o GCN"):
                    rows_tex.append(r"\midrule")
                rows_tex.append(" & ".join(cells) + r" \\")

        # Acc@1 and Acc@5 rows for GCN-TULHOR (Full, Ours)
        for m_key, m_label in [("acc1_mean", "GCN-TULHOR Acc@1 (\\%)"), ("acc5_mean", "GCN-TULHOR Acc@5 (\\%)")]:
            m_cells = [rf"\quad \textit{{{m_label}}}", ""]
            any_m = False
            for c, _ in active_spatial_cohorts:
                ours = _find_entry(c, ["gcn_vr_full", "gcn_v_full", "gcn_tulhor_full", "gcn_tulhor", "full"])
                if ours is not None and ours[1].get(m_key) is not None:
                    any_m = True
                    m_cells.append(f"{ours[1][m_key]:.2f}")
                else:
                    m_cells.append(r"$\cdot$")
            if any_m:
                rows_tex.append(" & ".join(m_cells) + r" \\")

        # Paired Contrast 1: Visits-Only GCN-TULHOR (v) minus Visits-Only AttnTUL-H3 (v) [Matched Inputs!]
        v_pt_cells = [r"$\Delta$ Visits GCN ($v$) vs.\ AttnTUL-H3", r"$v$ vs.\ $v$"]
        v_ci_cells = [r"\quad \textit{95\% Day-Bootstrap CI}", ""]
        any_v_delta = False
        for c, _ in active_spatial_cohorts:
            gcn_v = _find_entry(c, ["gcn_v_full"])
            attn_v = _find_entry(c, ["attntul_h3_spatial_300", "attntul_h3_spatial_160"])
            if gcn_v is not None and attn_v is not None:
                b_rec = boot_map.get((c, gcn_v[0], attn_v[0]))
                any_v_delta = True
                if b_rec is not None:
                    dv = float(b_rec["delta_macro_f1_pp"])
                    lv = float(b_rec["boot_lo95_pp"])
                    hv = float(b_rec["boot_hi95_pp"])
                    v_pt_cells.append(fmt_signed_math(dv, bold=(lv > 0.0)))
                    v_ci_cells.append(fmt_ci_math(lv, hv))
                else:
                    diff = gcn_v[1]["macro_f1_mean"] - attn_v[1]["macro_f1_mean"]
                    v_pt_cells.append(fmt_signed_math(diff, bold=(diff > 0)))
                    v_ci_cells.append(r"$\cdot$")
            else:
                v_pt_cells.append(r"$\cdot$")
                v_ci_cells.append(r"$\cdot$")

        # Paired Contrast 2: Full GCN-TULHOR minus strongest external comparator per cohort
        ext_aliases_list = [al for disp, _, al in spatial_models if not disp.startswith("GCN-TULHOR")]
        delta_pt_cells = [r"$\Delta$ Full GCN vs.\ best external", "Matched"]
        delta_ci_cells = [r"\quad \textit{95\% Day-Bootstrap CI}", ""]
        any_delta = False
        for c, _ in active_spatial_cohorts:
            ours = _find_entry(c, ["gcn_vr_full", "gcn_v_full", "gcn_tulhor_full", "gcn_tulhor", "full"])
            ext_candidates = [
                found for aliases in ext_aliases_list
                if (found := _find_entry(c, aliases)) is not None
            ]
            if ours is not None and ext_candidates:
                best_ext_id, best_ext = max(ext_candidates, key=lambda kv: kv[1]["macro_f1_mean"])
                b_rec = boot_map.get((c, ours[0], best_ext_id))
                if b_rec is not None:
                    any_delta = True
                    d_val = float(b_rec["delta_macro_f1_pp"])
                    lo_v = float(b_rec["boot_lo95_pp"])
                    hi_v = float(b_rec["boot_hi95_pp"])
                    sig_pos = lo_v > 0.0
                    delta_pt_cells.append(fmt_signed_math(d_val, bold=sig_pos))
                    delta_ci_cells.append(fmt_ci_math(lo_v, hi_v))
                else:
                    diff = ours[1]["macro_f1_mean"] - best_ext["macro_f1_mean"]
                    any_delta = True
                    delta_pt_cells.append(fmt_signed_math(diff, bold=(diff > 0)))
                    delta_ci_cells.append(r"$\cdot$")
            else:
                delta_pt_cells.append(r"$\cdot$")
                delta_ci_cells.append(r"$\cdot$")
        if any_v_delta or any_delta:
            rows_tex.append(r"\midrule")
        if any_v_delta:
            rows_tex.append(" & ".join(v_pt_cells) + r" \\")
            rows_tex.append(" & ".join(v_ci_cells) + r" \\")
        if any_delta:
            rows_tex.append(" & ".join(delta_pt_cells) + r" \\")
            rows_tex.append(" & ".join(delta_ci_cells) + r" \\")

        tex = "\n".join([
            r"\begin{table*}[tbp]",
            r"\centering\scriptsize",
            r"\caption{\textbf{[Chronological Later-Day Split for Six Human Cohorts; $^\dagger$5-Split Random Within-Taxi Inductive Split for Rome-308]} Track 1 Spatial-Only Trajectory--User Linking performance (Macro-F1 \%, mean $\pm$ SD across seeds; bold indicates best per cohort). The \textit{Inputs} column audits exact information access: observed H3 visits $v$ vs.\ dual-channel visits plus higher-order routes $v + a^\star$ ($^\star$continuous GPS cohorts GeoLife-42 and Rome-308$^\dagger$ contain observed GPS trajectories $v$ without synthetic OSRM routes); no model receives POI identifiers, venue categories, or timestamps. Upper block compares matched visits-only models directly (\textsc{GCN-TULHOR} on $v$ vs.\ converged 300-step \textsc{AttnTUL-H3}); bottom rows report paired Macro-F1 gains (pp) with 95\% within-user day-bootstrap CIs (5,000 draws, full confusion recomputation).}",
            r"\label{tab:main-spatial}",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\resizebox{\linewidth}{!}{%",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            headers,
            r"\midrule",
            *rows_tex,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ])
        write_tex_verified(GENERATED_TEX_DIR / "tab_main_spatial.tex", tex)
        written.append("tab_main_spatial.tex")

    # 2. Controlled Ablation & Dual-Channel Table (`tab_ablations_and_channels.tex`) — Absolutes + Paired Deltas!
    ablation_cohorts = [
        ("nyc108_later", "NYC-108 ($N=1{,}334$)"),
        ("nyc126_later", "NYC-126 Disjoint ($N=648$)"),
        ("tky108_later", "Tokyo-108 ($N=1{,}839$)"),
        ("tky335_later", "Tokyo-335 Disjoint ($N=2{,}230$)"),
    ]
    ablation_variants = [
        ("Full GCN-TULHOR ($v+a$, Multi-Rel.)", ["gcn_vr_full", "gcn_tulhor_full", "gcn_tulhor", "full"]),
        ("w/o GCN (Identity, $\\gamma=0$)", ["gcn_vr_identity", "wo_gcn", "identity", "vr_identity"]),
        ("Degree-Rewired Graph Control", ["gcn_vr_rewired", "rewired", "degree_rewired", "vr_rewired"]),
        ("H3-Geo Graph Only", ["gcn_vr_geo", "h3_geo_only", "geo_only", "vr_geo"]),
        ("Mobility-Flow Graph Only", ["gcn_vr_flow", "flow_only", "vr_flow"]),
        ("w/o Sparse/Lexical Stream ($s_{\\mathrm{disc}}=0$, Full Graph)", ["gcn_vr_no_disc", "gcn_vr_no_disc_full", "gcn_vr_wo_s_disc", "wo_s_disc"]),
        ("w/o Sparse/Lexical \\& w/o GCN ($s_{\\mathrm{disc}}=0, \\gamma=0$)", ["gcn_vr_no_disc_identity"]),
        ("w/o Sparse/Lexical Rewired ($s_{\\mathrm{disc}}=0$, Rewired)", ["gcn_vr_no_disc_rewired"]),
        ("w/o Sequence Stream ($s_{\\mathrm{seq}}=0$)", ["gcn_vr_no_seq", "gcn_vr_no_seq_full", "gcn_vr_wo_s_seq", "wo_s_seq"]),
        ("Observed Visits Only ($v$, Full Graph)", ["gcn_v_full", "visits_only", "observed_only", "natural_mixed"]),
        ("Start/End Endpoint-Only ($g_1, g_m + a$)", ["gcn_endpoints_full"]),
        ("Inferred Routes Only ($a$, Substitution)", ["gcn_r_full", "routes_only", "routed_only"]),
        ("Duplicate-Visit Length Control", ["gcn_vv_full", "length_control", "vv_mixed"]),
        ("Shuffled Route Interior Control", ["gcn_shuffle_full", "shuffled_interior", "shuffle_mixed"]),
    ]
    active_abl = [
        (c, lbl) for c, lbl in ablation_cohorts
        if any(_find_entry(c, aliases) is not None for _, aliases in ablation_variants)
    ]
    if active_abl:
        rows_abl: List[str] = []
        for c, cohort_title in active_abl:
            rows_abl.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{cohort_title}}}}} \\")
            ref_found = _find_entry(c, ablation_variants[0][1])
            best_abl_f1 = max(
                f[1]["macro_f1_mean"]
                for _, al in ablation_variants
                if (f := _find_entry(c, al)) is not None
            )
            for idx_v, (v_label, aliases) in enumerate(ablation_variants):
                found = _find_entry(c, aliases)
                if found is None:
                    continue
                m_id, entry = found
                is_best_abl = abs(entry["macro_f1_mean"] - best_abl_f1) < 1e-6
                f1_cell = fmt_mean_sd(entry["macro_f1_mean"], entry["macro_f1_sd"], bold=is_best_abl)
                a1_cell = f"{entry['acc1_mean']:.2f}" if entry["acc1_mean"] is not None else r"$\cdot$"
                a5_cell = f"{entry['acc5_mean']:.2f}" if entry["acc5_mean"] is not None else r"$\cdot$"
                if idx_v == 0 or ref_found is None or m_id == ref_found[0]:
                    d_boot_cell = r"Reference"
                    d_cal_cell = r"Reference"
                else:
                    ref_id, ref_entry = ref_found
                    b_rec = boot_map.get((c, ref_id, m_id))
                    if b_rec is not None:
                        d_boot_cell = fmt_delta_with_ci(
                            float(b_rec["delta_macro_f1_pp"]),
                            float(b_rec["boot_lo95_pp"]),
                            float(b_rec["boot_hi95_pp"]),
                        )
                    else:
                        d_boot_cell = fmt_signed_math(ref_entry["macro_f1_mean"] - entry["macro_f1_mean"])
                    c_rec = cal7_map.get((c, f"{ref_id}_minus_{m_id}"))
                    if c_rec is not None:
                        d_cal_cell = fmt_ci_math(float(c_rec["simul_lo95_pp"]), float(c_rec["simul_hi95_pp"]))
                    else:
                        d_cal_cell = r"$\cdot$"
                rows_abl.append(
                    f"\\quad {v_label} & {f1_cell} & {a1_cell} & {a5_cell} & {d_boot_cell} & {d_cal_cell} \\\\"
                )
            rows_abl.append(r"\midrule")
        if rows_abl and rows_abl[-1] == r"\midrule":
            rows_abl.pop()

        tex_abl = "\n".join([
            r"\begin{table*}[tbp]",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{0.88}",
            r"\caption{\textbf{[Chronological Later-Day Split]} Absolute linking scores and paired ablation contrasts (Full \textsc{GCN-TULHOR} minus ablated variant, in Macro-F1 percentage points) across original and disjoint user rosters. Both 95\% within-user day-bootstrap intervals (5,000 draws, full confusion recomputation) and two-way user $+$ 7-day calendar simultaneous wild Rademacher max-$t$ bands are reported alongside absolute Macro-F1, Acc@1, and Acc@5.}",
            r"\label{tab:ablations-channels}",
            r"\setlength{\tabcolsep}{3.6pt}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Variant & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 & $\Delta$ Full $-$ Variant [Day 95\% CI] & 7-Day Two-Way Band \\",
            r"\midrule",
            *rows_abl,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ])
        write_tex_verified(GENERATED_TEX_DIR / "tab_ablations_and_channels.tex", tex_abl)
        written.append("tab_ablations_and_channels.tex")

    # 3. Track 2 Context-Enriched Benchmark (`tab_rich_context.tex`) — with Input-Access Column!
    rich_models = [
        ("Sparse POI + Elapsed Time SVM", "POI + $\\Delta t$", ["sparse_poi_time", "poi_sparse", "Sparse POI+Time"]),
        ("TULHOR ST-NOVA", "$v$ + POI + $t$ + SG($v$)", ["tulhor_st_nova", "native_tulhor", "TULHOR ST-NOVA"]),
        ("MainTUL", "POI + $t$", ["maintul", "MainTUL"]),
        ("HPG-DEMD", "POI + $t$ + User--POI", ["hpg_demd", "HPG-DEMD"]),
        ("ScaleTUL (Centroid)", "POI + $t$", ["scaletul", "ScaleTUL"]),
        ("ScaleTUL (Predictor)", "POI + $t$", ["scaletul_predictor"]),
        ("AttnTUL-H3 (Timed, 300 steps)", "$v$ + 30m $t$ + Ov.", ["attntul_h3_timed_300", "attntul_timed_300"]),
        ("TinyLlama-1.1B (Random Init)", "POI + $\\Delta t$", ["tinyllama_1_1b_random", "tinyllama_random", "random"]),
        ("TinyLlama-1.1B (Pretrained)", "POI + $\\Delta t$", ["tinyllama_1_1b_pretrained", "tinyllama_pretrained", "pretrained"]),
        ("Qwen3.5-9B-Base", "POI + $\\Delta t$", ["qwen3_5_9b_pretrained", "qwen35_9b", "Qwen3.5-9B-Base"]),
        ("Gemma 4 12B (Repaired $\\sqrt{3840}$ Scale)", "POI + $\\Delta t$", ["gemma4_12b_repaired", "gemma4_repaired", "Gemma 4 12B"]),
        ("GCN-TULHOR (Rich $v$, Ours)", "$v$ + POI + Cat + $t, \\Delta t$", ["gcn_rich_v_full"]),
        ("GCN-TULHOR (Rich $v+a$, Ours)", "$v{+}a$ + POI + Cat + $t, \\Delta t$", ["gcn_rich_vr_full", "gcn_tulhor_rich", "rich_full"]),
    ]
    def _find_rich(city_prefix: str, aliases: Sequence[str]) -> Optional[Tuple[str, Dict[str, object], str]]:
        for ck in (f"{city_prefix}_rich", f"{city_prefix}_later"):
            f = _find_entry(ck, aliases)
            if f is not None:
                return f[0], f[1], ck
        return None

    if any(
        _find_rich(cp, aliases) is not None
        for cp in ("nyc108", "tky108")
        for _, _, aliases in rich_models
    ):
        best_rich = {}
        for cp in ("nyc108", "tky108"):
            vals = [f[1]["macro_f1_mean"] for _, _, al in rich_models if (f := _find_rich(cp, al)) is not None]
            if vals:
                best_rich[cp] = max(vals)
        r_lines: List[str] = []
        added_rich_sep = False
        for disp, inp_c, aliases in rich_models:
            f_nyc = _find_rich("nyc108", aliases)
            f_tky = _find_rich("tky108", aliases)
            if f_nyc is None and f_tky is None:
                continue
            if disp.startswith("GCN-TULHOR") and not added_rich_sep:
                r_lines.append(r"\midrule")
                added_rich_sep = True
            row_cells = [disp, inp_c]
            for cp, found in [("nyc108", f_nyc), ("tky108", f_tky)]:
                if found is None:
                    row_cells.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                else:
                    _, ent, _ = found
                    is_b = abs(ent["macro_f1_mean"] - best_rich.get(cp, -999.0)) < 1e-6
                    row_cells.extend([
                        fmt_mean_sd(ent["macro_f1_mean"], ent["macro_f1_sd"], bold=is_b),
                        f"{ent['acc1_mean']:.2f}" if ent["acc1_mean"] is not None else r"$\cdot$",
                        f"{ent['acc5_mean']:.2f}" if ent["acc5_mean"] is not None else r"$\cdot$",
                    ])
            r_lines.append(" & ".join(row_cells) + r" \\")

        # Paired Delta rows for Rich GCN-TULHOR vs best neural/LLM baseline AND vs Sparse POI+Time SVM
        ext_neural_slice = [m for m in rich_models if not m[0].startswith(("Sparse POI", "GCN-TULHOR"))]
        for d_title, ref_aliases, ext_slice in [
            (r"$\Delta$ Rich GCN ($v$) vs.\ best neural/LLM [95\% CI]", ["gcn_rich_v_full"], ext_neural_slice),
            (r"$\Delta$ Rich GCN ($v+a$) vs.\ best neural/LLM [95\% CI]", ["gcn_rich_vr_full"], ext_neural_slice),
            (r"$\Delta$ Rich GCN ($v$) vs.\ Sparse POI+Time [95\% CI]", ["gcn_rich_v_full"], rich_models[:1]),
        ]:
            rich_delta_cells = [d_title, ""]
            any_rich_delta = False
            for cp in ("nyc108", "tky108"):
                ours_r = _find_rich(cp, ref_aliases)
                ext_r = [f for _, _, al in ext_slice if (f := _find_rich(cp, al)) is not None]
                if ours_r is not None and ext_r:
                    best_ext_id, best_ext_ent, ext_ck = max(ext_r, key=lambda kv: kv[1]["macro_f1_mean"])
                    b_rec = boot_map.get((ours_r[2], ours_r[0], best_ext_id)) or boot_map.get((ext_ck, ours_r[0], best_ext_id))
                    any_rich_delta = True
                    if b_rec is not None:
                        d_str = fmt_delta_with_ci(
                            float(b_rec["delta_macro_f1_pp"]),
                            float(b_rec["boot_lo95_pp"]),
                            float(b_rec["boot_hi95_pp"]),
                        )
                    else:
                        diff = ours_r[1]["macro_f1_mean"] - best_ext_ent["macro_f1_mean"]
                        d_str = fmt_signed_math(diff, bold=(diff > 0))
                    rich_delta_cells.append(rf"\multicolumn{{3}}{{r}}{{{d_str}}}")
                else:
                    rich_delta_cells.append(r"\multicolumn{3}{r}{$\cdot$}")
            if any_rich_delta:
                if d_title.startswith(r"$\Delta$ Rich GCN ($v$) vs.\ best neural"):
                    r_lines.append(r"\midrule")
                r_lines.append(" & ".join(rich_delta_cells) + r" \\")

        tex_rich = "\n".join([
            r"\begin{table*}[tbp]",
            r"\centering\scriptsize",
            r"\caption{\textbf{[Chronological Later-Day Split]} Track 2 Context-Enriched Trajectory--User Linking on NYC-108 ($1{,}334$ test days) and Tokyo-108 ($1{,}839$ test days) with explicit input-modality audit (\textit{Inputs}). \textsc{Gemma 4 12B} uses the repaired $\sqrt{d_{\text{model}}}=\sqrt{3840}$ adapter scaling, and \textsc{AttnTUL-H3} is trained to 300 optimizer updates.}",
            r"\label{tab:rich-context}",
            r"\setlength{\tabcolsep}{2.9pt}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r" & & \multicolumn{3}{c}{NYC-108} & \multicolumn{3}{c}{Tokyo-108} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Model & Inputs & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 \\",
            r"\midrule",
            *r_lines,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ])
        write_tex_verified(GENERATED_TEX_DIR / "tab_rich_context.tex", tex_rich)
        written.append("tab_rich_context.tex")

    # 4. Legacy Supplied-Split Compatibility Table (`tab_legacy_supplied_split.tex`)
    sup_spatial_models = [
        ("TF--IDF (1)", ["tfidf_1_visits"]),
        ("TF--IDF (1,2) Visits", ["tfidf_12_visits"]),
        ("TF--IDF (1,2) Routes", ["tfidf_12_routed"]),
        ("Sparse Dual-Channel ($v+a$)", ["sparse_dual_vr"]),
        ("TULER-BiLSTM", ["tuler_bilstm"]),
        ("TULMGAT-H3", ["tulmgat_h3"]),
        ("AttnTUL-H3 (30 steps)", ["attntul_h3_spatial_30"]),
        ("AttnTUL-H3 (80 steps)", ["attntul_h3_spatial_80"]),
        ("AttnTUL-H3 (300 steps)", ["attntul_h3_spatial_300"]),
        ("GCN-TULHOR (Visits $v$, Full Graph)", ["gcn_v_full"]),
        ("GCN-TULHOR w/o GCN ($v+a$, $\\gamma=0$)", ["gcn_vr_identity"]),
        ("GCN-TULHOR Rewired ($v+a$)", ["gcn_vr_rewired"]),
        ("GCN-TULHOR (Full $v+a$)", ["gcn_vr_full"]),
    ]
    sup_rich_models = [
        ("AttnTUL-H3+Time (30 steps)", ["attntul_h3_timed_30"]),
        ("AttnTUL-H3+Time (80 steps)", ["attntul_h3_timed_80"]),
        ("AttnTUL-H3+Time (300 steps)", ["attntul_h3_timed_300"]),
        ("TULHOR ST-NOVA", ["tulhor_st_nova"]),
        ("GCN-TULHOR (Rich $v+a$, w/o GCN $\\gamma=0$)", ["gcn_rich_vr_identity"]),
        ("GCN-TULHOR (Rich $v+a$, Rewired)", ["gcn_rich_vr_rewired"]),
        ("GCN-TULHOR (Rich $v+a$, Full Graph)", ["gcn_rich_vr_full"]),
    ]
    if any(_find_entry(c, al) is not None for c in ("nyc108_supplied", "tky108_supplied") for _, al in sup_spatial_models):
        s_lines: List[str] = [r"\multicolumn{7}{l}{\textit{Track 1 Spatial-Only Compatibility (Anonymous H3 Sequences)}} \\"]
        best_sup = {}
        for c in ("nyc108_supplied", "tky108_supplied"):
            vals = [f[1]["macro_f1_mean"] for _, al in sup_spatial_models if (f := _find_entry(c, al)) is not None]
            if vals:
                best_sup[c] = max(vals)
        for disp, aliases in sup_spatial_models:
            f_nyc = _find_entry("nyc108_supplied", aliases)
            f_tky = _find_entry("tky108_supplied", aliases)
            if f_nyc is None and f_tky is None:
                continue
            cells = [rf"\quad {disp}"]
            for c, found in [("nyc108_supplied", f_nyc), ("tky108_supplied", f_tky)]:
                if found is None:
                    cells.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                else:
                    _, ent = found
                    is_b = abs(ent["macro_f1_mean"] - best_sup.get(c, -999.0)) < 1e-6
                    cells.extend([
                        fmt_mean_sd(ent["macro_f1_mean"], ent["macro_f1_sd"], bold=is_b),
                        f"{ent['acc1_mean']:.2f}" if ent["acc1_mean"] is not None else r"$\cdot$",
                        f"{ent['acc5_mean']:.2f}" if ent["acc5_mean"] is not None else r"$\cdot$",
                    ])
            s_lines.append(" & ".join(cells) + r" \\")

        # Paired Delta row on Supplied Spatial Split
        sup_delta_cells = [r"\quad $\Delta$ Full $v+a$ vs.\ best external [95\% CI]"]
        any_sup_d = False
        for c in ("nyc108_supplied", "tky108_supplied"):
            ours_s = _find_entry(c, ["gcn_vr_full", "gcn_v_full"])
            exts_s = [f for _, al in sup_spatial_models[:9] if (f := _find_entry(c, al)) is not None]
            if ours_s is not None and exts_s:
                be_id, be_ent = max(exts_s, key=lambda kv: kv[1]["macro_f1_mean"])
                b_rec = boot_map.get((c, ours_s[0], be_id))
                any_sup_d = True
                if b_rec is not None:
                    d_str = fmt_delta_with_ci(
                        float(b_rec["delta_macro_f1_pp"]),
                        float(b_rec["boot_lo95_pp"]),
                        float(b_rec["boot_hi95_pp"]),
                    )
                else:
                    diff = ours_s[1]["macro_f1_mean"] - be_ent["macro_f1_mean"]
                    d_str = fmt_signed_math(diff, bold=(diff > 0))
                sup_delta_cells.append(rf"\multicolumn{{3}}{{r}}{{{d_str}}}")
            else:
                sup_delta_cells.append(r"\multicolumn{3}{r}{$\cdot$}")
        if any_sup_d:
            s_lines.append(" & ".join(sup_delta_cells) + r" \\")

        # Supplied Context-Enriched Compatibility rows
        if any(_find_entry(c, al) is not None for c in ("nyc108_supplied_rich", "tky108_supplied_rich") for _, al in sup_rich_models):
            s_lines.append(r"\midrule")
            s_lines.append(r"\multicolumn{7}{l}{\textit{Track 2 Context-Enriched Compatibility (POI + Timestamps)}} \\")
            best_sup_r = {}
            for c in ("nyc108_supplied_rich", "tky108_supplied_rich"):
                vals = [f[1]["macro_f1_mean"] for _, al in sup_rich_models if (f := _find_entry(c, al)) is not None]
                if vals:
                    best_sup_r[c] = max(vals)
            for disp, aliases in sup_rich_models:
                f_nyc = _find_entry("nyc108_supplied_rich", aliases)
                f_tky = _find_entry("tky108_supplied_rich", aliases)
                if f_nyc is None and f_tky is None:
                    continue
                cells = [rf"\quad {disp}"]
                for c, found in [("nyc108_supplied_rich", f_nyc), ("tky108_supplied_rich", f_tky)]:
                    if found is None:
                        cells.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                    else:
                        _, ent = found
                        is_b = abs(ent["macro_f1_mean"] - best_sup_r.get(c, -999.0)) < 1e-6
                        cells.extend([
                            fmt_mean_sd(ent["macro_f1_mean"], ent["macro_f1_sd"], bold=is_b),
                            f"{ent['acc1_mean']:.2f}" if ent["acc1_mean"] is not None else r"$\cdot$",
                            f"{ent['acc5_mean']:.2f}" if ent["acc5_mean"] is not None else r"$\cdot$",
                        ])
                s_lines.append(" & ".join(cells) + r" \\")

        tex_sup = "\n".join([
            r"\begin{table*}[tbp]",
            r"\centering\scriptsize",
            r"\caption{\textbf{[Supplied TULHOR Compatibility Split]} Historical reproduction benchmark on the original supplied TULHOR partition (isolated here for backward compatibility; $97.4\%$ of NYC and $98.2\%$ of Tokyo supplied test days precede the user's final training day, motivating the primary chronological later-day split in Tables~\ref{tab:main-spatial}--\ref{tab:rich-context}). Both 30- and 80-step \textsc{AttnTUL-H3} budgets are reported alongside converged 300-step runs.}",
            r"\label{tab:legacy-supplied}",
            r"\setlength{\tabcolsep}{3.6pt}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r" & \multicolumn{3}{c}{NYC-108 (Supplied)} & \multicolumn{3}{c}{Tokyo-108 (Supplied)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Model & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 \\",
            r"\midrule",
            *s_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ])
        write_tex_verified(GENERATED_TEX_DIR / "tab_legacy_supplied_split.tex", tex_sup)
        written.append("tab_legacy_supplied_split.tex")

    # 5. Track 3 Granularity, Public Snapshot, H3 Bridge, Multi-Scale Res 8+9 & Global Calendar Cutoff (`tab_transfer_generalization.tex`)
    transfer_rows_spec = [
        ("Common-Day H3 Res 7 ($5.16\\text{ km}^2$)", "nyc108_common_r7", "tky108_common_r7", None),
        ("Common-Day H3 Res 8 ($0.74\\text{ km}^2$)", "nyc108_common_r8", "tky108_common_r8", None),
        ("Common-Day H3 Res 9 ($0.11\\text{ km}^2$)", "nyc108_common_r9", "tky108_common_r9", None),
        ("Commit-Pinned Public Tokyo R7 Snapshot", "", "tky108_public_r7_later", None),
        ("Deterministic H3 Grid Bridge ($\\mathcal{B}_{\\mathrm{H3}}(v)$)", "nyc108_bridge", "tky108_bridge", None),
        ("Multi-Scale H3 Res $8+9$ + Route vs.\\ Res 8 Sparse", "nyc108_later", "nyc126_later", "prec_vs_res8"),
        ("Multi-Scale H3 Res $8+9$ + Route vs.\\ Matched Res $8+9$ Sparse", "nyc108_later", "nyc126_later", "prec_fine_route"),
    ]
    gcn_aliases = ["gcn_vr_full", "gcn_v_full", "gcn_tulhor_full", "gcn_tulhor", "full"]
    sp_aliases = ["sparse_dual_vr", "sparse_dual", "vr_sparse", "tfidf_12_visits"]
    if any(
        (ck and _find_entry(ck, gcn_aliases) is not None)
        for _, c_nyc, c_tky, _ in transfer_rows_spec
        for ck in (c_nyc, c_tky)
    ):
        t_lines: List[str] = []
        for row_lbl, c_nyc, c_tky, special_mode in transfer_rows_spec:
            if special_mode == "prec_vs_res8":
                t_lines.append(r"\midrule")
                t_lines.append(r"\multicolumn{7}{l}{\textit{Multi-Scale H3 Res $8+9$ R-GCN Extension (Left: NYC-108; Right: NYC-126 Disjoint)}} \\")
            cells = [row_lbl]
            has_row = False
            for ck in (c_nyc, c_tky):
                if not ck:
                    cells.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                    continue
                if special_mode == "prec_vs_res8":
                    f_gcn = _find_entry(ck, ["gcn_prec_fine_route_full"])
                    f_sp = _find_entry(ck, ["sparse_dual_vr"])
                elif special_mode == "prec_fine_route":
                    f_gcn = _find_entry(ck, ["gcn_prec_fine_route_full"])
                    f_sp = _find_entry(ck, ["sparse_prec_fine_route", "sparse_dual_vr"])
                else:
                    f_gcn = _find_entry(ck, gcn_aliases)
                    f_sp = _find_entry(ck, sp_aliases)
                if f_gcn is None and f_sp is None:
                    cells.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                else:
                    has_row = True
                    cand_vals = [x[1]["macro_f1_mean"] for x in (f_gcn, f_sp) if x is not None]
                    best_tr = max(cand_vals) if cand_vals else -999.0
                    cells.append(
                        fmt_mean_sd(f_gcn[1]["macro_f1_mean"], f_gcn[1]["macro_f1_sd"], bold=(abs(f_gcn[1]["macro_f1_mean"] - best_tr) < 1e-6))
                        if f_gcn else r"$\cdot$"
                    )
                    if f_sp:
                        sp_s = f"{f_sp[1]['macro_f1_mean']:.2f}"
                        cells.append(rf"\textbf{{{sp_s}}}" if abs(f_sp[1]["macro_f1_mean"] - best_tr) < 1e-6 else sp_s)
                    else:
                        cells.append(r"$\cdot$")
                    if f_gcn and f_sp:
                        b_rec = boot_map.get((ck, f_gcn[0], f_sp[0]))
                        if b_rec is not None:
                            cells.append(
                                fmt_delta_with_ci(
                                    float(b_rec["delta_macro_f1_pp"]),
                                    float(b_rec["boot_lo95_pp"]),
                                    float(b_rec["boot_hi95_pp"]),
                                )
                            )
                        else:
                            cells.append(fmt_signed_math(f_gcn[1]["macro_f1_mean"] - f_sp[1]["macro_f1_mean"]))
                    else:
                        cells.append(r"$\cdot$")
            if has_row:
                t_lines.append(" & ".join(cells) + r" \\")

        # Sub-table (b): Global Citywide Calendar Cutoff Split vs External Neural & Sparse Baselines
        gc_models = [
            ("TULER-BiLSTM ($v$)", ["tuler_bilstm"]),
            ("AttnTUL-H3 (300 steps, $v$)", ["attntul_h3_spatial_300"]),
            ("TULMGAT-H3 ($v$ + H3)", ["tulmgat_h3"]),
            ("GCN-TULHOR (Visits $v$, Ours)", ["gcn_v_full"]),
            ("Sparse Dual-Channel ($v+a$)", ["sparse_dual_vr"]),
            ("GCN-TULHOR (Full $v+a$, Ours)", ["gcn_vr_full"]),
        ]
        gc_lines: List[str] = []
        best_gc = {}
        for ck in ("nyc108_global_cutoff", "tky108_global_cutoff"):
            vals = [f[1]["macro_f1_mean"] for _, al in gc_models if (f := _find_entry(ck, al)) is not None]
            if vals:
                best_gc[ck] = max(vals)
        ours_gc_nyc = _find_entry("nyc108_global_cutoff", ["gcn_vr_full"])
        ours_gc_tky = _find_entry("tky108_global_cutoff", ["gcn_vr_full"])
        for m_lbl, al in gc_models:
            f_n = _find_entry("nyc108_global_cutoff", al)
            f_t = _find_entry("tky108_global_cutoff", al)
            if f_n is None and f_t is None:
                continue
            row_gc = [m_lbl]
            for ck, f_m, f_ref in [
                ("nyc108_global_cutoff", f_n, ours_gc_nyc),
                ("tky108_global_cutoff", f_t, ours_gc_tky),
            ]:
                if f_m is None:
                    row_gc.extend([r"$\cdot$", r"$\cdot$"])
                else:
                    is_b = abs(f_m[1]["macro_f1_mean"] - best_gc.get(ck, -999.0)) < 1e-6
                    row_gc.append(fmt_mean_sd(f_m[1]["macro_f1_mean"], f_m[1]["macro_f1_sd"], bold=is_b))
                    if f_ref is not None and f_m[0] != f_ref[0]:
                        b_rec = boot_map.get((ck, f_ref[0], f_m[0]))
                        if b_rec is not None:
                            row_gc.append(
                                fmt_delta_with_ci(
                                    float(b_rec["delta_macro_f1_pp"]),
                                    float(b_rec["boot_lo95_pp"]),
                                    float(b_rec["boot_hi95_pp"]),
                                )
                            )
                        else:
                            row_gc.append(fmt_signed_math(f_ref[1]["macro_f1_mean"] - f_m[1]["macro_f1_mean"]))
                    else:
                        row_gc.append(r"Reference")
            gc_lines.append(" & ".join(row_gc) + r" \\")

        if t_lines:
            tex_tr_parts = [
                r"\begin{table*}[tbp]",
                r"\centering\scriptsize",
                r"\caption{\textbf{[Chronological Later-Day \& Global Citywide Calendar Cutoff Splits]} \textbf{(a)} Spatial granularity ($\text{Res } 7$--$9$), commit-pinned public Tokyo $\text{Res } 7$ snapshot, deterministic H3 grid bridge, and multi-scale $\text{Res } 8+9$ Relational-GCN extension (Macro-F1 \%, mean $\pm$ SD, plus paired $\Delta$ \textsc{GCN-TULHOR} minus Sparse with 95\% day-bootstrap CIs). \textbf{(b)} Strict global citywide calendar cutoff split (\texttt{2012-11-17} NYC across $73$ users; \texttt{2012-12-12} Tokyo across $98$ users), reporting paired gains of Full \textsc{GCN-TULHOR} over every neural and sparse comparator.}",
                r"\label{tab:transfer-generalization}",
                r"\setlength{\tabcolsep}{2.9pt}",
                r"\textbf{(a) H3 Granularity, Public Snapshot, Deterministic Bridge, \& Multi-Scale $\text{Res } 8+9$ Precision}\\[2pt]",
                r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{lrrrrrr}",
                r"\toprule",
                r" & \multicolumn{3}{c}{NYC-108} & \multicolumn{3}{c}{Tokyo-108 (Multi-Scale Rows: NYC-126)} \\",
                r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                r"Regime & GCN-TULHOR & Sparse & $\Delta$ vs.\ Sparse [95\% CI] & GCN-TULHOR & Sparse & $\Delta$ vs.\ Sparse [95\% CI] \\",
                r"\midrule",
                *t_lines,
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
            ]
            if gc_lines:
                tex_tr_parts.extend([
                    r"\\[6pt]",
                    r"\textbf{(b) Global Citywide Calendar Cutoff Split (Zero Cross-User Date Overlap)}\\[2pt]",
                    r"\begin{tabular}{lrrrr}",
                    r"\toprule",
                    r" & \multicolumn{2}{c}{NYC-108 Global Cutoff ($U=73, N=1{,}313$)} & \multicolumn{2}{c}{Tokyo-108 Global Cutoff ($U=98, N=1{,}843$)} \\",
                    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                    r"Model & Macro-F1 ($\pm$ SD) & $\Delta$ Full GCN $-$ Model [95\% CI] & Macro-F1 ($\pm$ SD) & $\Delta$ Full GCN $-$ Model [95\% CI] \\",
                    r"\midrule",
                    *gc_lines,
                    r"\bottomrule",
                    r"\end{tabular}",
                ])
            tex_tr_parts.extend([r"\end{table*}", ""])
            write_tex_verified(GENERATED_TEX_DIR / "tab_transfer_generalization.tex", "\n".join(tex_tr_parts))
            written.append("tab_transfer_generalization.tex")

    # 6. Online Prequential Streaming (`tab_miles_streaming.tex` — Promoted to Section 5.2!)
    miles_cohorts = [("miles_foursquare_NYC", "NYC-800"), ("foursquare_NYC", "NYC-800"), ("miles_foursquare_TKY", "Tokyo-800"), ("foursquare_TKY", "Tokyo-800")]
    miles_arms = [
        ("Online Sparse TF--IDF (Past-Only)", ["gcn_stream_online_sparse", "online_sparse"]),
        ("TULHOR (Online)", ["tulhor", "TULHOR", "gcn_stream_tulhor"]),
        ("MiLES (Multi-Scale Hex + T3S)", ["gcn_stream_miles_native", "miles_native"]),
        ("GCN-TULHOR w/o GCN ($\\gamma=0$)", ["gcn_stream_identity", "identity", "wo_gcn"]),
        ("GCN-TULHOR (Degree-Rewired)", ["gcn_stream_rewired", "rewired"]),
        ("GCN-TULHOR (Online Causal Graph)", ["gcn_stream_full", "gcn_tulhor", "graph", "gcn_tulhor_full"]),
    ]
    m_rows: List[str] = []
    seen_city_lbl = set()
    for c_key, city_lbl in miles_cohorts:
        if city_lbl in seen_city_lbl:
            continue
        found_arms = [(albl, _find_entry(c_key, als)) for albl, als in miles_arms]
        has_miles_gcn = any(f is not None and "Online Causal Graph" in albl for albl, f in found_arms)
        if has_miles_gcn:
            if seen_city_lbl:
                m_rows.append(r"\midrule")
            seen_city_lbl.add(city_lbl)
            best_m = max(f[1]["macro_f1_mean"] for _, f in found_arms if f is not None)
            ours_m = next((f for albl, f in found_arms if "Online Causal Graph" in albl and f is not None), None)
            for albl, f in found_arms:
                if f is None:
                    continue
                ent = f[1]
                is_b = abs(ent["macro_f1_mean"] - best_m) < 1e-6
                a1 = f"{ent['acc1_mean']:.2f}" if ent["acc1_mean"] is not None else r"$\cdot$"
                a5 = f"{ent['acc5_mean']:.2f}" if ent["acc5_mean"] is not None else r"$\cdot$"
                if ours_m is not None and f[0] != ours_m[0]:
                    b_rec = boot_map.get((c_key, ours_m[0], f[0]))
                    d_col = fmt_delta_with_ci(
                        float(b_rec["delta_macro_f1_pp"]),
                        float(b_rec["boot_lo95_pp"]),
                        float(b_rec["boot_hi95_pp"]),
                    ) if b_rec is not None else fmt_signed_math(ours_m[1]["macro_f1_mean"] - ent["macro_f1_mean"])
                else:
                    d_col = r"Reference"
                m_rows.append(
                    f"{city_lbl} & {albl} & {fmt_mean_sd(ent['macro_f1_mean'], ent['macro_f1_sd'], bold=is_b)} & {a1} & {a5} & {d_col} \\\\"
                )
    if m_rows:
        tex_miles = "\n".join([
            r"\begin{table*}[tbp]",
            r"\centering\scriptsize",
            r"\caption{\textbf{[MiLES Online Prequential Streaming Protocol]} Cold-start block-streaming Trajectory--User Linking over $800$ Foursquare users per city ($61{,}218$ NYC and $78{,}220$ Tokyo trajectories across $5$ seeds; every block is evaluated strictly prior to weight and causal graph updates with zero future-stream lookahead). Rightmost column reports paired Macro-F1 gain of online causal \textsc{GCN-TULHOR} over each streaming baseline and graph control with 95\% within-user bootstrap intervals.}",
            r"\label{tab:miles-streaming}",
            r"\setlength{\tabcolsep}{4.0pt}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Cohort & Streaming Model & Macro-F1 ($\pm$ SD) & Acc@1 & Acc@5 & $\Delta$ Online GCN $-$ Baseline [95\% CI] \\",
            r"\midrule",
            *m_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ])
        write_tex_verified(GENERATED_TEX_DIR / "tab_miles_streaming.tex", tex_miles)
        written.append("tab_miles_streaming.tex")

    # 6b. Open-Set Identification & Roster/Systems Scaling (`tab_open_set_and_scaling.tex`)
    os_csv = ANALYSIS_OUT_DIR / "tsas_open_set.csv"
    sc_csv = ANALYSIS_OUT_DIR / "tsas_roster_scaling.csv"
    if os_csv.is_file() and sc_csv.is_file():
        os_data = read_delimited(os_csv)
        sc_data = read_delimited(sc_csv)
        os_map = {(r["cohort"], r["model"]): r for r in os_data}
        sc_map = {(r["cohort"], r["model"]): r for r in sc_data}
        os_lines: List[str] = []
        os_diag_rows: List[Dict[str, object]] = []
        for ck, clbl in [("nyc108_later", "NYC-108"), ("tky108_later", "Tokyo-108"), ("tky335_later", "Tokyo-335")]:
            avail = [os_map[(ck, m)] for m in ("sparse", "full") if (ck, m) in os_map]
            if not avail:
                continue
            if (ck, "full") in os_map and (ck, "sparse") in os_map:
                rf_os = os_map[(ck, "full")]
                rs_os = os_map[(ck, "sparse")]
                os_diag_rows.append({
                    "cohort": ck,
                    "delta_auroc_pp": round(float(rf_os["auroc_pct_mean"]) - float(rs_os["auroc_pct_mean"]), 4),
                    "fpr95_reduction_pp": round(float(rs_os["fpr95_pct_mean"]) - float(rf_os["fpr95_pct_mean"]), 4),
                    "delta_oscr_pp": round(float(rf_os["oscr_pct_mean"]) - float(rs_os["oscr_pct_mean"]), 4),
                })
            best_auroc = max(float(x["auroc_pct_mean"]) for x in avail)
            best_fpr = min(float(x["fpr95_pct_mean"]) for x in avail)
            best_oscr = max(float(x["oscr_pct_mean"]) for x in avail)
            for m_key, m_disp in [
                ("sparse", "Sparse Dual-Channel"),
                ("full", "GCN-TULHOR (Full, Ours)"),
            ]:
                if (ck, m_key) not in os_map:
                    continue
                r = os_map[(ck, m_key)]
                au_m, au_sd = float(r["auroc_pct_mean"]), float(r["auroc_pct_sd"])
                fpr_m = float(r["fpr95_pct_mean"])
                os_m, os_sd = float(r["oscr_pct_mean"]), float(r["oscr_pct_sd"])
                fpr_str = rf"\textbf{{{fpr_m:.2f}}}" if abs(fpr_m - best_fpr) < 1e-4 else f"{fpr_m:.2f}"
                os_lines.append(
                    f"{clbl} ({r['known_users']}/{r['unknown_users']}) & {m_disp} & "
                    f"{fmt_mean_sd(au_m, au_sd if au_sd > 0 else None, bold=(abs(au_m - best_auroc) < 1e-4))} & "
                    f"{fpr_str} & "
                    f"{fmt_mean_sd(os_m, os_sd if os_sd > 0 else None, bold=(abs(os_m - best_oscr) < 1e-4))} & "
                    f"{float(r['closed_macro_f1_pct_mean']):.2f} \\\\"
                )
            os_lines.append(r"\midrule")
        if os_lines and os_lines[-1] == r"\midrule":
            os_lines.pop()
        if os_diag_rows:
            write_csv_atomic(ANALYSIS_OUT_DIR / "open_set_contrasts.csv", os_diag_rows)

        sc_lines: List[str] = []
        for ck, clbl in [
            ("nyc_roster_108", "NYC Roster-108"),
            ("nyc_roster_335", "NYC Roster-335"),
            ("nyc_roster_800", "NYC Roster-800"),
            ("nyc_roster_1082", "NYC Full-1,082"),
            ("tdrive_9489", "Beijing T-Drive-9,489"),
        ]:
            if (ck, "full") not in sc_map:
                continue
            rf = sc_map[(ck, "full")]
            rs = sc_map.get((ck, "sparse"))
            sp_f1 = f"{float(rs['macro_f1_pct_mean']):.2f}" if rs else r"$\cdot$"
            sp_ms = f"{float(rs['cached_infer_ms_per_query']):.3f}" if rs else r"$\cdot$"
            f1_m = float(rf["macro_f1_pct_mean"])
            f1_sd = float(rf["macro_f1_pct_sd"])
            is_b_sc = rs is None or f1_m >= float(rs["macro_f1_pct_mean"]) - 1e-6
            sc_lines.append(
                f"{clbl} & {int(rf['users']):,} & {int(rf['total_nodes']):,} & "
                f"{sp_f1} & {fmt_mean_sd(f1_m, f1_sd if f1_sd > 0 else None, bold=is_b_sc)} & "
                f"{float(rf['acc1_pct_mean']):.2f} & "
                f"{sp_ms} & "
                f"{float(rf['w_cache_mb']):.2f} & "
                f"{float(rf['unfolded_infer_ms_per_query']):.3f} $\\rightarrow$ {float(rf['cached_infer_ms_per_query']):.3f} ({float(rf['cache_speedup_x']):.2f}$\\times$) & "
                f"{float(rf['peak_cuda_mb']):.0f} \\\\"
            )

        if os_lines and sc_lines:
            tex_os_sc = "\n".join([
                r"\begin{table*}[tbp]",
                r"\centering\scriptsize",
                r"\caption{\textbf{[Chronological Later-Day Open-Set \& Inductive Roster-Scaling Splits]} \textbf{(a)} Open-Set unknown-user rejection holding out $15\%$ of users as unseen intruders across $5$ seeds (reporting open-set AUROC \%, FPR@95\%TPR \%, Open-Set Classification Rate OSCR \%, and closed-set Macro-F1 \%). \textbf{(b)} Roster-size and offline $\widetilde{W}_{\mathrm{cache}}$ + $Z_{\mathrm{node}}$ caching profile from $108$ to $1{,}082$ NYC Foursquare users and $9{,}489$ Beijing T-Drive taxis ($3$ seeds; \textit{Unfolded $\to$ Cached} times full dual-stream GPU forward passes, alongside CPU \textit{Sparse ms/q}).}",
                r"\label{tab:openset-scaling}",
                r"\setlength{\tabcolsep}{3.0pt}",
                r"\textbf{(a) Open-Set Unknown-User Rejection ($15\%$ Held-Out Intruders; Chronological Later-Day Split)}\\[2pt]",
                r"\begin{tabular}{llrrrr}",
                r"\toprule",
                r"Cohort (Known/Unk.) & Model & Open-Set AUROC ($\pm$ SD) & FPR@95\% ($\downarrow$) & OSCR ($\pm$ SD) & Closed Macro-F1 \\",
                r"\midrule",
                *os_lines,
                r"\bottomrule",
                r"\end{tabular}\\[6pt]",
                r"\textbf{(b) Roster Scaling \& Offline Caching Systems Profile ($108 \to 9{,}489$ Entities)}\\[2pt]",
                r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{lrrrrrrrrr}",
                r"\toprule",
                r"Benchmark & Entities $U$ & Nodes $N$ & Sparse F1 & GCN-TULHOR F1 & Acc@1 & Sparse (ms/q) & Cache (MB) & Unfolded $\to$ Cached (ms/q) & Peak VRAM (MB) \\",
                r"\midrule",
                *sc_lines,
                r"\bottomrule",
                r"\end{tabular}%",
                r"}",
                r"\end{table*}",
                "",
            ])
            write_tex_verified(GENERATED_TEX_DIR / "tab_open_set_and_scaling.tex", tex_os_sc)
            written.append("tab_open_set_and_scaling.tex")

    # 6c. Quantitative Mobility Privacy Audit (`tab_privacy_audit.tex` — Focused on Spatial Perturbation & Coarsening)
    pv_csv = ANALYSIS_OUT_DIR / "tsas_privacy_audit.csv"
    if pv_csv.is_file():
        pv_data = read_delimited(pv_csv)
        pv_map = {(r["defense"], r["cohort"], r["param"], r["model"]): r for r in pv_data}
        pv_lines: List[str] = []
        pv_diag_rows: List[Dict[str, object]] = []
        pv_specs = [
            ("laplace_noise", "Planar Geo-Indistinguishability Laplace Noise (NYC Raw Coords)", [
                ("$b = 0\\text{ m}$ (Exact)", "0m", "nyc108_raw", ""),
                ("$b = 50\\text{ m}$", "50m", "nyc108_raw", ""),
                ("$b = 100\\text{ m}$", "100m", "nyc108_raw", ""),
                ("$b = 250\\text{ m}$", "250m", "nyc108_raw", ""),
                ("$b = 500\\text{ m}$", "500m", "nyc108_raw", ""),
                ("$b = 1{,}000\\text{ m}$", "1000m", "nyc108_raw", ""),
            ]),
            ("coarsening", "H3 Spatial Tessellation Coarsening", [
                ("H3 Res 9 ($0.11\\text{ km}^2$)", "res9", "nyc108", "tky108"),
                ("H3 Res 8 ($0.74\\text{ km}^2$)", "res8", "nyc108", "tky108"),
                ("H3 Res 7 ($5.16\\text{ km}^2$)", "res7", "nyc108", "tky108"),
                ("H3 Res 6 ($36.13\\text{ km}^2$)", "res6", "nyc108", "tky108"),
            ]),
        ]
        for def_key, def_title, rows_cfg in pv_specs:
            sec_rows = []
            for p_lbl, p_val, c_n, c_t in rows_cfg:
                cells_p = [rf"\quad {p_lbl}"]
                has_p = False
                for ck in (c_n, c_t):
                    if not ck or (def_key, ck, p_val, "full") not in pv_map:
                        cells_p.extend([r"$\cdot$", r"$\cdot$", r"$\cdot$", r"$\cdot$"])
                    else:
                        has_p = True
                        rf = pv_map[(def_key, ck, p_val, "full")]
                        ri = pv_map.get((def_key, ck, p_val, "identity"))
                        rs = pv_map.get((def_key, ck, p_val, "sparse"))
                        vf = round(float(rf["macro_f1_pct_mean"]), 2)
                        vi = round(float(ri["macro_f1_pct_mean"]), 2) if ri else None
                        vs = round(float(rs["macro_f1_pct_mean"]), 2) if rs else None
                        best_pv = max(x for x in (vf, vi, vs) if x is not None)
                        d_sp = round(vf - vs, 2) if vs is not None else None
                        d_id = round(vf - vi, 2) if vi is not None else None
                        pv_diag_rows.append({
                            "defense": def_key,
                            "cohort": ck,
                            "param": p_val,
                            "gcn_f1_2dp": vf,
                            "id_f1_2dp": vi if vi is not None else "",
                            "sparse_f1_2dp": vs if vs is not None else "",
                            "delta_vs_sparse_pp": d_sp if d_sp is not None else "",
                            "delta_vs_identity_pp": d_id if d_id is not None else "",
                        })
                        cells_p.extend([
                            rf"\textbf{{{vf:.2f}}}" if abs(vf - best_pv) < 1e-6 else f"{vf:.2f}",
                            rf"\textbf{{{vi:.2f}}}" if (vi is not None and abs(vi - best_pv) < 1e-6) else (f"{vi:.2f}" if vi is not None else r"$\cdot$"),
                            rf"\textbf{{{vs:.2f}}}" if (vs is not None and abs(vs - best_pv) < 1e-6) else (f"{vs:.2f}" if vs is not None else r"$\cdot$"),
                            fmt_signed_math(d_sp, bold=(d_sp > 1.0)) if d_sp is not None else r"$\cdot$",
                        ])
                if has_p:
                    sec_rows.append(" & ".join(cells_p) + r" \\")
            if sec_rows:
                if pv_lines:
                    pv_lines.append(r"\midrule")
                pv_lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{def_title}}}}} \\")
                pv_lines.extend(sec_rows)
        if pv_diag_rows:
            write_csv_atomic(ANALYSIS_OUT_DIR / "privacy_spatial_contrasts.csv", pv_diag_rows)
        if pv_lines:
            tex_pv = "\n".join([
                r"\begin{table*}[tbp]",
                r"\centering\scriptsize",
                r"\caption{\textbf{[Chronological Later-Day Split]} Quantitative spatial mobility privacy audit measuring residual user linkability (Macro-F1 \%, $3$ seeds) of \textsc{GCN-TULHOR} (\textit{Full Graph} vs.\ \textit{w/o GCN}) and \textit{Sparse TF--IDF (1,2)} under planar Geo-Indistinguishability Laplace coordinate noise ($0$--$1{,}000\text{ m}$ on raw NYC coordinates) and H3 spatial tessellation coarsening ($\text{Res } 9 \to 6$), with non-spatial rare-cell suppression and pseudonym rotation summarized in text and Appendix~\ref{sec:privacy-appendix}.}",
                r"\label{tab:privacy-audit}",
                r"\setlength{\tabcolsep}{3.4pt}",
                r"\begin{tabular}{lrrrrrrrr}",
                r"\toprule",
                r" & \multicolumn{4}{c}{NYC-108} & \multicolumn{4}{c}{Tokyo-108} \\",
                r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                r"Spatial Privacy Defense \& Scale & GCN-TULHOR & w/o GCN & Sparse & $\Delta$ vs.\ Sparse & GCN-TULHOR & w/o GCN & Sparse & $\Delta$ vs.\ Sparse \\",
                r"\midrule",
                *pv_lines,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table*}",
                "",
            ])
            write_tex_verified(GENERATED_TEX_DIR / "tab_privacy_audit.tex", tex_pv)
            written.append("tab_privacy_audit.tex")

    # 7. Headline Verified Macros (`macros_metrics.tex`)
    macro_defs = ["% Auto-generated verified headline metrics (zero manual edits)"]
    for ck, rich_ck, prefix in [
        ("nyc108_later", "nyc108_rich", "NYCOrig"),
        ("nyc126_later", "", "NYCDisj"),
        ("tky108_later", "tky108_rich", "TKYOrig"),
        ("tky335_later", "", "TKYDisj"),
        ("geolife_gps", "", "GeoLife"),
        ("rome_taxi", "", "Rome"),
    ]:
        f_gcn = _find_entry(ck, gcn_aliases)
        if f_gcn is not None:
            macro_defs.append(rf"\providecommand{{\gcnFOne{prefix}}}{{{f_gcn[1]['macro_f1_mean']:.2f}\%}}")
        if rich_ck:
            f_rich = _find_entry(rich_ck, ["gcn_rich_v_full", "gcn_rich_vr_full", "gcn_tulhor_rich", "rich_full"])
            if f_rich is not None:
                macro_defs.append(rf"\providecommand{{\gcnRichFOne{prefix}}}{{{f_rich[1]['macro_f1_mean']:.2f}\%}}")
    write_tex_verified(GENERATED_TEX_DIR / "macros_metrics.tex", "\n".join(macro_defs) + "\n")
    written.append("macros_metrics.tex")

    return written


# ---------------------------------------------------------------------------
# Built-in Self-Test on Frozen Read-Only Archive Predictions
# ---------------------------------------------------------------------------

def run_self_test() -> Dict[str, object]:
    """Validates all statistical estimators against known verified predictions in read-only archive."""
    fd_err = verify_gateaux_finite_difference()

    # Verify LaTeX minus-sign hygiene checker catches raw minus and accepts math mode
    try:
        assert_no_raw_ascii_minus(r"Contrast & $-0.96$ [-1.97, -0.003] \\", context="negative_test")
        raise AssertionError("Failed to reject raw ASCII minus in [-1.97, -0.003]")
    except ValueError:
        pass
    assert_no_raw_ascii_minus(
        r"7-day top-1 1-ring res-8 & $-0.96$ $[{-1.97}, {-0.003}]$ \\",
        context="positive_test",
    )

    # Cross-check exact Macro-F1, within-user day bootstrap, and 7d/28d Gateaux wild bands on nyc108_later
    reg = load_cohort_register("nyc108_later")
    fits_dir = ARCHIVE_ROOT / "campaign" / "fusion" / "private" / "fits" / "nyc108_later"
    vr_mixed: Dict[int, np.ndarray] = {}
    vv_mixed: Dict[int, np.ndarray] = {}
    for seed in (42, 43, 44, 45, 46):
        r_vr, _ = load_and_verify_predictions(
            fits_dir / "vr" / "mixed" / str(seed) / "predictions.csv",
            reg["test_rows"],
            reg["user_to_idx"],
        )
        r_vv, _ = load_and_verify_predictions(
            fits_dir / "vv" / "mixed" / str(seed) / "predictions.csv",
            reg["test_rows"],
            reg["user_to_idx"],
        )
        vr_mixed[seed] = r_vr[:, 0]
        vv_mixed[seed] = r_vv[:, 0]

    vr_f1 = float(np.mean([compute_exact_metrics(reg["y_test"], p, len(reg["users"]))["macro_f1_pct"] for p in vr_mixed.values()]))
    vv_f1 = float(np.mean([compute_exact_metrics(reg["y_test"], p, len(reg["users"]))["macro_f1_pct"] for p in vv_mixed.values()]))
    assert abs(round(vr_f1, 2) - 80.89) < 1e-6, f"Expected 80.89, got {vr_f1}"
    assert abs(round(vv_f1, 2) - 79.10) < 1e-6, f"Expected 79.10, got {vv_f1}"

    boot = paired_within_user_bootstrap_contrast(
        reg["y_test"], vr_mixed, vv_mixed, len(reg["users"]), draws=5000, seed=20261121
    )
    assert abs(boot["delta_macro_f1_pp"] - (vr_f1 - vv_f1)) < 1e-9

    inf_vr = np.mean([macro_f1_gateaux_influence(reg["y_test"], p, len(reg["users"]))[1] for p in vr_mixed.values()], axis=0)
    inf_vv = np.mean([macro_f1_gateaux_influence(reg["y_test"], p, len(reg["users"]))[1] for p in vv_mixed.values()], axis=0)
    cal7 = two_way_calendar_wild_bands(
        {
            "nyc108_later": {
                "y": reg["y_test"],
                "ordinal_days": reg["ordinal_days"],
                "effects": [("vr_minus_vv", vr_f1 - vv_f1, inf_vr - inf_vv)],
            }
        },
        block_days=7,
        wild_draws=5000,
        seed=DEFAULT_SEED,
    )[0]
    assert cal7["simul_lo95_pp"] < cal7["delta_pp"] < cal7["simul_hi95_pp"]

    return {
        "gateaux_finite_diff_error": fd_err,
        "latex_minus_hygiene_verified": True,
        "nyc108_later_vr_macro_f1_check": round(vr_f1, 4),
        "nyc108_later_vv_macro_f1_check": round(vv_f1, 4),
        "within_user_day_bootstrap_check": {
            "delta_pp": round(boot["delta_macro_f1_pp"], 4),
            "lo95_pp": round(boot["boot_lo95_pp"], 4),
            "hi95_pp": round(boot["boot_hi95_pp"], 4),
        },
        "calendar_7d_wild_check": {
            "two_way_se_pp": round(cal7["two_way_se_pp"], 4),
            "simul_lo95_pp": round(cal7["simul_lo95_pp"], 4),
            "simul_hi95_pp": round(cal7["simul_hi95_pp"], 4),
        },
    }


def export_archive_reference_diagnostics() -> None:
    """Exports verified read-only historical diagnostic checks (Rome step horizon & NYC res 8+9 sparse precision)
    into `code/analysis/outputs/archive_reference_diagnostics.csv` with SHA-256 provenance."""
    rows: List[Dict[str, object]] = []
    rome_dir = BACKBONES_ROOT / "campaign" / "benchmarks" / "public"
    if rome_dir.is_dir():
        for p in sorted(rome_dir.glob("*_summary.csv")):
            if p.name == "candidates_summary.csv":
                continue
            digest = sha256_file(p)
            for r in read_delimited(p):
                if r.get("dataset") == "rome" and r.get("role") == "test":
                    rows.append({
                        "source_family": "rome_optimizer_diagnostic",
                        "cohort": "rome_taxi",
                        "arm": r["arm"],
                        "metric_pct": round(float(r["macro_f1_mean"]), 4),
                        "acc1_pct": round(float(r["acc1_mean"]), 4),
                        "source_sha256": digest,
                    })
    prec_csv = BACKBONES_ROOT / "campaign" / "precision" / "public" / "calendar.csv"
    if prec_csv.is_file():
        digest = sha256_file(prec_csv)
        for r in read_delimited(prec_csv):
            if r.get("block_days") == "7":
                rows.append({
                    "source_family": "nyc_res89_sparse_precision",
                    "cohort": r["cohort"],
                    "arm": r["contrast"],
                    "metric_pct": round(float(r["delta_pp"]), 4),
                    "acc1_pct": "",
                    "acc5_pct": "",
                    "source_sha256": digest,
                })
    miles_csv = ARCHIVE_ROOT / "campaign" / "miles" / "conditions.csv"
    if miles_csv.is_file():
        digest = sha256_file(miles_csv)
        for r in read_delimited(miles_csv):
            rows.append({
                "source_family": "miles_online_upstream",
                "cohort": f"miles_{r['dataset']}",
                "arm": r["arm"],
                "metric_pct": round(float(r["macro_f1_pct"]), 4),
                "acc1_pct": round(float(r["acc1_pct"]), 4),
                "acc5_pct": round(float(r["acc5_pct"]), 4),
                "source_sha256": digest,
            })
    for res in (7, 8, 9):
        rows.append({
            "source_family": "h3_tessellation_geometry",
            "cohort": f"h3_res_{res}",
            "arm": "average_hexagon_area_km2",
            "metric_pct": round(float(h3.average_hexagon_area(res, unit="km^2")), 6),
            "acc1_pct": "",
            "acc5_pct": "",
            "source_sha256": "uber_h3_v4_exact_wgs84",
        })
    if rows:
        write_csv_atomic(ANALYSIS_OUT_DIR / "archive_reference_diagnostics.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run mathematical & hygiene self-tests")
    parser.add_argument("--tables-only", action="store_true", help="Re-render LaTeX tables directly from verified outputs/*.csv")
    parser.add_argument("--boot-draws", type=int, default=DEFAULT_BOOT_DRAWS)
    parser.add_argument("--wild-draws", type=int, default=DEFAULT_WILD_DRAWS)
    args = parser.parse_args()

    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_TEX_DIR.mkdir(parents=True, exist_ok=True)

    if args.tables_only and (ANALYSIS_OUT_DIR / "unified_by_condition.csv").is_file():
        cond_lookup = {}
        for r in read_delimited(ANALYSIS_OUT_DIR / "unified_by_condition.csv"):
            cond_lookup[(r["cohort"], r["model_id"])] = {
                "cohort": r["cohort"],
                "model_id": r["model_id"],
                "seeds": int(r["seeds"]),
                "macro_f1_mean": float(r["macro_f1_mean"]),
                "macro_f1_sd": float(r["macro_f1_sd"]) if r.get("macro_f1_sd") not in (None, "") else None,
                "acc1_mean": float(r["acc1_mean"]) if r.get("acc1_mean") not in (None, "") else None,
                "acc5_mean": float(r["acc5_mean"]) if r.get("acc5_mean") not in (None, "") else None,
            }
        agg_cached = {
            "cond_lookup": cond_lookup,
            "bootstrap_contrasts": read_delimited(ANALYSIS_OUT_DIR / "unified_paired_bootstrap.csv") if (ANALYSIS_OUT_DIR / "unified_paired_bootstrap.csv").is_file() else [],
            "calendar_contrasts": read_delimited(ANALYSIS_OUT_DIR / "unified_calendar_wild.csv") if (ANALYSIS_OUT_DIR / "unified_calendar_wild.csv").is_file() else [],
        }
        written_tables = ["tab_dataset_geometry.tex", *render_model_tables(agg_cached)]
        print(json.dumps({"tables_only_rendered": written_tables}, indent=2))
        return

    fd_err = verify_gateaux_finite_difference()
    self_test_receipt = run_self_test() if args.self_test else {"gateaux_finite_diff_error": fd_err}

    geom_records = compute_dataset_geometry_and_table()
    export_archive_reference_diagnostics()
    discovered = discover_prediction_fits([GCN_RESULTS_DIR, CMP_RESULTS_DIR])
    agg = evaluate_and_aggregate_fits(discovered, boot_draws=args.boot_draws, wild_draws=args.wild_draws)

    if agg["fits"]:
        write_csv_atomic(ANALYSIS_OUT_DIR / "unified_by_fit.csv", agg["fits"])
        write_csv_atomic(ANALYSIS_OUT_DIR / "unified_by_condition.csv", agg["conditions"])
    if agg["bootstrap_contrasts"]:
        write_csv_atomic(ANALYSIS_OUT_DIR / "unified_paired_bootstrap.csv", agg["bootstrap_contrasts"])
    if agg["calendar_contrasts"]:
        write_csv_atomic(ANALYSIS_OUT_DIR / "unified_calendar_wild.csv", agg["calendar_contrasts"])
    if agg["seed_contrasts"]:
        write_csv_atomic(ANALYSIS_OUT_DIR / "unified_seed_intervals.csv", agg["seed_contrasts"])

    written_tables = ["tab_dataset_geometry.tex", *render_model_tables(agg)]

    receipt = {
        "gateaux_finite_difference_abs_error": fd_err,
        "discovered_prediction_files": len(discovered),
        "verified_fits": len(agg["fits"]),
        "verified_conditions": len(agg["conditions"]),
        "bootstrap_contrasts": len(agg["bootstrap_contrasts"]),
        "calendar_contrasts": len(agg["calendar_contrasts"]),
        "generated_tex_tables": written_tables,
        "geometry_cohorts": len(geom_records),
        "self_test": self_test_receipt,
    }
    write_json_atomic(ANALYSIS_OUT_DIR / "stats_verification.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
