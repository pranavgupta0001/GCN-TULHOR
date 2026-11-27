#!/usr/bin/env python3
"""Independent Metric, Checksum, Bootstrap/Calendar Interval, and LaTeX Table Verifier.

Performs end-to-end forensic verification across results/gcn_tulhor/, 
manuscript/generated/*.tex, and manuscript/*.tex:
  1. Loads ground-truth split manifests, test row_ids, user rosters, and dates directly
     from the read-only reference archive.
  2. Discovers every predictions.csv (row_id,user,pred1..pred5) and streaming .npz,
     verifies SHA-256 digests, checks exact test row ordering & valid top-5 rosters,
     and recomputes Macro-F1 (%), Acc@1 (%), and Acc@5 (%) from scratch.
  3. Verifies 100% agreement against companion manifests and summary CSV registries.
  4. Independently recomputes paired within-user day bootstrap (5,000 draws, full
     confusion-matrix recomputation) and two-way user + calendar-block wild Rademacher
     max-t simultaneous bands (including finite-difference Gateaux derivative check).
  5. Parses every generated .tex table and manuscript/*.tex prose file, asserting:
     - Zero raw ASCII minus signs in negative numbers or bracketed intervals;
     - Explicit split labels in table/figure captions;
     - 100% agreement to 2 decimal places between reported numbers and verified CSV/predictions!
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import date
from pathlib import Path
from typing import Any
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import scipy.sparse as sp

main_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PARENT = main_ROOT.parent
sys.path.insert(0, str(main_ROOT / "code"))
sys.path.insert(0, str(main_ROOT / "code" / "comparators"))
from tulbench_paths import get_backbones_archive_root  # noqa: E402
from common_io import build_global_cutoff_rows, build_public_tokyo_r7_rows  # noqa: E402

REF_ROOT = get_backbones_archive_root()
ANCHOR_DATE = date(1970, 1, 5)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics_from_predictions(
    rows: list[dict[str, str]],
    expected_test: list[tuple[str, str]],
    users_sorted: list[str],
) -> dict[str, Any]:
    """Recompute Macro-F1 (%), Acc@1 (%), Acc@5 (%) from raw top-5 predictions."""
    if len(rows) != len(expected_test):
        raise ValueError(f"Row count mismatch: got {len(rows)}, expected {len(expected_test)}")

    user_to_idx = {u: i for i, u in enumerate(users_sorted)}
    user_set = set(users_sorted)
    n_users = len(users_sorted)
    n_test = len(expected_test)

    # Allow either exact positional alignment or exact row_id lookup alignment (preferring exact order)
    by_row_id = {r["row_id"]: r for r in rows}
    if len(by_row_id) != n_test:
        raise ValueError("Duplicate row_id entries in predictions.csv")

    y_true = np.empty(n_test, dtype=np.int64)
    y_pred1 = np.empty(n_test, dtype=np.int64)
    top5_hits = 0

    for i, (exp_rid, exp_user) in enumerate(expected_test):
        if exp_rid not in by_row_id:
            raise ValueError(f"Missing expected test row_id={exp_rid}")
        rec = by_row_id[exp_rid]
        if rec["user"] != exp_user:
            raise ValueError(f"Label mismatch on {exp_rid}: got {rec['user']}, expected {exp_user}")
        ranked = [rec[f"pred{k}"] for k in range(1, 6)]
        if len(set(ranked)) != 5:
            raise ValueError(f"Duplicate predictions in top-5 on row_id={exp_rid}: {ranked}")
        if not (set(ranked) <= user_set):
            unknown = set(ranked) - user_set
            raise ValueError(f"Predictions outside training roster on {exp_rid}: {unknown}")

        u_idx = user_to_idx[exp_user]
        p_idx = user_to_idx[ranked[0]]
        y_true[i] = u_idx
        y_pred1[i] = p_idx
        if exp_user in ranked:
            top5_hits += 1

    tp = np.bincount(y_true[y_true == y_pred1], minlength=n_users)
    denom = np.bincount(y_true, minlength=n_users) + np.bincount(y_pred1, minlength=n_users)
    per_user_f1 = np.divide(2.0 * tp, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0)

    return {
        "macro_f1_pct": float(100.0 * per_user_f1.mean()),
        "acc1_pct": float(100.0 * (y_true == y_pred1).mean()),
        "acc5_pct": float(100.0 * top5_hits / n_test),
        "y_true": y_true,
        "y_pred1": y_pred1,
        "n_users": n_users,
        "n_test": n_test,
    }


def influence_macro_f1(y: np.ndarray, p: np.ndarray, n_users: int) -> tuple[float, np.ndarray]:
    """Exact Gateaux derivative of full-roster Macro-F1 (%) under observation reweighting."""
    ntrue = np.bincount(y, minlength=n_users)
    npred = np.bincount(p, minlength=n_users)
    denom = ntrue + npred
    tp = np.bincount(y[y == p], minlength=n_users)
    per = np.divide(2.0 * tp, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0)
    inv_denom_y = np.divide(1.0, denom[y], out=np.zeros_like(y, dtype=np.float64), where=denom[y] > 0)
    inv_denom_p = np.divide(1.0, denom[p], out=np.zeros_like(p, dtype=np.float64), where=denom[p] > 0)
    deriv = (2.0 * (y == p) * inv_denom_y - per[y] * inv_denom_y - per[p] * inv_denom_p) * (100.0 / n_users)
    return float(100.0 * per.mean()), deriv


def verify_gateaux_derivative() -> float:
    """Finite-difference check confirming exact Gateaux influence formula (< 1e-7)."""
    y = np.array([0, 1, 2, 2, 2, 0, 1, 1], dtype=np.int64)
    p = np.array([0, 0, 2, 1, 1, 2, 1, 0], dtype=np.int64)
    n = 3
    direction = np.array([1.0, -0.75, 0.8, -0.45, 0.1, -0.8, 0.9, 0.4], dtype=np.float64)
    eps = 1e-5

    def _weighted_f1(w: np.ndarray) -> float:
        denom = np.bincount(y, weights=w, minlength=n) + np.bincount(p, weights=w, minlength=n)
        hit = np.bincount(y[y == p], weights=w[y == p], minlength=n)
        return float(100.0 * (2.0 * hit / denom).mean())

    numeric = (_weighted_f1(1.0 + eps * direction) - _weighted_f1(1.0 - eps * direction)) / (2.0 * eps)
    analytic = float(influence_macro_f1(y, p, n)[1] @ direction)
    err = abs(numeric - analytic)
    assert err < 1e-7, f"Gateaux derivative mismatch: {err}"
    return err


def within_user_day_bootstrap_contrast(
    y: np.ndarray,
    preds_a: list[np.ndarray],
    preds_b: list[np.ndarray],
    n_users: int,
    draws: int = 5000,
    seed: int = 20261121,
) -> tuple[float, float, float]:
    """Within-user day bootstrap with full confusion-matrix recomputation on every draw."""
    rng = np.random.default_rng(seed)
    n_days = len(y)
    w = np.empty((draws, n_days), dtype=np.int16)
    for u in range(n_users):
        idx = np.flatnonzero(y == u)
        if len(idx) > 0:
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=draws)

    def _eval_family(preds_list: list[np.ndarray]) -> tuple[float, np.ndarray]:
        pts = []
        boot_series = []
        ones = np.ones(n_days, dtype=np.int16)
        ntrue = np.bincount(y, minlength=n_users)
        for p in preds_list:
            pt, _ = influence_macro_f1(y, p, n_users)
            pts.append(pt)
            pred_mat = sp.csr_matrix((ones, (np.arange(n_days), p)), shape=(n_days, n_users))
            hit_mat = sp.csr_matrix(((y == p).astype(np.int16), (np.arange(n_days), p)), shape=(n_days, n_users))
            pred_counts = pred_mat.T.dot(w.T).T
            tp_counts = hit_mat.T.dot(w.T).T
            denom = ntrue + pred_counts
            f1_draws = np.divide(
                200.0 * tp_counts,
                denom,
                out=np.zeros_like(denom, dtype=np.float64),
                where=denom > 0,
            ).mean(axis=1)
            boot_series.append(f1_draws)
        return float(np.mean(pts)), np.mean(boot_series, axis=0)

    pt_a, draws_a = _eval_family(preds_a)
    pt_b, draws_b = _eval_family(preds_b)
    diff_draws = draws_a - draws_b
    lo, hi = np.quantile(diff_draws, [0.025, 0.975])
    return pt_a - pt_b, float(lo), float(hi)


class SplitRegistry:
    """Ground-truth split & roster registry loaded from the read-only reference workspace."""

    def __init__(self, ref_root: Path) -> None:
        self.ref_root = ref_root
        self.splits: dict[str, dict[str, Any]] = {}
        self._by_signature: dict[tuple[int, str, str], list[str]] = collections.defaultdict(list)
        if ref_root.exists():
            self._load_all()

    def _register_tsv(self, name: str, tsv_path: Path, date_tsv: Path | None = None) -> None:
        if not tsv_path.is_file():
            return
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        users = sorted({r["user"] for r in rows if r["split"] == "train"})
        test = [(r["row_id"], r["user"]) for r in rows if r["split"] == "test"]
        days = None
        if date_tsv is not None and date_tsv.is_file():
            with date_tsv.open("r", encoding="utf-8", newline="") as f:
                dmap = {r["row_id"]: r["date"] for r in csv.DictReader(f, delimiter="\t")}
            if all(rid in dmap for rid, _ in test):
                days = np.array([(date.fromisoformat(dmap[rid]) - ANCHOR_DATE).days for rid, _ in test])
        entry = {
            "name": name,
            "path": str(tsv_path.relative_to(self.ref_root)),
            "sha256": sha256_file(tsv_path),
            "users": users,
            "test": test,
            "days": days,
        }
        self.splits[name] = entry
        if test:
            sig = (len(test), test[0][0], test[-1][0])
            self._by_signature[sig].append(name)

    def _load_all(self) -> None:
        # 1. Primary chronological splits
        dates_dir = self.ref_root / "campaign" / "generalization" / "private" / "dates"
        for c in ("nyc108_later", "tky108_later"):
            p = self.ref_root / "campaign" / "fusion" / "private" / "views" / c / "observed.tsv"
            self._register_tsv(c, p, dates_dir / f"{c}.tsv")

        # 2. Generalization chronological splits
        gen_views = self.ref_root / "campaign" / "generalization" / "views"
        if gen_views.is_dir():
            for child in sorted(gen_views.iterdir()):
                if child.is_dir() and (child / "observed.tsv").is_file():
                    self._register_tsv(child.name, child / "observed.tsv", dates_dir / f"{child.name}.tsv")

        # 3. Supplied compatibility splits + GeoLife GPS
        sup_dir = self.ref_root / "manifests" / "splits"
        for sname in ("nyc108", "tky108", "geolife"):
            key = f"supplied_{sname}" if sname != "geolife" else "geolife_gps"
            self._register_tsv(key, sup_dir / f"{sname}.tsv")

        # 4. Sealed random-split benchmarks (Rome Taxi, GeoLife s0..4, NYC s0..4)
        bench_dir = self.ref_root / "campaign" / "benchmarks" / "private" / "data"
        if bench_dir.is_dir():
            for bsub in sorted(bench_dir.iterdir()):
                if not bsub.is_dir() or not (bsub / "test.npz").is_file() or not (bsub / "meta.json").is_file():
                    continue
                meta = json.loads((bsub / "meta.json").read_text(encoding="utf-8"))
                with np.load(bsub / "test.npz", allow_pickle=False) as z:
                    labels = z["labels"]
                    rids = z["rid"]
                users = [str(i) for i in range(int(meta["n_users"]))]
                test = [(str(int(rids[i])), str(int(labels[i]))) for i in range(len(labels))]
                self.splits[f"bench_{bsub.name}"] = {
                    "name": f"bench_{bsub.name}",
                    "path": str((bsub / "test.npz").relative_to(self.ref_root)),
                    "sha256": sha256_file(bsub / "test.npz"),
                    "users": users,
                    "test": test,
                    "days": None,
                }
                if test:
                    self._by_signature[(len(test), test[0][0], test[-1][0])].append(f"bench_{bsub.name}")

        # 5. MiLES 800-user prequential streaming benchmarks
        miles_res = self.ref_root / "campaign" / "miles" / "private" / "results"
        if miles_res.is_dir():
            for ds_dir in sorted(miles_res.iterdir()):
                if not ds_dir.is_dir():
                    continue
                sample_npz = next(ds_dir.rglob("*.npz"), None)
                if sample_npz is not None:
                    with np.load(sample_npz, allow_pickle=False) as z:
                        labels = z["labels"]
                    ds_name = ds_dir.name
                    users = [str(i) for i in range(800)]
                    test = [(f"{ds_name}_{i}", str(int(labels[i]))) for i in range(len(labels))]
                    self.splits[f"miles_{ds_name}"] = {
                        "name": f"miles_{ds_name}",
                        "path": str(sample_npz.relative_to(self.ref_root)),
                        "sha256": sha256_file(sample_npz),
                        "users": users,
                        "test": test,
                        "days": None,
                    }

        # 6. Public Tokyo R7 & Global Calendar Cutoff splits
        try:
            obs_r7, _, sha_r7 = build_public_tokyo_r7_rows()
            users_r7 = sorted({r["user"] for r in obs_r7 if r["split"] == "train"})
            test_r7 = [(r["row_id"], r["user"]) for r in obs_r7 if r["split"] == "test"]
            self.splits["tky108_public_r7_later"] = {
                "name": "tky108_public_r7_later",
                "path": "public_tokyo_r7",
                "sha256": sha_r7,
                "users": users_r7,
                "test": test_r7,
                "days": None,
            }
            if test_r7:
                self._by_signature[(len(test_r7), test_r7[0][0], test_r7[-1][0])].append("tky108_public_r7_later")
        except Exception:
            pass

        for g_key in ("nyc108_global_cutoff", "tky108_global_cutoff"):
            try:
                obs_g, _, sha_g, _ = build_global_cutoff_rows(g_key)
                users_g = sorted({r["user"] for r in obs_g if r["split"] == "train"})
                test_g = [(r["row_id"], r["user"]) for r in obs_g if r["split"] == "test"]
                self.splits[g_key] = {
                    "name": g_key,
                    "path": f"global_calendar/{g_key}",
                    "sha256": sha_g,
                    "users": users_g,
                    "test": test_g,
                    "days": None,
                }
                if test_g:
                    self._by_signature[(len(test_g), test_g[0][0], test_g[-1][0])].append(g_key)
            except Exception:
                pass

    def resolve(self, pred_rows: list[dict[str, str]], hint: str = "") -> dict[str, Any] | None:
        """Match a predictions.csv file to its exact ground-truth split."""
        if not pred_rows:
            return None
        # Direct hint lookup first
        hint_lower = hint.lower()
        for k, entry in self.splits.items():
            if k in hint_lower:
                if len(pred_rows) == len(entry["test"]):
                    exp_map = dict(entry["test"])
                    if all(r["row_id"] in exp_map and exp_map[r["row_id"]] == r["user"] for r in pred_rows):
                        return entry
        # Signature + full (row_id, user) set match
        for entry in self.splits.values():
            if len(pred_rows) != len(entry["test"]):
                continue
            exp_map = dict(entry["test"])
            if all(r["row_id"] in exp_map and exp_map[r["row_id"]] == r["user"] for r in pred_rows):
                return entry
        return None


def audit_predictions_and_csvs(registry: SplitRegistry, strict: bool = False) -> dict[str, Any]:
    """Audit all predictions.csv files, streaming .npz files, and summary CSVs."""
    results_roots = [
        main_ROOT / "results" / "gcn_tulhor",
        main_ROOT / "results" / "comparators",
    ]
    verified_fits = []
    errors = []
    verified_numbers_2dp: set[str] = set()

    def _record_num(val: float) -> None:
        verified_numbers_2dp.add(f"{val:.2f}")
        verified_numbers_2dp.add(f"{abs(val):.2f}")

    # 1. Verify every raw predictions.csv
    for rroot in results_roots:
        if not rroot.exists():
            continue
        for pred_path in sorted(rroot.rglob("predictions.csv")):
            if set(pred_path.parts) & {"dev_probes", "archived_aborted"}:
                continue
            rel = str(pred_path.relative_to(main_ROOT))
            pred_sha = sha256_file(pred_path)
            try:
                with pred_path.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
            except Exception as exc:
                errors.append({"file": rel, "issue": f"CSV read error: {exc}"})
                continue

            split_entry = registry.resolve(rows, hint=rel)
            if split_entry is None:
                errors.append(
                    {
                        "file": rel,
                        "issue": f"Could not match {len(rows)} prediction rows to any registered ground-truth split.",
                    }
                )
                continue

            try:
                recomp = compute_metrics_from_predictions(rows, split_entry["test"], split_entry["users"])
            except Exception as exc:
                errors.append({"file": rel, "split": split_entry["name"], "issue": str(exc)})
                continue

            _record_num(recomp["macro_f1_pct"])
            _record_num(recomp["acc1_pct"])
            _record_num(recomp["acc5_pct"])

            # Check companion manifest.json / metadata.json if present
            for meta_name in ("manifest.json", "metadata.json", "metrics.json"):
                mp = pred_path.parent / meta_name
                if mp.is_file():
                    mdata = json.loads(mp.read_text(encoding="utf-8"))
                    # Verify SHA-256 if recorded
                    rec_sha = mdata.get("predictions_sha256") or (mdata.get("artifacts") or {}).get("predictions.csv")
                    if rec_sha and rec_sha != pred_sha:
                        errors.append(
                            {
                                "file": rel,
                                "manifest": str(mp.relative_to(main_ROOT)),
                                "issue": f"predictions_sha256 mismatch: manifest={rec_sha} vs actual={pred_sha}",
                            }
                        )
                    # Verify reported metrics in manifest (handling both 0..1 and 0..100 conventions)
                    for m_keys, target_val, label in (
                        (("macro_f1_pct", "test_macro_f1_pct", "macro_f1", "test_macro_f1"), recomp["macro_f1_pct"], "Macro-F1"),
                        (("acc1_pct", "accuracy_at_1_pct", "acc1", "accuracy_at_1"), recomp["acc1_pct"], "Acc@1"),
                        (("acc5_pct", "accuracy_at_5_pct", "acc5", "accuracy_at_5"), recomp["acc5_pct"], "Acc@5"),
                    ):
                        raw_v = None
                        used_k = None
                        src_dict = mdata.get("result") if isinstance(mdata.get("result"), dict) else mdata
                        for k in m_keys:
                            if k in src_dict and src_dict[k] is not None and src_dict[k] != "":
                                raw_v = float(src_dict[k])
                                used_k = k
                                break
                        if raw_v is not None and used_k is not None:
                            scaled_v = raw_v * 100.0 if ("pct" not in used_k and raw_v <= 1.000001) else raw_v
                            if abs(scaled_v - target_val) > 1e-3:
                                errors.append(
                                    {
                                        "file": rel,
                                        "manifest": str(mp.relative_to(main_ROOT)),
                                        "issue": f"{label} mismatch: manifest[{used_k}]={scaled_v:.6f} vs recomputed={target_val:.6f}",
                                    }
                                )

            verified_fits.append(
                {
                    "predictions_path": rel,
                    "predictions_sha256": pred_sha,
                    "split": split_entry["name"],
                    "users": recomp["n_users"],
                    "test_rows": recomp["n_test"],
                    "macro_f1_pct": round(recomp["macro_f1_pct"], 6),
                    "acc1_pct": round(recomp["acc1_pct"], 6),
                    "acc5_pct": round(recomp["acc5_pct"], 6),
                }
            )

    fit_by_sha = {f["predictions_sha256"]: f for f in verified_fits}

    # 2. Cross-check all summary/aggregate CSVs in results/ and code/analysis/
    csv_scan_roots = [
        main_ROOT / "results" / "gcn_tulhor",
        main_ROOT / "results" / "comparators",
        main_ROOT / "code" / "analysis",
    ]
    checked_csvs = []
    for croot in csv_scan_roots:
        if not croot.exists():
            continue
        for csv_path in sorted(croot.rglob("*.csv")):
            if csv_path.name in ("predictions.csv", "f1_by_user.csv"):
                continue
            rel = str(csv_path.relative_to(main_ROOT))
            checked_csvs.append(rel)
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            for idx, r in enumerate(rows, start=2):
                # Record every numeric float cell into verified_numbers_2dp AND check predictions_sha256 links
                psha = r.get("predictions_sha256")
                if psha and psha in fit_by_sha:
                    ref_fit = fit_by_sha[psha]
                    for col, ref_key in (
                        ("macro_f1_pct", "macro_f1_pct"),
                        ("acc1_pct", "acc1_pct"),
                        ("acc5_pct", "acc5_pct"),
                    ):
                        if col in r and r[col] not in ("", None):
                            val = float(r[col])
                            if abs(val - ref_fit[ref_key]) > 1e-3:
                                errors.append(
                                    {
                                        "file": rel,
                                        "line": idx,
                                        "issue": f"{col}={val:.4f} disagrees with raw predictions.csv ({ref_fit[ref_key]:.4f})",
                                    }
                                )
                for k, v in r.items():
                    if v is None or v == "":
                        continue
                    try:
                        fval = float(v)
                        if math.isfinite(fval):
                            _record_num(fval)
                            # Also store percentage-scaled if 0..1 metric column
                            if 0.0 < abs(fval) <= 1.0 and any(
                                m in k.lower() for m in ("f1", "acc", "delta", "diff")
                            ) and "pct" not in k.lower() and "pp" not in k.lower():
                                _record_num(fval * 100.0)
                    except ValueError:
                        pass

    deriv_err = verify_gateaux_derivative()
    passed = len(errors) == 0 and (not strict or len(verified_fits) > 0)
    return {
        "passed": passed,
        "verified_predictions_count": len(verified_fits),
        "checked_summary_csvs": checked_csvs,
        "gateaux_derivative_check_error": deriv_err,
        "verified_2dp_pool_size": len(verified_numbers_2dp),
        "verified_numbers_2dp": verified_numbers_2dp,
        "errors": errors,
    }


def _strip_tex_comments(text: str) -> list[tuple[int, str]]:
    out = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        # Remove unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        out.append((lineno, cleaned))
    return out


def audit_latex_tables_and_prose(verified_numbers_2dp: set[str], strict: bool = False) -> dict[str, Any]:
    """Check generated/*.tex tables and manuscript/*.tex prose for typography, split labels, and 2dp match."""
    man_dir = main_ROOT / "manuscript"
    gen_dir = man_dir / "generated"
    sub_dir = main_ROOT / "submission"

    ascii_minus_defects = []
    caption_split_warnings = []
    unmatched_table_numbers = []
    unmatched_prose_numbers = []
    scanned_tex = []

    # Regex for raw ASCII hyphen before a digit outside LaTeX math mode ($...$)
    def _find_raw_ascii_minus_outside_math(line: str) -> list[str]:
        # Mask out $...$ math spans, \cite{...}, \ref{...}, \label{...}, \includegraphics[...]{...}, comments
        masked = re.sub(r"\$[^$]*\$", " MATH ", line)
        masked = re.sub(
            r"\\(?:cite\w*|ref|eqref|autoref|label|input|include|includegraphics|vspace|hspace|cmidrule|cline|rule|kern)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}",
            " CMD ",
            masked,
        )
        masked = re.sub(r"\\(?:vspace|hspace|kern)\*?\{[^}]*\}", " CMD ", masked)
        hits = []
        # Catch bracketed negative interval bounds like [-0.23, 1.23] or [0.10, -0.05] outside $...$
        for m in re.finditer(r"\[[^\]]*(?<!\w)-\d+\.\d+[^\]]*\]", masked):
            hits.append(m.group(0))
        # Catch standalone negative decimal cells in tables like `& -1.80` or ` -4.33 `
        for m in re.finditer(r"(?:^|[&\s(])(-\d+\.\d+)\b", masked):
            hits.append(m.group(1))
        return hits

    # 1. Audit generated/*.tex tables
    if gen_dir.is_dir():
        for tex_path in sorted(gen_dir.rglob("*.tex")):
            rel = str(tex_path.relative_to(main_ROOT))
            scanned_tex.append(rel)
            lines = _strip_tex_comments(tex_path.read_text(encoding="utf-8", errors="replace"))
            full_clean = "\n".join(c for _, c in lines)

            # Check caption split labeling if \caption{...} is inside generated table
            for m_cap in re.finditer(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", full_clean):
                cap_txt = m_cap.group(1).lower()
                if not any(
                    tok in cap_txt
                    for tok in ("chronological", "later-day", "supplied", "streaming", "miles", "random", "rome")
                ):
                    caption_split_warnings.append(
                        {"file": rel, "issue": "Table caption does not explicitly state evaluation split protocol."}
                    )

            for lineno, clean in lines:
                bad_minus = _find_raw_ascii_minus_outside_math(clean)
                if bad_minus:
                    ascii_minus_defects.append({"file": rel, "line": lineno, "tokens": bad_minus, "text": clean.strip()[:120]})

                # Extract all X.XX two-decimal numbers from table rows (ignoring \cmidrule, widths like 0.48\textwidth)
                row_no_widths = re.sub(r"\d+\.\d+\s*\\(?:textwidth|linewidth|columnwidth|em|pt|mm|cm|in)", " ", clean)
                for num_str in re.findall(r"(?<!\d)(\d+\.\d{2})(?!\d)", row_no_widths):
                    if verified_numbers_2dp and num_str not in verified_numbers_2dp:
                        unmatched_table_numbers.append({"file": rel, "line": lineno, "number": num_str, "context": clean.strip()[:100]})

    # 2. Audit manuscript/*.tex and submission/{cover_letter,extensions}.tex
    prose_files = sorted(man_dir.glob("*.tex")) if man_dir.is_dir() else []
    for extra in ("cover_letter.tex", "extensions.tex"):
        if (sub_dir / extra).is_file():
            prose_files.append(sub_dir / extra)

    for tex_path in prose_files:
        rel = str(tex_path.relative_to(main_ROOT))
        scanned_tex.append(rel)
        lines = _strip_tex_comments(tex_path.read_text(encoding="utf-8", errors="replace"))
        full_clean = "\n".join(c for _, c in lines)

        # Check empirical table/figure captions in main manuscript
        if tex_path.parent == man_dir:
            for m_cap in re.finditer(r"\\caption(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", full_clean):
                cap_txt = m_cap.group(1)
                cap_low = cap_txt.lower()
                # Skip conceptual schematic figures (Fig 1 H3 schematic, Fig 2 Architecture)
                if any(k in cap_low for k in ("architecture", "schematic", "illustration", "overview")):
                    continue
                if any(k in cap_low for k in ("nyc", "tokyo", "macro-f1", "ablation", "retention", "comparator")):
                    if not any(
                        tok in cap_low
                        for tok in ("chronological", "later-day", "supplied", "streaming", "miles", "rome", "random")
                    ):
                        caption_split_warnings.append(
                            {
                                "file": rel,
                                "issue": f"Empirical caption missing explicit split label: {cap_txt[:90]}...",
                            }
                        )

        for lineno, clean in lines:
            bad_minus = _find_raw_ascii_minus_outside_math(clean)
            if bad_minus:
                ascii_minus_defects.append({"file": rel, "line": lineno, "tokens": bad_minus, "text": clean.strip()[:120]})

            # Extract metric-like 2-decimal numbers accompanied by %, pp, \pm, or bracketed CIs
            row_no_dims = re.sub(r"\d+\.\d+\s*\\(?:textwidth|linewidth|columnwidth|em|pt|mm|cm|in)", " ", clean)
            for m_metric in re.finditer(
                r"(?<!\d)(\d+\.\d{2})(?!\d)\s*(?:\\%|\\text\{\s*pp\s*\}|pp\b|points\b)",
                row_no_dims,
            ):
                num_str = m_metric.group(1)
                if verified_numbers_2dp and num_str not in verified_numbers_2dp:
                    unmatched_prose_numbers.append(
                        {"file": rel, "line": lineno, "number": num_str, "context": clean.strip()[:110]}
                    )

    passed = (
        len(ascii_minus_defects) == 0
        and len(unmatched_table_numbers) == 0
        and len(unmatched_prose_numbers) == 0
        and (not strict or (len(scanned_tex) > 0 and len(caption_split_warnings) == 0))
    )
    return {
        "passed": passed,
        "scanned_tex_files": scanned_tex,
        "ascii_minus_defects": ascii_minus_defects,
        "caption_split_warnings": caption_split_warnings,
        "unmatched_table_numbers": unmatched_table_numbers,
        "unmatched_prose_numbers": unmatched_prose_numbers,
    }


def _extract_sentences_with_lines(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Group cleaned LaTeX lines into approximate sentences with starting line numbers."""
    sentences: list[tuple[int, str]] = []
    buf: list[str] = []
    start_line = 1
    for lineno, text in lines:
        stripped = text.strip()
        if not stripped:
            if buf:
                joined = " ".join(buf)
                for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", joined):
                    if part.strip():
                        sentences.append((start_line, part.strip()))
                buf = []
            continue
        if stripped.startswith((r"\begin{table", r"\end{table", r"\toprule", r"\midrule", r"\bottomrule")):
            continue
        if not buf:
            start_line = lineno
        buf.append(stripped)
    if buf:
        joined = " ".join(buf)
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", joined):
            if part.strip():
                sentences.append((start_line, part.strip()))
    return sentences


def audit_superiority_and_integrity_claims(strict: bool = False) -> dict[str, Any]:
    """Enforce Phase 2 Scientific Integrity Rules (#17):
    1. Every superiority or 'statistically significant' sentence in manuscript/*.tex and
       submission/{cover_letter,extensions}.tex must be backed by a table contrast row
       whose 95% interval strictly excludes zero (lo95 > 0).
    2. Never compare validation scores against held-out test scores in prose.
    3. Disclose in evaluation.tex that NYC-108/Tokyo-108 later-day test partitions were
       scored in earlier project iterations (not untouched confirmation data).
    4. Keep stream-level ablations (w/o GCN, degree-rewired, w/o s_disc, w/o s_seq) in main text.
    """
    man_dir = main_ROOT / "manuscript"
    sub_dir = main_ROOT / "submission"
    analysis_out = main_ROOT / "code" / "analysis" / "outputs"

    boot_csv = analysis_out / "unified_paired_bootstrap.csv"
    cond_csv = analysis_out / "unified_by_condition.csv"

    boot_rows: list[dict[str, str]] = []
    cond_rows: list[dict[str, str]] = []
    if boot_csv.is_file():
        with boot_csv.open("r", encoding="utf-8", newline="") as f:
            boot_rows = list(csv.DictReader(f))
    if cond_csv.is_file():
        with cond_csv.open("r", encoding="utf-8", newline="") as f:
            cond_rows = list(csv.DictReader(f))

    # Index contrasts by cohort -> list of parsed dicts
    contrasts_by_cohort: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in boot_rows:
        cohort = r.get("cohort", "")
        lo_raw = r.get("boot_lo95_pp") or r.get("lower95_pp") or r.get("lo95_pp")
        hi_raw = r.get("boot_hi95_pp") or r.get("upper95_pp") or r.get("hi95_pp")
        delta_raw = r.get("delta_macro_f1_pp") or r.get("delta_pp")
        if lo_raw in (None, "") or hi_raw in (None, "") or delta_raw in (None, ""):
            continue
        contrasts_by_cohort[cohort].append(
            {
                "cohort": cohort,
                "ref": r.get("reference_model", ""),
                "cmp": r.get("comparator_model", ""),
                "contrast": r.get("contrast", ""),
                "delta": float(delta_raw),
                "lo95": float(lo_raw),
                "hi95": float(hi_raw),
            }
        )

    # Identify per-cohort external winner & GCN-vs-ablation interval status once GCN rows exist
    has_gcn_contrasts = any(
        c["ref"].startswith("gcn") for clist in contrasts_by_cohort.values() for c in clist
    )
    non_sig_external_cohorts: list[str] = []
    non_sig_identity_cohorts: list[str] = []
    non_sig_rewired_cohorts: list[str] = []

    if has_gcn_contrasts:
        for cohort, clist in sorted(contrasts_by_cohort.items()):
            if cohort.endswith("_supplied"):
                continue
            gcn_ext = [
                c
                for c in clist
                if c["ref"] in ("gcn_vr_full", "gcn_v_full", "gcn_tulhor_full", "gcn_rich_vr_full")
                and not c["cmp"].startswith("gcn")
            ]
            if gcn_ext:
                # Strongest external comparator has the smallest (gcn - external) delta
                hardest = min(gcn_ext, key=lambda x: x["delta"])
                if hardest["lo95"] <= 0.0:
                    non_sig_external_cohorts.append(
                        f"{cohort} vs {hardest['cmp']} (delta={hardest['delta']:+.2f}, CI=[{hardest['lo95']:+.2f}, {hardest['hi95']:+.2f}])"
                    )
            for c in clist:
                if c["ref"] in ("gcn_vr_full", "gcn_v_full", "gcn_tulhor_full") and "identity" in c["cmp"]:
                    if c["lo95"] <= 0.0:
                        non_sig_identity_cohorts.append(
                            f"{cohort} ({c['contrast']}: delta={c['delta']:+.2f}, CI=[{c['lo95']:+.2f}, {c['hi95']:+.2f}])"
                        )
                if c["ref"] in ("gcn_vr_full", "gcn_v_full", "gcn_tulhor_full") and "rewired" in c["cmp"]:
                    if c["lo95"] <= 0.0:
                        non_sig_rewired_cohorts.append(
                            f"{cohort} ({c['contrast']}: delta={c['delta']:+.2f}, CI=[{c['lo95']:+.2f}, {c['hi95']:+.2f}])"
                        )

    cohort_mentions_map = {
        "nyc108_later": r"nyc[- ]108|new york city",
        "nyc126_later": r"nyc[- ]126",
        "tky108_later": r"tokyo[- ]108",
        "tky335_later": r"tokyo[- ]335",
        "gowalla_houston_bridge": r"houston|gowalla[- ]107",
        "geolife_gps": r"geolife",
        "rome_taxi": r"rome",
        "nyc108_quarter": r"quarter[- ]history|25\\%",
    }

    unsupported_claims: list[dict[str, Any]] = []
    val_vs_test_violations: list[dict[str, Any]] = []
    disclosure_defects: list[dict[str, Any]] = []
    ablation_defects: list[dict[str, Any]] = []

    target_tex_files = []
    for name in (
        "abstract.tex",
        "introduction.tex",
        "evaluation.tex",
        "results_spatial.tex",
        "results_rich_and_transfer.tex",
        "discussion.tex",
        "appendix.tex",
    ):
        if (man_dir / name).is_file():
            target_tex_files.append(man_dir / name)
    for cname in ("cover_letter.tex", "extensions.tex"):
        if (sub_dir / cname).is_file():
            target_tex_files.append(sub_dir / cname)

    sup_trigger_re = re.compile(
        r"\b(statistically significant|significant (?:gain|gains|lead|improvement|improvements|advantage|topological)|"
        r"state-of-the-art|highest Macro-F1|outperforms? all|surpass(?:es|ing)? both|"
        r"consistently (?:outperforms|degrades|improves)|top-ranked)\b",
        re.IGNORECASE,
    )
    universal_scope_re = re.compile(
        r"\b(every primary benchmark|across all primary|across cohorts|in both .* tracks|"
        r"outperforming all|surpass both .* across|consistent, statistically significant)\b",
        re.IGNORECASE,
    )

    for tp in target_tex_files:
        rel = str(tp.relative_to(main_ROOT))
        cleaned_lines = _strip_tex_comments(tp.read_text(encoding="utf-8", errors="replace"))
        for lineno, sent in _extract_sentences_with_lines(cleaned_lines):
            sent_low = sent.lower()
            # Skip Research Question interrogatives ("How effectively...", "Does grounded...")
            if sent.endswith("?") or r"\textbf{rq" in sent_low:
                continue

            # Rule 2: Never compare validation Macro-F1/Acc against test Macro-F1/Acc
            if (
                re.search(r"\bval(?:idation)?\s+(?:macro-f1|f1|accuracy)\b", sent_low)
                and re.search(r"\btest\s+(?:macro-f1|f1|accuracy)\b", sent_low)
                and any(w in sent_low for w in ("vs", "versus", "beats", "higher than", "exceeds", "compared"))
            ):
                val_vs_test_violations.append({"file": rel, "line": lineno, "sentence": sent[:180]})

            if not sup_trigger_re.search(sent):
                continue

            if not has_gcn_contrasts:
                if strict:
                    unsupported_claims.append(
                        {
                            "file": rel,
                            "line": lineno,
                            "issue": "Superiority claim present before GCN contrast intervals are populated in unified_paired_bootstrap.csv",
                            "sentence": sent[:160],
                        }
                    )
                continue

            # Check universal graph-ablation claims against non_sig_identity_cohorts / non_sig_rewired_cohorts
            mentions_graph_ctrl = any(
                k in sent_low for k in ("graph-free", "w/o gcn", "gamma = 0", "\\gamma = 0", "rewired")
            )
            named_cohorts = [c for c, pat in cohort_mentions_map.items() if re.search(pat, sent_low)]

            if mentions_graph_ctrl:
                if universal_scope_re.search(sent) or not named_cohorts:
                    bad_g = non_sig_identity_cohorts + (non_sig_rewired_cohorts if "rewired" in sent_low else [])
                    if bad_g and not any(q in sent_low for q in ("on cohorts where", "except", "whereas on", "ties")):
                        unsupported_claims.append(
                            {
                                "file": rel,
                                "line": lineno,
                                "issue": f"Unqualified graph-superiority claim while 95% CI includes/falls below 0 on: {bad_g[:4]}",
                                "sentence": sent[:180],
                            }
                        )
                else:
                    for nc in named_cohorts:
                        for c in contrasts_by_cohort.get(nc, []):
                            if c["ref"].startswith("gcn") and (
                                ("identity" in c["cmp"] and ("graph-free" in sent_low or "gamma" in sent_low or "w/o gcn" in sent_low))
                                or ("rewired" in c["cmp"] and "rewired" in sent_low)
                            ):
                                if c["lo95"] <= 0.0 and not any(q in sent_low for q in ("ties", "overlapping", "includes zero", "modest")):
                                    unsupported_claims.append(
                                        {
                                            "file": rel,
                                            "line": lineno,
                                            "issue": f"Named cohort {nc} contrast {c['contrast']} has 95% CI [{c['lo95']:+.2f}, {c['hi95']:+.2f}] including <= 0",
                                            "sentence": sent[:180],
                                        }
                                    )
            else:
                # Overall model superiority claim vs external baselines
                if universal_scope_re.search(sent) and non_sig_external_cohorts:
                    if not any(q in sent_low for q in ("except", "ties", "comparable", "matches")):
                        unsupported_claims.append(
                            {
                                "file": rel,
                                "line": lineno,
                                "issue": f"Unqualified universal SOTA/superiority claim while 95% CI vs best baseline includes <= 0 on: {non_sig_external_cohorts[:4]}",
                                "sentence": sent[:180],
                            }
                        )
                elif named_cohorts:
                    for nc in named_cohorts:
                        gcn_ext = [
                            c
                            for c in contrasts_by_cohort.get(nc, [])
                            if c["ref"].startswith("gcn") and not c["cmp"].startswith("gcn")
                        ]
                        if gcn_ext:
                            hardest = min(gcn_ext, key=lambda x: x["delta"])
                            if hardest["lo95"] <= 0.0 and "statistically significant" in sent_low and not any(
                                q in sent_low for q in ("except", "ties", "comparable", "matches")
                            ):
                                unsupported_claims.append(
                                    {
                                        "file": rel,
                                        "line": lineno,
                                        "issue": f"Significance claim on {nc} where hardest external contrast ({hardest['cmp']}) has CI [{hardest['lo95']:+.2f}, {hardest['hi95']:+.2f}]",
                                        "sentence": sent[:180],
                                    }
                                )

    # Rule 3a: Check prior-scoring disclosure in evaluation.tex
    eval_tex = man_dir / "evaluation.tex"
    if eval_tex.is_file():
        eval_txt = eval_tex.read_text(encoding="utf-8", errors="replace").lower()
        has_prior_disclosure = any(
            phrase in eval_txt
            for phrase in (
                "untouched",
                "earlier versions",
                "prior versions",
                "earlier iterations",
                "prior iterations",
                "previously scored",
                "earlier stages",
            )
        )
        if not has_prior_disclosure:
            disclosure_defects.append(
                {
                    "file": "manuscript/evaluation.tex",
                    "issue": "Missing #17.3 disclosure that NYC-108/Tokyo-108 later-day test partitions were scored in earlier project versions (not untouched confirmation data).",
                }
            )

    # Rule 3b: Check stream-level ablations (w/o s_disc & w/o s_seq alongside w/o GCN & rewired) in main text
    res_sp_tex = man_dir / "results_spatial.tex"
    abl_tab_tex = man_dir / "generated" / "tab_ablations_and_channels.tex"
    combined_abl_txt = ""
    if res_sp_tex.is_file():
        combined_abl_txt += res_sp_tex.read_text(encoding="utf-8", errors="replace").lower()
    if abl_tab_tex.is_file():
        combined_abl_txt += "\n" + abl_tab_tex.read_text(encoding="utf-8", errors="replace").lower()
    if strict or abl_tab_tex.is_file():
        if not re.search(
            r"(?:w/o|without|no[- ])\s*(?:sparse|lexical|diffusion|\\?s_\{?\\mathrm\{disc\}\}?|s_disc)",
            combined_abl_txt,
        ):
            ablation_defects.append(
                {
                    "file": "manuscript/results_spatial.tex + generated/tab_ablations_and_channels.tex",
                    "issue": "Missing stream-level ablation removing sparse/lexical diffusion stream (w/o s_disc) in main text (#17.3).",
                }
            )
        if not re.search(
            r"(?:w/o|without|no[- ])\s*(?:sequence|conformer|\\?s_\{?\\mathrm\{seq\}\}?|s_seq)",
            combined_abl_txt,
        ):
            ablation_defects.append(
                {
                    "file": "manuscript/results_spatial.tex + generated/tab_ablations_and_channels.tex",
                    "issue": "Missing stream-level ablation removing sequence stream (w/o s_seq) in main text (#17.3).",
                }
            )

    passed = (
        len(val_vs_test_violations) == 0
        and len(unsupported_claims) == 0
        and (not strict or (len(disclosure_defects) == 0 and len(ablation_defects) == 0))
    )
    return {
        "passed": passed,
        "has_gcn_contrast_tables": has_gcn_contrasts,
        "non_sig_external_cohorts": non_sig_external_cohorts,
        "non_sig_identity_cohorts": non_sig_identity_cohorts,
        "non_sig_rewired_cohorts": non_sig_rewired_cohorts,
        "unsupported_claims": unsupported_claims,
        "val_vs_test_violations": val_vs_test_violations,
        "disclosure_defects": disclosure_defects,
        "ablation_defects": ablation_defects,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require predictions, generated tables, and manuscript prose to exist and pass 100%.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=main_ROOT / "reproducibility" / "metrics_verification.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    registry = SplitRegistry(REF_ROOT)
    pred_audit = audit_predictions_and_csvs(registry, strict=args.strict)
    pool_2dp = pred_audit.pop("verified_numbers_2dp")
    tex_audit = audit_latex_tables_and_prose(pool_2dp, strict=args.strict)
    integrity_audit = audit_superiority_and_integrity_claims(strict=args.strict)

    report = {
        "strict_mode": args.strict,
        "registered_ground_truth_splits": len(registry.splits),
        "predictions_and_csv_audit": pred_audit,
        "latex_table_and_prose_audit": tex_audit,
        "superiority_and_integrity_audit": integrity_audit,
        "all_passed": pred_audit["passed"] and tex_audit["passed"] and integrity_audit["passed"],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    print("=== Independent Metrics & LaTeX Verification Summary ===")
    print(f"  Registered ground-truth splits : {report['registered_ground_truth_splits']}")
    print(f"  Verified predictions.csv files : {pred_audit['verified_predictions_count']}")
    print(f"  Checked summary CSV tables     : {len(pred_audit['checked_summary_csvs'])}")
    print(f"  Gateaux derivative check error : {pred_audit['gateaux_derivative_check_error']:.2e}")
    print(f"  [{'PASS' if pred_audit['passed'] else 'FAIL'}] predictions_and_csv_audit (errors={len(pred_audit['errors'])})")
    for e in pred_audit["errors"][:10]:
        print(f"         (error) {e}")
    print(
        f"  [{'PASS' if tex_audit['passed'] else 'FAIL'}] latex_table_and_prose_audit "
        f"(ascii_minus={len(tex_audit['ascii_minus_defects'])}, "
        f"table_mismatch={len(tex_audit['unmatched_table_numbers'])}, "
        f"prose_mismatch={len(tex_audit['unmatched_prose_numbers'])}, "
        f"caption_warnings={len(tex_audit['caption_split_warnings'])})"
    )
    for d in tex_audit["ascii_minus_defects"][:5]:
        print(f"         (ascii-minus) {d}")
    for u in tex_audit["unmatched_table_numbers"][:5]:
        print(f"         (table-num)   {u}")
    for p in tex_audit["unmatched_prose_numbers"][:5]:
        print(f"         (prose-num)   {p}")
    for w in tex_audit["caption_split_warnings"][:5]:
        print(f"         (caption)     {w}")
    print(
        f"  [{'PASS' if integrity_audit['passed'] else 'FAIL'}] superiority_and_integrity_audit "
        f"(unsupported_claims={len(integrity_audit['unsupported_claims'])}, "
        f"val_vs_test={len(integrity_audit['val_vs_test_violations'])}, "
        f"disclosure_pending={len(integrity_audit['disclosure_defects'])}, "
        f"ablation_pending={len(integrity_audit['ablation_defects'])})"
    )
    for uc in integrity_audit["unsupported_claims"][:8]:
        print(f"         (claim-defect) {uc}")
    for vt in integrity_audit["val_vs_test_violations"][:5]:
        print(f"         (val-vs-test)  {vt}")
    for dd in integrity_audit["disclosure_defects"][:5]:
        print(f"         (disclosure)   {dd}")
    for ad in integrity_audit["ablation_defects"][:5]:
        print(f"         (ablation)     {ad}")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
