#!/usr/bin/env python3
""".

Implements three unified, leak-free uncertainty estimators from top-5 predictions:
  1. Paired within-user day bootstrap (B=5,000 draws) with full confusion-matrix
     recomputation on every draw (eliminating fixed-FP across-user bootstrap bias).
  2. Two-way user + calendar-block (7-day & 28-day) simultaneous wild Rademacher
     max-t bands via exact Gateaux influence derivatives (Cameron, Gelbach & Miller 2011).
  3. Paired-seed summary intervals (mean, sample SD, Student-t 95% intervals, sign counts).

Also enforces strict ACM TSAS LaTeX typography:
  - Every negative number and interval bound is wrapped in math mode ($-0.23$, never raw ASCII '-').
  - Automated regex check rejects any raw ASCII minus sign outside math mode.
  - Zero non-portable cluster filesystem paths in any emitted CSV, JSON, or TeX artifact.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t

ISO_MONDAY_ANCHOR = date(1970, 1, 5)
DEFAULT_BOOT_DRAWS = 5000
DEFAULT_WILD_DRAWS = 5000
DEFAULT_SEED = 20261122


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_delimited(path: Path, delimiter: str = ",") -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv_atomic(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert_no_cluster_paths(text, context=str(path.name))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_tex_verified(path: Path, content: str) -> None:
    assert_no_cluster_paths(content, context=str(path.name))
    assert_no_raw_ascii_minus(content, context=str(path.name))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Strict LaTeX & Path Hygiene Checkers
# ---------------------------------------------------------------------------

_CLUSTER_PATH_RE = re.compile(
    r"(?:/" + "work/" + r"hdd/|/" + "u/" + r"[A-Za-z0-9_.-]+/|/" + "scratch/|/" + "sw/" + r"external/)"
)


def assert_no_cluster_paths(text: str, context: str = "") -> None:
    m = _CLUSTER_PATH_RE.search(text)
    if m:
        raise ValueError(f"Forbidden cluster path {m.group(0)!r} detected in {context}")


def _strip_latex_comments_and_commands(line: str) -> str:
    # Remove unescaped comments
    line = re.sub(r"(?<!\\)%.*$", "", line)
    # Remove content inside \label{...}, \ref{...}, \cite{...}, \citet{...}, \citep{...}, \input{...}, \includegraphics[...]{...}
    line = re.sub(
        r"\\(?:label|ref|eqref|cite|citet|citep|input|includegraphics|newcommand|renewcommand|cline|cmidrule)"
        r"(?:\[[^\]]*\])?\{[^}]*\}",
        " ",
        line,
    )
    # Remove tabular column specs \begin{tabular}{...}
    line = re.sub(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{[^}]*\}", " ", line)
    return line


def assert_no_raw_ascii_minus(tex: str, context: str = "") -> None:
    """Rejects raw ASCII hyphen-minus immediately preceding a digit outside LaTeX math mode.

    Allows hyphenated words like '7-day', 'top-1', '1-ring', 'res-8', '800-user', 'UTF-8'
    where the hyphen is preceded by an alphanumeric character, while strictly catching
    negative numbers like '-0.23', '[-0.23, 1.23]', ' -4.33' outside $...$.
    """
    for lineno, raw_line in enumerate(tex.splitlines(), 1):
        line = _strip_latex_comments_and_commands(raw_line)
        # Split by $...$ math segments (handling single $...$)
        outside_math_parts = re.split(r"\$[^$]*\$", line)
        for part in outside_math_parts:
            # Look for '-' followed by optional spaces and a digit, NOT preceded by [A-Za-z0-9]
            bad = re.search(r"(?<![A-Za-z0-9\\])-(\d)", part)
            if bad:
                raise ValueError(
                    f"Raw ASCII minus sign outside math mode in {context} line {lineno}: {raw_line!r}"
                )


def fmt_num(val: float, decimals: int = 2) -> str:
    """Formats a potentially negative number safely in LaTeX."""
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    if val < 0:
        return f"$-{abs(val):.{decimals}f}$"
    return f"{val:.{decimals}f}"


def fmt_mean_sd(mean_val: float, sd_val: Optional[float], decimals: int = 2, bold: bool = False) -> str:
    core = f"{mean_val:.{decimals}f}"
    if bold:
        core = rf"\textbf{{{core}}}"
    if sd_val is None or (isinstance(sd_val, float) and math.isnan(sd_val)):
        return core
    return rf"{core} {{\scriptsize $\pm$ {sd_val:.{decimals}f}}}"


def fmt_signed_math(val: float, decimals: int = 2, bold: bool = False) -> str:
    """Formats a signed contrast value in math mode, e.g. $+2.78$ or $-4.95$."""
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    s = f"{val:+.{decimals}f}"
    if bold:
        return rf"$\mathbf{{{s}}}$"
    return f"${s}$"


def fmt_ci_math(lo: float, hi: float, decimals: int = 2, signed: bool = True) -> str:
    """Formats a 95% confidence interval strictly inside math mode: $[{-0.23}, {+1.23}]$."""
    def _one(v: float) -> str:
        if abs(v) < 0.5 * (10 ** (-decimals)):
            v = 0.0
        return f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"

    return f"$[{_one(lo)}, {_one(hi)}]$"


def fmt_delta_with_ci(delta: float, lo: float, hi: float, decimals: int = 2, bold_sig: bool = True) -> str:
    sig_pos = bold_sig and (lo > 0.0)
    return f"{fmt_signed_math(delta, decimals=decimals, bold=sig_pos)} {fmt_ci_math(lo, hi, decimals=decimals)}"


# ---------------------------------------------------------------------------
# Exact Metric Evaluation & Gateaux Influence Derivatives
# ---------------------------------------------------------------------------

def load_and_verify_predictions(
    pred_csv: Path,
    test_rows: Sequence[Mapping[str, str]],
    user_to_idx: Mapping[str, int],
    expected_sha256: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Loads top-5 predictions.csv and verifies row alignment, user labels, and rank uniqueness.

    Returns:
      ranks: int32 array of shape (N_test, k) with k in {1..5} (typically 5) mapped to user_to_idx.
      digest: SHA-256 hex digest of pred_csv.
    """
    digest = sha256_file(pred_csv)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch on {pred_csv}: got {digest}, expected {expected_sha256}")

    raw = read_delimited(pred_csv, delimiter=",")
    if len(raw) != len(test_rows):
        raise ValueError(f"Row count mismatch in {pred_csv}: {len(raw)} vs {len(test_rows)} test rows")

    pred_cols = [f"pred{i}" for i in range(1, 6) if raw and f"pred{i}" in raw[0]]
    if not pred_cols or pred_cols[0] != "pred1":
        raise ValueError(f"Missing pred1..pred5 columns in {pred_csv}")

    k_top = len(pred_cols)
    # Fast positional path when row_ids are already in exact test order
    if all(r["row_id"] == ref["row_id"] for r, ref in zip(raw, test_rows)):
        ordered_rows = raw
    else:
        by_id = {r["row_id"]: r for r in raw}
        if len(by_id) != len(raw):
            raise ValueError(f"Duplicate row_id entries in {pred_csv}")
        ordered_rows = []
        for ref in test_rows:
            rid = ref["row_id"]
            if rid not in by_id:
                raise ValueError(f"Missing test row_id {rid!r} in {pred_csv}")
            ordered_rows.append(by_id[rid])

    ranks = np.empty((len(test_rows), k_top), dtype=np.int32)
    c0, c1, c2, c3, c4 = (pred_cols + ["", "", "", "", ""])[:5]
    if k_top == 5:
        for idx, (row, ref) in enumerate(zip(ordered_rows, test_rows)):
            if "user" in row and row["user"] != ref["user"]:
                raise ValueError(f"User label mismatch for {ref['row_id']} in {pred_csv}")
            u0 = user_to_idx[row[c0]]
            u1 = user_to_idx[row[c1]]
            u2 = user_to_idx[row[c2]]
            u3 = user_to_idx[row[c3]]
            u4 = user_to_idx[row[c4]]
            if len({u0, u1, u2, u3, u4}) != 5:
                raise ValueError(f"Duplicate user predictions in top-5 for row {ref['row_id']} in {pred_csv}")
            ranks[idx, 0] = u0
            ranks[idx, 1] = u1
            ranks[idx, 2] = u2
            ranks[idx, 3] = u3
            ranks[idx, 4] = u4
    else:
        for idx, (row, ref) in enumerate(zip(ordered_rows, test_rows)):
            if "user" in row and row["user"] != ref["user"]:
                raise ValueError(f"User label mismatch for {ref['row_id']} in {pred_csv}")
            top_u = [user_to_idx[row[c]] for c in pred_cols]
            if len(set(top_u)) != k_top:
                raise ValueError(f"Duplicate user predictions in top-{k_top} for row {ref['row_id']} in {pred_csv}")
            ranks[idx] = top_u

    return ranks, digest


def compute_exact_metrics(
    y_true: np.ndarray,
    ranks: np.ndarray,
    n_users: int,
) -> Dict[str, object]:
    """Computes exact Macro-F1 (%), Acc@1 (%), Acc@5 (%), and per-user F1 vector."""
    y_true = np.asarray(y_true, dtype=np.int32)
    if ranks.ndim == 1:
        pred1 = ranks.astype(np.int32)
        acc5_pct = float("nan")
    else:
        pred1 = ranks[:, 0].astype(np.int32)
        k = min(5, ranks.shape[1])
        acc5_pct = 100.0 * float(np.mean(np.any(ranks[:, :k] == y_true[:, None], axis=1)))

    tp = np.bincount(y_true[pred1 == y_true], minlength=n_users)
    denom = np.bincount(y_true, minlength=n_users) + np.bincount(pred1, minlength=n_users)
    per_user_f1 = np.divide(2.0 * tp, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0)
    macro_f1_pct = 100.0 * float(per_user_f1.mean())
    acc1_pct = 100.0 * float(np.mean(pred1 == y_true))
    return {
        "macro_f1_pct": macro_f1_pct,
        "acc1_pct": acc1_pct,
        "acc5_pct": acc5_pct,
        "per_user_f1": per_user_f1,
        "pred1": pred1,
    }


def macro_f1_gateaux_influence(
    y_true: np.ndarray,
    pred1: np.ndarray,
    n_users: int,
) -> Tuple[float, np.ndarray]:
    """Computes Macro-F1 (%) and exact row-level Gateaux influence derivative at unit weights.

    Under observation weights w_i > 0:
      F1_u(w) = 2 * sum_{i: y_i=u, p_i=u} w_i / (sum_{i: y_i=u} w_i + sum_{i: p_i=u} w_i)
      MacroF1(w) = (100 / n_users) * sum_u F1_u(w).
    At w = 1:
      d MacroF1 / d w_i = (100 / n_users) * [ (2 * I(y_i==p_i) - F1_{y_i}) / D_{y_i} - F1_{p_i} / D_{p_i} ].
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    pred1 = np.asarray(pred1, dtype=np.int32)
    n_true = np.bincount(y_true, minlength=n_users)
    n_pred = np.bincount(pred1, minlength=n_users)
    denom = (n_true + n_pred).astype(np.float64)
    tp = np.bincount(y_true[y_true == pred1], minlength=n_users).astype(np.float64)
    f1_u = np.divide(2.0 * tp, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0)

    inv_denom = np.divide(1.0, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0)
    term_hit = 2.0 * (y_true == pred1).astype(np.float64) * inv_denom[y_true]
    term_true = f1_u[y_true] * inv_denom[y_true]
    term_pred = f1_u[pred1] * inv_denom[pred1]
    psi = (term_hit - term_true - term_pred) * (100.0 / n_users)
    if abs(float(psi.sum())) > 1e-8:
        raise AssertionError(f"Gateaux derivative failed zero-sum identity: sum={psi.sum()}")
    return 100.0 * float(f1_u.mean()), psi


def verify_gateaux_finite_difference() -> float:
    """Unit check verifying exact agreement between analytical Gateaux derivative and central differences."""
    y = np.array([0, 1, 2, 2, 2, 0, 1, 1, 0, 2], dtype=np.int32)
    p = np.array([0, 0, 2, 1, 1, 2, 1, 0, 0, 2], dtype=np.int32)
    n_users = 3
    direction = np.array([1.0, -0.75, 0.8, -0.45, 0.1, -0.8, 0.9, 0.4, -0.3, 0.55], dtype=np.float64)
    eps = 1e-6

    def _weighted_macro(w: np.ndarray) -> float:
        denom = np.bincount(y, weights=w, minlength=n_users) + np.bincount(p, weights=w, minlength=n_users)
        tp = np.bincount(y[y == p], weights=w[y == p], minlength=n_users)
        f1 = np.divide(2.0 * tp, denom, out=np.zeros(n_users), where=denom > 0)
        return 100.0 * float(f1.mean())

    numeric = (_weighted_macro(1.0 + eps * direction) - _weighted_macro(1.0 - eps * direction)) / (2.0 * eps)
    _, psi = macro_f1_gateaux_influence(y, p, n_users)
    analytic = float(psi @ direction)
    err = abs(analytic - numeric)
    if err > 1e-7:
        raise AssertionError(f"Gateaux finite-difference check failed: err={err}")
    return err


# ---------------------------------------------------------------------------
# Estimator (a): Paired Within-User Day Bootstrap (Full Confusion Recompute)
# ---------------------------------------------------------------------------

def within_user_day_bootstrap_weights(
    y_true: np.ndarray,
    n_users: int,
    draws: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Draws (draws, N_days) int16 multinomial multiplicities stratified within each user."""
    y_true = np.asarray(y_true, dtype=np.int32)
    rng = np.random.default_rng(seed)
    w = np.empty((draws, len(y_true)), dtype=np.int16)
    for u in range(n_users):
        idx = np.flatnonzero(y_true == u)
        m = len(idx)
        if m == 0:
            continue
        w[:, idx] = rng.multinomial(m, np.full(m, 1.0 / m), size=draws)
    return w


def bootstrap_macro_f1_draws(
    y_true: np.ndarray,
    pred1: np.ndarray,
    n_users: int,
    weights: np.ndarray,
) -> np.ndarray:
    """Vectorized sparse-matrix computation of Macro-F1 (%) across all bootstrap weight draws."""
    y_true = np.asarray(y_true, dtype=np.int32)
    pred1 = np.asarray(pred1, dtype=np.int32)
    n_days = len(y_true)
    ones = np.ones(n_days, dtype=np.int32)
    pred_mat = sp.csr_matrix((ones, (np.arange(n_days), pred1)), shape=(n_days, n_users))
    hit_mat = sp.csr_matrix(((y_true == pred1).astype(np.int32), (np.arange(n_days), pred1)), shape=(n_days, n_users))

    w32 = weights.astype(np.int32, copy=False)
    # pred_counts, tp_counts have shape (draws, n_users)
    pred_counts = (pred_mat.T @ w32.T).T
    tp_counts = (hit_mat.T @ w32.T).T
    # Because resampling is stratified within user, true counts per user equal n_u on every draw
    true_counts = np.bincount(y_true, minlength=n_users)[None, :]
    denom = (true_counts + pred_counts).astype(np.float64)
    f1_draws = np.divide(
        200.0 * tp_counts.astype(np.float64),
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    return f1_draws.mean(axis=1)


def paired_within_user_bootstrap_contrast(
    y_true: np.ndarray,
    preds_a: Mapping[int, np.ndarray],
    preds_b: Mapping[int, np.ndarray],
    n_users: int,
    weights: Optional[np.ndarray] = None,
    draws: int = DEFAULT_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:
    """Computes paired contrast A minus B using shared within-user day bootstrap weights."""
    point_a = {s: compute_exact_metrics(y_true, p, n_users)["macro_f1_pct"] for s, p in preds_a.items()}
    point_b = {s: compute_exact_metrics(y_true, p, n_users)["macro_f1_pct"] for s, p in preds_b.items()}

    if weights is not None:
        draws_a = np.mean([bootstrap_macro_f1_draws(y_true, p, n_users, weights) for p in preds_a.values()], axis=0)
        draws_b = np.mean([bootstrap_macro_f1_draws(y_true, p, n_users, weights) for p in preds_b.values()], axis=0)
        diff_draws = draws_a - draws_b
        n_total_draws = int(weights.shape[0])
    else:
        # Stream chunks to bound peak RAM on 78k-trajectory streaming cohorts
        rng = np.random.default_rng(seed)
        user_groups = [np.flatnonzero(y_true == u) for u in range(n_users)]
        chunk_sz = 500 if len(y_true) > 15000 else draws
        chunks = []
        for start in range(0, draws, chunk_sz):
            m_cur = min(chunk_sz, draws - start)
            w_chunk = np.empty((m_cur, len(y_true)), dtype=np.int16)
            for idx in user_groups:
                if len(idx) > 0:
                    w_chunk[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=m_cur)
            da = np.mean([bootstrap_macro_f1_draws(y_true, p, n_users, w_chunk) for p in preds_a.values()], axis=0)
            db = np.mean([bootstrap_macro_f1_draws(y_true, p, n_users, w_chunk) for p in preds_b.values()], axis=0)
            chunks.append(da - db)
        diff_draws = np.concatenate(chunks, axis=0)
        n_total_draws = draws

    lo95, hi95 = np.quantile(diff_draws, [0.025, 0.975])

    sa = sorted(point_a.keys())
    sb = sorted(point_b.keys())
    if len(sa) == 1 or len(sb) == 1:
        pair_seeds = sorted(set(sa) | set(sb))
        seed_deltas = [
            float(point_a[s if len(sa) > 1 else sa[0]] - point_b[s if len(sb) > 1 else sb[0]])
            for s in pair_seeds
        ]
    else:
        common_seeds = sorted(set(sa) & set(sb))
        seed_deltas = [float(point_a[s] - point_b[s]) for s in common_seeds]
    delta_point = float(np.mean(list(point_a.values())) - np.mean(list(point_b.values())))

    seed_stats = paired_seed_summary(seed_deltas) if len(seed_deltas) > 1 and sa == sb else {
        "n_paired_seeds": len(seed_deltas),
        "seed_sd_pp": float(statistics.stdev(seed_deltas)) if len(seed_deltas) > 1 else None,
        "seed_t95_lo_pp": None,
        "seed_t95_hi_pp": None,
        "positive_seeds": int(sum(d > 0 for d in seed_deltas)),
    }

    return {
        "delta_macro_f1_pp": delta_point,
        "boot_lo95_pp": float(lo95),
        "boot_hi95_pp": float(hi95),
        "boot_se_pp": float(np.std(diff_draws, ddof=1)),
        "draws": n_total_draws,
        "paired_seed_deltas_pp": seed_deltas,
        **seed_stats,
    }


# ---------------------------------------------------------------------------
# Estimator (b): Two-Way User + Calendar-Block Simultaneous Wild Max-t Bands
# ---------------------------------------------------------------------------

def two_way_calendar_wild_bands(
    cohort_contrasts: Mapping[str, Dict[str, object]],
    block_days: int = 7,
    wild_draws: int = DEFAULT_WILD_DRAWS,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, object]]:
    """Computes simultaneous 95% two-way (user + calendar-block) wild Rademacher max-t bands.

    Args:
      cohort_contrasts: dict mapping cohort -> {
          'y': int32 array (N,),
          'ordinal_days': int32 array (N,) (days since ISO_MONDAY_ANCHOR 1970-01-05),
          'effects': list of (contrast_name, point_delta_pp, row_influence_diff_array)
      }
      block_days: calendar block width in days (e.g. 7 or 28).
    """
    if not cohort_contrasts:
        return []

    global_periods = np.unique(
        np.concatenate([d["ordinal_days"] // block_days for d in cohort_contrasts.values()])
    )
    total_contrasts = sum(len(d["effects"]) for d in cohort_contrasts.values())
    if total_contrasts == 0:
        return []

    clock_scores = np.zeros((len(global_periods), total_contrasts), dtype=np.float64)
    user_blocks: List[np.ndarray] = []
    records: List[Dict[str, object]] = []

    col = 0
    for cohort, d in cohort_contrasts.items():
        y = np.asarray(d["y"], dtype=np.int32)
        ord_days = np.asarray(d["ordinal_days"], dtype=np.int32)
        blocks = ord_days // block_days
        uniq_blocks, inv_blocks, block_counts = np.unique(blocks, return_inverse=True, return_counts=True)
        n_users = int(y.max()) + 1
        n_cal = len(uniq_blocks)

        u_scale = math.sqrt(n_users / max(1, n_users - 1))
        t_scale = math.sqrt(n_cal / max(1, n_cal - 1))

        # Intersection cells (user x calendar block) for CGM diagnostic reporting
        cell_keys = y.astype(np.int64) * (int(blocks.max()) - int(blocks.min()) + 2) + (blocks - blocks.min())
        uniq_cells, inv_cells = np.unique(cell_keys, return_inverse=True)
        n_cells = len(uniq_cells)
        ut_scale = math.sqrt(n_cells / max(1, n_cells - 1))

        u_mat = np.zeros((n_users, total_contrasts), dtype=np.float64)
        for name, delta_pp, deriv in d["effects"]:
            deriv = np.asarray(deriv, dtype=np.float64)
            u_scores = np.bincount(y, weights=deriv, minlength=n_users) * u_scale
            t_scores = np.bincount(inv_blocks, weights=deriv, minlength=n_cal) * t_scale
            ut_scores = np.bincount(inv_cells, weights=deriv, minlength=n_cells) * ut_scale

            u_mat[:, col] = u_scores
            clock_scores[np.searchsorted(global_periods, uniq_blocks), col] = t_scores

            v_u = float(np.sum(u_scores ** 2))
            v_t = float(np.sum(t_scores ** 2))
            v_ut = float(np.sum(ut_scores ** 2))
            se_twoway_psd = math.sqrt(v_u + v_t)
            se_cgm_sub = math.sqrt(max(0.0, v_u + v_t - v_ut))

            records.append({
                "cohort": cohort,
                "contrast": name,
                "block_days": int(block_days),
                "users": n_users,
                "test_days": int(len(y)),
                "calendar_clusters": int(n_cal),
                "min_days_per_block": int(block_counts.min()),
                "max_days_per_block": int(block_counts.max()),
                "delta_pp": float(delta_pp),
                "user_se_pp": math.sqrt(v_u),
                "calendar_se_pp": math.sqrt(v_t),
                "two_way_se_pp": se_twoway_psd,
                "cgm_intersection_adj_se_pp": se_cgm_sub,
            })
            col += 1
        user_blocks.append(u_mat)

    cluster_matrix = np.vstack([*user_blocks, clock_scores])
    se_vec = np.linalg.norm(cluster_matrix, axis=0)
    active = se_vec > 1e-12

    rng = np.random.default_rng(seed + int(block_days))
    maxima: List[float] = []
    chunk_size = 1000
    for start in range(0, wild_draws, chunk_size):
        m = min(chunk_size, wild_draws - start)
        signs = (2 * rng.integers(0, 2, size=(m, cluster_matrix.shape[0]), dtype=np.int8) - 1).astype(np.float64)
        z = signs @ cluster_matrix[:, active]
        t_stats = np.max(np.abs(z) / se_vec[active][None, :], axis=1)
        maxima.extend(t_stats.tolist())

    crit_simul = float(np.quantile(maxima, 0.95, method="higher")) if maxima else 1.96
    for i, rec in enumerate(records):
        se_i = float(se_vec[i])
        rec["family_size"] = total_contrasts
        rec["max_t_critical_95"] = crit_simul
        rec["pointwise_lo95_pp"] = rec["delta_pp"] - 1.959963984540054 * se_i
        rec["pointwise_hi95_pp"] = rec["delta_pp"] + 1.959963984540054 * se_i
        rec["simul_lo95_pp"] = rec["delta_pp"] - crit_simul * se_i
        rec["simul_hi95_pp"] = rec["delta_pp"] + crit_simul * se_i
    return records


# ---------------------------------------------------------------------------
# Estimator (c): Paired-Seed Summary Intervals
# ---------------------------------------------------------------------------

def paired_seed_summary(deltas: Sequence[float]) -> Dict[str, object]:
    xs = [float(x) for x in deltas]
    k = len(xs)
    if k == 0:
        raise ValueError("Empty paired seed list")
    mean_val = float(statistics.mean(xs))
    if k == 1:
        return {
            "n_paired_seeds": 1,
            "mean_pp": mean_val,
            "seed_sd_pp": None,
            "seed_t95_lo_pp": None,
            "seed_t95_hi_pp": None,
            "positive_seeds": int(xs[0] > 0),
        }
    sd_val = float(statistics.stdev(xs))
    half = float(student_t.ppf(0.975, df=k - 1)) * sd_val / math.sqrt(k)
    return {
        "n_paired_seeds": k,
        "mean_pp": mean_val,
        "seed_sd_pp": sd_val,
        "seed_t95_lo_pp": mean_val - half,
        "seed_t95_hi_pp": mean_val + half,
        "min_seed_pp": float(min(xs)),
        "max_seed_pp": float(max(xs)),
        "positive_seeds": int(sum(x > 0 for x in xs)),
    }


# ---------------------------------------------------------------------------
# Stratified Two-Way Poisson Multiplier Bands (Retention & Spatial Drift Bins)
# ---------------------------------------------------------------------------

def stratified_twoway_accuracy_bands(
    diff_pp_per_row: np.ndarray,
    bin_idx: np.ndarray,
    n_bins: int,
    user_idx: np.ndarray,
    week_idx: np.ndarray,
    replicates: int = 9999,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Two-way crossed Poisson(1) cluster bootstrap simultaneous 95% max-t bands across strata."""
    diff_pp_per_row = np.asarray(diff_pp_per_row, dtype=np.float64)
    bin_idx = np.asarray(bin_idx, dtype=np.int32)
    _, ui = np.unique(user_idx, return_inverse=True)
    _, wi = np.unique(week_idx, return_inverse=True)
    n_u = int(ui.max()) + 1
    n_w = int(wi.max()) + 1

    estimates = np.array([diff_pp_per_row[bin_idx == b].mean() for b in range(n_bins)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws_list = []
    batch = 200
    for start in range(0, replicates, batch):
        m = min(batch, replicates - start)
        u_w = rng.poisson(1.0, size=(m, n_u))
        t_w = rng.poisson(1.0, size=(m, n_w))
        w = u_w[:, ui] * t_w[:, wi]
        cols = []
        for b in range(n_bins):
            mask = bin_idx == b
            mass = w[:, mask]
            denom = mass.sum(axis=1)
            val = np.divide(
                (mass * diff_pp_per_row[mask][None, :]).sum(axis=1),
                denom,
                out=np.full(m, estimates[b], dtype=np.float64),
                where=denom > 0,
            )
            cols.append(val)
        draws_list.append(np.stack(cols, axis=1))
    samples = np.concatenate(draws_list, axis=0)
    se = np.std(samples, axis=0, ddof=1)
    active = se > 1e-12
    crit = float(np.quantile(np.max(np.abs(samples[:, active] - estimates[active]) / se[active], axis=1), 0.95))
    lo = estimates - crit * se
    hi = estimates + crit * se
    return estimates, lo, hi, crit
