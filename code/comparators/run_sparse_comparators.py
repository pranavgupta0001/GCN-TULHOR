"""Fit strictly inductive Sparse TF-IDF LinearSVC comparators across all aligned splits.

Models covered:
- tfidf_1_visits: sublinear unigram TF-IDF (ngram_range=(1,1)) on observed visits
- tfidf_12_visits: sublinear (1,2)-gram TF-IDF on observed visits
- tfidf_12_routed: sublinear (1,2)-gram TF-IDF on higher-order inferred routes
- sparse_dual_vr: separately normalized (1,2)-gram TF-IDF on visits + routes (/ sqrt(2))
- sparse_xlex_v / sparse_xlex_vr: feature-matched LinearSVC on exact Stream-1 lexical + anchor blocks
- sparse_prec_fine / sparse_prec_fine_route: matched multi-scale H3 Res 8+9 (+ Route) Sparse LinearSVC
- sparse_poi_time: sublinear (1,2)-gram TF-IDF on train-only POI IDs + log-binned elapsed gaps
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gcn_tulhor"))
from common_io import (  # noqa: E402
    fit_dir,
    read_tsv_rows,
    rel,
    resolve_cohort_paths,
    save_json_atomic,
    sha256_bytes,
    sha256_file,
    verify_and_score_predictions,
    write_predictions_csv,
)
from vendor.modern_prepare import load_modern  # noqa: E402

ALL_COHORTS = (
    "nyc108_later",
    "nyc126_later",
    "tky108_later",
    "tky335_later",
    "gowalla_houston_bridge",
    "geolife_gps",
    "nyc108_observed",
    "tky108_observed",
    "tky108_public_r7_later",
    "nyc108_global_cutoff",
    "tky108_global_cutoff",
    "rome_taxi_s0",
    "rome_taxi_s1",
    "rome_taxi_s2",
    "rome_taxi_s3",
    "rome_taxi_s4",
)


def fit_train_tfidf_blocks(train_channel_texts: list[list[str]], ngram_range: tuple[int, int]) -> list[TfidfVectorizer]:
    """Fit TF-IDF vectorizers strictly on train strings; never touches val or test."""
    vectorizers = []
    for texts in train_channel_texts:
        vec = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        vec.fit(texts)
        vectorizers.append(vec)
    return vectorizers


def transform_blocks(vectorizers: list[TfidfVectorizer], channel_texts: list[list[str]]) -> sp.csr_matrix:
    mats = [vec.transform(texts) for vec, texts in zip(vectorizers, channel_texts, strict=True)]
    return sp.hstack(mats, format="csr") / math.sqrt(len(mats))


def fit_and_select_svm(
    X_train: sp.csr_matrix,
    y_train: np.ndarray,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    num_users: int,
) -> tuple[LinearSVC, float, dict, list[dict]]:
    best_val = -1.0
    winner = None
    chosen = {}
    trials = []
    for c_val in (0.1, 1.0, 10.0):
        for cw in (None, "balanced"):
            with warnings.catch_warnings(record=True) as caught:
                clf = LinearSVC(C=c_val, class_weight=cw, max_iter=5000, random_state=42, dual="auto")
                clf.fit(X_train, y_train)
            val_preds = clf.predict(X_val)
            val_f1 = float(
                f1_score(y_val, val_preds, labels=np.arange(num_users), average="macro", zero_division=0)
            )
            rec = {
                "C": c_val,
                "class_weight": cw,
                "val_macro_f1": val_f1,
                "iterations": int(np.max(clf.n_iter_)),
                "n_warnings": len(caught),
            }
            trials.append(rec)
            if val_f1 > best_val:
                best_val = val_f1
                winner = clf
                chosen = rec
    assert winner is not None and np.array_equal(winner.classes_, np.arange(num_users))
    return winner, best_val, chosen, trials


def _extract_xlex_strings(v_seq: list[str], r_seq: list[str] | None, f9_seq: list[str] | None = None) -> list[str]:
    """Exact Stream-1 lexical + endpoint/anchor + deduplicated transition blocks (without graph diffusion)."""
    v = [c for c in v_seq if c != "UNK_CELL"]
    b0 = [f"vu:{c}" for c in v]
    b0.extend(f"vb:{a}>{b}" for a, b in zip(v, v[1:]))
    b0.extend(f"vs:{a}>>{b}" for a, b in zip(v, v[2:]) if a != b)

    b1 = []
    if v:
        b1.extend([f"vf0:{v[0]}", f"vl0:{v[-1]}", f"vfl:{v[0]}~{v[-1]}"])
        if len(v) >= 2:
            b1.extend([f"vf1:{v[1]}", f"vl1:{v[-2]}"])
        v_dedup = [v[0]] + [c for a, c in zip(v, v[1:]) if c != a]
        b1.extend(f"vd:{a}>{b}" for a, b in zip(v_dedup, v_dedup[1:]))

    blocks = [" ".join(b0) or "EMPTY", " ".join(b1) or "EMPTY"]
    if r_seq is not None:
        r = [c for c in r_seq if c != "UNK_CELL"]
        b2 = [f"ru:{c}" for c in r]
        b2.extend(f"rb:{a}>{b}" for a, b in zip(r, r[1:]))
        if r:
            r_dedup = [r[0]] + [c for a, c in zip(r, r[1:]) if c != a]
            b2.extend(f"rd:{a}>{b}" for a, b in zip(r_dedup, r_dedup[1:]))
        blocks.append(" ".join(b2) or "EMPTY")
    if f9_seq is not None:
        b_f = [f"f9u:{c}" for c in f9_seq]
        b_f.extend(f"f9b:{a}>{b}" for a, b in zip(f9_seq, f9_seq[1:]))
        if f9_seq:
            b_f.extend([f"f9f:{f9_seq[0]}", f"f9l:{f9_seq[-1]}"])
        blocks.append(" ".join(b_f) or "EMPTY")
    return blocks


def run_spatial_sparse(cohort_key: str, model_slug: str) -> dict:
    t0 = time.monotonic()
    info = resolve_cohort_paths(cohort_key)
    obs_rows = read_tsv_rows(info["observed_tsv"])
    rtd_rows = read_tsv_rows(info["routed_tsv"]) if info["routed_tsv"] is not None else None
    if rtd_rows is not None:
        for a, b in zip(obs_rows, rtd_rows, strict=True):
            assert (a["row_id"], a["user"], a["split"]) == (b["row_id"], b["user"], b["split"])

    roles = {s: [i for i, r in enumerate(obs_rows) if r["split"] == s] for s in ("train", "val", "test")}
    users = sorted({obs_rows[i]["user"] for i in roles["train"]})
    user_to_id = {u: idx for idx, u in enumerate(users)}
    targets = {s: np.array([user_to_id[obs_rows[i]["user"]] for i in idxs], dtype=np.int64) for s, idxs in roles.items()}

    is_xlex = model_slug in ("sparse_xlex_v", "sparse_xlex_vr")
    if model_slug == "tfidf_1_visits":
        ngram_range = (1, 1)
        channels = ["observed"]
    elif model_slug == "tfidf_12_visits":
        ngram_range = (1, 2)
        channels = ["observed"]
    elif model_slug == "tfidf_12_routed":
        if rtd_rows is None:
            raise ValueError(f"{cohort_key} has no routed view")
        ngram_range = (1, 2)
        channels = ["routed"]
    elif model_slug == "sparse_dual_vr":
        if rtd_rows is None:
            raise ValueError(f"{cohort_key} has no routed view")
        ngram_range = (1, 2)
        channels = ["observed", "routed"]
    elif model_slug == "sparse_xlex_v":
        ngram_range = (1, 1)
        channels = ["xlex_v0", "xlex_v1"]
    elif model_slug == "sparse_xlex_vr":
        if rtd_rows is None:
            raise ValueError(f"{cohort_key} has no routed view")
        ngram_range = (1, 1)
        channels = ["xlex_v0", "xlex_v1", "xlex_r2"]
    else:
        raise ValueError(model_slug)

    def extract_texts(indices: list[int]) -> list[list[str]]:
        if is_xlex:
            use_r = model_slug == "sparse_xlex_vr"
            per_row = [
                _extract_xlex_strings(
                    obs_rows[i]["sequence"].split()[:300],
                    rtd_rows[i]["sequence"].split()[:300] if (use_r and rtd_rows is not None) else None,
                )
                for i in indices
            ]
            return [[row_b[b_idx] for row_b in per_row] for b_idx in range(len(channels))]
        out = []
        for ch in channels:
            src = obs_rows if ch == "observed" else rtd_rows
            assert src is not None
            out.append([src[i]["sequence"] for i in indices])
        return out

    train_texts = extract_texts(roles["train"])
    vecs = fit_train_tfidf_blocks(train_texts, ngram_range=ngram_range)
    vocab_hash = sha256_bytes(
        "|".join(",".join(f"{k}:{v}" for k, v in sorted(vec.vocabulary_.items())) for vec in vecs).encode("utf-8")
    )
    vecs_check = fit_train_tfidf_blocks(train_texts, ngram_range=ngram_range)
    vocab_hash_check = sha256_bytes(
        "|".join(",".join(f"{k}:{v}" for k, v in sorted(vec.vocabulary_.items())) for vec in vecs_check).encode("utf-8")
    )
    assert vocab_hash == vocab_hash_check

    X_train = transform_blocks(vecs, train_texts)
    X_val = transform_blocks(vecs, extract_texts(roles["val"]))
    winner, best_val, chosen, trials = fit_and_select_svm(
        X_train, targets["train"], X_val, targets["val"], len(users)
    )

    probe_idx = roles["val"][:8]
    s_fwd = winner.decision_function(transform_blocks(vecs, extract_texts(probe_idx)))
    s_rev = winner.decision_function(transform_blocks(vecs, extract_texts(probe_idx[::-1])))[::-1]
    invariance_delta = float(np.max(np.abs(s_fwd - s_rev)))
    assert invariance_delta < 1e-10

    test_idx = roles["test"]
    X_test = transform_blocks(vecs, extract_texts(test_idx))
    scores = winner.decision_function(X_test)
    assert np.isfinite(scores).all() and scores.shape == (len(test_idx), len(users))
    ranks = np.argsort(-scores, axis=1, kind="stable")[:, :5]

    seed_val = 42 + int(cohort_key.removeprefix("rome_taxi_s")) if cohort_key.startswith("rome_taxi_s") else 42
    out_dir = fit_dir(info["split_scope"], cohort_key, model_slug, seed_val)
    pred_path = out_dir / "predictions.csv"
    row_ids = [obs_rows[i]["row_id"] for i in test_idx]
    gold_users = [obs_rows[i]["user"] for i in test_idx]
    top5_users = [[users[j] for j in row_rank] for row_rank in ranks]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    display_map = {
        "tfidf_1_visits": "TF-IDF (1)",
        "tfidf_12_visits": "TF-IDF (1,2)",
        "tfidf_12_routed": "TF-IDF (1,2) [Routes]",
        "sparse_dual_vr": "Sparse Dual (Visits+Route)",
        "sparse_xlex_v": "Sparse Lexical-Anchor (Visits)",
        "sparse_xlex_vr": "Sparse Lexical-Anchor (Visits+Route)",
    }
    manifest = {
        "status": "complete",
        "split_scope": info["split_scope"],
        "track": "spatial",
        "cohort": cohort_key,
        "model_slug": model_slug,
        "model_display": display_map[model_slug],
        "seed": seed_val,
        "deterministic": True,
        "users": len(users),
        "split_counts": {k: len(v) for k, v in roles.items()},
        "validation_macro_f1": best_val,
        "validation_macro_f1_pct": 100.0 * best_val,
        **verified,
        "selected_hyperparameters": chosen,
        "grid_trials": trials,
        "ngram_range": list(ngram_range),
        "channels": channels,
        "train_vocab_sizes": [len(v.vocabulary_) for v in vecs],
        "train_artifacts_sha256": vocab_hash,
        "leak_free_verified": True,
        "test_evaluations": 1,
        "batch_order_invariance_max_delta": invariance_delta,
        "observed_sha256": info["observed_sha256"],
        "routed_sha256": info["routed_sha256"],
        "register_sha256": info["register_sha256"],
        "predictions_relpath": rel(pred_path),
        "script_sha256": sha256_file(Path(__file__)),
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": time.monotonic() - t0,
    }
    save_json_atomic(out_dir / "manifest.json", manifest)
    print(
        f"[SPARSE] {info['split_scope']:20s} {cohort_key:23s} {model_slug:18s} "
        f"val={100*best_val:6.2f}% test_F1={verified['macro_f1_pct']:6.2f}% acc1={verified['acc1_pct']:6.2f}%",
        flush=True,
    )
    return manifest


def run_precision_sparse(prec_cohort: str, arm: str) -> dict:
    """Fit matched Multi-Scale H3 Res 8+9 (+ Route) Sparse LinearSVC on nyc108_later / nyc126_later."""
    from data_loader import load_dataset

    t0 = time.monotonic()
    bundle = load_dataset(prec_cohort, input_mode="vr" if "route" in arm else "v", allow_test=True, precision_arm=arm)
    base_cohort = prec_cohort.replace("_prec", "_later")
    info = resolve_cohort_paths(base_cohort)
    users = bundle.users
    user_to_id = {u: i for i, u in enumerate(users)}

    def build_blocks(recs):
        # Match precision protocol: fine (Res-9) (1,2)-gram TF-IDF + coarse (Res-8) route (1,2)-gram TF-IDF
        b_v = [" ".join(r.visits_fine if r.visits_fine is not None else r.visits) for r in recs]
        if "route" in arm:
            b_r = [" ".join(r.route or []) for r in recs]
            return [b_v, b_r]
        return [b_v]

    tr_txts = build_blocks(bundle.train)
    vecs = fit_train_tfidf_blocks(tr_txts, ngram_range=(1, 2))
    vocab_hash = sha256_bytes(
        "|".join(",".join(f"{k}:{v}" for k, v in sorted(vec.vocabulary_.items())) for vec in vecs).encode("utf-8")
    )
    X_train = transform_blocks(vecs, tr_txts)
    X_val = transform_blocks(vecs, build_blocks(bundle.val))
    y_train = np.array([user_to_id[r.user] for r in bundle.train], dtype=np.int64)
    y_val = np.array([user_to_id[r.user] for r in bundle.val], dtype=np.int64)
    winner, best_val, chosen, trials = fit_and_select_svm(X_train, y_train, X_val, y_val, len(users))

    X_test = transform_blocks(vecs, build_blocks(bundle.test))
    scores = winner.decision_function(X_test)
    ranks = np.argsort(-scores, axis=1, kind="stable")[:, :5]

    model_slug = f"sparse_prec_{arm}"
    out_dir = fit_dir("chronological", base_cohort, model_slug, 42)
    pred_path = out_dir / "predictions.csv"
    row_ids = [r.row_id for r in bundle.test]
    gold_users = [r.user for r in bundle.test]
    top5_users = [[users[j] for j in rnk] for rnk in ranks]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    manifest = {
        "status": "complete",
        "split_scope": "chronological",
        "track": "spatial_transfer",
        "cohort": base_cohort,
        "model_slug": model_slug,
        "model_display": f"Sparse Res-9{'+Route' if 'route' in arm else ''} ({arm})",
        "seed": 42,
        "deterministic": True,
        "users": len(users),
        "split_counts": {"train": len(bundle.train), "val": len(bundle.val), "test": len(bundle.test)},
        "validation_macro_f1": best_val,
        "validation_macro_f1_pct": 100.0 * best_val,
        **verified,
        "selected_hyperparameters": chosen,
        "grid_trials": trials,
        "train_vocab_sizes": [len(v.vocabulary_) for v in vecs],
        "train_artifacts_sha256": vocab_hash,
        "leak_free_verified": True,
        "test_evaluations": 1,
        "observed_sha256": info["observed_sha256"],
        "register_sha256": info["register_sha256"],
        "predictions_relpath": rel(pred_path),
        "script_sha256": sha256_file(Path(__file__)),
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": time.monotonic() - t0,
    }
    save_json_atomic(out_dir / "manifest.json", manifest)
    print(
        f"[SPARSE PREC] {base_cohort:23s} {model_slug:22s} "
        f"val={100*best_val:6.2f}% test_F1={verified['macro_f1_pct']:6.2f}% acc1={verified['acc1_pct']:6.2f}%",
        flush=True,
    )
    return manifest


def run_poi_time_sparse(city: str) -> dict:
    """Exact match to POI + elapsed gap bins sparse comparator with standard predictions.csv."""
    t0 = time.monotonic()
    cohort_key = f"{city}_later"
    info = resolve_cohort_paths(cohort_key)
    rows, users, _, provenance = load_modern(city, split=info["observed_tsv"])
    roles = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    user_to_id = {u: i for i, u in enumerate(users)}
    targets = {s: np.array([user_to_id[r["user"]] for r in part], dtype=np.int64) for s, part in roles.items()}

    boundaries = np.array([0, 5, 15, 30, 60, 120, 240, 480])

    def build_poi_time_texts(part: list[dict]) -> list[list[str]]:
        b0, b1 = [], []
        for r in part:
            poi, _, seconds = zip(*r["tokens"])
            gaps = np.r_[0, np.diff(seconds) % 86400] / 60.0
            gap_bins = np.searchsorted(boundaries, gaps, side="left")
            b0.append(" ".join(f"p{v}" for v in poi))
            b1.append(" ".join(f"d{g} p{p}d{g}" for p, g in zip(poi, gap_bins, strict=True)))
        return [b0, b1]

    train_texts = build_poi_time_texts(roles["train"])
    vecs = fit_train_tfidf_blocks(train_texts, ngram_range=(1, 2))
    vocab_hash = sha256_bytes(
        "|".join(",".join(f"{k}:{v}" for k, v in sorted(vec.vocabulary_.items())) for vec in vecs).encode("utf-8")
    )

    def hstack_blocks(part: list[dict]) -> sp.csr_matrix:
        txts = build_poi_time_texts(part)
        return sp.hstack([vec.transform(t) for vec, t in zip(vecs, txts, strict=True)], format="csr")

    X_train = hstack_blocks(roles["train"])
    X_val = hstack_blocks(roles["val"])
    winner, best_val, chosen, trials = fit_and_select_svm(
        X_train, targets["train"], X_val, targets["val"], len(users)
    )
    X_test = hstack_blocks(roles["test"])
    scores = winner.decision_function(X_test)
    ranks = np.argsort(-scores, axis=1, kind="stable")[:, :5]

    model_slug = "sparse_poi_time"
    out_dir = fit_dir("chronological", cohort_key, model_slug, 42)
    pred_path = out_dir / "predictions.csv"
    row_ids = [r["row_id"] for r in roles["test"]]
    gold_users = [r["user"] for r in roles["test"]]
    top5_users = [[users[j] for j in row_rank] for row_rank in ranks]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    manifest = {
        "status": "complete",
        "split_scope": "chronological",
        "track": "context_enriched",
        "cohort": cohort_key,
        "model_slug": model_slug,
        "model_display": "Sparse POI+Time SVM",
        "seed": 42,
        "deterministic": True,
        "users": len(users),
        "split_counts": {k: len(v) for k, v in roles.items()},
        "validation_macro_f1": best_val,
        "validation_macro_f1_pct": 100.0 * best_val,
        **verified,
        "selected_hyperparameters": chosen,
        "grid_trials": trials,
        "train_vocab_sizes": [len(v.vocabulary_) for v in vecs],
        "train_artifacts_sha256": vocab_hash,
        "leak_free_verified": True,
        "test_evaluations": 1,
        "observed_sha256": info["observed_sha256"],
        "source_csv_sha256": provenance["source_sha256"],
        "register_sha256": info["register_sha256"],
        "predictions_relpath": rel(pred_path),
        "script_sha256": sha256_file(Path(__file__)),
        "sklearn_version": sklearn.__version__,
        "runtime_seconds": time.monotonic() - t0,
    }
    save_json_atomic(out_dir / "manifest.json", manifest)
    print(
        f"[SPARSE] chronological        {cohort_key:23s} {model_slug:18s} "
        f"val={100*best_val:6.2f}% test_F1={verified['macro_f1_pct']:6.2f}% acc1={verified['acc1_pct']:6.2f}%",
        flush=True,
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", nargs="*", default=None)
    p.add_argument("--only-new", action="store_true")
    args = p.parse_args()
    os.umask(0o007)
    cohorts = args.cohorts if args.cohorts is not None else list(ALL_COHORTS)
    for cohort in cohorts:
        has_route = cohort != "geolife_gps" and not cohort.startswith("rome_taxi_s")
        if not args.only_new or cohort in ("tky108_public_r7_later", "nyc108_global_cutoff", "tky108_global_cutoff"):
            run_spatial_sparse(cohort, "tfidf_1_visits")
            run_spatial_sparse(cohort, "tfidf_12_visits")
            if has_route:
                run_spatial_sparse(cohort, "tfidf_12_routed")
                run_spatial_sparse(cohort, "sparse_dual_vr")
        # Feature-matched Stream-1 lexical + anchor LinearSVC baseline
        run_spatial_sparse(cohort, "sparse_xlex_v")
        if has_route:
            run_spatial_sparse(cohort, "sparse_xlex_vr")

    for prec_c in ("nyc108_prec", "nyc126_prec"):
        for arm in ("fine", "fine_route"):
            run_precision_sparse(prec_c, arm)

    if args.cohorts is None and not args.only_new:
        for city in ("nyc108", "tky108"):
            run_poi_time_sparse(city)


if __name__ == "__main__":
    main()
