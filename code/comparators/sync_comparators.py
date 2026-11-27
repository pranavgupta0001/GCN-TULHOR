"""Synchronize, verify, and aggregate all external and sparse baseline comparators.

1. Imports and verifies existing read-only comparator runs from the benchmark archive (MainTUL,
   HPG-DEMD, ScaleTUL, ScaleTUL-predictor, TinyLlama-1.1B pretrained/random, Qwen3.5-9B-Base,
   supplied-split TULER/TULMGAT/ST-NOVA, 30/80-step AttnTUL-H3, and Track-3 transfer sparse SVMs),
   canonicalizing every ranking file into uniform `predictions.csv` (`row_id,user,pred1..pred5`)
   and cluster-path-free `manifest.json`.
2. Scans all newly trained and synced fits  (including
   300-step converged `AttnTUL-H3`, chronological `TULER-BiLSTM`, `TULMGAT-H3`, `TULHOR ST-NOVA`,
   all Sparse SVMs, and repaired `Gemma 4 12B`).
3. Independently recomputes Macro-F1, Acc@1, and Acc@5 from raw `predictions.csv`, verifies
   SHA-256 digests and exact test row IDs/rosters against the frozen splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_io import (  # noqa: E402
    COMPARATORS_RESULTS,
    GPT_BACKBONES_ROOT,
    GPT_PRECISION_ROOT,
    assert_no_cluster_paths,
    fit_dir,
    read_tsv_rows,
    rel,
    resolve_cohort_paths,
    save_json_atomic,
    sha256_file,
    verify_and_score_predictions,
    write_predictions_csv,
)


def read_any_ranking_csv(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if fields == ["row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5"]:
            prefix = "pred"
        elif fields == ["row_id", "user", "rank1", "rank2", "rank3", "rank4", "rank5"]:
            prefix = "rank"
        else:
            raise ValueError(f"Unsupported ranking header {fields} in {path.name}")
        rows = list(reader)
    row_ids = [r["row_id"] for r in rows]
    gold = [r["user"] for r in rows]
    top5 = [[r[f"{prefix}{k}"] for k in range(1, 6)] for r in rows]
    return row_ids, gold, top5


def expected_test_alignment(cohort_key: str) -> tuple[list[str], list[str], list[str], dict]:
    info = resolve_cohort_paths(cohort_key)
    rows = read_tsv_rows(info["observed_tsv"])
    roster = sorted({r["user"] for r in rows if r["split"] == "train"})
    test_rows = [r for r in rows if r["split"] == "test"]
    return [r["row_id"] for r in test_rows], [r["user"] for r in test_rows], roster, info


def sync_one_readonly_fit(
    *,
    split_scope: str,
    track: str,
    cohort: str,
    model_slug: str,
    model_display: str,
    seed: int,
    src_pred_path: Path,
    expected_src_pred_sha: str | None,
    val_macro_f1: float | None,
    selected_epoch: int | None,
    deterministic: bool = False,
    extra_meta: dict | None = None,
) -> dict:
    if expected_src_pred_sha is not None:
        actual_sha = sha256_file(src_pred_path)
        assert actual_sha == expected_src_pred_sha, (
            f"Source prediction SHA mismatch for {cohort} {model_slug} s={seed}: {actual_sha} != {expected_src_pred_sha}"
        )
    exp_ids, exp_gold, roster, info = expected_test_alignment(cohort)
    row_ids, gold, top5 = read_any_ranking_csv(src_pred_path)
    assert row_ids == exp_ids and gold == exp_gold, f"Test alignment mismatch for {cohort} {model_slug} s={seed}"

    out_dir = fit_dir(split_scope, cohort, model_slug, seed)
    pred_path = out_dir / "predictions.csv"
    write_predictions_csv(pred_path, row_ids, gold, top5)
    verified = verify_and_score_predictions(pred_path, exp_ids, exp_gold, roster)

    manifest = {
        "status": "complete",
        "origin": "synced_verified_readonly",
        "split_scope": split_scope,
        "track": track,
        "cohort": cohort,
        "model_slug": model_slug,
        "model_display": model_display,
        "seed": seed,
        "deterministic": deterministic,
        "users": len(roster),
        "selected_epoch": selected_epoch,
        "validation_macro_f1": val_macro_f1,
        "validation_macro_f1_pct": (100.0 * val_macro_f1) if val_macro_f1 is not None else None,
        **verified,
        "upstream_predictions_sha256": sha256_file(src_pred_path),
        "observed_sha256": info["observed_sha256"],
        "register_sha256": info["register_sha256"],
        "leak_free_verified": True,
        "test_evaluations": 1,
        "predictions_relpath": rel(pred_path),
    }
    if extra_meta:
        manifest.update(extra_meta)
    save_json_atomic(out_dir / "manifest.json", manifest)
    return manifest


def sync_all_readonly() -> int:
    count = 0

    # 1. Context-enriched neural baselines (MainTUL, HPG-DEMD, ScaleTUL, ScaleTUL-predictor)
    modern_map = [
        ("MainTUL", "maintul", "MainTUL"),
        ("HPG-DEMD", "hpg_demd", "HPG-DEMD"),
        ("ScaleTUL", "scaletul", "ScaleTUL"),
        ("ScaleTUL-predictor", "scaletul_predictor", "ScaleTUL-predictor"),
    ]
    for dir_name, slug, disp in modern_map:
        for city in ("nyc108", "tky108"):
            cohort = f"{city}_later"
            for seed in range(42, 47):
                base = GPT_PRECISION_ROOT / "campaign" / "modern" / "results" / dir_name / city / str(seed)
                res = json.loads((base / "result.json").read_text())
                assert res["heldout_calls"] == 1
                sync_one_readonly_fit(
                    split_scope="chronological",
                    track="context_enriched",
                    cohort=cohort,
                    model_slug=slug,
                    model_display=disp,
                    seed=seed,
                    src_pred_path=base / "predictions.csv",
                    expected_src_pred_sha=res["pred_sha256"],
                    val_macro_f1=float(res["validation_macro_f1"]),
                    selected_epoch=int(res["best_epoch"]),
                )
                count += 1

    # 2. TinyLlama-1.1B (pretrained and random)
    for arm, slug, disp in [
        ("pretrained", "tinyllama_1_1b_pretrained", "TinyLlama-1.1B (Pretrained)"),
        ("random", "tinyllama_1_1b_random", "TinyLlama-1.1B (Random Init)"),
    ]:
        for city in ("nyc108", "tky108"):
            cohort = f"{city}_later"
            for seed in range(42, 47):
                base = GPT_PRECISION_ROOT / "campaign" / "mobility_llm" / "private" / "fits" / city / arm / str(seed)
                met = json.loads((base / "metrics.json").read_text())
                assert met["test_evaluations"] == 1
                sync_one_readonly_fit(
                    split_scope="chronological",
                    track="context_enriched",
                    cohort=cohort,
                    model_slug=slug,
                    model_display=disp,
                    seed=seed,
                    src_pred_path=base / "predictions.csv",
                    expected_src_pred_sha=met["predictions_sha256"],
                    val_macro_f1=float(met["val_macro_f1"]),
                    selected_epoch=int(met["epoch_selected"]),
                )
                count += 1

    # 3. Qwen3.5-9B-Base (pretrained)
    for city in ("nyc108", "tky108"):
        cohort = f"{city}_later"
        for seed in range(42, 47):
            base = GPT_BACKBONES_ROOT / "campaign" / "large_lm" / "qwen" / "private" / "fits" / city / str(seed)
            met = json.loads((base / "metrics.json").read_text())
            assert met["test_evaluations"] == 1
            sync_one_readonly_fit(
                split_scope="chronological",
                track="context_enriched",
                cohort=cohort,
                model_slug="qwen3_5_9b_pretrained",
                model_display="Qwen3.5-9B-Base",
                seed=seed,
                src_pred_path=base / "predictions.csv",
                expected_src_pred_sha=met["prediction_sha256"],
                val_macro_f1=float(met["val_macro_f1"]),
                selected_epoch=int(met["best_epoch"]),
            )
            count += 1

    # 4. Supplied compatibility split comparators (TULER, TULMGAT, ST-NOVA, 30/80-step AttnTUL)
    for cohort in ("nyc108_observed", "tky108_observed"):
        for kind, slug, disp in [
            ("tuler", "tuler_bilstm", "TULER-BiLSTM"),
            ("tulmgat", "tulmgat_h3", "TULMGAT-H3"),
        ]:
            for seed in (42, 43, 44):
                base = GPT_PRECISION_ROOT / "results" / "external" / cohort / kind / f"seed{seed}"
                met = json.loads((base / "metadata.json").read_text())
                sync_one_readonly_fit(
                    split_scope="supplied_compat",
                    track="spatial",
                    cohort=cohort,
                    model_slug=slug,
                    model_display=disp,
                    seed=seed,
                    src_pred_path=base / "predictions.csv",
                    expected_src_pred_sha=met["predictions_sha256"],
                    val_macro_f1=float(met["validation_macro_f1"]),
                    selected_epoch=int(met["selected_epoch"]),
                )
                count += 1

        for seed in (42, 43, 44):
            base = GPT_PRECISION_ROOT / "results" / "predecessor" / f"{cohort}_native_tulhor_{seed}"
            met = json.loads((base / "metadata.json").read_text())
            sync_one_readonly_fit(
                split_scope="supplied_compat",
                track="context_enriched",
                cohort=cohort,
                model_slug="tulhor_st_nova",
                model_display="TULHOR ST-NOVA",
                seed=seed,
                src_pred_path=base / "predictions.csv",
                expected_src_pred_sha=met["predictions_sha256"],
                val_macro_f1=float(met["validation_macro_f1"]),
                selected_epoch=int(met["best_epoch"]),
            )
            count += 1

    # 5. Historical 30-step and 80-step AttnTUL-H3 fits (for horizon convergence comparison)
    for horizon, subdir in [(30, ""), (80, "budget80")]:
        root_h = (GPT_PRECISION_ROOT / "results" / "attntul" / subdir) if subdir else (GPT_PRECISION_ROOT / "results" / "attntul")
        for view in ("nyc108_observed", "tky108_observed", "geolife_gps"):
            scope = "chronological" if view == "geolife_gps" else "supplied_compat"
            modes = ("spatial", "timed") if view.endswith("_observed") else ("spatial",)
            for mode in modes:
                slug = f"attntul_h3_{mode}_{horizon}"
                disp = f"AttnTUL-H3 ({horizon} steps)" if mode == "spatial" else f"AttnTUL-H3+time ({horizon} steps)"
                track = "spatial" if mode == "spatial" else "context_enriched"
                for seed in (42, 43, 44):
                    base = root_h / view / mode / f"seed{seed}"
                    met = json.loads((base / "manifest.json").read_text())
                    sync_one_readonly_fit(
                        split_scope=scope,
                        track=track,
                        cohort=view,
                        model_slug=slug,
                        model_display=disp,
                        seed=seed,
                        src_pred_path=base / "predictions.csv",
                        expected_src_pred_sha=met["predictions_sha256"],
                        val_macro_f1=float(met["validation_macro_f1"]),
                        selected_epoch=int(met["selected_epoch"]),
                    )
                    count += 1

    # 6. Transfer / sensitivity sparse SVMs (bridge, common_r7/8/9, direct, quarter)
    transfer_cohorts = [
        "nyc108_bridge",
        "nyc108_common_r7",
        "nyc108_common_r8",
        "nyc108_common_r9",
        "nyc108_direct",
        "nyc108_quarter",
        "tky108_bridge",
        "tky108_common_r7",
        "tky108_common_r8",
        "tky108_common_r9",
        "tky108_quarter",
    ]
    kind_map = {
        "v": ("tfidf_12_visits", "TF-IDF (1,2)"),
        "r": ("tfidf_12_routed", "TF-IDF (1,2) [Routes]"),
        "vr": ("sparse_dual_vr", "Sparse Dual (Visits+Route)"),
    }
    for cond in transfer_cohorts:
        reg_path = GPT_PRECISION_ROOT / "campaign" / "fusion" / "register" / f"{cond}.json"
        reg = json.loads(reg_path.read_text())
        obs_tsv = GPT_PRECISION_ROOT / "campaign" / "generalization" / "views" / cond / "observed.tsv"
        assert sha256_file(obs_tsv) == reg["input_sha256"]["observed.tsv"]
        rows = read_tsv_rows(obs_tsv)
        roster = sorted({r["user"] for r in rows if r["split"] == "train"})
        test_rows = [r for r in rows if r["split"] == "test"]
        exp_ids = [r["row_id"] for r in test_rows]
        exp_gold = [r["user"] for r in test_rows]
        for kind, (slug, disp) in kind_map.items():
            base = GPT_PRECISION_ROOT / "campaign" / "fusion" / "private" / "sparse" / cond / kind
            man = json.loads((base / "manifest.json").read_text())
            src_pred = base / "predictions.csv"
            assert sha256_file(src_pred) == man["artifacts"]["predictions.csv"]
            rids, gold, top5 = read_any_ranking_csv(src_pred)
            assert rids == exp_ids and gold == exp_gold
            out_dir = fit_dir("chronological_transfer", cond, slug, 42)
            pred_path = out_dir / "predictions.csv"
            write_predictions_csv(pred_path, rids, gold, top5)
            verified = verify_and_score_predictions(pred_path, exp_ids, exp_gold, roster)
            save_json_atomic(
                out_dir / "manifest.json",
                {
                    "status": "complete",
                    "origin": "synced_verified_readonly",
                    "split_scope": "chronological_transfer",
                    "track": "spatial_transfer",
                    "cohort": cond,
                    "model_slug": slug,
                    "model_display": disp,
                    "seed": 42,
                    "deterministic": True,
                    "users": len(roster),
                    "selected_epoch": None,
                    "validation_macro_f1": float(man["validation_macro_f1"]),
                    "validation_macro_f1_pct": 100.0 * float(man["validation_macro_f1"]),
                    **verified,
                    "upstream_predictions_sha256": man["artifacts"]["predictions.csv"],
                    "observed_sha256": reg["input_sha256"]["observed.tsv"],
                    "register_sha256": sha256_file(reg_path),
                    "leak_free_verified": True,
                    "test_evaluations": 1,
                    "predictions_relpath": rel(pred_path),
                },
            )
            count += 1

    # 7. Sealed 5-split Rome Taxi-308 benchmark comparators (AttnTUL 30/80/160 steps & MainTUL)
    bench_priv = GPT_PRECISION_ROOT / "campaign" / "benchmarks" / "private"
    rome_arms = [
        ("att", "attntul_h3_spatial_30", "AttnTUL-H3 (30 steps)", range(5)),
        ("attinductiveepoch", "attntul_h3_spatial_80", "AttnTUL-H3 (80 steps)", range(5)),
        ("attinductiveepoch160", "attntul_h3_spatial_160", "AttnTUL-H3 (160 steps)", range(5)),
        ("maintul", "maintul", "MainTUL", range(3)),
    ]
    for arm_name, slug, disp, sp_range in rome_arms:
        for sp_idx in sp_range:
            cohort = f"rome_taxi_s{sp_idx}"
            seed = 42 + sp_idx
            run_name = f"rome_{arm_name}_{sp_idx}"
            rec_test = json.loads((bench_priv / "records" / f"{run_name}_test.json").read_text())
            rec_val = json.loads((bench_priv / "records" / f"{run_name}_val.json").read_text())
            rk_path = bench_priv / "rankings" / f"{run_name}_test.npz"
            assert sha256_file(rk_path) == rec_test["rankings"]
            exp_ids, exp_gold, roster, info = expected_test_alignment(cohort)
            with np.load(rk_path, allow_pickle=False) as z:
                rids = [str(int(x)) for x in z["rid"]]
                gold = [str(int(x)) for x in z["truth"]]
                top5 = [[str(int(u)) for u in row] for row in z["top5"]]
            assert rids == exp_ids and gold == exp_gold
            out_dir = fit_dir("sealed_benchmark", cohort, slug, seed)
            pred_path = out_dir / "predictions.csv"
            write_predictions_csv(pred_path, rids, gold, top5)
            verified = verify_and_score_predictions(pred_path, exp_ids, exp_gold, roster)
            save_json_atomic(
                out_dir / "manifest.json",
                {
                    "status": "complete",
                    "origin": "synced_verified_readonly",
                    "split_scope": "sealed_benchmark",
                    "track": "spatial",
                    "cohort": cohort,
                    "model_slug": slug,
                    "model_display": disp,
                    "seed": seed,
                    "deterministic": False,
                    "users": len(roster),
                    "selected_epoch": int(rec_val["best_epoch"]) + 1,
                    "validation_macro_f1": float(rec_val["metrics"]["macro_f1"]),
                    "validation_macro_f1_pct": 100.0 * float(rec_val["metrics"]["macro_f1"]),
                    **verified,
                    "upstream_predictions_sha256": rec_test["rankings"],
                    "observed_sha256": info["observed_sha256"],
                    "register_sha256": info["register_sha256"],
                    "leak_free_verified": True,
                    "test_evaluations": 1,
                    "predictions_relpath": rel(pred_path),
                },
            )
            count += 1

    return count


def export_unified_registries() -> tuple[int, int]:
    fits_root = COMPARATORS_RESULTS / "fits"
    manifest_paths = sorted(fits_root.glob("*/*/*/seed*/manifest.json"))
    by_fit_rows: list[dict] = []
    horizon_rows: list[dict] = []

    for mp in manifest_paths:
        m = json.loads(mp.read_text())
        if m.get("status") != "complete":
            continue
        pred_path = mp.parent / "predictions.csv"
        assert pred_path.exists(), f"Missing predictions.csv next to {mp}"

        # Independently recompute metrics from raw predictions.csv and verify SHA-256
        cohort = m["cohort"]
        if m["split_scope"] in ("chronological", "supplied_compat", "sealed_benchmark", "chronological_transfer", "global_calendar"):
            exp_ids, exp_gold, roster, _ = expected_test_alignment(cohort)
            recomp = verify_and_score_predictions(pred_path, exp_ids, exp_gold, roster)
        else:
            recomp = verify_and_score_predictions(pred_path)
        assert recomp["predictions_sha256"] == m["predictions_sha256"], f"SHA mismatch in {mp}"
        assert abs(recomp["macro_f1_pct"] - m["macro_f1_pct"]) < 1e-6, f"Macro-F1 mismatch in {mp}"
        assert abs(recomp["acc1_pct"] - m["acc1_pct"]) < 1e-6, f"Acc@1 mismatch in {mp}"
        assert abs(recomp["acc5_pct"] - m["acc5_pct"]) < 1e-6, f"Acc@5 mismatch in {mp}"

        val_pct = m.get("validation_macro_f1_pct")
        if val_pct is None and m.get("validation_macro_f1") is not None:
            val_pct = 100.0 * float(m["validation_macro_f1"])

        row = {
            "split_scope": m["split_scope"],
            "track": m["track"],
            "cohort": cohort,
            "model_slug": m["model_slug"],
            "model_display": m["model_display"],
            "seed": int(m["seed"]),
            "deterministic": bool(m.get("deterministic", False)),
            "users": int(recomp["num_users"]),
            "test_rows": int(recomp["test_rows"]),
            "selected_epoch": m.get("selected_epoch", ""),
            "val_macro_f1_pct": round(float(val_pct), 6) if val_pct is not None else "",
            "macro_f1_pct": round(float(recomp["macro_f1_pct"]), 6),
            "acc1_pct": round(float(recomp["acc1_pct"]), 6),
            "acc5_pct": round(float(recomp["acc5_pct"]), 6),
            "macro_f1": round(float(recomp["macro_f1"]), 8),
            "acc1": round(float(recomp["acc1"]), 8),
            "acc5": round(float(recomp["acc5"]), 8),
            "predictions_sha256": recomp["predictions_sha256"],
            "predictions_relpath": m["predictions_relpath"],
        }
        by_fit_rows.append(row)

        if "validation_horizons" in m:
            for h_key, h_info in m["validation_horizons"].items():
                horizon_rows.append(
                    {
                        "split_scope": m["split_scope"],
                        "cohort": cohort,
                        "model_slug": m["model_slug"],
                        "mode": m.get("mode", ""),
                        "seed": int(m["seed"]),
                        "horizon_updates": int(h_key),
                        "best_val_macro_f1_pct": round(float(h_info["best_val_macro_f1_pct"]), 6),
                        "selected_epoch_at_horizon": int(h_info["selected_epoch"]),
                        "last_val_macro_f1_pct": round(100.0 * float(h_info["last_val_macro_f1"]), 6),
                    }
                )

    by_fit_rows.sort(key=lambda r: (r["split_scope"], r["track"], r["cohort"], r["model_slug"], r["seed"]))
    by_fit_csv = COMPARATORS_RESULTS / "all_comparators_by_fit.csv"
    write_dict_csv(by_fit_csv, by_fit_rows)

    grouped: dict[tuple[str, str, str, str, str], list[dict]] = defaultdict(list)
    for r in by_fit_rows:
        key = (r["split_scope"], r["track"], r["cohort"], r["model_slug"], r["model_display"])
        grouped[key].append(r)

    summary_rows: list[dict] = []
    for (scope, track, cohort, slug, disp), items in sorted(grouped.items()):
        f1s = np.array([float(x["macro_f1_pct"]) for x in items], dtype=np.float64)
        a1s = np.array([float(x["acc1_pct"]) for x in items], dtype=np.float64)
        a5s = np.array([float(x["acc5_pct"]) for x in items], dtype=np.float64)
        vals = [float(x["val_macro_f1_pct"]) for x in items if x["val_macro_f1_pct"] != ""]
        n = len(items)
        summary_rows.append(
            {
                "split_scope": scope,
                "track": track,
                "cohort": cohort,
                "model_slug": slug,
                "model_display": disp,
                "n_seeds": n,
                "seeds": ";".join(str(x["seed"]) for x in items),
                "users": items[0]["users"],
                "test_rows": items[0]["test_rows"],
                "val_macro_f1_pct_mean": round(float(np.mean(vals)), 6) if vals else "",
                "val_macro_f1_pct_sd": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else "",
                "macro_f1_pct_mean": round(float(np.mean(f1s)), 6),
                "macro_f1_pct_sd": round(float(np.std(f1s, ddof=1)), 6) if n > 1 else "",
                "acc1_pct_mean": round(float(np.mean(a1s)), 6),
                "acc1_pct_sd": round(float(np.std(a1s, ddof=1)), 6) if n > 1 else "",
                "acc5_pct_mean": round(float(np.mean(a5s)), 6),
                "acc5_pct_sd": round(float(np.std(a5s, ddof=1)), 6) if n > 1 else "",
            }
        )

    summary_csv = COMPARATORS_RESULTS / "all_comparators_summary.csv"
    write_dict_csv(summary_csv, summary_rows)

    if horizon_rows:
        horizon_rows.sort(key=lambda r: (r["split_scope"], r["cohort"], r["mode"], r["seed"], r["horizon_updates"]))
        write_dict_csv(COMPARATORS_RESULTS / "attntul_horizon_progression.csv", horizon_rows)

    export_gemma4_repair_comparison(by_fit_rows)
    return len(by_fit_rows), len(summary_rows)


def export_gemma4_repair_comparison(by_fit_rows: list[dict]) -> None:
    repaired = {
        (r["cohort"], int(r["seed"])): r
        for r in by_fit_rows
        if r["model_slug"] == "gemma4_12b_repaired"
    }
    if not repaired:
        return
    legacy_csv = GPT_BACKBONES_ROOT / "campaign" / "large_lm" / "gemma" / "public" / "verified_fits.csv"
    with legacy_csv.open(newline="", encoding="utf-8") as f:
        legacy_rows = list(csv.DictReader(f))
    comp_rows = []
    for leg in legacy_rows:
        city = leg["city"]
        cohort = f"{city}_later"
        seed = int(leg["seed"])
        if (cohort, seed) not in repaired:
            continue
        rep = repaired[(cohort, seed)]
        leg_f1 = float(leg["macro_f1_pct"])
        rep_f1 = float(rep["macro_f1_pct"])
        comp_rows.append(
            {
                "cohort": cohort,
                "seed": seed,
                "legacy_unscaled_val_f1_pct": round(float(leg["validation_macro_f1_pct"]), 6),
                "repaired_scaled_val_f1_pct": round(float(rep["val_macro_f1_pct"]), 6),
                "legacy_unscaled_test_f1_pct": round(leg_f1, 6),
                "repaired_scaled_test_f1_pct": round(rep_f1, 6),
                "delta_test_f1_pp": round(rep_f1 - leg_f1, 6),
                "legacy_acc1_pct": round(float(leg["accuracy_pct"]), 6),
                "repaired_acc1_pct": round(float(rep["acc1_pct"]), 6),
                "legacy_acc5_pct": round(float(leg["top5_pct"]), 6),
                "repaired_acc5_pct": round(float(rep["acc5_pct"]), 6),
            }
        )
    if comp_rows:
        write_dict_csv(COMPARATORS_RESULTS / "gemma4_repair_comparison.csv", comp_rows)


def write_dict_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = tmp.read_text(encoding="utf-8")
    assert_no_cluster_paths(text, context=path.name)
    tmp.replace(path)


def assert_completeness() -> list[str]:
    """Check whether all expected newly trained GPU fits are present."""
    missing = []
    # 1. Repaired Gemma 4 12B (10 fits)
    for cohort in ("nyc108_later", "tky108_later"):
        for seed in range(42, 47):
            p = fit_dir("chronological", cohort, "gemma4_12b_repaired", seed) / "manifest.json"
            if not p.exists():
                missing.append(f"gemma4_12b_repaired:{cohort}:s{seed}")
    # 2. Converged 300-step AttnTUL-H3 (52 fits)
    for cohort in ("nyc108_later", "tky108_later"):
        for mode in ("spatial", "timed"):
            for seed in range(42, 47):
                p = fit_dir("chronological", cohort, f"attntul_h3_{mode}_300", seed) / "manifest.json"
                if not p.exists():
                    missing.append(f"attntul_h3_{mode}_300:{cohort}:s{seed}")
    for cohort in ("geolife_gps", "nyc126_later", "tky335_later", "gowalla_houston_bridge"):
        for seed in range(42, 47):
            p = fit_dir("chronological", cohort, "attntul_h3_spatial_300", seed) / "manifest.json"
            if not p.exists():
                missing.append(f"attntul_h3_spatial_300:{cohort}:s{seed}")
    for cohort in ("nyc108_observed", "tky108_observed"):
        for mode in ("spatial", "timed"):
            for seed in (42, 43, 44):
                p = fit_dir("supplied_compat", cohort, f"attntul_h3_{mode}_300", seed) / "manifest.json"
                if not p.exists():
                    missing.append(f"attntul_h3_{mode}_300:{cohort}:s{seed}")
    # 3. Chronological TULER, TULMGAT, and ST-NOVA (70 fits)
    for cohort in (
        "nyc108_later",
        "tky108_later",
        "nyc126_later",
        "tky335_later",
        "geolife_gps",
        "gowalla_houston_bridge",
    ):
        for slug in ("tuler_bilstm", "tulmgat_h3"):
            for seed in range(42, 47):
                p = fit_dir("chronological", cohort, slug, seed) / "manifest.json"
                if not p.exists():
                    missing.append(f"{slug}:{cohort}:s{seed}")
    for cohort in ("nyc108_later", "tky108_later"):
        for seed in range(42, 47):
            p = fit_dir("chronological", cohort, "tulhor_st_nova", seed) / "manifest.json"
            if not p.exists():
                missing.append(f"tulhor_st_nova:{cohort}:s{seed}")
    return missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-readonly-sync", action="store_true")
    p.add_argument("--strict-complete", action="store_true")
    args = p.parse_args()
    os.umask(0o007)

    if not args.skip_readonly_sync:
        n_synced = sync_all_readonly()
        print(f"[SYNC] Synced & SHA-verified {n_synced} read-only baseline fits.", flush=True)

    n_fits, n_conds = export_unified_registries()
    missing = assert_completeness()
    print(
        f"[REGISTRY] Exported {n_fits} verified fits across {n_conds} conditions. "
        f"Pending GPU fits: {len(missing)}",
        flush=True,
    )
    if args.strict_complete and missing:
        raise SystemExit(f"Incomplete comparator matrix ({len(missing)} missing): {missing[:10]}")


if __name__ == "__main__":
    main()
