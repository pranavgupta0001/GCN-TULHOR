"""Train strictly inductive AttnTUL-H3 (spatial and timed) to 300 optimizer updates.

Runs strictly inductive cross-fitted AttnTUL-H3 on:
(a) Primary Chronological Splits (5 seeds 42..46):
    - nyc108_later (spatial, timed)
    - tky108_later (spatial, timed)
    - geolife_gps (spatial)
    - nyc126_later (spatial)
    - tky335_later (spatial)
    - gowalla_houston_bridge (spatial)
(b) Sealed Rome Taxi-308 & Global Calendar Cutoff Splits (5 seeds)
(c) Supplied Compatibility Splits (3 seeds 42..44):
    - nyc108_observed (spatial, timed)
    - tky108_observed (spatial, timed)

Records validation Macro-F1 across all 1..300 updates (explicitly summarizing horizons 30, 80,
160, and 300), selects the earliest maximum validation Macro-F1 checkpoint across 1..300,
verifies query batch/order invariance, and scores held-out test strictly once per seed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_io import (  # noqa: E402
    claim_fit_lock,
    fit_dir,
    load_stbert_clocks_and_pois,
    read_tsv_rows,
    rel,
    resolve_cohort_paths,
    save_json_atomic,
    sha256_bytes,
    sha256_file,
    verify_and_score_predictions,
    write_predictions_csv,
)
from vendor.attntul_graphs import Counts, attach, local_graph, make_reference  # noqa: E402
from vendor.attntul_model import AttnTUL  # noqa: E402
VENDOR_DIR = HERE / "vendor"


def build_schedule() -> list[tuple[str, str, int]]:
    tasks: list[tuple[str, str, int]] = []
    # (a) Primary Chronological Splits (5 seeds 42..46)
    for cohort in ("nyc108_later", "tky108_later"):
        for mode in ("spatial", "timed"):
            for seed in range(42, 47):
                tasks.append((cohort, mode, seed))
    for cohort in ("geolife_gps", "nyc126_later", "tky335_later", "gowalla_houston_bridge"):
        for seed in range(42, 47):
            tasks.append((cohort, "spatial", seed))
    # (b) Supplied Compatibility Splits (3 seeds 42..44)
    for cohort in ("nyc108_observed", "tky108_observed"):
        for mode in ("spatial", "timed"):
            for seed in range(42, 45):
                tasks.append((cohort, mode, seed))
    # (c) Sealed Rome Taxi-308 splits (s0..s4 with seed 42..46) & Global Calendar Cutoff splits
    for k in range(5):
        tasks.append((f"rome_taxi_s{k}", "spatial", 42 + k))
    for cohort in ("nyc108_global_cutoff", "tky108_global_cutoff"):
        for seed in range(42, 47):
            tasks.append((cohort, "spatial", seed))
    return tasks


def build_inductive_train_artifacts(
    train_rows: list[dict],
    train_indices: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, int], list[str], dict[str, int], object, Counts, list, list[dict], object, str]:
    """Fit cell vocabulary, local transition graph, 5-fold cross-fit graphs, and full train reference
    strictly from train_rows ONLY (zero access to val or test)."""
    assert all(r["split"] == "train" for r in train_rows)
    users = sorted({r["user"] for r in train_rows})
    user_ids = {u: i for i, u in enumerate(users)}
    vocab = {c: i + 1 for i, c in enumerate(sorted({c for r in train_rows for c in r["sequence"].split()}))}
    train_seqs = [[vocab[c] for c in r["sequence"].split()] for r in train_rows]
    train_targets = np.array([user_ids[r["user"]] for r in train_rows], dtype=np.int64)

    local = local_graph(train_seqs, len(vocab) + 1, device)
    counter = Counts(train_seqs, len(vocab) + 1)
    training_counts, training_levels = counter.encode(train_seqs)

    fold = np.empty(len(train_rows), dtype=np.int64)
    for uid in range(len(users)):
        inds = np.flatnonzero(train_targets == uid)
        ordered = sorted(
            inds,
            key=lambda j: hashlib.sha256(("42:" + train_rows[j]["row_id"]).encode()).digest(),
        )
        for k, j in enumerate(ordered):
            fold[j] = (k + uid) % 5

    folds = []
    fold_report = []
    for n in range(5):
        r = np.flatnonzero(fold != n)
        q = np.flatnonzero(fold == n)
        assert not np.intersect1d(train_indices[r], train_indices[q]).size
        graph = make_reference(training_counts[r], training_levels[r], train_targets[r], len(users), local, device)
        attach_tensors = attach(graph, training_counts[q], training_levels[q], device)
        folds.append((graph, train_indices[q], attach_tensors))
        fold_report.append(
            {
                "fold": n,
                "reference_trajectories": int(len(r)),
                "heldout_queries": int(len(q)),
                "reference_overlap_edges": int(graph.edge_count),
                "owner_edges": int(graph.n_refs),
                "query_owner_edges": 0,
                "shared_query_reference_ids": 0,
            }
        )

    reference = make_reference(training_counts, training_levels, train_targets, len(users), local, device)
    artifact_digest = sha256_bytes(
        (
            ",".join(f"{k}:{v}" for k, v in vocab.items())
            + f"|edges={local[2]}|overlap={reference.edge_count}|levels={len(counter.levels)}"
        ).encode("utf-8")
    )
    return vocab, users, user_ids, local, counter, folds, fold_report, reference, artifact_digest


def atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    tmp.replace(path)


def run_one(cohort_key: str, mode: str, seed: int, epochs: int = 300, force: bool = False) -> dict:
    start = time.monotonic()
    info = resolve_cohort_paths(cohort_key)
    model_slug = f"attntul_h3_{mode}_{epochs}"
    model_display = f"AttnTUL-H3 ({epochs} steps)" if mode == "spatial" else f"AttnTUL-H3+time ({epochs} steps)"
    track = "spatial" if mode == "spatial" else "context_enriched"

    out_dir = fit_dir(info["split_scope"], cohort_key, model_slug, seed)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = __import__("json").loads(manifest_path.read_text())
        if existing.get("status") == "complete" and (out_dir / "predictions.csv").exists():
            verify_and_score_predictions(out_dir / "predictions.csv")
            print(f"[SKIP COMPLETE] {cohort_key} {mode} seed={seed}", flush=True)
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for AttnTUL-H3")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    # Full-FP32 matmuls (no TF32) so held-out scores do not depend on batch companions (TF32 gives ~2e-4 drift)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rows = read_tsv_rows(info["observed_tsv"])
    parts = {k: np.asarray([i for i, r in enumerate(rows) if r["split"] == k], dtype=np.int64) for k in ("train", "val", "test")}
    train_idx, val_idx, test_idx = parts["train"], parts["val"], parts["test"]
    train_rows = [rows[int(i)] for i in train_idx]

    clocks, clock_sha = (None, None)
    if mode == "timed":
        if not cohort_key.startswith(("nyc108_", "tky108_")):
            raise ValueError(f"Timed mode unsupported for {cohort_key}")
        clocks, _, clock_sha = load_stbert_clocks_and_pois(cohort_key, rows)

    vocab, users, user_ids, local, counter, folds, fold_report, reference, train_art_sha = (
        build_inductive_train_artifacts(train_rows, train_idx, device)
    )

    targets = np.array([user_ids[r["user"]] for r in rows], dtype=np.int64)
    seq = [[vocab.get(c, 0) for c in r["sequence"].split()] for r in rows]
    seq_tensor = [torch.tensor(x, dtype=torch.long) for x in seq]
    clock_tensor = [torch.tensor(x, dtype=torch.float32) for x in clocks] if clocks is not None else None
    all_tokens_gpu = nn.utils.rnn.pad_sequence(seq_tensor, batch_first=True).to(device)
    all_lengths_cpu = np.array([len(x) for x in seq], dtype=np.int64)
    all_lengths_gpu = torch.as_tensor(all_lengths_cpu, dtype=torch.long, device=device)
    arange_gpu = torch.arange(all_tokens_gpu.shape[1], device=device)
    all_clocks_gpu = (
        nn.utils.rnn.pad_sequence(clock_tensor, batch_first=True).to(device)
        if clock_tensor is not None
        else None
    )

    def batch_inputs(selected: np.ndarray):
        max_l = int(all_lengths_cpu[selected].max())
        idx_t = torch.as_tensor(selected, dtype=torch.long, device=device)
        tokens = all_tokens_gpu[idx_t, :max_l]
        lengths = all_lengths_gpu[idx_t]
        pad = arange_gpu[:max_l][None, :] >= lengths[:, None]
        times = all_clocks_gpu[idx_t, :max_l] if all_clocks_gpu is not None else None
        return tokens, pad, times

    def query_features(selected: np.ndarray):
        counts, levels = counter.encode([seq[int(i)] for i in selected])
        return attach(reference, counts, levels, device)

    val_features = query_features(val_idx)
    max_seq_len = max(300, max(len(x) for x in seq))
    model = AttnTUL(
        len(vocab) + 1,
        len(users),
        n_slots=48 if mode == "timed" else 0,
        max_len=max_seq_len,
    ).to(device)
    opt = torch.optim.Adam(
        [
            {"params": model.encoder_parameters(), "lr": 0.001, "weight_decay": 0.0},
            {"params": model.gcn_parameters(), "lr": 0.01, "weight_decay": 0.0005},
        ]
    )
    labels = torch.tensor(targets, device=device)

    def outputs(graph, attachment):
        cells, support, keys = model.graphs(graph)
        queries = model.global_gcn.attach(*attachment, *support)
        return cells, queries, keys

    def logits_fn(cells, queries, keys, index: np.ndarray, global_rows: np.ndarray):
        tokens, pad, secs = batch_inputs(global_rows[index])
        local_rep = model.local(cells, tokens, pad, secs)
        context = model.context(queries[index], keys, self_key=False)
        return model.classifier(torch.cat([local_rep, context], dim=-1))

    @torch.no_grad()
    def evaluate(selected: np.ndarray, features):
        model.eval()
        cells, queries, keys = outputs(reference, features)
        chunks = [
            logits_fn(cells, queries, keys, np.arange(lo, min(lo + 32, len(selected))), selected)
            for lo in range(0, len(selected), 32)
        ]
        return torch.cat(chunks, dim=0).cpu().numpy()

    # Verify batch/order/padding invariance on val[:8]
    probe_sel = val_idx[:8]
    s_batch = evaluate(probe_sel, query_features(probe_sel))
    s_rev = evaluate(probe_sel[::-1], query_features(probe_sel[::-1]))[::-1]
    s_indiv = np.vstack([evaluate(probe_sel[k : k + 1], query_features(probe_sel[k : k + 1])) for k in range(len(probe_sel))])
    invariance_delta = float(max(np.max(np.abs(s_batch - s_rev)), np.max(np.abs(s_batch - s_indiv))))
    assert invariance_delta < 1e-3, f"Batch/padding invariance violation: {invariance_delta}"
    assert np.array_equal(s_batch.argmax(1), s_rev.argmax(1)) and np.array_equal(s_batch.argmax(1), s_indiv.argmax(1))

    setup_seconds = time.monotonic() - start
    rng = np.random.default_rng(seed)
    hist: list[dict] = []
    best = -1.0
    best_epoch = 0
    prior_train_seconds = 0.0

    resume_path = out_dir / "resume.pt"
    best_path = out_dir / "best.pt"
    if resume_path.exists() and not force:
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("train_artifacts_sha256") == train_art_sha and saved.get("epochs_target") == epochs:
            if "best_ckpt" in saved:
                atomic_torch_save(saved["best_ckpt"], best_path)
            elif best_path.exists():
                disk_best = torch.load(best_path, map_location="cpu", weights_only=True)
                if int(disk_best.get("selected_epoch", -1)) != int(saved["best_epoch"]):
                    saved = {}
        else:
            saved = {}
        if saved:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            rng.bit_generator.state = saved["rng_state"]
            hist = saved["hist"]
            best = saved["best"]
            best_epoch = saved["best_epoch"]
            prior_train_seconds = float(saved.get("train_seconds", 0.0))
            print(f"[RESUME] {cohort_key} {mode} seed={seed} from epoch {len(hist)}", flush=True)

    t_train0 = time.monotonic()
    for epoch in range(len(hist) + 1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        for n in rng.permutation(5):
            graph, global_rows, edges = folds[int(n)]
            cells, queries, keys = outputs(graph, edges)
            leaves = [t.detach().requires_grad_() for t in (cells, queries, keys)]
            ordering = rng.permutation(len(global_rows))
            for lo in range(0, len(ordering), 16):
                j = ordering[lo : lo + 16]
                score = logits_fn(*leaves, j, global_rows)
                loss = nn.functional.cross_entropy(score, labels[global_rows[j]], reduction="sum") / len(train_idx)
                loss.backward()
                total_loss_t = total_loss_t + loss.detach()
            torch.autograd.backward([cells, queries, keys], [z.grad for z in leaves])
        total_loss = float(total_loss_t.item())
        if not np.isfinite(total_loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        opt.step()

        val_score = evaluate(val_idx, val_features)
        val_f1 = float(
            f1_score(targets[val_idx], val_score.argmax(1), average="macro", labels=range(len(users)), zero_division=0)
        )
        hist.append({"epoch": epoch, "train_loss": total_loss, "val_macro_f1": val_f1})
        if val_f1 > best:
            best = val_f1
            best_epoch = epoch
            atomic_torch_save(
                {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "selected_epoch": epoch},
                best_path,
            )
        if epoch in (1, 10, 30, 60, 80, 120, 160, 200, 250, 300) or epoch % 25 == 0:
            print(
                f"[AttnTUL] {cohort_key:22s} {mode:7s} s={seed} ep={epoch:3d}/{epochs} "
                f"loss={total_loss:.4f} val_F1={100*val_f1:6.2f}% (best={100*best:6.2f}%@{best_epoch}) "
                f"t={time.monotonic()-start:.1f}s",
                flush=True,
            )
        if epoch % 25 == 0 and epoch < epochs:
            best_ckpt_snap = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.exists() else None
            atomic_torch_save(
                {
                    "train_artifacts_sha256": train_art_sha,
                    "epochs_target": epochs,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "rng_state": rng.bit_generator.state,
                    "hist": hist,
                    "best": best,
                    "best_epoch": best_epoch,
                    "best_ckpt": best_ckpt_snap,
                    "train_seconds": prior_train_seconds + (time.monotonic() - t_train0),
                },
                resume_path,
            )

    train_seconds = prior_train_seconds + (time.monotonic() - t_train0)

    def horizon_summary(limit: int) -> dict:
        sub = hist[: min(limit, len(hist))]
        best_item = max(sub, key=lambda d: d["val_macro_f1"])  # earliest max preserved by Python max()
        return {
            "horizon_updates": len(sub),
            "best_val_macro_f1": float(best_item["val_macro_f1"]),
            "best_val_macro_f1_pct": 100.0 * float(best_item["val_macro_f1"]),
            "selected_epoch": int(best_item["epoch"]),
            "last_val_macro_f1": float(sub[-1]["val_macro_f1"]),
        }

    horizons = {str(h): horizon_summary(h) for h in (30, 80, 160, 300) if h <= epochs}

    # Reload best validation checkpoint and evaluate held-out test strictly ONCE
    best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
    assert int(best_ckpt["selected_epoch"]) == best_epoch
    model.load_state_dict(best_ckpt["state"])

    eval_t0 = time.monotonic()
    test_scores = evaluate(test_idx, query_features(test_idx))
    test_evaluations = 1
    assert test_scores.shape == (len(test_idx), len(users)) and np.isfinite(test_scores).all()
    ranked = np.argsort(-test_scores, axis=1, kind="stable")[:, :5]

    pred_path = out_dir / "predictions.csv"
    row_ids = [rows[int(i)]["row_id"] for i in test_idx]
    gold_users = [rows[int(i)]["user"] for i in test_idx]
    top5_users = [[users[int(j)] for j in r] for r in ranked]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    manifest = {
        "status": "complete",
        "split_scope": info["split_scope"],
        "track": track,
        "cohort": cohort_key,
        "model_slug": model_slug,
        "model_display": model_display,
        "mode": mode,
        "seed": seed,
        "deterministic": False,
        "users": len(users),
        "n_train_tokens": len(vocab),
        "split_counts": {k: int(len(v)) for k, v in parts.items()},
        "selected_epoch": best_epoch,
        "validation_macro_f1": best,
        "validation_macro_f1_pct": 100.0 * best,
        "validation_horizons": horizons,
        **verified,
        "history": hist,
        "local_transition_edges": int(local[2]),
        "full_training_overlap_edges": int(reference.edge_count),
        "crossfit": fold_report,
        "query_owner_edges": 0,
        "query_query_edges": 0,
        "train_artifacts_sha256": train_art_sha,
        "leak_free_verified": True,
        "test_evaluations": test_evaluations,
        "batch_order_invariance_max_delta": invariance_delta,
        "observed_sha256": info["observed_sha256"],
        "clock_source_sha256": clock_sha,
        "register_sha256": info["register_sha256"],
        "checkpoint_sha256": sha256_file(best_path),
        "predictions_relpath": rel(pred_path),
        "source_sha256": {
            "run_attntul_converged.py": sha256_file(Path(__file__)),
            "graphs.py": sha256_file(VENDOR_DIR / "attntul_graphs.py"),
            "model.py": sha256_file(VENDOR_DIR / "attntul_model.py"),
        },
        "original_model_commit": "b48154ceb2056988cbda42a0cb86b67e478defce",
        "hyperparameters": {
            "epochs": epochs,
            "minibatch": 16,
            "optimizer_steps_per_epoch": 1,
            "gcn_lr": 0.01,
            "gcn_decay": 0.0005,
            "encoder_lr": 0.001,
            "model_dim": 128,
            "head_dim": 64,
            "heads": 5,
            "layers": 2,
            "ffn_dim": 512,
            "gcn_hidden": 512,
            "gcn_dropout": 0.5,
            "temporal_slot_minutes": 30 if mode == "timed" else None,
            "crossfit_folds": 5,
            "self_query_in_attention_bank": False,
        },
        "setup_seconds": setup_seconds,
        "training_seconds": train_seconds,
        "test_seconds": time.monotonic() - eval_t0,
        "runtime_seconds": time.monotonic() - start,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    save_json_atomic(manifest_path, manifest)
    resume_path.unlink(missing_ok=True)
    print(
        f"[DONE AttnTUL] {cohort_key} {mode} s={seed} best_ep={best_epoch}/{epochs} "
        f"val30={horizons.get('30',{}).get('best_val_macro_f1_pct',0):.2f}% "
        f"val80={horizons.get('80',{}).get('best_val_macro_f1_pct',0):.2f}% "
        f"val300={100*best:.2f}% -> test_F1={verified['macro_f1_pct']:.2f}% acc1={verified['acc1_pct']:.2f}%",
        flush=True,
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-id", type=int, default=None, help="0-based index into build_schedule()")
    p.add_argument("--chunk-size", type=int, default=1, help="Number of consecutive schedule items to run")
    p.add_argument("--cohort", type=str, default=None)
    p.add_argument("--mode", choices=("spatial", "timed"), default="spatial")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--list", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    os.umask(0o007)

    sched = build_schedule()
    if args.list:
        for idx, (c, m, s) in enumerate(sched):
            print(f"{idx:2d}: {c} {m} {s}")
        print(f"Total tasks: {len(sched)}")
        return

    if args.task_id is not None:
        lo = args.task_id * args.chunk_size
        hi = min(len(sched), lo + args.chunk_size)
        for idx in range(lo, hi):
            c, m, s = sched[idx]
            info = resolve_cohort_paths(c)
            out = fit_dir(info["split_scope"], c, f"attntul_h3_{m}_{args.epochs}", s)
            with claim_fit_lock(out, blocking=False) as got:
                if got:
                    run_one(c, m, s, epochs=args.epochs, force=args.force)
                else:
                    print(f"[SKIP LOCKED] {c} {m} s={s}", flush=True)
    else:
        assert args.cohort is not None, "Specify --task-id or --cohort"
        info = resolve_cohort_paths(args.cohort)
        out = fit_dir(info["split_scope"], args.cohort, f"attntul_h3_{args.mode}_{args.epochs}", args.seed)
        with claim_fit_lock(out, blocking=False) as got:
            if got:
                run_one(args.cohort, args.mode, args.seed, epochs=args.epochs, force=args.force)
            else:
                print(f"[SKIP LOCKED] {args.cohort} {args.mode} s={args.seed}", flush=True)


if __name__ == "__main__":
    main()
