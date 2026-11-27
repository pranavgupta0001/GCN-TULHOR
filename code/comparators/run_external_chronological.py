"""Run TULER-BiLSTM, TULMGAT-H3, and TULHOR ST-NOVA on aligned chronological splits.

Preserves exact upstream architectures, train-only Word2Vec embeddings, train-only H3 1-ring +
transition graphs, and validation Macro-F1 selection via standalone vendored modules

Strictly inductive: zero access to val/test during vocabulary, graph, or skip-gram fitting;
held-out test evaluated strictly once per seed.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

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
import h3  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402
from vendor.external_models import GATmodel, GraphBatches, RecurrentBatches, Tuler  # noqa: E402
from vendor.stnova_model import NativeSTNOVA  # noqa: E402
VENDOR_DIR = HERE / "vendor"

TULMGAT_REVISION = "fea0a6c4ccb294a03f67d11c48b99f7913095751"
SHI_REVISION = "fc69fe54c28e5124f31e747bbc5cd8ba82ece731"
SPECIAL = ["[PAD]", "[CLS]", "[UNK]"]


def build_schedule() -> list[tuple[str, str, int]]:
    tasks: list[tuple[str, str, int]] = []
    # 1. TULER-BiLSTM and TULMGAT-H3 across all chronological spatial cohorts (seeds 42..46)
    for cohort in (
        "nyc108_later",
        "tky108_later",
        "nyc126_later",
        "tky335_later",
        "geolife_gps",
        "gowalla_houston_bridge",
    ):
        for method in ("tuler_bilstm", "tulmgat_h3"):
            for seed in range(42, 47):
                tasks.append((cohort, method, seed))
    # 2. TULHOR ST-NOVA on chronological nyc108_later and tky108_later (seeds 42..46)
    for cohort in ("nyc108_later", "tky108_later"):
        for seed in range(42, 47):
            tasks.append((cohort, "tulhor_st_nova", seed))
    # 3. Sealed Rome Taxi-308 splits (s0..s4 with seed 42..46) & Global Calendar Cutoff splits
    for k in range(5):
        tasks.append((f"rome_taxi_s{k}", "tuler_bilstm", 42 + k))
        tasks.append((f"rome_taxi_s{k}", "tulmgat_h3", 42 + k))
    for cohort in ("nyc108_global_cutoff", "tky108_global_cutoff"):
        for method in ("tuler_bilstm", "tulmgat_h3"):
            for seed in range(42, 47):
                tasks.append((cohort, method, seed))
    return tasks


def fit_external_train_artifacts(
    train_cells_list: list[tuple[str, ...]],
    kind: str,
    seed: int,
) -> tuple[dict[str, int], torch.Tensor, dict[int, set[int]] | None, str]:
    """Fit vocabulary, skip-gram embeddings, and optional H3+transition graph strictly on train."""
    is_gat = kind == "tulmgat_h3"
    vocab = {c: i + 1 for i, c in enumerate(sorted({c for cells in train_cells_list for c in cells}))}
    w2v = Word2Vec(
        sentences=train_cells_list,
        vector_size=128 if is_gat else 250,
        window=9 if is_gat else 5,
        min_count=1,
        sg=1,
        hs=int(is_gat),
        negative=5,
        epochs=100 if is_gat else 5,
        workers=1,
        seed=seed,
        sorted_vocab=1,
    )
    matrix = np.stack([w2v.wv[c] for c in vocab])
    rng = np.random.default_rng(seed)
    unk = rng.normal(matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-8)).astype("float32")
    weights = torch.from_numpy(np.vstack([unk, matrix]))

    graph = None
    if is_gat:
        neighbors: dict[int, set[int]] = collections.defaultdict(set)
        for c, idx in vocab.items():
            if not h3.is_valid_cell(c):
                continue
            for nb in h3.grid_disk(c, 1):
                if nb != c and nb in vocab:
                    neighbors[idx].add(vocab[nb])
        for cells in train_cells_list:
            seq = [vocab[c] for c in cells]
            for a, b in zip(seq, seq[1:]):
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
        graph = neighbors

    art_sha = sha256_bytes(weights.numpy().tobytes())
    return vocab, weights, graph, art_sha


def eval_external(model, maker, indices: np.ndarray, batchsz: int, labels: torch.Tensor, gat: bool):
    model.eval()
    pieces = []
    with torch.inference_mode():
        for i in range(0, len(indices), batchsz):
            inp = maker.make(indices[i : i + batchsz])
            logits = model(*inp) if gat else model(inp)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite evaluation logits")
            pieces.append(logits.cpu())
    all_logits = torch.cat(pieces, dim=0)
    ranks = torch.argsort(all_logits, dim=1, descending=True, stable=True)
    truth = labels[indices].cpu().numpy()
    best = ranks[:, 0].numpy()
    return (
        all_logits,
        ranks,
        {
            "acc1": float((best == truth).mean()),
            "acc5": float((ranks[:, :5].numpy() == truth[:, None]).any(axis=1).mean()),
            "macro_f1": float(
                f1_score(truth, best, labels=np.arange(ranks.shape[1]), average="macro", zero_division=0)
            ),
        },
    )


def run_external_one(cohort_key: str, model_slug: str, seed: int, epochs: int = 30, force: bool = False) -> dict:
    t0 = time.monotonic()
    info = resolve_cohort_paths(cohort_key)
    gat = model_slug == "tulmgat_h3"
    model_display = "TULMGAT-H3" if gat else "TULER-BiLSTM"
    out_dir = fit_dir(info["split_scope"], cohort_key, model_slug, seed)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = __import__("json").loads(manifest_path.read_text())
        if existing.get("status") == "complete" and (out_dir / "predictions.csv").exists():
            verify_and_score_predictions(out_dir / "predictions.csv")
            print(f"[SKIP COMPLETE] {cohort_key} {model_slug} seed={seed}", flush=True)
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    rows = read_tsv_rows(info["observed_tsv"])
    splits = {s: np.asarray([i for i, r in enumerate(rows) if r["split"] == s], dtype=np.int64) for s in ("train", "val", "test")}
    train_rows = [rows[int(i)] for i in splits["train"]]
    assert all(r["split"] == "train" for r in train_rows)

    users = sorted({r["user"] for r in train_rows})
    user_map = {u: i for i, u in enumerate(users)}
    labels = torch.tensor([user_map[r["user"]] for r in rows], dtype=torch.long, device=device)

    train_cells = [tuple(r["sequence"].split()) for r in train_rows]
    vocab, weights, graph, train_art_sha = fit_external_train_artifacts(train_cells, model_slug, seed)
    tokens = [[vocab.get(c, 0) for c in r["sequence"].split()] for r in rows]

    if gat:
        assert graph is not None
        model = GATmodel(
            len(users),
            hidden_channels2=120,
            input_size=128,
            hidden_size=32,
            n_head=12,
            output_size=64,
        ).to(device)
        maker = GraphBatches(tokens, graph, weights, device)
    else:
        model = Tuler(weights, len(users)).to(device)
        maker = RecurrentBatches(tokens, device)

    batchsz = 96 if gat else 64
    lr = 0.0025 if gat else 0.00095
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    prep_seconds = time.monotonic() - t0

    # Batch/order invariance check on val[:8]
    probe = splits["val"][:8]
    l_fwd, _, _ = eval_external(model, maker, probe, batchsz, labels, gat)
    l_rev, _, _ = eval_external(model, maker, probe[::-1].copy(), batchsz, labels, gat)
    invariance_delta = float((l_fwd - l_rev.flip(0)).abs().max().item())
    assert invariance_delta < 1e-4, f"Invariance delta too high: {invariance_delta}"

    best, best_epoch = -1.0, -1
    best_state = None
    history = []
    t_train = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(splits["train"])
        running_loss = torch.zeros((), device=device)
        for start in range(0, len(order), batchsz):
            ix = order[start : start + batchsz]
            inputs = maker.make(ix)
            opt.zero_grad(set_to_none=True)
            logits = model(*inputs) if gat else model(inputs)
            loss = criterion(logits, labels[ix])
            loss.backward()
            opt.step()
            running_loss += loss.detach() * len(ix)
        _, _, val_m = eval_external(model, maker, splits["val"], batchsz, labels, gat)
        val_m.update(epoch=epoch, train_loss=float(running_loss.item() / len(order)))
        if not math.isfinite(val_m["train_loss"]):
            raise ValueError("Nonfinite train loss")
        history.append(val_m)
        if val_m["macro_f1"] > best:
            best, best_epoch = val_m["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not gat:
            for pg in opt.param_groups:
                pg["lr"] = lr * (0.88 ** (epoch - 1))

    train_seconds = time.monotonic() - t_train
    assert best_state is not None
    best_path = out_dir / "best.pt"
    torch.save({"state_dict": best_state, "epoch": best_epoch}, best_path)
    model.load_state_dict(best_state)

    # Evaluate held-out test strictly ONCE
    _, ranks, _ = eval_external(model, maker, splits["test"], batchsz, labels, gat)
    test_evaluations = 1
    ranklist = ranks[:, :5].tolist()
    pred_path = out_dir / "predictions.csv"
    row_ids = [rows[int(i)]["row_id"] for i in splits["test"]]
    gold_users = [rows[int(i)]["user"] for i in splits["test"]]
    top5_users = [[users[int(j)] for j in top] for top in ranklist]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    manifest = {
        "status": "complete",
        "split_scope": info["split_scope"],
        "track": "spatial",
        "cohort": cohort_key,
        "model_slug": model_slug,
        "model_display": model_display,
        "seed": seed,
        "deterministic": False,
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "validation_macro_f1": best,
        "validation_macro_f1_pct": 100.0 * best,
        **verified,
        "users": len(users),
        "train_vocab": len(vocab),
        "split_counts": {s: int(len(ids)) for s, ids in splits.items()},
        "epoch_history": history,
        "word2vec": {
            "vector_size": int(weights.shape[1]),
            "window": 9 if gat else 5,
            "epochs": 100 if gat else 5,
            "sg": 1,
            "hs": int(gat),
            "negative": 5,
            "workers": 1,
            "seed": seed,
        },
        "lr": lr,
        "batch_size": batchsz,
        "train_artifacts_sha256": train_art_sha,
        "leak_free_verified": True,
        "test_evaluations": test_evaluations,
        "batch_order_invariance_max_delta": invariance_delta,
        "observed_sha256": info["observed_sha256"],
        "register_sha256": info["register_sha256"],
        "checkpoint_sha256": sha256_file(best_path),
        "predictions_relpath": rel(pred_path),
        "upstream_commit": TULMGAT_REVISION if gat else SHI_REVISION,
        "source_sha256": {
            "run_external_chronological.py": sha256_file(Path(__file__)),
            "external_models.py": sha256_file(VENDOR_DIR / "external_models.py"),
        },
        "seconds_preprocess": prep_seconds,
        "seconds_training": train_seconds,
        "runtime_seconds": time.monotonic() - t0,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    save_json_atomic(manifest_path, manifest)
    print(
        f"[DONE {model_display}] {cohort_key:23s} s={seed} ep={best_epoch:2d} "
        f"val={100*best:6.2f}% test_F1={verified['macro_f1_pct']:6.2f}% acc1={verified['acc1_pct']:6.2f}% "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return manifest


def encode_cls_padded(values: list[str], vocabulary: dict[str, int], width: int) -> list[int]:
    ids = [1] + [vocabulary.get(val, 2) for val in values[: width - 1]]
    return ids + [0] * (width - len(ids))


def fit_stnova_train_artifacts(
    train_obs_cells: list[list[str]],
    train_pois: list[list[str]],
    train_routes: list[list[str]],
) -> tuple[dict[str, int], dict[str, int], int, np.ndarray, str]:
    """Fit cell_ids, poi_ids, sequence_width, and routed skip-gram embeddings strictly on train."""
    cells_train = sorted({v for seq in train_obs_cells for v in seq})
    cell_ids = {v: i for i, v in enumerate(SPECIAL + cells_train)}
    poi_ids = {v: i for i, v in enumerate(SPECIAL + sorted({p for seq in train_pois for p in seq}))}
    sequence_width = 1 + max(len(seq) for seq in train_obs_cells)
    w2v = Word2Vec(
        train_routes,
        sg=1,
        vector_size=512,
        window=60,
        negative=5,
        min_count=1,
        epochs=5,
        workers=1,
        seed=1,
        sample=1e-3,
    )
    vectors = np.zeros((len(cell_ids), 512), dtype=np.float32)
    for cell in cells_train:
        if cell in w2v.wv:
            vectors[cell_ids[cell]] = w2v.wv[cell]
    art_sha = sha256_bytes(vectors.tobytes() + f"|p={len(poi_ids)}|w={sequence_width}".encode("utf-8"))
    return cell_ids, poi_ids, sequence_width, vectors, art_sha


def run_stnova_one(cohort_key: str, seed: int, epochs: int = 30, force: bool = False) -> dict:
    t0 = time.monotonic()
    info = resolve_cohort_paths(cohort_key)
    model_slug = "tulhor_st_nova"
    model_display = "TULHOR ST-NOVA"
    out_dir = fit_dir(info["split_scope"], cohort_key, model_slug, seed)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = __import__("json").loads(manifest_path.read_text())
        if existing.get("status") == "complete" and (out_dir / "predictions.csv").exists():
            verify_and_score_predictions(out_dir / "predictions.csv")
            print(f"[SKIP COMPLETE] {cohort_key} {model_slug} seed={seed}", flush=True)
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    obs_rows = read_tsv_rows(info["observed_tsv"])
    assert info["routed_tsv"] is not None
    rtd_rows = read_tsv_rows(info["routed_tsv"])
    for a, b in zip(obs_rows, rtd_rows, strict=True):
        assert (a["row_id"], a["user"], a["split"]) == (b["row_id"], b["user"], b["split"])

    clocks, pois, raw_sha = load_stbert_clocks_and_pois(cohort_key, obs_rows)
    splits = {s: np.asarray([i for i, r in enumerate(obs_rows) if r["split"] == s], dtype=np.int64) for s in ("train", "val", "test")}
    train_idx = splits["train"]

    classes = sorted({obs_rows[int(i)]["user"] for i in train_idx})
    assert len(classes) == 108 and set(classes) == {r["user"] for r in obs_rows}
    class_map = {u: i for i, u in enumerate(classes)}

    prep_t0 = time.monotonic()
    cell_ids, poi_ids, sequence_width, vectors, train_art_sha = fit_stnova_train_artifacts(
        [obs_rows[int(i)]["sequence"].split() for i in train_idx],
        [pois[int(i)] for i in train_idx],
        [rtd_rows[int(i)]["sequence"].split() for i in train_idx],
    )
    assert np.isfinite(vectors).all() and np.median(np.linalg.norm(vectors[3:], axis=1)) > 0.1
    prep_seconds = time.monotonic() - prep_t0

    cell_arr = np.array(
        [encode_cls_padded(r["sequence"].split(), cell_ids, sequence_width) for r in obs_rows],
        dtype=np.int64,
    )
    poi_arr = np.array([encode_cls_padded(p, poi_ids, sequence_width) for p in pois], dtype=np.int64)
    time_arr = np.zeros((len(obs_rows), sequence_width), dtype=np.float32)
    for i, ts in enumerate(clocks):
        trunc = ts[: sequence_width - 1]
        time_arr[i, 1 : len(trunc) + 1] = trunc
    y_arr = np.array([class_map[r["user"]] for r in obs_rows], dtype=np.int64)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    cell_t = torch.as_tensor(cell_arr, device=device, dtype=torch.long)
    poi_t = torch.as_tensor(poi_arr, device=device, dtype=torch.long)
    times_t = torch.as_tensor(time_arr, device=device, dtype=torch.float32)
    y_t = torch.as_tensor(y_arr, device=device, dtype=torch.long)
    train_t = torch.as_tensor(splits["train"], device=device)
    val_t = torch.as_tensor(splits["val"], device=device)
    test_t = torch.as_tensor(splits["test"], device=device)

    model = NativeSTNOVA(torch.from_numpy(vectors), len(poi_ids), len(classes), sequence_width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-5, fused=True)
    counts = y_t[train_t].bincount(minlength=len(classes)).float()
    cb_weights = (1.0 - 0.999) / (1.0 - torch.pow(0.999, counts))
    cb_weights *= len(classes) / cb_weights.sum()

    @torch.inference_mode()
    def infer_logits(index_t: torch.Tensor) -> torch.Tensor:
        model.eval()
        return torch.cat([model(cell_t[b], poi_t[b], times_t[b]) for b in index_t.split(128)], dim=0)

    # Batch/order invariance check on val[:8]
    probe_t = val_t[:8]
    lf = infer_logits(probe_t)
    lr_rev = infer_logits(probe_t.flip(0)).flip(0)
    invariance_delta = float((lf - lr_rev).abs().max().item())
    assert invariance_delta < 1e-4, f"ST-NOVA invariance delta: {invariance_delta}"

    history = []
    best_score, best_epoch = -1.0, 0
    best_weights = None
    received = train_t.numel()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        for batch in train_t[torch.randperm(received, device=device)].split(12):
            opt.zero_grad(set_to_none=True)
            logits = model(cell_t[batch], poi_t[batch], times_t[batch])
            loss = F.cross_entropy(logits, F.one_hot(y_t[batch], len(classes)).float(), weight=cb_weights)
            loss.backward()
            opt.step()
        val_logits = infer_logits(val_t)
        val_preds = torch.argsort(val_logits, dim=-1, descending=True, stable=True)[:, 0].cpu().numpy()
        score = float(
            f1_score(
                y_t[val_t].cpu().numpy(),
                val_preds,
                labels=np.arange(len(classes)),
                average="macro",
                zero_division=0,
            )
        )
        if score > best_score:
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_score, best_epoch = score, epoch
        history.append({"epoch": epoch, "val_macro_f1": score, "seconds": time.monotonic() - ep_t0})

    assert best_weights is not None
    best_path = out_dir / "best.pt"
    torch.save({"state_dict": best_weights, "epoch": best_epoch}, best_path)
    model.load_state_dict(best_weights)

    # Score held-out test strictly ONCE
    test_logits = infer_logits(test_t)
    test_evaluations = 1
    ranked = torch.argsort(test_logits, dim=-1, descending=True, stable=True)[:, :5].cpu().numpy()
    pred_path = out_dir / "predictions.csv"
    row_ids = [obs_rows[int(i)]["row_id"] for i in splits["test"]]
    gold_users = [obs_rows[int(i)]["user"] for i in splits["test"]]
    top5_users = [[classes[int(j)] for j in r] for r in ranked]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, classes)

    manifest = {
        "status": "complete",
        "split_scope": info["split_scope"],
        "track": "context_enriched",
        "cohort": cohort_key,
        "model_slug": model_slug,
        "model_display": model_display,
        "seed": seed,
        "deterministic": False,
        "features": [
            "observed H3 resolution 8",
            "POI ID (train-only vocab)",
            "seconds of day",
            "sinusoidal position",
            "training-only routed H3 skip-gram (512d)",
        ],
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "validation_macro_f1": best_score,
        "validation_macro_f1_pct": 100.0 * best_score,
        **verified,
        "users": len(classes),
        "split_counts": {s: int(len(ids)) for s, ids in splits.items()},
        "width_including_cls": sequence_width,
        "heldout_rows_truncated_to_train_width": int(
            sum(len(obs_rows[int(i)]["sequence"].split()) >= sequence_width for s in ("val", "test") for i in splits[s])
        ),
        "training_history": history,
        "architecture": {
            "embedding": 512,
            "head_width": 256,
            "heads": 16,
            "encoder_layers": 1,
            "dropout": 0.1,
            "class_balance_beta": 0.999,
        },
        "optimizer": "Adam, lr=2e-5, batch size 12",
        "train_artifacts_sha256": train_art_sha,
        "leak_free_verified": True,
        "test_evaluations": test_evaluations,
        "batch_order_invariance_max_delta": invariance_delta,
        "observed_sha256": info["observed_sha256"],
        "routed_sha256": info["routed_sha256"],
        "source_csv_sha256": raw_sha,
        "register_sha256": info["register_sha256"],
        "checkpoint_sha256": sha256_file(best_path),
        "predictions_relpath": rel(pred_path),
        "source_sha256": {
            "run_external_chronological.py": sha256_file(Path(__file__)),
            "stnova_model.py": sha256_file(VENDOR_DIR / "stnova_model.py"),
        },
        "preparation_seconds": prep_seconds,
        "runtime_seconds": time.monotonic() - t0,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    save_json_atomic(manifest_path, manifest)
    print(
        f"[DONE ST-NOVA] {cohort_key:23s} s={seed} ep={best_epoch:2d} "
        f"val={100*best_score:6.2f}% test_F1={verified['macro_f1_pct']:6.2f}% acc1={verified['acc1_pct']:6.2f}% "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return manifest


def dispatch(cohort: str, method: str, seed: int, force: bool = False) -> dict:
    if method in ("tuler_bilstm", "tulmgat_h3"):
        return run_external_one(cohort, method, seed, force=force)
    if method == "tulhor_st_nova":
        return run_stnova_one(cohort, seed, force=force)
    raise ValueError(method)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-id", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--cohort", type=str, default=None)
    p.add_argument("--method", choices=("tuler_bilstm", "tulmgat_h3", "tulhor_st_nova"), default=None)
    p.add_argument("--seed", type=int, default=42)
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
            out = fit_dir(info["split_scope"], c, m, s)
            with claim_fit_lock(out, blocking=False) as got:
                if got:
                    dispatch(c, m, s, force=args.force)
                else:
                    print(f"[SKIP LOCKED] {c} {m} s={s}", flush=True)
    else:
        assert args.cohort is not None and args.method is not None
        info = resolve_cohort_paths(args.cohort)
        out = fit_dir(info["split_scope"], args.cohort, args.method, args.seed)
        with claim_fit_lock(out, blocking=False) as got:
            if got:
                dispatch(args.cohort, args.method, args.seed, force=args.force)
            else:
                print(f"[SKIP LOCKED] {args.cohort} {args.method} s={args.seed}", flush=True)


if __name__ == "__main__":
    main()
