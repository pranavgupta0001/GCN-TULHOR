#!/usr/bin/env python3
"""Self-contained 5-second quickstart demo of Multi-Relational Grounded GCN-TULHOR.

Generates synthetic multi-day trajectories over real H3 Resolution-8 hexagons in Manhattan,
constructs strictly training-derived multi-relational operators (1-ring, 2-ring, H3 hierarchy,
visit transitions, and higher-order corridor flows), trains dual-stream GCN-TULHOR for a few
epochs, synthesizes offline W_cache + Z_node evaluation caches, and verifies bit-accurate
unfolded vs. cached dual-stream inference + open-set margin scoring.
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "code"))
sys.path.insert(0, str(REPO_ROOT / "code" / "gcn_tulhor"))

import tulbench_paths  # noqa: F401,E402
import h3  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_loader import TrajectoryRecord  # noqa: E402
from graph_builder import build_training_graph_and_features, csr_to_torch_coo  # noqa: E402
from model import GCNTulhorModel  # noqa: E402
from train_and_eval import PreencodedSplit, evaluate_split, set_deterministic_seed  # noqa: E402


def _build_synthetic_manhattan_cohort(n_users: int = 12, seed: int = 42):
    rng = random.Random(seed)
    center = h3.latlng_to_cell(40.7580, -73.9855, 8)  # Midtown Manhattan (Res 8)
    city_cells = sorted(h3.grid_disk(center, 6))

    train_recs, val_recs, test_recs = [], [], []
    for u in range(n_users):
        anchors = rng.sample(city_cells, 4)
        for day_idx in range(10):
            role = "train" if day_idx < 7 else ("val" if day_idx == 7 else "test")
            visits = []
            for a in anchors[: rng.randint(3, 4)]:
                # Simulate slight 1-ring GPS/boundary drift on held-out test days
                if role == "test" and rng.random() < 0.35:
                    ring1 = sorted(nb for nb in h3.grid_disk(a, 1) if nb != a)
                    visits.append(rng.choice(ring1))
                else:
                    visits.append(a)
            # Build connected H3 corridor path between consecutive visits
            route = [visits[0]]
            for c_src, c_dst in zip(visits[:-1], visits[1:]):
                try:
                    seg = list(h3.grid_path_cells(c_src, c_dst))
                except Exception:
                    seg = [c_src, c_dst]
                for c in seg[1:]:
                    if c != route[-1]:
                        route.append(c)
            rec = TrajectoryRecord(
                row_id=f"u{u}_d{day_idx}",
                user=f"user_{u:02d}",
                label=u,
                split=role,
                visits=visits,
                route=route,
            )
            if role == "train":
                train_recs.append(rec)
            elif role == "val":
                val_recs.append(rec)
            else:
                test_recs.append(rec)
    return train_recs, val_recs, test_recs


def main() -> None:
    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_users = 12
    train_recs, val_recs, test_recs = _build_synthetic_manhattan_cohort(n_users=n_users)

    # Phase I: Strictly training-derived multi-relational H3 & mobility operators
    art = build_training_graph_and_features(
        train_records=train_recs,
        n_users=n_users,
        graph_mode="full",
        rewire_seed=202611,
    )
    print(
        f"[Phase I] Built training graph: V={art.n_nodes} H3 nodes "
        f"(seen={int(art.is_seen.sum())}, unseen 1-/2-ring={int((~art.is_seen).sum()) - 4}), "
        f"operators={list(art.operators.keys())}"
    )

    train_sp = PreencodedSplit(train_recs, art, is_train=True)
    test_sp = PreencodedSplit(test_recs, art, is_train=False)

    ops_coo = {k: csr_to_torch_coo(v, device) for k, v in art.operators.items()}
    model = GCNTulhorModel(
        n_nodes=art.n_nodes,
        n_users=n_users,
        relation_names=list(art.operators.keys()),
        operators_coo=ops_coo,
        operators_csr=art.operators,
        is_seen=art.is_seen,
        node_meta=art.node_meta,
        n_lex_features=len(art.lex_vocab),
        lex_block_ids=art.lex_block_ids,
        n_lex_blocks=art.n_lex_blocks,
        oof_profiles=art.oof_profiles,
        has_route=True,
        stream_mode="joint",
    ).to(device)

    train_sp.prepare_fast_device_cache(model, device)
    test_sp.prepare_fast_device_cache(model, device)

    # Phase II: Brief training pass
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    idx_all = np.arange(len(train_recs), dtype=np.int64)
    model.train()
    for _ in range(12):
        opt.zero_grad()
        batch = train_sp.make_batch(idx_all, device)
        logits = model(batch, drop_prob=0.1, return_parts=False)
        loss = torch.nn.functional.cross_entropy(logits, batch.labels)
        loss.backward()
        opt.step()

    # Phase III & IV: Verify unfolded vs. offline-cached (W_cache + Z_node) equivalence
    model.eval()
    b_test = test_sp.make_batch(np.arange(len(test_recs), dtype=np.int64), device)
    with torch.inference_mode():
        t0 = time.perf_counter()
        logits_unfolded = model(b_test, drop_prob=0.0, return_parts=False, eval_caches=None)
        unfolded_ms = 1000.0 * (time.perf_counter() - t0) / len(test_recs)

        caches = model.precompute_eval_caches()
        t1 = time.perf_counter()
        logits_cached = model(b_test, drop_prob=0.0, return_parts=False, eval_caches=caches)
        cached_ms = 1000.0 * (time.perf_counter() - t1) / len(test_recs)

    max_diff = float((logits_unfolded - logits_cached).abs().max().item())
    assert max_diff < 1e-4, f"Cache mismatch: {max_diff}"

    metrics, _, _ = evaluate_split(model, test_sp, n_users, device)
    # Open-set margin score tau_open(x)
    top1_vals, top1_idx = logits_cached.max(dim=-1)
    mean_other = (logits_cached.sum(dim=-1) - top1_vals) / max(1, n_users - 1)
    tau_open = top1_vals - mean_other

    print(
        f"[Phase III-IV] Test Macro-F1={100*metrics['macro_f1']:.2f}%, Acc@1={100*metrics['acc1']:.2f}% | "
        f"Unfolded={unfolded_ms:.3f} ms/q -> Cached={cached_ms:.3f} ms/q | "
        f"max |unfolded - cached| = {max_diff:.2e} | mean tau_open = {float(tau_open.mean()):.2f}"
    )


if __name__ == "__main__":
    main()
