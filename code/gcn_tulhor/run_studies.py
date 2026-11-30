"""Comprehensive  Empirical Suite (`run_studies.py`).

Executes five high-impact methodological, systems, and human-mobility studies:
  1. `scarcity`     : Enrollment history sweep k in {1, 2, 3, 5, 10, all} days/user (NYC-108, Tokyo-108; 5 seeds)
  2. `perturbation` : Spatial 1-ring H3 boundary perturbation p in {0, 0.25, 0.5, 0.75, 1.0} (NYC-108, Tokyo-108; 5 seeds)
  3. `openset`      : Open-set identification (15% unknown intruders held out; AUROC, FPR@95, OSCR; 5 seeds)
  4. `scaling`      : Roster-scale & W_cache systems scaling (108 -> 335 -> 800 -> 1,082 NYC users & 9,489 T-Drive taxis)
  5. `privacy`      : Quantitative mobility privacy audit (k-user cell suppression, H3 coarsening Res 9->6,
                      planar Laplace geo-indistinguishability coordinate noise, and sub-daily pseudonym rotation)

"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import ast
import collections
import copy
import csv
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import time
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_info

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code"))

from tulbench_paths import get_precision_archive_root, get_stbert_dataset_root  # noqa: E402
import h3  # noqa: E402
from data_loader import DatasetBundle, TrajectoryRecord, _parse_utc_date, load_dataset  # noqa: E402
from graph_builder import (  # noqa: E402
    N_SPECIAL,
    build_training_graph_and_features,
    csr_to_torch_coo,
)
from model import GCNTulhorModel  # noqa: E402
from train_and_eval import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    PreencodedSplit,
    compute_metrics,
    evaluate_split,
    multiclass_squared_hinge,
    save_json_atomic,
    set_deterministic_seed,
    supervised_contrastive_loss,
    update_ema,
)

# Earlier protocols used different coarse hop initializers, profiles, selection, or timings.
INTERNAL_DIR = DEFAULT_RESULTS_DIR / "internal_studies" / "v4"
SCALING_RESULTS_DIR = INTERNAL_DIR / "scaling"
_CLUSTER_PATH_RE = re.compile(r"(?:/" + "work/hdd/|/" + "scratch/|/" + "u/[A-Za-z0-9_.-]+)")


def write_public_csv(filename: str, rows: List[dict]) -> None:
    if not rows:
        return
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_RESULTS_DIR / filename
    tmp = out_path.with_suffix(f".tmp.{os.getpid()}.csv")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    txt = tmp.read_text(encoding="utf-8")
    if _CLUSTER_PATH_RE.search(txt):
        raise RuntimeError(f"Cluster path detected in {filename}")
    tmp.replace(out_path)
    print(f"[AGGREGATE] Saved {len(rows)} rows -> {out_path}", flush=True)


def paired_day_bootstrap_ci(
    y_true: np.ndarray,
    preds_a: List[np.ndarray],
    preds_b: List[np.ndarray],
    n_users: int,
    draws: int = 5000,
    seed: int = 20261125,
) -> Tuple[float, float, float]:
    """Exact 5,000-draw within-user day bootstrap with full confusion-matrix recomputation."""
    rng = np.random.default_rng(seed)
    n_days = len(y_true)
    w = np.empty((draws, n_days), dtype=np.int16)
    for u in range(n_users):
        idx = np.flatnonzero(y_true == u)
        if len(idx) > 0:
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=draws)

    def _eval(p_list: List[np.ndarray]) -> Tuple[float, np.ndarray]:
        pts, series = [], []
        ones = np.ones(n_days, dtype=np.int16)
        ntrue = np.bincount(y_true, minlength=n_users)
        for p in p_list:
            pts.append(float(100.0 * f1_score(y_true, p, labels=np.arange(n_users), average="macro", zero_division=0)))
            pred_mat = sp.csr_matrix((ones, (np.arange(n_days), p)), shape=(n_days, n_users))
            hit_mat = sp.csr_matrix(((y_true == p).astype(np.int16), (np.arange(n_days), p)), shape=(n_days, n_users))
            pred_cnt = pred_mat.T.dot(w.T).T
            tp_cnt = hit_mat.T.dot(w.T).T
            denom = ntrue + pred_cnt
            f1_d = np.divide(200.0 * tp_cnt, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0).mean(axis=1)
            series.append(f1_d)
        return float(np.mean(pts)), np.mean(series, axis=0)

    pt_a, da = _eval(preds_a)
    pt_b, db = _eval(preds_b)
    lo, hi = np.quantile(da - db, [0.025, 0.975])
    return pt_a - pt_b, float(lo), float(hi)


def fit_gcn_bundle(
    bundle: DatasetBundle,
    graph_mode: str,
    seed: int,
    device: torch.device,
    epochs: int = 22,
    batch_size: int = 192,
    precomputed_prep: Optional[Tuple[GraphArtifacts, PreencodedSplit, PreencodedSplit, float]] = None,
) -> Tuple[GCNTulhorModel, GraphArtifacts, dict]:
    """Train GCNTulhorModel strictly on bundle.train, selecting checkpoint strictly on bundle.val."""
    from torch.nn import functional as F

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    n_users = len(bundle.users)
    if precomputed_prep is not None:
        art, train_split, val_split, prep_sec = precomputed_prep
    else:
        prep_sec = 0.0
        set_deterministic_seed(seed)
        art = build_training_graph_and_features(
            train_records=bundle.train,
            n_users=n_users,
            graph_mode=graph_mode,
            rewire_seed=202611 + 17 * seed,
        )
        train_split = PreencodedSplit(bundle.train, art, is_train=True)
        val_split = PreencodedSplit(bundle.val, art, is_train=False)
    ops_coo = {k: csr_to_torch_coo(v, device) for k, v in art.operators.items()}
    n_fine = (len(art.fine_vocab) + N_SPECIAL) if art.fine_vocab is not None else 0
    n_pois = (len(art.poi_vocab) + 2) if art.poi_vocab is not None else 0
    n_cats = (len(art.cat_vocab) + 2) if art.cat_vocab is not None else 0

    set_deterministic_seed(seed)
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
        has_route=bundle.has_route,
        n_fine_nodes=n_fine,
        n_pois=n_pois,
        n_cats=n_cats,
    ).to(device)
    ema_dev = torch.device("cpu") if n_users >= 2000 else device
    ema_model = copy.deepcopy(model).to(ema_dev)
    ema_model.eval()

    train_split.prepare_fast_device_cache(model, device)
    val_split.prepare_fast_device_cache(model, device)

    disc_names = {"w_cell_visit", "w_cell_end", "w_cell_route", "w_cell_fine", "w_lex", "b_disc"}
    disc_params = [p for n, p in model.named_parameters() if p.requires_grad and any(n.endswith(d) for d in disc_names)]
    net_params = [p for n, p in model.named_parameters() if p.requires_grad and not any(n.endswith(d) for d in disc_names)]
    disc_lr = 6.5e-3 if n_users >= 2000 else 4.5e-3
    net_lr = 3.5e-3 if n_users >= 2000 else 2.6e-3
    optimizer = torch.optim.AdamW(
        [
            {"params": disc_params, "lr": disc_lr, "weight_decay": 1.8e-2},
            {"params": net_params, "lr": net_lr, "weight_decay": 1.2e-2},
        ],
        fused=(device.type == "cuda"),
    )

    max_bsz = 512 if n_users >= 2000 else batch_size
    eff_bsz = min(max_bsz, max(32, train_split.n // 16))
    n_batches = max(1, math.ceil(train_split.n / eff_bsz))
    tot_steps = epochs * n_batches
    warm = min(3 * n_batches, max(1, tot_steps // 5))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st + 1) / warm if st < warm else 0.05 + 0.475 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm))),
    )

    cls_counts = np.bincount(train_split.labels.numpy(), minlength=n_users).astype(np.float32)
    cb_w = (1.0 - 0.99) / (1.0 - np.power(0.99, np.maximum(cls_counts, 1.0)))
    cb_w = torch.as_tensor(cb_w / cb_w.mean(), dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed + 10007)
    best_key = (-1.0, -1.0, -1)
    best_state = None
    best_val = {}
    val_check_eps = (8, 14, 18, 21, 22) if n_users >= 2000 else (1, 4, 8, 12, 15, 18, 20, 21, 22)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_split.n)
        for b0 in range(0, train_split.n, eff_bsz):
            batch = train_split.make_batch(perm[b0 : b0 + eff_bsz], device=device)
            y = batch.labels
            s_joint, s_disc, s_rel, s_seq, z_sc = model(batch, drop_prob=0.15, return_parts=True)
            margin_y = 0.35 * F.one_hot(y, num_classes=n_users).float()
            loss_joint = 0.55 * F.cross_entropy(s_joint - margin_y, y, weight=cb_w, label_smoothing=0.03) + 0.45 * multiclass_squared_hinge(s_joint, y, 1.0)
            loss_disc = 0.5 * F.cross_entropy(s_disc - margin_y, y, weight=cb_w, label_smoothing=0.03) + 0.5 * multiclass_squared_hinge(s_disc, y, 1.0)
            loss_rel = F.cross_entropy(s_rel, y, weight=cb_w)
            loss_seq = F.cross_entropy(s_seq, y, weight=cb_w, label_smoothing=0.05)
            loss_sc = supervised_contrastive_loss(z_sc, y)
            l2_d = sum(torch.linalg.vector_norm(p).square() for p in disc_params) * (0.35 / max(100, train_split.n))
            loss = loss_joint + 0.30 * loss_disc + 0.08 * loss_rel + 0.45 * loss_seq + 0.12 * loss_sc + l2_d
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            update_ema(ema_model, model, decay=0.985)

        if ep in val_check_eps or ep == epochs:
            if ema_dev != device:
                # Use the accelerator for validation while retaining the CPU EMA.
                tmp_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_model.state_dict())
                try:
                    val_metrics = evaluate_split(model, val_split, n_users, device, cache_full_profiles=False)[0]
                finally:
                    model.load_state_dict(tmp_sd)
                del tmp_sd
            else:
                val_metrics = evaluate_split(ema_model, val_split, n_users, device, cache_full_profiles=False)[0]
            key = (val_metrics["macro_f1"], val_metrics["acc1"], -ep)
            if key > best_key:
                best_key = key
                best_val = dict(val_metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = prep_sec + (time.monotonic() - t0)
    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    eval_net = copy.deepcopy(model).to(device)
    eval_net.load_state_dict(best_state)
    eval_net.eval()
    return eval_net, art, {"train_seconds": train_sec, "peak_cuda_mb": peak_mb, "val_macro_f1": best_val["macro_f1"]}


def fit_sparse_bundle(
    bundle: DatasetBundle,
    device: Optional[torch.device] = None,
) -> Tuple[LinearSVC, List[TfidfVectorizer], dict]:
    """Fit validation-selected TF-IDF (1,2) LinearSVC strictly on bundle.train + bundle.val."""
    t0 = time.monotonic()
    n_users = len(bundle.users)

    def _txts(recs: Sequence[TrajectoryRecord]) -> List[List[str]]:
        v_t = [" ".join(r.visits) or "EMPTY" for r in recs]
        if bundle.has_route:
            r_t = [" ".join(r.route or []) or "EMPTY" for r in recs]
            return [v_t, r_t]
        return [v_t]

    tr_b = _txts(bundle.train)
    vecs = []
    for b in tr_b:
        if n_users >= 2000:
            vec = TfidfVectorizer(
                tokenizer=str.split, token_pattern=None, lowercase=False,
                ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=48000, dtype=np.float32,
            )
        else:
            vec = TfidfVectorizer(
                tokenizer=str.split, token_pattern=None, lowercase=False,
                ngram_range=(1, 2), sublinear_tf=True,
            )
        vec.fit(b)
        vecs.append(vec)

    def _mat(recs: Sequence[TrajectoryRecord]) -> sp.csr_matrix:
        bs = _txts(recs)
        return sp.hstack([v.transform(t) for v, t in zip(vecs, bs)], format="csr") / math.sqrt(len(vecs))

    X_tr = _mat(bundle.train)
    X_va = _mat(bundle.val)
    y_tr = np.array([r.label for r in bundle.train], dtype=np.int64)
    y_va = np.array([r.label for r in bundle.val], dtype=np.int64)

    if n_users >= 2000 and device is not None and device.type == "cuda":
        # Exact GPU primal L2-regularized L2-loss LinearSVC solver in 1,024-class blocks (cuSPARSE CSR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x_tr_gpu = torch.sparse_csr_tensor(
                torch.as_tensor(X_tr.indptr, dtype=torch.int32, device=device),
                torch.as_tensor(X_tr.indices, dtype=torch.int32, device=device),
                torch.as_tensor(X_tr.data.astype(np.float32, copy=False), dtype=torch.float32, device=device),
                size=X_tr.shape,
                device=device,
            )
            X_tr_csc = X_tr.tocsc()
            xt_gpu = torch.sparse_csr_tensor(
                torch.as_tensor(X_tr_csc.indptr, dtype=torch.int32, device=device),
                torch.as_tensor(X_tr_csc.indices, dtype=torch.int32, device=device),
                torch.as_tensor(X_tr_csc.data.astype(np.float32, copy=False), dtype=torch.float32, device=device),
                size=(X_tr.shape[1], X_tr.shape[0]),
                device=device,
            )
        n_feat = X_tr.shape[1]

        best_v = -1.0
        winner = None
        for c_val in (0.5, 1.0):
            coef_all = np.empty((n_users, n_feat), dtype=np.float32)
            inter_all = np.empty(n_users, dtype=np.float32)
            blk = 1024
            for c0 in range(0, n_users, blk):
                c1 = min(n_users, c0 + blk)
                m_cls = c1 - c0
                pos_mask = (y_tr >= c0) & (y_tr < c1)
                pos_r_t = torch.as_tensor(np.flatnonzero(pos_mask), dtype=torch.long, device=device)
                pos_c_t = torch.as_tensor(y_tr[pos_mask] - c0, dtype=torch.long, device=device)

                w_b = torch.zeros((n_feat, m_cls), dtype=torch.float32, device=device, requires_grad=True)
                b_b = torch.full((m_cls,), -1.0, dtype=torch.float32, device=device, requires_grad=True)
                opt_svm = torch.optim.LBFGS(
                    [w_b, b_b],
                    lr=1.0,
                    max_iter=75,
                    history_size=12,
                    tolerance_grad=1e-5,
                    tolerance_change=1e-9,
                    line_search_fn="strong_wolfe",
                )

                def _closure():
                    opt_svm.zero_grad(set_to_none=True)
                    scores_b = torch.sparse.mm(x_tr_gpu, w_b) + b_b.unsqueeze(0)
                    z_s = -scores_b
                    if pos_r_t.numel() > 0:
                        z_s = z_s.clone()
                        z_s[pos_r_t, pos_c_t] = scores_b[pos_r_t, pos_c_t]
                    viol = torch.relu(1.0 - z_s)
                    loss_b = 0.5 * ((w_b * w_b).sum() + (b_b * b_b).sum()) + float(c_val) * (viol * viol).sum()
                    # Analytic sparse gradient matching liblinear intercept_scaling=1.0 exact objective
                    g_s = (2.0 * float(c_val)) * viol
                    if pos_r_t.numel() > 0:
                        g_s = g_s.clone()
                        g_s[pos_r_t, pos_c_t] = -g_s[pos_r_t, pos_c_t]
                    w_b.grad = w_b.detach() + torch.sparse.mm(xt_gpu, g_s)
                    b_b.grad = b_b.detach() + g_s.sum(dim=0)
                    return loss_b

                with torch.no_grad():
                    opt_svm.step(_closure)
                coef_all[c0:c1] = w_b.detach().transpose(0, 1).cpu().numpy()
                inter_all[c0:c1] = b_b.detach().cpu().numpy()

            clf_pack = LinearSVC(C=c_val, random_state=42)
            clf_pack.classes_ = np.arange(n_users, dtype=np.int64)
            clf_pack.coef_ = coef_all
            clf_pack.intercept_ = inter_all
            va_preds = (X_va @ clf_pack.coef_.T + clf_pack.intercept_).argmax(axis=1)
            vf1 = float(f1_score(y_va, va_preds, labels=np.arange(n_users), average="macro", zero_division=0))
            if vf1 > best_v:
                best_v = vf1
                winner = clf_pack

        del x_tr_gpu, xt_gpu
        torch.cuda.empty_cache()
        assert winner is not None
        return winner, vecs, {"train_seconds": time.monotonic() - t0, "val_macro_f1": best_v}

    if n_users >= 2000:
        from sklearn.multiclass import OneVsRestClassifier
        best_v = -1.0
        winner = None
        for c_val in (0.5, 1.0):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ovr = OneVsRestClassifier(
                    LinearSVC(C=c_val, max_iter=1000, tol=1e-3, random_state=42, dual=True),
                    n_jobs=min(12, os.cpu_count() or 8),
                )
                ovr.fit(X_tr, y_tr)
            clf_pack = LinearSVC(C=c_val, random_state=42)
            clf_pack.classes_ = ovr.classes_
            clf_pack.coef_ = np.vstack([est.coef_ for est in ovr.estimators_]).astype(np.float32, copy=False)
            clf_pack.intercept_ = np.concatenate([est.intercept_ for est in ovr.estimators_]).astype(np.float32, copy=False)
            vf1 = float(f1_score(y_va, (X_va @ clf_pack.coef_.T + clf_pack.intercept_).argmax(axis=1), labels=np.arange(n_users), average="macro", zero_division=0))
            if vf1 > best_v:
                best_v = vf1
                winner = clf_pack
        assert winner is not None
        return winner, vecs, {"train_seconds": time.monotonic() - t0, "val_macro_f1": best_v}

    from concurrent.futures import ThreadPoolExecutor

    max_it = 1500 if n_users >= 2000 else 4000
    tol_val = 1e-3 if n_users >= 2000 else 1e-4

    def _fit_one_svc(cfg: Tuple[float, Optional[str]]) -> Tuple[float, LinearSVC]:
        c_val, cw = cfg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LinearSVC(C=c_val, class_weight=cw, max_iter=max_it, tol=tol_val, random_state=42, dual="auto")
            clf.fit(X_tr, y_tr)
        vf1 = float(f1_score(y_va, clf.predict(X_va), labels=np.arange(n_users), average="macro", zero_division=0))
        return vf1, clf

    cfgs = [(c_val, cw) for c_val in (0.1, 1.0, 10.0) for cw in (None, "balanced")]
    with ThreadPoolExecutor(max_workers=min(6, len(cfgs))) as pool:
        cand_results = list(pool.map(_fit_one_svc, cfgs))

    best_v = -1.0
    winner = None
    for vf1, clf in cand_results:
        if vf1 > best_v:
            best_v = vf1
            winner = clf
    assert winner is not None
    return winner, vecs, {"train_seconds": time.monotonic() - t0, "val_macro_f1": best_v}


def score_sparse_bundle(clf: LinearSVC, vecs: List[TfidfVectorizer], recs: Sequence[TrajectoryRecord], has_route: bool) -> np.ndarray:
    v_t = [" ".join(r.visits) or "EMPTY" for r in recs]
    bs = [v_t, [" ".join(r.route or []) or "EMPTY" for r in recs]] if has_route else [v_t]
    X = sp.hstack([v.transform(t) for v, t in zip(vecs, bs)], format="csr") / math.sqrt(len(vecs))
    scores = clf.decision_function(X)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return scores


# ---------------------------------------------------------------------------
# Task Builders & Executors for Each of the 5 Studies
# ---------------------------------------------------------------------------

def build_all_study_tasks(study: str) -> List[dict]:
    tasks: List[dict] = []

    if study in ("all", "scarcity"):
        # 1. Enrollment Scarcity Sweep: k in {1, 2, 3, 5, 10, 0 (=all)} days/user
        for cond in ("nyc108_later", "tky108_later"):
            for inp in ("vr", "v"):
                for k_days in (1, 2, 3, 5, 10, 0):
                    tasks.append({"study": "scarcity", "condition": cond, "input_mode": inp, "k_days": k_days, "model": "sparse", "seed": 42})
                    for grp in ("full", "identity", "rewired"):
                        for s in (42, 43, 44, 45, 46):
                            tasks.append({"study": "scarcity", "condition": cond, "input_mode": inp, "k_days": k_days, "model": grp, "seed": s})

    if study in ("all", "perturbation"):
        # 2. Spatial 1-Ring Perturbation Sweep: p in {0, 0.25, 0.50, 0.75, 1.00}
        # One trained model per (city, model, seed) scores all 5 p values at once!
        for cond in ("nyc108_later", "tky108_later"):
            tasks.append({"study": "perturbation", "condition": cond, "model": "sparse", "seed": 42})
            for grp in ("full", "identity", "rewired"):
                for s in (42, 43, 44, 45, 46):
                    tasks.append({"study": "perturbation", "condition": cond, "model": grp, "seed": s})

    if study in ("all", "openset"):
        # 3. Open-Set Identification (15% unknown users held out; 5 seeds)
        for cond in ("nyc108_later", "tky108_later", "tky335_later"):
            for s in (42, 43, 44, 45, 46):
                tasks.append({"study": "openset", "condition": cond, "model": "sparse", "seed": s})
                for grp in ("full",):
                    tasks.append({"study": "openset", "condition": cond, "model": grp, "seed": s})

    if study in ("all", "scaling"):
        # 4. Roster-Scale & Systems Latency Scaling (108, 335, 800, 1082 NYC + 9489 T-Drive; 3 seeds)
        for cond in ("nyc_roster_108", "nyc_roster_335", "nyc_roster_800", "nyc_roster_1082", "tdrive_9489"):
            for sp_s in (0, 1, 2):
                tasks.append({"study": "scaling", "condition": cond, "model": "sparse", "split_seed": sp_s, "seed": 42 + sp_s})
                for grp in ("full",):
                    tasks.append({"study": "scaling", "condition": cond, "model": grp, "split_seed": sp_s, "seed": 42 + sp_s})

    if study in ("all", "privacy"):
        # 5. Four-Defense Quantitative Mobility Privacy Audit (3 seeds 42..44)
        # (5a) k-user cell suppression: k in {1, 2, 5, 10, 20}
        for cond in ("nyc108_later", "tky108_later"):
            for k_sup in (1, 2, 5, 10, 20):
                tasks.append({"study": "privacy", "defense": "k_suppression", "condition": cond, "param": str(k_sup), "model": "sparse", "seed": 42})
                for grp in ("full", "identity"):
                    for s in (42, 43, 44):
                        tasks.append({"study": "privacy", "defense": "k_suppression", "condition": cond, "param": str(k_sup), "model": grp, "seed": s})
        # (5b) H3 spatial coarsening: Res 9 -> 8 -> 7 -> 6
        for cond in ("nyc108_common_r9", "tky108_common_r9"):
            city_tag = "nyc108" if cond.startswith("nyc") else "tky108"
            for res in (9, 8, 7, 6):
                tasks.append({"study": "privacy", "defense": "coarsening", "condition": city_tag, "param": f"res{res}", "model": "sparse", "seed": 42})
                for grp in ("full", "identity"):
                    for s in (42, 43, 44):
                        tasks.append({"study": "privacy", "defense": "coarsening", "condition": city_tag, "param": f"res{res}", "model": grp, "seed": s})
        # (5c) Planar Geo-Indistinguishability Laplace coordinate noise on NYC raw coordinates: b in {0, 50, 100, 250, 500, 1000} m
        for b_m in (0, 50, 100, 250, 500, 1000):
            for s in (42, 43, 44):
                tasks.append({"study": "privacy", "defense": "laplace_noise", "condition": "nyc108_raw", "param": f"{b_m}m", "model": "sparse", "seed": s})
                for grp in ("full", "identity"):
                    tasks.append({"study": "privacy", "defense": "laplace_noise", "condition": "nyc108_raw", "param": f"{b_m}m", "model": grp, "seed": s})
        # (5d) Sub-daily pseudonym rotation windows: W in {24, 12, 6, 3} hours
        for cond in ("nyc108_rich", "tky108_rich"):
            city_tag = cond.replace("_rich", "")
            for win_h in (24, 12, 6, 3):
                tasks.append({"study": "privacy", "defense": "pseudonym_rotation", "condition": city_tag, "param": f"{win_h}h", "model": "sparse", "seed": 42})
                for grp in ("full", "identity"):
                    for s in (42, 43, 44):
                        tasks.append({"study": "privacy", "defense": "pseudonym_rotation", "condition": city_tag, "param": f"{win_h}h", "model": grp, "seed": s})

    return tasks


def _task_out_file(item: dict) -> Path:
    st = item["study"]
    if st == "scarcity":
        return INTERNAL_DIR / "scarcity" / f"{item['condition']}_{item['input_mode']}_k{item['k_days']}_{item['model']}_s{item['seed']}.npz"
    if st == "perturbation":
        return INTERNAL_DIR / "perturbation" / f"{item['condition']}_{item['model']}_s{item['seed']}.npz"
    if st == "openset":
        return INTERNAL_DIR / "openset" / f"{item['condition']}_{item['model']}_s{item['seed']}.json"
    if st == "scaling":
        return SCALING_RESULTS_DIR / f"{item['condition']}_sp{item['split_seed']}_{item['model']}_s{item['seed']}.json"
    if st == "privacy":
        return INTERNAL_DIR / "privacy" / f"{item['defense']}_{item['condition']}_{item['param']}_{item['model']}_s{item['seed']}.json"
    raise ValueError(st)


# ---------------------------------------------------------------------------
# Study 1: Enrollment Scarcity
# ---------------------------------------------------------------------------

def exec_scarcity(item: dict, device: torch.device) -> None:
    out_p = _task_out_file(item)
    if out_p.exists():
        return
    k_opt = item["k_days"] if item["k_days"] > 0 else None
    bundle = load_dataset(item["condition"], input_mode=item["input_mode"], allow_test=True, max_train_days=k_opt)
    n_users = len(bundle.users)
    seen_train = {c for r in bundle.train for c in r.visits if c != "UNK_CELL"}
    tot_v_tok = sum(len(r.visits) for r in bundle.test)
    unseen_v_tok = sum(1 for r in bundle.test for c in r.visits if c not in seen_train)
    unseen_pct = 100.0 * unseen_v_tok / max(1, tot_v_tok)

    y_true = np.array([r.label for r in bundle.test], dtype=np.int64)
    if item["model"] == "sparse":
        clf, vecs, meta = fit_sparse_bundle(bundle, device=device)
        scores = score_sparse_bundle(clf, vecs, bundle.test, bundle.has_route)
        m, ranks = compute_metrics(scores, y_true, n_users)
    else:
        net, art, meta = fit_gcn_bundle(bundle, item["model"], item["seed"], device)
        test_sp = PreencodedSplit(bundle.test, art, is_train=False)
        test_sp.prepare_fast_device_cache(net, device)
        m, ranks, _ = evaluate_split(net, test_sp, n_users, device)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        y_true=y_true,
        pred1=ranks[:, 0],
        macro_f1_pct=100.0 * m["macro_f1"],
        acc1_pct=100.0 * m["acc1"],
        acc5_pct=100.0 * m["acc5"],
        train_rows=len(bundle.train),
        unseen_visit_pct=unseen_pct,
    )
    tmp.replace(out_p)
    print(f"[SCARCITY] {item['condition']} {item['input_mode']} k={item['k_days']} {item['model']} s={item['seed']} -> F1={100*m['macro_f1']:.2f}% (unseen={unseen_pct:.1f}%)", flush=True)


# ---------------------------------------------------------------------------
# Study 2: Spatial 1-Ring Perturbation
# ---------------------------------------------------------------------------

def _perturb_visits_1ring(records: Sequence[TrajectoryRecord], prob: float, seed: int) -> List[TrajectoryRecord]:
    if prob <= 0.0:
        return list(records)
    rng = random.Random(seed)
    out = []
    for rec in records:
        new_v = []
        for c in rec.visits:
            if h3.is_valid_cell(c) and rng.random() < prob:
                nbs = sorted(nb for nb in h3.grid_disk(c, 1) if nb != c)
                new_v.append(rng.choice(nbs) if nbs else c)
            else:
                new_v.append(c)
        out.append(copy.replace(rec, visits=new_v, route=None) if hasattr(copy, "replace") else TrajectoryRecord(
            row_id=rec.row_id, user=rec.user, label=rec.label, split=rec.split,
            visits=new_v, route=None, source_row=rec.source_row,
        ))
    return out


def exec_perturbation(item: dict, device: torch.device) -> None:
    out_p = _task_out_file(item)
    if out_p.exists():
        return
    bundle = load_dataset(item["condition"], input_mode="v", allow_test=True)
    n_users = len(bundle.users)
    y_true = np.array([r.label for r in bundle.test], dtype=np.int64)

    p_grid = [0.0, 0.25, 0.50, 0.75, 1.00]
    preds_by_p = {}
    metrics_by_p = {}

    if item["model"] == "sparse":
        clf, vecs, _ = fit_sparse_bundle(bundle)
        for p_idx, prob in enumerate(p_grid):
            # Evaluate averaged over 5 perturbation realizations for deterministic sparse baseline
            p_f1s, p_a1s, p_a5s = [], [], []
            for s_rep in range(42, 47):
                pert_test = _perturb_visits_1ring(bundle.test, prob, seed=91000 + 100 * p_idx + s_rep)
                sc = score_sparse_bundle(clf, vecs, pert_test, False)
                m, rnk = compute_metrics(sc, y_true, n_users)
                preds_by_p[f"p{int(prob*100)}_s{s_rep}"] = rnk[:, 0]
                p_f1s.append(100.0 * m["macro_f1"])
                p_a1s.append(100.0 * m["acc1"])
                p_a5s.append(100.0 * m["acc5"])
            metrics_by_p[f"p{int(prob*100)}"] = [float(np.mean(p_f1s)), float(np.mean(p_a1s)), float(np.mean(p_a5s))]
    else:
        net, art, _ = fit_gcn_bundle(bundle, item["model"], item["seed"], device)
        for p_idx, prob in enumerate(p_grid):
            pert_test = _perturb_visits_1ring(bundle.test, prob, seed=91000 + 100 * p_idx + item["seed"])
            sp_t = PreencodedSplit(pert_test, art, is_train=False)
            sp_t.prepare_fast_device_cache(net, device)
            m, rnk, _ = evaluate_split(net, sp_t, n_users, device)
            preds_by_p[f"p{int(prob*100)}_s{item['seed']}"] = rnk[:, 0]
            metrics_by_p[f"p{int(prob*100)}"] = [100.0 * m["macro_f1"], 100.0 * m["acc1"], 100.0 * m["acc5"]]

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, y_true=y_true, metrics_json=json.dumps(metrics_by_p), **preds_by_p)
    tmp.replace(out_p)
    print(f"[PERTURB] {item['condition']} {item['model']} s={item['seed']} -> p0={metrics_by_p['p0'][0]:.2f}% p50={metrics_by_p['p50'][0]:.2f}% p100={metrics_by_p['p100'][0]:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Study 3: Open-Set Identification (15% Unknown Users)
# ---------------------------------------------------------------------------

def compute_oscr_and_fpr95(known_scores: np.ndarray, known_correct: np.ndarray, unk_scores: np.ndarray) -> Tuple[float, float]:
    """Return empirical FPR@95%TPR and OSCR (Dhamija et al., 2018) in percent.

    >>> known, correct = np.array([1.0]), np.array([True])
    >>> compute_oscr_and_fpr95(known, correct, np.array([0.0]))  # perfect separation
    (0.0, 100.0)
    >>> compute_oscr_and_fpr95(known, correct, np.array([2.0]))  # inverted
    (100.0, 0.0)
    >>> compute_oscr_and_fpr95(known, correct, known)  # tied
    (100.0, 50.0)
    >>> compute_oscr_and_fpr95(np.array([0, 2]), np.array([False, True]), known)
    (100.0, 50.0)
    """
    n_known = len(known_scores)
    if n_known == 0 or len(unk_scores) == 0 or known_correct.shape != known_scores.shape:
        raise ValueError("Open-set metrics require known and unknown scores and one correctness flag per known score")

    # Highest observed threshold that accepts at least 95% of known queries, including ties.
    threshold_index = n_known // 20
    thresh_95 = np.partition(known_scores, threshold_index)[threshold_index]
    fpr95 = float((unk_scores >= thresh_95).mean())

    # The empirical CCR–FPR area counts each correct known score above an unknown
    # score as one win, and simultaneous jumps (equal scores) as half a win.
    unknown = np.sort(unk_scores)
    correct_scores = known_scores[known_correct.astype(bool)]
    below = np.searchsorted(unknown, correct_scores, side="left")
    at_or_below = np.searchsorted(unknown, correct_scores, side="right")
    oscr = float((below + 0.5 * (at_or_below - below)).sum() / (n_known * len(unknown)))
    return 100.0 * fpr95, 100.0 * oscr


def exec_openset(item: dict, device: torch.device) -> None:
    out_p = _task_out_file(item)
    if out_p.exists():
        return
    full_b = load_dataset(item["condition"], input_mode="vr", allow_test=True)
    all_users = full_b.users
    n_total_u = len(all_users)
    n_unk = max(1, round(0.15 * n_total_u))
    rng = np.random.default_rng(202650 + item["seed"])
    unk_idx = set(rng.choice(n_total_u, size=n_unk, replace=False).tolist())
    known_users = [u for i, u in enumerate(all_users) if i not in unk_idx]
    unk_users_set = {u for i, u in enumerate(all_users) if i in unk_idx}
    k_map = {u: i for i, u in enumerate(known_users)}

    def _remap(recs: Sequence[TrajectoryRecord]) -> List[TrajectoryRecord]:
        return [
            TrajectoryRecord(
                row_id=r.row_id, user=r.user, label=k_map[r.user], split=r.split,
                visits=r.visits, route=r.route, date_str=r.date_str, source_row=r.source_row,
            )
            for r in recs
            if r.user in k_map
        ]

    known_bundle = DatasetBundle(
        condition=f"{item['condition']}_openset",
        track="openset",
        users=known_users,
        train=_remap(full_b.train),
        val=_remap(full_b.val),
        test=_remap(full_b.test),
        has_route=full_b.has_route,
        has_fine_visits=False,
        has_rich_context=False,
        provenance={},
    )
    unk_test = [
        TrajectoryRecord(
            row_id=r.row_id, user=r.user, label=0, split="test",
            visits=r.visits, route=r.route, date_str=r.date_str, source_row=r.source_row,
        )
        for r in full_b.test
        if r.user in unk_users_set
    ]
    n_known = len(known_users)
    y_known = np.array([r.label for r in known_bundle.test], dtype=np.int64)

    if item["model"] == "sparse":
        clf, vecs, _ = fit_sparse_bundle(known_bundle)
        sc_known = score_sparse_bundle(clf, vecs, known_bundle.test, known_bundle.has_route)
        sc_unk = score_sparse_bundle(clf, vecs, unk_test, known_bundle.has_route)
        conf_k = sc_known.max(axis=1)
        conf_u = sc_unk.max(axis=1)
    else:
        net, art, _ = fit_gcn_bundle(known_bundle, item["model"], item["seed"], device)
        sp_k = PreencodedSplit(known_bundle.test, art, is_train=False)
        sp_u = PreencodedSplit(unk_test, art, is_train=False)
        sp_k.prepare_fast_device_cache(net, device)
        sp_u.prepare_fast_device_cache(net, device)
        _, _, sc_known = evaluate_split(net, sp_k, n_known, device)
        _, _, sc_unk = evaluate_split(net, sp_u, n_known, device)
        # Calibrated margin confidence: top1 logit minus mean of remaining logits
        def _margin_conf(sc: np.ndarray) -> np.ndarray:
            mx = sc.max(axis=1)
            rest_mean = (sc.sum(axis=1) - mx) / max(1, sc.shape[1] - 1)
            return mx - rest_mean
        conf_k = _margin_conf(sc_known)
        conf_u = _margin_conf(sc_unk)

    m_closed, ranks_k = compute_metrics(sc_known, y_known, n_known)
    known_correct = ranks_k[:, 0] == y_known
    y_bin = np.concatenate([np.ones(len(conf_k)), np.zeros(len(conf_u))])
    c_all = np.concatenate([conf_k, conf_u])
    auroc = 100.0 * float(roc_auc_score(y_bin, c_all))
    aupr = 100.0 * float(average_precision_score(y_bin, c_all))
    fpr95, oscr = compute_oscr_and_fpr95(conf_k, known_correct, conf_u)

    save_json_atomic(
        out_p,
        {
            "condition": item["condition"],
            "model": item["model"],
            "seed": item["seed"],
            "known_users": n_known,
            "unknown_users": n_unk,
            "known_test_days": len(conf_k),
            "unknown_test_days": len(conf_u),
            "closed_macro_f1_pct": 100.0 * m_closed["macro_f1"],
            "closed_acc1_pct": 100.0 * m_closed["acc1"],
            "auroc_pct": auroc,
            "aupr_pct": aupr,
            "fpr95_pct": fpr95,
            "oscr_pct": oscr,
        },
    )
    print(f"[OPENSET] {item['condition']} {item['model']} s={item['seed']} -> closed_F1={100*m_closed['macro_f1']:.2f}% AUROC={auroc:.2f}% FPR95={fpr95:.2f}% OSCR={oscr:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Study 4: Roster-Scale & Systems Latency Scaling (108..1,082 NYC + 9,489 T-Drive)
# ---------------------------------------------------------------------------

def _timing_host_info() -> dict:
    cpu_model = None
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    cpu_model = value.strip()
                    break
    except OSError:
        pass

    threads = {f"{p['internal_api']}={p['num_threads']}" for p in threadpool_info()}
    threads.add(f"torch_intraop={torch.get_num_threads()}")
    threads.add(f"torch_interop={torch.get_num_interop_threads()}")
    if hasattr(os, "sched_getaffinity"):
        threads.add(f"cpu_affinity_count={len(os.sched_getaffinity(0))}")
    return {"timing_cpu_model": cpu_model, "timing_cpu_threads": ", ".join(sorted(threads))}


def _measure_scaling_latency(records, scorers, device: torch.device) -> dict:
    """Time parsed trajectories through host logits on identical warmed batches."""
    batch_size = 64
    repeats = 2
    count = min(len(records), 512)
    if not count:
        raise ValueError("Scaling latency requires at least one test trajectory")
    indices = np.linspace(0, len(records) - 1, count, dtype=np.int64)
    probe = [records[i] for i in indices]
    timings = {name: 0.0 for name in scorers}
    order = list(scorers)
    for score in scorers.values():
        score(probe[:batch_size])
    for start in range(0, count, batch_size):
        rows = probe[start:start + batch_size]
        for repeat in range(repeats):
            outputs = {}
            for name in (order if repeat == 0 else reversed(order)):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                outputs[name] = scorers[name](rows)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timings[name] += time.perf_counter() - t0
            if "unfolded" in outputs:
                np.testing.assert_allclose(
                    outputs["cached"], outputs["unfolded"], rtol=1e-4, atol=1e-4, equal_nan=False
                )
    cached = 1000 * timings["cached"] / (count * repeats)
    unfolded = 1000 * timings["unfolded"] / (count * repeats) if "unfolded" in timings else None
    return {
        "cached_infer_ms_per_query": cached,
        "unfolded_infer_ms_per_query": unfolded,
        "timing_queries": count,
        "timing_batch_size": batch_size,
        "timing_repeats": repeats,
        "timing_query_ids_sha256": hashlib.sha256(json.dumps([r.row_id for r in probe]).encode()).hexdigest(),
        "timing_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        **_timing_host_info(),
    }


def exec_scaling(item: dict, device: torch.device) -> None:
    import pickle

    out_p = _task_out_file(item)
    if out_p.exists():
        return
    prep_p = SCALING_RESULTS_DIR / f"_prep_{item['condition']}_sp{item['split_seed']}_{item['model']}_s{item['seed']}.pkl"
    pre_pack = None
    if item["model"] != "sparse" and prep_p.is_file():
        with prep_p.open("rb") as pf:
            pre_pack = pickle.load(pf)
        bundle, art_pre, tr_pre, va_pre, te_pre, prep_sec = pre_pack
    else:
        bundle = load_dataset(item["condition"], input_mode="v", allow_test=True, split_seed=item["split_seed"])
    n_users = len(bundle.users)
    y_true = np.array([r.label for r in bundle.test], dtype=np.int64)

    if item["model"] == "sparse":
        clf, vecs, meta = fit_sparse_bundle(bundle, device=device)
        timing = _measure_scaling_latency(
            bundle.test, {"cached": lambda rows: score_sparse_bundle(clf, vecs, rows, False)}, torch.device("cpu")
        )
        sc = score_sparse_bundle(clf, vecs, bundle.test, False)
        m, _ = compute_metrics(sc, y_true, n_users)
        w_mb = float(clf.coef_.nbytes) / (1024 * 1024)
        res = {
            "condition": item["condition"],
            "model": "sparse",
            "split_seed": item["split_seed"],
            "seed": item["seed"],
            "users": n_users,
            "train_rows": len(bundle.train),
            "test_rows": len(bundle.test),
            "total_nodes": int(sum(len(v.vocabulary_) for v in vecs)),
            "macro_f1_pct": 100.0 * m["macro_f1"],
            "acc1_pct": 100.0 * m["acc1"],
            "acc5_pct": 100.0 * m["acc5"],
            "train_seconds": meta["train_seconds"],
            "cache_synthesis_ms": 0.0,
            **timing,
            "w_cache_mb": w_mb,
            "relational_profile_cache_mib": 0.0,
            "peak_cuda_mb": 0.0,
        }
    else:
        if pre_pack is not None:
            net, art, meta = fit_gcn_bundle(
                bundle, item["model"], item["seed"], device,
                precomputed_prep=(art_pre, tr_pre, va_pre, prep_sec),
            )
            test_sp = te_pre
        else:
            net, art, meta = fit_gcn_bundle(bundle, item["model"], item["seed"], device)
            test_sp = PreencodedSplit(bundle.test, art, is_train=False)
        # Time all cache construction. Table 9 counts the weight and node tables separately from host profiles.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_c0 = time.monotonic()
        with torch.inference_mode():
            caches = net.precompute_eval_caches()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        synth_ms = 1000.0 * (time.monotonic() - t_c0)

        weights, node_table, fine_table, profile_cache = caches
        w_bytes = sum(t.nbytes for t in (weights or ()) if t is not None)
        w_bytes += sum(t.nbytes for t in (node_table, fine_table) if t is not None)
        w_mb = float(w_bytes) / (1024 * 1024)

        with torch.inference_mode():
            def score_queries(rows, eval_caches):
                query_split = PreencodedSplit(rows, art, is_train=False)
                batch = query_split.make_batch(range(len(rows)), device=device)
                return net(batch, drop_prob=0.0, eval_caches=eval_caches).cpu().numpy()

            # Query-dependent relational features are computed online in both modes.
            timing = _measure_scaling_latency(
                bundle.test,
                {"cached": lambda rows: score_queries(rows, caches), "unfolded": lambda rows: score_queries(rows, None)},
                device,
            )
            # Untimed full-test accuracy pass; only the paired probe above measures latency.
            test_sp.prepare_fast_device_cache(net, device)
            chunks = [
                net(test_sp.make_batch(range(st, min(test_sp.n, st + 256)), device=device), drop_prob=0.0, eval_caches=caches).cpu().numpy()
                for st in range(0, test_sp.n, 256)
            ]
        scores = np.concatenate(chunks, axis=0)
        m, _ = compute_metrics(scores, y_true, n_users)
        peak_mb = max(meta["peak_cuda_mb"], (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0)
        res = {
            "condition": item["condition"],
            "model": item["model"],
            "split_seed": item["split_seed"],
            "seed": item["seed"],
            "users": n_users,
            "train_rows": len(bundle.train),
            "test_rows": len(bundle.test),
            "total_nodes": art.n_nodes,
            "macro_f1_pct": 100.0 * m["macro_f1"],
            "acc1_pct": 100.0 * m["acc1"],
            "acc5_pct": 100.0 * m["acc5"],
            "train_seconds": meta["train_seconds"],
            "cache_synthesis_ms": synth_ms,
            **timing,
            "w_cache_mb": w_mb,
            "relational_profile_cache_mib": profile_cache.nbytes / (1024 ** 2) if profile_cache is not None else 0.0,
            "peak_cuda_mb": peak_mb,
        }

    save_json_atomic(out_p, res)
    print(f"[SCALING] {item['condition']} (U={n_users}) {item['model']} sp={item['split_seed']} -> F1={res['macro_f1_pct']:.2f}% acc1={res['acc1_pct']:.2f}% train={res['train_seconds']:.1f}s infer={res['cached_infer_ms_per_query']:.3f}ms/q mem={res['peak_cuda_mb']:.0f}MB", flush=True)


# ---------------------------------------------------------------------------
# Study 5: Quantitative Mobility Privacy Audit
# ---------------------------------------------------------------------------

_RAW_NYC_CACHE = None


def _get_raw_nyc_coordinate_records() -> Tuple[List[str], List[dict]]:
    """Load exact raw (lat, lon) Foursquare NYC check-ins matched 1-to-1 to nyc108_later."""
    global _RAW_NYC_CACHE
    if _RAW_NYC_CACHE is not None:
        return _RAW_NYC_CACHE

    prec_root = get_precision_archive_root()
    stbert_root = get_stbert_dataset_root()
    obs_path = prec_root / "campaign/fusion/private/views/nyc108_later/observed.tsv"
    with obs_path.open(encoding="utf-8") as f:
        obs_rows = list(csv.DictReader(f, delimiter="\t"))
    csv_108 = stbert_root / "ST-BERT NYC/hex8/nyc_hex8_train+test_108_users.csv"
    with csv_108.open(encoding="utf-8-sig") as f:
        raw_108 = list(csv.DictReader(f))

    expected = collections.Counter()
    parsed_108 = []
    for v_row in obs_rows:
        orig = raw_108[int(v_row["source_row"])]
        ts_list = tuple(ast.literal_eval(orig["time_full"]))[:300]
        h9_list = tuple(orig["h3"].split()[:300])
        if orig["user"] != v_row["user"] or not ts_list or len(ts_list) != len(h9_list):
            raise ValueError(f"Unaligned raw NYC user-day at source row {v_row['source_row']}")
        for ts, c9 in zip(ts_list, h9_list):
            expected[(v_row["user"], ts, c9)] += 1
        parsed_108.append((v_row, ts_list, h9_list))

    yang_zip = prec_root / "campaign/generalization/private/raw/yang.zip"
    coords_map: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    with zipfile.ZipFile(yang_zip) as zf:
        raw_bytes = zf.read("dataset_tsmc2014/dataset_TSMC2014_NYC.txt")
    for row in csv.reader(io.StringIO(raw_bytes.decode("latin1")), delimiter="\t"):
        lat, lon = float(row[4]), float(row[5])
        key = (row[0], row[7], h3.latlng_to_cell(lat, lon, 9))
        if key in expected:
            coords_map[key] = (lat, lon)

    users = sorted({r["user"] for r in obs_rows if r["split"] == "train"})
    u_map = {u: i for i, u in enumerate(users)}
    records = []
    for v_row, ts_list, h9_list in parsed_108:
        latlons = [coords_map[(v_row["user"], ts, c9)] for ts, c9 in zip(ts_list, h9_list)]
        records.append(
            {
                "row_id": v_row["row_id"],
                "user": v_row["user"],
                "label": u_map[v_row["user"]],
                "split": v_row["split"],
                "date_str": _parse_utc_date(ts_list[0]),
                "latlons": latlons,
                "source_row": int(v_row["source_row"]),
            }
        )
    _RAW_NYC_CACHE = (users, records)
    return _RAW_NYC_CACHE


def _build_privacy_bundle(item: dict) -> DatasetBundle:
    defense = item["defense"]
    cond = item["condition"]
    param = item["param"]

    if defense == "k_suppression":
        k_min = int(param)
        base = load_dataset(cond, input_mode="v", allow_test=True)
        cell_users: Dict[str, set] = collections.defaultdict(set)
        for r in base.train:
            for c in r.visits:
                if c != "UNK_CELL":
                    cell_users[c].add(r.label)
        allowed = {c for c, us in cell_users.items() if len(us) >= k_min}

        def _sup(recs: Sequence[TrajectoryRecord]) -> List[TrajectoryRecord]:
            out = []
            for r in recs:
                v_new = [c if c in allowed else "UNK_CELL" for c in r.visits]
                out.append(TrajectoryRecord(
                    row_id=r.row_id, user=r.user, label=r.label, split=r.split,
                    visits=v_new, date_str=r.date_str, source_row=r.source_row,
                ))
            return out

        return DatasetBundle(
            condition=f"{cond}_ksup{k_min}", track="privacy", users=base.users,
            train=_sup(base.train), val=_sup(base.val), test=_sup(base.test),
            has_route=False, has_fine_visits=False, has_rich_context=False, provenance={},
        )

    if defense == "coarsening":
        target_res = int(param.removeprefix("res"))
        src_cond = f"{cond}_common_r9"
        base = load_dataset(src_cond, input_mode="v", allow_test=True)
        primary_dates = {}
        if any(not r.date_str for split in (base.train, base.val, base.test) for r in split):
            # Common-resolution views retain the primary cohort's user and row IDs.
            dates_path = get_precision_archive_root() / "campaign/generalization/private/dates" / f"{cond}_later.tsv"
            with dates_path.open(newline="", encoding="utf-8") as f:
                primary_dates = {(r["user"], r["row_id"]): r["date"] for r in csv.DictReader(f, delimiter="\t")}

        def _coarsen(recs: Sequence[TrajectoryRecord]) -> List[TrajectoryRecord]:
            out = []
            for r in recs:
                v_c = [h3.cell_to_parent(c, target_res) if h3.is_valid_cell(c) else c for c in r.visits]
                out.append(TrajectoryRecord(
                    row_id=r.row_id, user=r.user, label=r.label, split=r.split,
                    visits=v_c, date_str=r.date_str or primary_dates[(r.user, r.row_id)], source_row=r.source_row,
                ))
            return out

        return DatasetBundle(
            condition=f"{cond}_res{target_res}", track="privacy", users=base.users,
            train=_coarsen(base.train), val=_coarsen(base.val), test=_coarsen(base.test),
            has_route=False, has_fine_visits=False, has_rich_context=False, provenance={},
        )

    if defense == "laplace_noise":
        b_meters = float(param.removesuffix("m"))
        users, raw_recs = _get_raw_nyc_coordinate_records()
        rng = np.random.default_rng(77000 + int(b_meters) * 13 + item["seed"])
        splits: Dict[str, List[TrajectoryRecord]] = {"train": [], "val": [], "test": []}
        earth_m_per_deg_lat = 111320.0
        for rec in raw_recs:
            role = rec["split"]
            v_cells = []
            # Apply planar Geo-Indistinguishability Laplace perturbation on released query trajectories
            # (clean historical enrollment vs perturbed held-out val/test queries, modeling user-side location privacy!)
            apply_noise = (b_meters > 0.0) and (role != "train")
            for lat, lon in rec["latlons"]:
                if apply_noise:
                    # Planar Laplace polar sampling: r ~ Gamma(shape=2, scale=b), theta ~ Uniform(0, 2*pi)
                    rad_m = float(rng.gamma(shape=2.0, scale=b_meters))
                    theta = float(rng.uniform(0.0, 2.0 * math.pi))
                    dlat = (rad_m * math.cos(theta)) / earth_m_per_deg_lat
                    dlon = (rad_m * math.sin(theta)) / (earth_m_per_deg_lat * max(0.2, math.cos(math.radians(lat))))
                    n_lat = max(-89.9, min(89.9, lat + dlat))
                    n_lon = ((lon + dlon + 180.0) % 360.0) - 180.0
                    v_cells.append(h3.latlng_to_cell(n_lat, n_lon, 8))
                else:
                    v_cells.append(h3.latlng_to_cell(lat, lon, 8))
            splits[role].append(
                TrajectoryRecord(
                    row_id=rec["row_id"], user=rec["user"], label=rec["label"],
                    split=role, visits=v_cells, date_str=rec["date_str"], source_row=rec["source_row"],
                )
            )
        return DatasetBundle(
            condition=f"nyc108_laplace_{int(b_meters)}m", track="privacy", users=users,
            train=splits["train"], val=splits["val"], test=splits["test"],
            has_route=False, has_fine_visits=False, has_rich_context=False, provenance={},
        )

    if defense == "pseudonym_rotation":
        win_hours = int(param.removesuffix("h"))
        rich_b = load_dataset(f"{cond}_rich", input_mode="v", allow_test=True)
        win_sec = win_hours * 3600

        def _window_split(recs: Sequence[TrajectoryRecord], split_test_only: bool) -> List[TrajectoryRecord]:
            if win_hours >= 24 or not split_test_only:
                return [
                    TrajectoryRecord(
                        row_id=r.row_id, user=r.user, label=r.label, split=r.split,
                        visits=r.visits, date_str=r.date_str, source_row=r.source_row,
                    )
                    for r in recs
                ]
            out = []
            for r in recs:
                buckets: Dict[int, List[str]] = collections.defaultdict(list)
                for c, sec in zip(r.visits, r.clock_seconds or [0] * len(r.visits)):
                    buckets[int(sec) // win_sec].append(c)
                for b_id, sub_v in sorted(buckets.items()):
                    if sub_v:
                        out.append(
                            TrajectoryRecord(
                                row_id=f"{r.row_id}_w{b_id}", user=r.user, label=r.label,
                                split=r.split, visits=sub_v, date_str=r.date_str, source_row=r.source_row,
                            )
                        )
            return out

        return DatasetBundle(
            condition=f"{cond}_rot_{win_hours}h", track="privacy", users=rich_b.users,
            train=_window_split(rich_b.train, split_test_only=False),
            val=_window_split(rich_b.val, split_test_only=True),
            test=_window_split(rich_b.test, split_test_only=True),
            has_route=False, has_fine_visits=False, has_rich_context=False, provenance={},
        )

    raise ValueError(defense)


def exec_privacy(item: dict, device: torch.device) -> None:
    out_p = _task_out_file(item)
    if out_p.exists():
        return
    bundle = _build_privacy_bundle(item)
    n_users = len(bundle.users)
    y_true = np.array([r.label for r in bundle.test], dtype=np.int64)

    if item["model"] == "sparse":
        clf, vecs, _ = fit_sparse_bundle(bundle)
        sc = score_sparse_bundle(clf, vecs, bundle.test, False)
        m, _ = compute_metrics(sc, y_true, n_users)
    else:
        net, art, _ = fit_gcn_bundle(bundle, item["model"], item["seed"], device)
        test_sp = PreencodedSplit(bundle.test, art, is_train=False)
        test_sp.prepare_fast_device_cache(net, device)
        m, _, _ = evaluate_split(net, test_sp, n_users, device)

    res = {
        "defense": item["defense"],
        "condition": item["condition"],
        "param": item["param"],
        "model": item["model"],
        "seed": item["seed"],
        "users": n_users,
        "test_queries": len(bundle.test),
        "macro_f1_pct": 100.0 * m["macro_f1"],
        "acc1_pct": 100.0 * m["acc1"],
        "acc5_pct": 100.0 * m["acc5"],
    }
    save_json_atomic(out_p, res)
    print(f"[PRIVACY] {item['defense']} {item['condition']} {item['param']} {item['model']} s={item['seed']} -> F1={res['macro_f1_pct']:.2f}% acc1={res['acc1_pct']:.2f}%", flush=True)


# ---------------------------------------------------------------------------
# Aggregation into Clean Public Verified Summary CSVs
# ---------------------------------------------------------------------------

def aggregate_all_studies() -> None:
    # 1. Enrollment Scarcity Summary + Paired Bootstrap CIs
    sc_dir = INTERNAL_DIR / "scarcity"
    if sc_dir.is_dir():
        sc_rows = []
        for cond in ("nyc108_later", "tky108_later"):
            for inp in ("vr", "v"):
                for k_days in (1, 2, 3, 5, 10, 0):
                    by_m = {}
                    y_ref = None
                    n_u = 108
                    tr_rows = 0
                    unseen_pct = 0.0
                    for m_name, seeds in [("full", range(42, 47)), ("identity", range(42, 47)), ("rewired", range(42, 47)), ("sparse", [42])]:
                        preds, f1s, a1s, a5s = [], [], [], []
                        for s in seeds:
                            fp = sc_dir / f"{cond}_{inp}_k{k_days}_{m_name}_s{s}.npz"
                            if fp.exists():
                                with np.load(fp) as z:
                                    y_ref = z["y_true"]
                                    preds.append(z["pred1"])
                                    f1s.append(float(z["macro_f1_pct"]))
                                    a1s.append(float(z["acc1_pct"]))
                                    a5s.append(float(z["acc5_pct"]))
                                    tr_rows = int(z["train_rows"])
                                    unseen_pct = float(z["unseen_visit_pct"])
                        if preds:
                            by_m[m_name] = (preds, f1s, a1s, a5s)
                    if "full" not in by_m or y_ref is None:
                        continue
                    for m_name, (preds, f1s, a1s, a5s) in by_m.items():
                        d_id = lo_id = hi_id = ""
                        d_rw = lo_rw = hi_rw = ""
                        d_sp = lo_sp = hi_sp = ""
                        if m_name == "full":
                            if "identity" in by_m:
                                d_v, l_v, h_v = paired_day_bootstrap_ci(y_ref, preds, by_m["identity"][0], n_u)
                                d_id, lo_id, hi_id = round(d_v, 4), round(l_v, 4), round(h_v, 4)
                            if "rewired" in by_m:
                                d_v, l_v, h_v = paired_day_bootstrap_ci(y_ref, preds, by_m["rewired"][0], n_u)
                                d_rw, lo_rw, hi_rw = round(d_v, 4), round(l_v, 4), round(h_v, 4)
                            if "sparse" in by_m:
                                d_v, l_v, h_v = paired_day_bootstrap_ci(y_ref, preds, by_m["sparse"][0], n_u)
                                d_sp, lo_sp, hi_sp = round(d_v, 4), round(l_v, 4), round(h_v, 4)
                        sc_rows.append(
                            {
                                "cohort": cond,
                                "input_mode": inp,
                                "k_days_label": "all" if k_days == 0 else str(k_days),
                                "k_days": k_days,
                                "train_rows": tr_rows,
                                "unseen_visit_pct": round(unseen_pct, 2),
                                "model": m_name,
                                "seeds": len(f1s),
                                "macro_f1_pct_mean": round(float(np.mean(f1s)), 4),
                                "macro_f1_pct_sd": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
                                "acc1_pct_mean": round(float(np.mean(a1s)), 4),
                                "acc5_pct_mean": round(float(np.mean(a5s)), 4),
                                "delta_vs_identity_pp": d_id,
                                "lo95_vs_identity_pp": lo_id,
                                "hi95_vs_identity_pp": hi_id,
                                "delta_vs_rewired_pp": d_rw,
                                "lo95_vs_rewired_pp": lo_rw,
                                "hi95_vs_rewired_pp": hi_rw,
                                "delta_vs_sparse_pp": d_sp,
                                "lo95_vs_sparse_pp": lo_sp,
                                "hi95_vs_sparse_pp": hi_sp,
                            }
                        )
        write_public_csv("enrollment_scarcity.csv", sc_rows)

    # 2. Spatial Perturbation Summary + Paired Bootstrap CIs
    pt_dir = INTERNAL_DIR / "perturbation"
    if pt_dir.is_dir():
        pt_rows = []
        for cond in ("nyc108_later", "tky108_later"):
            raw_loaded = {}
            y_ref = None
            for m_name, seeds in [("full", range(42, 47)), ("identity", range(42, 47)), ("rewired", range(42, 47)), ("sparse", [42])]:
                items = []
                for s in seeds:
                    fp = pt_dir / f"{cond}_{m_name}_s{s}.npz"
                    if fp.exists():
                        with np.load(fp) as z:
                            y_ref = z["y_true"]
                            m_dict = json.loads(str(z["metrics_json"]))
                            p_dict = {k: z[k].copy() for k in z.files if k.startswith("p")}
                            items.append((s, m_dict, p_dict))
                if items:
                    raw_loaded[m_name] = items
            if "full" not in raw_loaded or y_ref is None:
                continue
            for p_pct in (0, 25, 50, 75, 100):
                pk = f"p{p_pct}"
                preds_map = {}
                stats_map = {}
                for m_name, items in raw_loaded.items():
                    f1s = [it[1][pk][0] for it in items]
                    a1s = [it[1][pk][1] for it in items]
                    a5s = [it[1][pk][2] for it in items]
                    if m_name == "sparse":
                        p_list = [items[0][2][f"{pk}_s{sr}"] for sr in range(42, 47)]
                    else:
                        p_list = [it[2][f"{pk}_s{it[0]}"] for it in items]
                    preds_map[m_name] = p_list
                    stats_map[m_name] = (f1s, a1s, a5s)
                for m_name, (f1s, a1s, a5s) in stats_map.items():
                    d_id = lo_id = hi_id = ""
                    d_rw = lo_rw = hi_rw = ""
                    d_sp = lo_sp = hi_sp = ""
                    if m_name == "full":
                        if "identity" in preds_map:
                            dv, lv, hv = paired_day_bootstrap_ci(y_ref, preds_map["full"], preds_map["identity"], 108)
                            d_id, lo_id, hi_id = round(dv, 4), round(lv, 4), round(hv, 4)
                        if "rewired" in preds_map:
                            dv, lv, hv = paired_day_bootstrap_ci(y_ref, preds_map["full"], preds_map["rewired"], 108)
                            d_rw, lo_rw, hi_rw = round(dv, 4), round(lv, 4), round(hv, 4)
                        if "sparse" in preds_map:
                            dv, lv, hv = paired_day_bootstrap_ci(y_ref, preds_map["full"], preds_map["sparse"], 108)
                            d_sp, lo_sp, hi_sp = round(dv, 4), round(lv, 4), round(hv, 4)
                    pt_rows.append(
                        {
                            "cohort": cond,
                            "shift_prob": round(p_pct / 100.0, 2),
                            "shift_pct": p_pct,
                            "model": m_name,
                            "seeds": len(f1s),
                            "macro_f1_pct_mean": round(float(np.mean(f1s)), 4),
                            "macro_f1_pct_sd": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
                            "acc1_pct_mean": round(float(np.mean(a1s)), 4),
                            "acc5_pct_mean": round(float(np.mean(a5s)), 4),
                            "delta_vs_identity_pp": d_id,
                            "lo95_vs_identity_pp": lo_id,
                            "hi95_vs_identity_pp": hi_id,
                            "delta_vs_rewired_pp": d_rw,
                            "lo95_vs_rewired_pp": lo_rw,
                            "hi95_vs_rewired_pp": hi_rw,
                            "delta_vs_sparse_pp": d_sp,
                            "lo95_vs_sparse_pp": lo_sp,
                            "hi95_vs_sparse_pp": hi_sp,
                        }
                    )
        write_public_csv("spatial_perturbation.csv", pt_rows)

    # 3. Open-Set Summary
    os_dir = INTERNAL_DIR / "openset"
    if os_dir.is_dir():
        grouped_os = collections.defaultdict(list)
        for fp in sorted(os_dir.glob("*.json")):
            rec = json.loads(fp.read_text())
            grouped_os[(rec["condition"], rec["model"])].append(rec)
        os_rows = []
        for (cond, mod), items in sorted(grouped_os.items()):
            os_rows.append(
                {
                    "cohort": cond,
                    "model": mod,
                    "seeds": len(items),
                    "known_users": items[0]["known_users"],
                    "unknown_users": items[0]["unknown_users"],
                    "auroc_pct_mean": round(float(np.mean([x["auroc_pct"] for x in items])), 4),
                    "auroc_pct_sd": round(float(np.std([x["auroc_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "aupr_pct_mean": round(float(np.mean([x["aupr_pct"] for x in items])), 4),
                    "fpr95_pct_mean": round(float(np.mean([x["fpr95_pct"] for x in items])), 4),
                    "fpr95_pct_sd": round(float(np.std([x["fpr95_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "oscr_pct_mean": round(float(np.mean([x["oscr_pct"] for x in items])), 4),
                    "oscr_pct_sd": round(float(np.std([x["oscr_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "closed_macro_f1_pct_mean": round(float(np.mean([x["closed_macro_f1_pct"] for x in items])), 4),
                    "closed_macro_f1_pct_sd": round(float(np.std([x["closed_macro_f1_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "closed_acc1_pct_mean": round(float(np.mean([x["closed_acc1_pct"] for x in items])), 4),
                }
            )
        write_public_csv("open_set_rejection.csv", os_rows)

    # 4. Roster-Scale & Systems Scaling Summary
    sc2_dir = SCALING_RESULTS_DIR
    if sc2_dir.is_dir():
        grouped_sc = collections.defaultdict(list)
        for fp in sorted(sc2_dir.glob("*.json")):
            rec = json.loads(fp.read_text())
            grouped_sc[(rec["condition"], rec["model"])].append(rec)
        sc2_rows = []
        for (cond, mod), items in sorted(grouped_sc.items()):
            required = ("timing_device", "timing_queries", "timing_batch_size", "timing_repeats")
            timing_setup = {}
            for key in (*required, "timing_cpu_model", "timing_cpu_threads"):
                values = {x.get(key) for x in items}
                if len(values) != 1 or (key in required and None in values):
                    raise ValueError(
                        f"Cannot pool scaling timings for {cond}/{mod}: {key} has values "
                        f"{sorted(values, key=str)}. Aggregate runs with the same hardware, thread "
                        "settings and timing protocol in a separate GCN_RESULTS_DIR."
                    )
                timing_setup[key] = values.pop()
            c_ms = float(np.mean([x["cached_infer_ms_per_query"] for x in items]))
            # Sparse inference has one implementation; previous receipts repeated its time in both fields.
            u_ms = float(np.mean([x["unfolded_infer_ms_per_query"] for x in items])) if mod != "sparse" else None
            sc2_rows.append(
                {
                    "cohort": cond,
                    "model": mod,
                    "seeds": len(items),
                    "users": items[0]["users"],
                    "train_rows": int(round(np.mean([x["train_rows"] for x in items]))),
                    "test_rows": int(round(np.mean([x["test_rows"] for x in items]))),
                    "total_nodes": int(round(np.mean([x["total_nodes"] for x in items]))),
                    "macro_f1_pct_mean": round(float(np.mean([x["macro_f1_pct"] for x in items])), 4),
                    "macro_f1_pct_sd": round(float(np.std([x["macro_f1_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "acc1_pct_mean": round(float(np.mean([x["acc1_pct"] for x in items])), 4),
                    "acc1_pct_sd": round(float(np.std([x["acc1_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "acc5_pct_mean": round(float(np.mean([x["acc5_pct"] for x in items])), 4),
                    "train_seconds_mean": round(float(np.mean([x["train_seconds"] for x in items])), 2),
                    "cache_synthesis_ms_mean": round(float(np.mean([x["cache_synthesis_ms"] for x in items])), 2),
                    "cached_infer_ms_per_query": round(c_ms, 4),
                    "unfolded_infer_ms_per_query": round(u_ms, 4) if u_ms is not None else None,
                    "cache_speedup_x": round(u_ms / c_ms, 2) if u_ms is not None else None,
                    "w_cache_mb": round(float(np.mean([x["w_cache_mb"] for x in items])), 2),
                    "relational_profile_cache_mib": round(float(np.mean([x["relational_profile_cache_mib"] for x in items])), 2),
                    "peak_cuda_mb": round(float(np.mean([x["peak_cuda_mb"] for x in items])), 1),
                    "timing_protocol": "matched_batches",
                    **timing_setup,
                }
            )
        write_public_csv("roster_scaling.csv", sc2_rows)

    # 5. Privacy Audit Summary
    pv_dir = INTERNAL_DIR / "privacy"
    if pv_dir.is_dir():
        grouped_pv = collections.defaultdict(list)
        for fp in sorted(pv_dir.glob("*.json")):
            rec = json.loads(fp.read_text())
            grouped_pv[(rec["defense"], rec["condition"], rec["param"], rec["model"])].append(rec)
        pv_rows = []
        for (defn, cond, prm, mod), items in sorted(grouped_pv.items()):
            pv_rows.append(
                {
                    "defense": defn,
                    "cohort": cond,
                    "param": prm,
                    "model": mod,
                    "seeds": len(items),
                    "users": items[0]["users"],
                    "test_queries": items[0]["test_queries"],
                    "macro_f1_pct_mean": round(float(np.mean([x["macro_f1_pct"] for x in items])), 4),
                    "macro_f1_pct_sd": round(float(np.std([x["macro_f1_pct"] for x in items], ddof=1)), 4) if len(items) > 1 else 0.0,
                    "acc1_pct_mean": round(float(np.mean([x["acc1_pct"] for x in items])), 4),
                    "acc5_pct_mean": round(float(np.mean([x["acc5_pct"] for x in items])), 4),
                }
            )
        write_public_csv("spatial_privacy_audit.csv", pv_rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", default="all", choices=["all", "scarcity", "perturbation", "openset", "scaling", "privacy"])
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--work_steal", action="store_true")
    p.add_argument("--aggregate_only", action="store_true")
    args = p.parse_args()

    if args.aggregate_only:
        aggregate_all_studies()
        return

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)

    tasks = build_all_study_tasks(args.study)
    lock_dir = INTERNAL_DIR / ".locks" / args.study
    lock_dir.mkdir(parents=True, exist_ok=True)

    indices = list(range(len(tasks))) if args.work_steal else list(range(args.shard_id, len(tasks), args.num_shards))
    if args.work_steal and indices:
        off = (args.shard_id * len(indices)) // max(1, args.num_shards)
        indices = indices[off:] + indices[:off]

    print(f"[  STUDIES] study={args.study} dev={device} shard={args.shard_id}/{args.num_shards} tasks={len(indices)}/{len(tasks)}", flush=True)
    for idx in indices:
        item = tasks[idx]
        if _task_out_file(item).exists():
            continue
        lf = (lock_dir / f"task_{idx}.lock").open("w")
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lf.close()
            continue
        try:
            st = item["study"]
            if st == "scarcity":
                exec_scarcity(item, device)
            elif st == "perturbation":
                exec_perturbation(item, device)
            elif st == "openset":
                exec_openset(item, device)
            elif st == "scaling":
                exec_scaling(item, device)
            elif st == "privacy":
                exec_privacy(item, device)
        finally:
            lf.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.shard_id == 0:
        aggregate_all_studies()


if __name__ == "__main__":
    main()
