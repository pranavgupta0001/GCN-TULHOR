"""End-to-end training, strict validation selection, and one-pass evaluation (`train_and_eval.py`).

Supports:
  - `--val_only`: Strictly loads ONLY `train` and `val` splits (zero `test` access!) for model and hyperparameter validation.
  - Full locked evaluation across Track 1 (Spatial-Only),
    Track 2 (Context-Enriched POI/Time/Route), and Track 3 (Transfer, Precision, Resolutions,
    Global-Cutoff, Legacy Supplied Splits).
  - Saves SHA-256 verified `manifest.json`, `history.json`, and `predictions.csv`
    (`row_id,user,pred1,pred2,pred3,pred4,pred5`) with ZERO leaked cluster paths.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import re
from data_loader import DatasetBundle, TrajectoryRecord, load_dataset
from graph_builder import (
    N_SPECIAL,
    PAD,
    UNK,
    GraphArtifacts,
    build_training_graph_and_features,
    csr_to_torch_coo,
    encode_fine_cell_vectors,
    encode_grounded_cell_vectors,
    encode_lexical_matrix,
)
from model import BatchInputs, GCNTulhorModel

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
DEFAULT_RESULTS_DIR = Path(
    os.environ.get(
        "TSAS_GCN_RESULTS_DIR",
        str(REPO_ROOT / "results" / "fits"),
    )
)

_CLUSTER_PATH_RE = re.compile(r"(?:/" + "work/hdd/|/" + "scratch/|/" + "u/[A-Za-z0-9_.-]+)")


def _fast_csr_rows_to_coo(csr: sp.csr_matrix, idx_arr: np.ndarray, device: torch.device) -> torch.Tensor:
    n_rows = len(idx_arr)
    n_cols = csr.shape[1]
    if n_cols == 0 or n_rows == 0:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
            (n_rows, n_cols),
            device=device,
        ).coalesce()
    starts = csr.indptr[idx_arr]
    ends = csr.indptr[idx_arr + 1]
    lengths = ends - starts
    total = int(lengths.sum())
    if total == 0:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
            (n_rows, n_cols),
            device=device,
        ).coalesce()
    row_out = np.repeat(np.arange(n_rows, dtype=np.int64), lengths)
    # Vectorized flat gather of variable-length CSR slices
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    gather_pos = np.repeat(starts, lengths) + offsets
    col_out = csr.indices[gather_pos].astype(np.int64, copy=False)
    val_out = csr.data[gather_pos]
    indices = torch.as_tensor(np.vstack((row_out, col_out)), dtype=torch.long, device=device)
    values = torch.as_tensor(val_out, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, (n_rows, n_cols), device=device).coalesce()


def _csr_to_padded_2d_bag(
    csr: sp.csr_matrix, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    n_rows = csr.shape[0]
    lengths = np.diff(csr.indptr).astype(np.int64)
    k_max = int(lengths.max()) if n_rows > 0 and lengths.size > 0 else 0
    if k_max == 0:
        return (
            torch.zeros((n_rows, 0), dtype=torch.long, device=device),
            torch.zeros((n_rows, 0), dtype=torch.float32, device=device),
            lengths,
        )
    cols_np = np.zeros((n_rows, k_max), dtype=np.int64)
    vals_np = np.zeros((n_rows, k_max), dtype=np.float32)
    for i in range(n_rows):
        s, e = csr.indptr[i], csr.indptr[i + 1]
        ln = e - s
        if ln > 0:
            cols_np[i, :ln] = csr.indices[s:e]
            vals_np[i, :ln] = csr.data[s:e]
    return (
        torch.as_tensor(cols_np, dtype=torch.long, device=device),
        torch.as_tensor(vals_np, dtype=torch.float32, device=device),
        lengths,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if _CLUSTER_PATH_RE.search(text):
        raise RuntimeError("SECURITY/PATH GUARD: Cluster path detected in JSON payload!")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def set_deterministic_seed(seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")


class PreencodedSplit:
    """Holds pre-encoded leak-free sparse/sequence tensors for one split (`train`, `val`, or `test`)."""

    def __init__(
        self,
        records: Sequence[TrajectoryRecord],
        art: GraphArtifacts,
        is_train: bool,
    ):
        self.records = list(records)
        self.n = len(self.records)
        xv, xe, xr, q_stats = encode_grounded_cell_vectors(
            self.records, art.vocab, art.n_nodes, art.idf_visit, art.idf_route
        )
        for i, rec in enumerate(self.records):
            v = [c for c in rec.visits if c != "UNK_CELL"]
            if v:
                unseen_cnt = sum(1 for c in v if (c not in art.vocab) or (not art.is_seen[art.vocab[c]]))
                q_stats[i, 2] = unseen_cnt / len(v)

        self.x_visit_csr = xv
        self.x_end_csr = xe
        self.x_route_csr = xr
        self.x_lex_csr = encode_lexical_matrix(
            self.records, art.lex_vocab, art.lex_idf, art.lex_block_ids, art.n_lex_blocks
        )
        if art.fine_vocab is not None and art.idf_fine is not None and art.fine_operators is not None:
            self.x_fine_csr = encode_fine_cell_vectors(
                self.records, art.fine_vocab, len(art.fine_vocab) + N_SPECIAL, art.idf_fine
            )
        else:
            self.x_fine_csr = sp.csr_matrix((self.n, 0), dtype=np.float32)
        self.query_stats = torch.as_tensor(q_stats, dtype=torch.float32)
        if is_train:
            self.fold_ids = torch.as_tensor(art.oof_profiles["fold_ids"], dtype=torch.long)
        else:
            self.fold_ids = torch.full((self.n,), -1, dtype=torch.long)

        self.labels = torch.as_tensor([r.label for r in self.records], dtype=torch.long)
        self.visit_seqs: List[torch.Tensor] = []
        self.route_seqs: List[torch.Tensor] = []
        self.route_ov_seqs: List[torch.Tensor] = []
        self.fine_seqs: List[torch.Tensor] = []
        self.poi_seqs: List[torch.Tensor] = []
        self.cat_seqs: List[torch.Tensor] = []
        self.clock_seqs: List[torch.Tensor] = []
        self.gap_seqs: List[torch.Tensor] = []
        self.weekdays: List[int] = []

        has_route = any(r.route is not None for r in self.records)
        has_fine = art.fine_vocab is not None
        has_rich = art.poi_vocab is not None and art.cat_vocab is not None
        self.has_route = has_route
        self.has_fine = has_fine
        self.has_rich = has_rich
        self._fast_device: Optional[torch.device] = None

        for rec in self.records:
            v_ids = [art.vocab.get(c, UNK) for c in rec.visits] or [UNK]
            self.visit_seqs.append(torch.tensor(v_ids, dtype=torch.long))

            if has_route:
                r_raw = rec.route or []
                r_ids = [art.vocab.get(c, UNK) for c in r_raw] or [UNK]
                v_set = set(rec.visits)
                ov = [1.0 if c in v_set else 0.0 for c in r_raw] or [0.0]
                self.route_seqs.append(torch.tensor(r_ids, dtype=torch.long))
                self.route_ov_seqs.append(torch.tensor(ov, dtype=torch.float32))

            if has_fine:
                f_raw = rec.visits_fine or []
                f_ids = [art.fine_vocab.get(c, UNK) for c in f_raw[: len(v_ids)]]
                if len(f_ids) < len(v_ids):
                    f_ids.extend([UNK] * (len(v_ids) - len(f_ids)))
                self.fine_seqs.append(torch.tensor(f_ids, dtype=torch.long))

            if has_rich:
                pois = [art.poi_vocab.get(p, 1) for p in (rec.pois or [])[: len(v_ids)]]
                cats = [art.cat_vocab.get(c, 1) for c in (rec.categories or [])[: len(v_ids)]]
                secs = list((rec.clock_seconds or [])[: len(v_ids)])
                gaps = [0.0] + [
                    math.log1p(((b - a) % 86400) / 60.0) for a, b in zip(secs, secs[1:])
                ]
                self.poi_seqs.append(torch.tensor(pois, dtype=torch.long))
                self.cat_seqs.append(torch.tensor(cats, dtype=torch.long))
                self.clock_seqs.append(torch.tensor(secs, dtype=torch.float32))
                self.gap_seqs.append(torch.tensor(gaps, dtype=torch.float32))
                self.weekdays.append(rec.weekday if rec.weekday is not None else 0)

    def prepare_fast_device_cache(self, model: GCNTulhorModel, device: torch.device) -> None:
        """Pre-stage 2D bags, pre-padded sequences, and relational kernel tensors on `device` (zero per-batch H2D!)."""
        self._v_cols, self._v_vals, self._v_klens = _csr_to_padded_2d_bag(self.x_visit_csr, device)
        self._e_cols, self._e_vals, self._e_klens = _csr_to_padded_2d_bag(self.x_end_csr, device)
        self._r_cols, self._r_vals, self._r_klens = _csr_to_padded_2d_bag(self.x_route_csr, device)
        self._l_cols, self._l_vals, self._l_klens = _csr_to_padded_2d_bag(self.x_lex_csr, device)
        self._f_cols, self._f_vals, self._f_klens = _csr_to_padded_2d_bag(self.x_fine_csr, device)

        self._v_lens_np = np.array([len(s) for s in self.visit_seqs], dtype=np.int64)
        self._v_tok_dev = pad_sequence(self.visit_seqs, batch_first=True, padding_value=PAD).to(device)
        if self.has_route:
            self._r_lens_np = np.array([len(s) for s in self.route_seqs], dtype=np.int64)
            self._r_tok_dev = pad_sequence(self.route_seqs, batch_first=True, padding_value=PAD).to(device)
            self._r_ov_dev = pad_sequence(self.route_ov_seqs, batch_first=True, padding_value=0.0).to(device)
        if self.has_fine:
            self._f_tok_dev = pad_sequence(self.fine_seqs, batch_first=True, padding_value=PAD).to(device)
        if self.has_rich:
            self._p_tok_dev = pad_sequence(self.poi_seqs, batch_first=True, padding_value=0).to(device)
            self._c_tok_dev = pad_sequence(self.cat_seqs, batch_first=True, padding_value=0).to(device)
            self._clk_dev = pad_sequence(self.clock_seqs, batch_first=True, padding_value=0.0).to(device)
            self._gap_dev = pad_sequence(self.gap_seqs, batch_first=True, padding_value=0.0).to(device)
            self._wk_dev = torch.as_tensor(self.weekdays, dtype=torch.long, device=device)

        self._q_stats_dev = self.query_stats.to(device)
        self._fold_ids_dev = self.fold_ids.to(device)
        self._labels_dev = self.labels.to(device)

        # Precompute exact relational & novel-neighbor features once when memory-bounded
        if model.diff_stream.large_roster_mode or (self.n * model.diff_stream.n_users > 3_500_000):
            self._rel_feats_dev = None
        else:
            with torch.no_grad():
                dg_static = model.diff_stream._static_specificity_gates()
                rel_chunks = []
                for st in range(0, self.n, 512):
                    en = min(self.n, st + 512)
                    sub_arr = np.arange(st, en, dtype=np.int64)
                    xv_c = _fast_csr_rows_to_coo(self.x_visit_csr, sub_arr, device)
                    xe_c = _fast_csr_rows_to_coo(self.x_end_csr, sub_arr, device)
                    xr_c = _fast_csr_rows_to_coo(self.x_route_csr, sub_arr, device)
                    rf = model.diff_stream.extract_rel_tensor_no_grad(
                        xv_c, xe_c, xr_c, dg_static, self._fold_ids_dev[st:en], self_drop_prob=0.0
                    )
                    rel_chunks.append(rf)
                self._rel_feats_dev = torch.cat(rel_chunks, dim=0)

        self._empty_sp = torch.zeros((0, 0), dtype=torch.float32, device=device)
        self._fast_device = device

    def make_batch(self, indices: Sequence[int], device: torch.device, extra_pad: int = 0) -> BatchInputs:
        idx_arr = np.asarray(indices, dtype=np.int64)
        if self._fast_device is not None and self._fast_device == device and extra_pad == 0:
            idx_dev = torch.as_tensor(idx_arr, dtype=torch.long, device=device)
            max_lv = int(self._v_lens_np[idx_arr].max())
            v_tok = self._v_tok_dev[idx_dev, :max_lv]
            v_pad = v_tok.eq(PAD)

            r_tok = r_pad = r_ov = None
            if self.has_route:
                max_lr = int(self._r_lens_np[idx_arr].max())
                r_tok = self._r_tok_dev[idx_dev, :max_lr]
                r_pad = r_tok.eq(PAD)
                r_ov = self._r_ov_dev[idx_dev, :max_lr]

            f_tok = self._f_tok_dev[idx_dev, :max_lv] if self.has_fine else None
            p_tok = c_tok = clk = lg = wk = None
            if self.has_rich:
                p_tok = self._p_tok_dev[idx_dev, :max_lv]
                c_tok = self._c_tok_dev[idx_dev, :max_lv]
                clk = self._clk_dev[idx_dev, :max_lv]
                lg = self._gap_dev[idx_dev, :max_lv]
                wk = self._wk_dev[idx_dev]

            kv = int(self._v_klens[idx_arr].max()) if self._v_cols.size(1) > 0 else 0
            ke = int(self._e_klens[idx_arr].max()) if self._e_cols.size(1) > 0 else 0
            kr = int(self._r_klens[idx_arr].max()) if self._r_cols.size(1) > 0 else 0
            kl = int(self._l_klens[idx_arr].max()) if self._l_cols.size(1) > 0 else 0
            kf = int(self._f_klens[idx_arr].max()) if self._f_cols.size(1) > 0 else 0

            return BatchInputs(
                x_visit=self._empty_sp,
                x_end=self._empty_sp,
                x_route=self._empty_sp,
                x_lex=self._empty_sp,
                query_stats=self._q_stats_dev[idx_dev],
                fold_ids=self._fold_ids_dev[idx_dev],
                visit_tokens=v_tok,
                visit_pad=v_pad,
                route_tokens=r_tok,
                route_pad=r_pad,
                route_in_visit=r_ov,
                fine_tokens=f_tok,
                poi_tokens=p_tok,
                cat_tokens=c_tok,
                clock_seconds=clk,
                log_gaps=lg,
                weekday=wk,
                labels=self._labels_dev[idx_dev],
                precomp_rel_feats=self._rel_feats_dev[idx_dev] if self._rel_feats_dev is not None else None,
                bag_visit=(self._v_cols[idx_dev, :kv], self._v_vals[idx_dev, :kv]),
                bag_end=(self._e_cols[idx_dev, :ke], self._e_vals[idx_dev, :ke]),
                bag_route=(self._r_cols[idx_dev, :kr], self._r_vals[idx_dev, :kr]),
                bag_lex=(self._l_cols[idx_dev, :kl], self._l_vals[idx_dev, :kl]),
                bag_fine=(self._f_cols[idx_dev, :kf], self._f_vals[idx_dev, :kf]) if self._f_cols.size(1) > 0 else None,
            )

        xv = _fast_csr_rows_to_coo(self.x_visit_csr, idx_arr, device)
        xe = _fast_csr_rows_to_coo(self.x_end_csr, idx_arr, device)
        xr = _fast_csr_rows_to_coo(self.x_route_csr, idx_arr, device)
        xlex = _fast_csr_rows_to_coo(self.x_lex_csr, idx_arr, device)
        xfine = _fast_csr_rows_to_coo(self.x_fine_csr, idx_arr, device) if self.x_fine_csr.shape[1] > 0 else None

        v_list = [self.visit_seqs[i] for i in idx_arr]
        v_tok = pad_sequence(v_list, batch_first=True, padding_value=PAD)
        if extra_pad > 0:
            v_tok = F.pad(v_tok, (0, extra_pad), value=PAD)
        v_pad = v_tok.eq(PAD)

        r_tok = r_pad = r_ov = None
        if self.has_route:
            r_list = [self.route_seqs[i] for i in idx_arr]
            ov_list = [self.route_ov_seqs[i] for i in idx_arr]
            r_tok = pad_sequence(r_list, batch_first=True, padding_value=PAD)
            r_ov = pad_sequence(ov_list, batch_first=True, padding_value=0.0)
            if extra_pad > 0:
                r_tok = F.pad(r_tok, (0, extra_pad), value=PAD)
                r_ov = F.pad(r_ov, (0, extra_pad), value=0.0)
            r_pad = r_tok.eq(PAD)
            r_tok = r_tok.to(device)
            r_pad = r_pad.to(device)
            r_ov = r_ov.to(device)

        f_tok = None
        if self.has_fine:
            f_tok = pad_sequence([self.fine_seqs[i] for i in idx_arr], batch_first=True, padding_value=PAD)
            if extra_pad > 0:
                f_tok = F.pad(f_tok, (0, extra_pad), value=PAD)
            f_tok = f_tok.to(device)

        p_tok = c_tok = clk = lg = wk = None
        if self.has_rich:
            p_tok = pad_sequence([self.poi_seqs[i] for i in idx_arr], batch_first=True, padding_value=0)
            c_tok = pad_sequence([self.cat_seqs[i] for i in idx_arr], batch_first=True, padding_value=0)
            clk = pad_sequence([self.clock_seqs[i] for i in idx_arr], batch_first=True, padding_value=0.0)
            lg = pad_sequence([self.gap_seqs[i] for i in idx_arr], batch_first=True, padding_value=0.0)
            if extra_pad > 0:
                p_tok = F.pad(p_tok, (0, extra_pad), value=0)
                c_tok = F.pad(c_tok, (0, extra_pad), value=0)
                clk = F.pad(clk, (0, extra_pad), value=0.0)
                lg = F.pad(lg, (0, extra_pad), value=0.0)
            p_tok = p_tok.to(device)
            c_tok = c_tok.to(device)
            clk = clk.to(device)
            lg = lg.to(device)
            wk = torch.as_tensor([self.weekdays[i] for i in idx_arr], dtype=torch.long, device=device)

        idx_t = torch.as_tensor(idx_arr, dtype=torch.long)
        return BatchInputs(
            x_visit=xv,
            x_end=xe,
            x_route=xr,
            x_lex=xlex,
            query_stats=self.query_stats[idx_t].to(device),
            fold_ids=self.fold_ids[idx_t].to(device),
            visit_tokens=v_tok.to(device),
            visit_pad=v_pad.to(device),
            route_tokens=r_tok,
            route_pad=r_pad,
            route_in_visit=r_ov,
            fine_tokens=f_tok,
            poi_tokens=p_tok,
            cat_tokens=c_tok,
            clock_seconds=clk,
            log_gaps=lg,
            weekday=wk,
            labels=self.labels[idx_t].to(device),
            x_fine=xfine,
        )


def multiclass_squared_hinge(logits: torch.Tensor, targets: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    bsz, n_cls = logits.shape
    y_onehot = F.one_hot(targets, num_classes=n_cls).float()
    signs = 2.0 * y_onehot - 1.0
    losses = F.relu(margin - signs * logits).pow(2)
    weights = y_onehot + (1.0 / max(1.0, math.sqrt(n_cls))) * (1.0 - y_onehot)
    return (losses * weights).sum(dim=1).mean()


def supervised_contrastive_loss(z: torch.Tensor, targets: torch.Tensor, temp: float = 0.12) -> torch.Tensor:
    bsz = z.size(0)
    if bsz < 4:
        return z.new_zeros(())
    sim = (z @ z.T) / temp
    eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = targets.unsqueeze(0).eq(targets.unsqueeze(1)) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z.new_zeros(())
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_pos_log_prob = (log_prob * pos_mask.float()).sum(dim=1)[has_pos] / pos_mask.float().sum(dim=1)[has_pos]
    return -mean_pos_log_prob.mean()


def compute_metrics(scores: np.ndarray, y_true: np.ndarray, n_users: int) -> Tuple[Dict[str, float], np.ndarray]:
    k_top = min(5, scores.shape[1])
    if scores.shape[1] >= 2000:
        ranks = torch.topk(torch.from_numpy(np.ascontiguousarray(scores)), k=k_top, dim=1, largest=True, sorted=True).indices.numpy()
    else:
        ranks = np.argsort(-scores, axis=1, kind="stable")[:, :k_top]
    pred1 = ranks[:, 0]
    tp = np.bincount(y_true[y_true == pred1], minlength=n_users)
    denom = np.bincount(y_true, minlength=n_users) + np.bincount(pred1, minlength=n_users)
    macro_f1 = float(np.divide(2.0 * tp, denom, out=np.zeros(n_users, dtype=np.float64), where=denom > 0).mean())
    acc1 = float((pred1 == y_true).mean())
    acc5 = float((ranks == y_true[:, None]).any(axis=1).mean())
    return {"macro_f1": macro_f1, "acc1": acc1, "acc5": acc5}, ranks


@torch.inference_mode()
def evaluate_split(
    model: GCNTulhorModel,
    split_data: PreencodedSplit,
    n_users: int,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        caches = model.precompute_eval_caches()
        all_scores = []
        for start in range(0, split_data.n, batch_size):
            stop = min(split_data.n, start + batch_size)
            batch = split_data.make_batch(range(start, stop), device=device)
            logits = model(batch, drop_prob=0.0, return_parts=False, eval_caches=caches)
            all_scores.append(logits.cpu().numpy())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        torch.set_float32_matmul_precision(prev_prec)
    scores = np.concatenate(all_scores, axis=0)
    y_np = split_data.labels.numpy()
    m, ranks = compute_metrics(scores, y_np, n_users)
    return m, ranks, scores


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_and_evaluate(
    condition: str,
    input_mode: str = "vr",
    graph_mode: str = "full",
    stream_mode: str = "joint",
    seed: int = 42,
    split_seed: int = 0,
    precision_arm: str = "fine_route",
    val_only: bool = False,
    epochs: int = 22,
    batch_size: int = 192,
    lr_disc: float = 4.5e-3,
    wd_disc: float = 1.8e-2,
    lr_net: float = 2.6e-3,
    wd_net: float = 1.2e-2,
    drop_prob: float = 0.15,
    seq_dim: int = 128,
    seq_heads: int = 4,
    visit_layers: int = 2,
    device_str: str = "cuda",
    out_subdir: Optional[str] = None,
    force: bool = False,
    max_train_days: Optional[int] = None,
    enable_fine_gcn: bool = False,
) -> dict:
    t_start = time.monotonic()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    if device_str == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA requested but no GPU available!")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if condition in ("rome_taxi",) or condition.startswith("nyc_roster_") or condition == "tdrive_9489":
        tag_cond = f"{condition}_s{split_seed}"
    elif condition in ("nyc108_prec", "nyc126_prec"):
        tag_cond = f"{condition}_{precision_arm}"
    elif max_train_days is not None:
        tag_cond = f"{condition}_k{max_train_days}"
    else:
        tag_cond = condition
    eff_inp_tag = input_mode if stream_mode == "joint" else f"{input_mode}_{stream_mode}"
    mode_folder = "val_runs" if val_only else (out_subdir or "fits")
    out_dir = DEFAULT_RESULTS_DIR / mode_folder / tag_cond / eff_inp_tag / graph_mode / str(seed)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"[SKIP EXISTING] {tag_cond} | {eff_inp_tag} | {graph_mode} | seed={seed} "
            f"-> val_F1={existing['validation_macro_f1']*100:.2f}%",
            flush=True,
        )
        return existing

    rng_seed = seed + 42 if condition in ("rome_taxi",) and seed < 42 else seed
    set_deterministic_seed(rng_seed)

    # 1. Load dataset (test is NEVER loaded when val_only=True!)
    bundle: DatasetBundle = load_dataset(
        condition=condition,
        input_mode=input_mode,
        allow_test=not val_only,
        split_seed=split_seed,
        precision_arm=precision_arm,
        max_train_days=max_train_days,
    )
    n_users = len(bundle.users)

    # 2. Build Multi-Relational Graph & Grounded Features STRICTLY on `bundle.train`!
    art: GraphArtifacts = build_training_graph_and_features(
        train_records=bundle.train,
        n_users=n_users,
        graph_mode=graph_mode,
        rewire_seed=202611 + 17 * rng_seed,
        enable_fine_gcn=enable_fine_gcn,
    )

    train_split = PreencodedSplit(bundle.train, art, is_train=True)
    val_split = PreencodedSplit(bundle.val, art, is_train=False)
    test_split = PreencodedSplit(bundle.test, art, is_train=False) if not val_only else None

    relation_names = list(art.operators.keys())
    ops_coo = {k: csr_to_torch_coo(v, device) for k, v in art.operators.items()}
    f_ops_coo = (
        {k: csr_to_torch_coo(v, device) for k, v in art.fine_operators.items()}
        if art.fine_operators is not None
        else None
    )
    n_fine = (len(art.fine_vocab) + N_SPECIAL) if art.fine_vocab is not None else 0
    n_pois = (len(art.poi_vocab) + 2) if art.poi_vocab is not None else 0
    n_cats = (len(art.cat_vocab) + 2) if art.cat_vocab is not None else 0

    set_deterministic_seed(rng_seed)
    model = GCNTulhorModel(
        n_nodes=art.n_nodes,
        n_users=n_users,
        relation_names=relation_names,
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
        seq_dim=seq_dim,
        seq_heads=seq_heads,
        visit_layers=visit_layers,
        dropout=0.15,
        stream_mode=stream_mode,
        is_seen_fine=art.is_seen_fine,
        fine_node_meta=art.fine_node_meta,
        fine_operators_coo=f_ops_coo,
    ).to(device)

    if stream_mode == "no_disc":
        for dn in ("w_cell_visit", "w_cell_end", "w_cell_route", "w_cell_fine", "w_lex", "b_disc", "lex_block_LogScale", "channel_scales", "fine_scale"):
            if hasattr(model.diff_stream, dn):
                getattr(model.diff_stream, dn).requires_grad_(False)
        for hp in ("hop1_visit_w", "hop2_visit_w", "hop1_end_w", "hop1_route_w", "hop1_fine_w", "hop2_fine_w"):
            if hasattr(model.diff_stream, hp):
                getattr(model.diff_stream, hp).requires_grad_(False)
    elif stream_mode == "no_seq":
        for p in model.seq_stream.parameters():
            p.requires_grad_(False)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    train_split.prepare_fast_device_cache(model, device)
    val_split.prepare_fast_device_cache(model, device)
    if test_split is not None:
        test_split.prepare_fast_device_cache(model, device)

    disc_matrix_names = {"w_cell_visit", "w_cell_end", "w_cell_route", "w_cell_fine", "w_lex", "b_disc"}
    disc_params = []
    net_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(name.endswith(dn) for dn in disc_matrix_names):
            disc_params.append(p)
        else:
            net_params.append(p)

    param_groups = []
    if disc_params:
        param_groups.append({"params": disc_params, "lr": lr_disc, "weight_decay": wd_disc})
    if net_params:
        param_groups.append({"params": net_params, "lr": lr_net, "weight_decay": wd_net})
    optimizer = torch.optim.AdamW(param_groups)

    eff_bsz = min(batch_size, max(64, train_split.n // 16))
    n_batches_per_ep = max(1, math.ceil(train_split.n / eff_bsz))
    total_steps = epochs * n_batches_per_ep
    warmup_steps = min(3 * n_batches_per_ep, total_steps // 5)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    cls_counts = np.bincount(train_split.labels.numpy(), minlength=n_users).astype(np.float32)
    cb_w = (1.0 - 0.99) / (1.0 - np.power(0.99, np.maximum(cls_counts, 1.0)))
    cb_w = torch.as_tensor(cb_w / cb_w.mean(), dtype=torch.float32, device=device)

    rng = np.random.default_rng(rng_seed + 10007)
    best_key = (-1.0, -1.0, -1)
    best_epoch = 0
    best_val_metrics = {}
    best_state = None
    best_source = "ema"
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_split.n)
        ep_loss = 0.0
        n_seen_rows = 0

        for b_start in range(0, train_split.n, eff_bsz):
            b_idx = perm[b_start : b_start + eff_bsz]
            batch = train_split.make_batch(b_idx, device=device)
            y = batch.labels

            s_joint, s_disc, s_rel, s_seq, z_supcon = model(
                batch, drop_prob=drop_prob, return_parts=True
            )

            margin_y = 0.35 * F.one_hot(y, num_classes=n_users).float()
            loss_joint = (
                0.55 * F.cross_entropy(s_joint - margin_y, y, weight=cb_w, label_smoothing=0.03)
                + 0.45 * multiclass_squared_hinge(s_joint, y, margin=1.0)
            )
            loss_rel = F.cross_entropy(s_rel, y, weight=cb_w)

            if stream_mode == "no_disc":
                loss_seq = F.cross_entropy(s_seq, y, weight=cb_w, label_smoothing=0.05)
                loss_sc = supervised_contrastive_loss(z_supcon, y)
                loss = loss_joint + 0.12 * loss_rel + 0.35 * loss_seq + 0.12 * loss_sc
            elif stream_mode == "no_seq":
                loss_disc = (
                    0.5 * F.cross_entropy(s_disc - margin_y, y, weight=cb_w, label_smoothing=0.03)
                    + 0.5 * multiclass_squared_hinge(s_disc, y, margin=1.0)
                )
                l2_disc = sum((p * p).sum() for p in disc_params) * (0.35 / max(100, train_split.n))
                loss = loss_joint + 0.30 * loss_disc + 0.08 * loss_rel + l2_disc
            else:
                loss_disc = (
                    0.5 * F.cross_entropy(s_disc - margin_y, y, weight=cb_w, label_smoothing=0.03)
                    + 0.5 * multiclass_squared_hinge(s_disc, y, margin=1.0)
                )
                loss_seq = F.cross_entropy(s_seq, y, weight=cb_w, label_smoothing=0.05)
                loss_sc = supervised_contrastive_loss(z_supcon, y)
                l2_disc = sum((p * p).sum() for p in disc_params) * (0.35 / max(100, train_split.n))
                loss = loss_joint + 0.30 * loss_disc + 0.08 * loss_rel + 0.45 * loss_seq + 0.12 * loss_sc + l2_disc
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, decay=0.985)

            ep_loss += float(loss.detach().item()) * len(b_idx)
            n_seen_rows += len(b_idx)

        should_eval = (epoch in (1, 4, 8, 12, 15, 18, 20, 21, 22)) or (epoch == epochs)
        if not should_eval:
            continue

        val_raw, _, _ = evaluate_split(model, val_split, n_users, device)
        val_ema = evaluate_split(ema_model, val_split, n_users, device)[0] if epoch >= 10 else val_raw

        if epoch >= 10 and (val_ema["macro_f1"], val_ema["acc1"]) >= (val_raw["macro_f1"], val_raw["acc1"]):
            cand_m, cand_src, cand_mod = val_ema, "ema", ema_model
        else:
            cand_m, cand_src, cand_mod = val_raw, "raw", model

        key = (cand_m["macro_f1"], cand_m["acc1"], -epoch)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_val_metrics = dict(cand_m)
            best_source = cand_src
            best_state = {k: v.detach().cpu().clone() for k, v in cand_mod.state_dict().items()}

        history.append(
            {
                "epoch": epoch,
                "train_loss": ep_loss / max(1, n_seen_rows),
                "val_raw_macro_f1": val_raw["macro_f1"],
                "val_ema_macro_f1": val_ema["macro_f1"],
                "val_macro_f1": cand_m["macro_f1"],
                "val_acc1": cand_m["acc1"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save history.json as a JSON list so verify_leak_free.py verifies argmax(val_macro_f1) == selected_epoch!
    save_json_atomic(out_dir / "history.json", history)

    code_hashes = {
        fname: sha256_file(CODE_DIR / fname)
        for fname in ("data_loader.py", "graph_builder.py", "model.py", "train_and_eval.py")
    }

    result_payload = {
        "condition": tag_cond,
        "base_condition": condition,
        "track": bundle.track,
        "input_mode": eff_inp_tag,
        "base_input_mode": input_mode,
        "graph_mode": graph_mode,
        "stream_mode": stream_mode,
        "seed": seed,
        "val_only": bool(val_only),
        "users": n_users,
        "train_rows": train_split.n,
        "val_rows": val_split.n,
        "selected_epoch": best_epoch,
        "selected_weights": best_source,
        "validation_macro_f1": best_val_metrics["macro_f1"],
        "validation_acc1": best_val_metrics["acc1"],
        "validation_acc5": best_val_metrics["acc5"],
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "graph_stats": art.stats,
        "provenance": bundle.provenance,
        "code_sha256": code_hashes,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_disc": lr_disc,
            "wd_disc": wd_disc,
            "lr_net": lr_net,
            "wd_net": wd_net,
            "drop_prob": drop_prob,
            "seq_dim": seq_dim,
            "seq_heads": seq_heads,
            "visit_layers": visit_layers,
        },
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }

    if stream_mode != "joint":
        result_payload["model_slug"] = (
            f"gcn_{eff_inp_tag}" if graph_mode == "full" else f"gcn_{eff_inp_tag}_{graph_mode}"
        )

    if not val_only and test_split is not None:
        eval_net = copy.deepcopy(model).to(device)
        eval_net.load_state_dict(best_state)
        eval_net.eval()

        if test_split.n >= 4:
            k_chk = min(8, test_split.n)
            prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
            prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
            prev_prec = torch.get_float32_matmul_precision()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            try:
                b_fwd = test_split.make_batch(list(range(k_chk)), device=device, extra_pad=0)
                b_rev = test_split.make_batch(list(reversed(range(k_chk))), device=device, extra_pad=5)
                with torch.inference_mode():
                    out_fwd = eval_net(b_fwd)
                    out_rev = eval_net(b_rev).flip(0)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
                torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
                torch.set_float32_matmul_precision(prev_prec)
            max_diff = float((out_fwd - out_rev).abs().max().item())
            if max_diff > 1e-4:
                raise RuntimeError(f"Batch/padding invariance check failed: max_diff={max_diff}")
            result_payload["invariance_max_logit_diff"] = max_diff

        t_inf0 = time.monotonic()
        test_m, test_ranks, _ = evaluate_split(eval_net, test_split, n_users, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_total_s = time.monotonic() - t_inf0
        pred_path = out_dir / "predictions.csv"
        tmp_pred = out_dir / f"predictions.tmp{os.getpid()}.csv"
        with tmp_pred.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5"])
            for rec, rnk in zip(test_split.records, test_ranks):
                writer.writerow([rec.row_id, rec.user, *[bundle.users[idx] for idx in rnk]])
        tmp_pred.replace(pred_path)

        result_payload.update(
            {
                "test_rows": test_split.n,
                "macro_f1": test_m["macro_f1"],
                "acc1": test_m["acc1"],
                "acc5": test_m["acc5"],
                "infer_total_seconds": infer_total_s,
                "infer_ms_per_query": 1000.0 * infer_total_s / max(1, test_split.n),
                "peak_cuda_mb": (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0,
                "predictions_sha256": sha256_file(pred_path),
                "artifacts": {
                    "predictions.csv": sha256_file(pred_path),
                    "history.json": sha256_file(out_dir / "history.json"),
                },
            }
        )
        print(
            f"[DONE TEST] {tag_cond} | {eff_inp_tag} | {graph_mode} | s={seed} | "
            f"val_F1={best_val_metrics['macro_f1']*100:.2f}% -> test_F1={test_m['macro_f1']*100:.2f}% "
            f"acc1={test_m['acc1']*100:.2f}% acc5={test_m['acc5']*100:.2f}% ({time.monotonic()-t_start:.1f}s)",
            flush=True,
        )
    else:
        result_payload["artifacts"] = {
            "history.json": sha256_file(out_dir / "history.json"),
        }
        print(
            f"[DONE VAL] {tag_cond} | {eff_inp_tag} | {graph_mode} | s={seed} | "
            f"val_F1={best_val_metrics['macro_f1']*100:.2f}% val_acc1={best_val_metrics['acc1']*100:.2f}% "
            f"ep={best_epoch} ({time.monotonic()-t_start:.1f}s)",
            flush=True,
        )

    result_payload["runtime_seconds"] = time.monotonic() - t_start
    save_json_atomic(manifest_path, result_payload)
    return result_payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", required=True)
    p.add_argument("--input_mode", default="vr")
    p.add_argument("--graph_mode", default="full", choices=["full", "identity", "rewired", "geo", "flow"])
    p.add_argument("--stream_mode", default="joint", choices=["joint", "no_disc", "no_seq"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--precision_arm", default="fine_route")
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--batch_size", type=int, default=192)
    p.add_argument("--lr_disc", type=float, default=4.5e-3)
    p.add_argument("--wd_disc", type=float, default=1.8e-2)
    p.add_argument("--lr_net", type=float, default=2.6e-3)
    p.add_argument("--wd_net", type=float, default=1.2e-2)
    p.add_argument("--drop_prob", type=float, default=0.15)
    p.add_argument("--seq_dim", type=int, default=128)
    p.add_argument("--seq_heads", type=int, default=4)
    p.add_argument("--visit_layers", type=int, default=2)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--out_subdir", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--max_train_days", type=int, default=None)
    p.add_argument("--enable_fine_gcn", action="store_true")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_and_evaluate(
        condition=args.condition,
        input_mode=args.input_mode,
        graph_mode=args.graph_mode,
        stream_mode=args.stream_mode,
        seed=args.seed,
        split_seed=args.split_seed,
        precision_arm=args.precision_arm,
        val_only=args.val_only,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_disc=args.lr_disc,
        wd_disc=args.wd_disc,
        lr_net=args.lr_net,
        wd_net=args.wd_net,
        drop_prob=args.drop_prob,
        seq_dim=args.seq_dim,
        seq_heads=args.seq_heads,
        visit_layers=args.visit_layers,
        device_str=args.device,
        out_subdir=args.out_subdir,
        force=args.force,
        max_train_days=args.max_train_days,
        enable_fine_gcn=args.enable_fine_gcn,
    )
