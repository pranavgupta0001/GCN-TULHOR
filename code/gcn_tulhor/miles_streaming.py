"""MiLES 800-User Prequential Cold-Start Streaming Benchmark (`miles_streaming.py`).

Evaluates strictly prequential (`tested_before_update=True`) online trajectory-user linkers
on the pinned 800-user `foursquare_NYC` (61,218 trajectories) and `foursquare_TKY` (78,220 trajectories)
cold-start streams:
  1. `full`: Online Multi-Relational Grounded GCN-TULHOR (causal online hex expansion + positional encoding)
  2. `identity`: Online w/o GCN control (gamma = 0)
  3. `rewired`: Online Degree-Rewired graph control (Maslov-Sneppen switching over causal graph)
  4. `online_sparse`: Strictly past-only Online TF-IDF Cell + Hour Cosine/Linear Baseline
  5. `miles_native`: Upstream MiLES Multi-Scale Hex + Temporal Transformer-LSTM (Cazzonelli & Thoma 2026)

Zero future-stream cell lookahead: at step t, only cells visited strictly at steps < t and their
deterministic 1-ring / 2-ring axial hexagonal neighbors exist in the online spatial graph G_{<t}.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code"))
from tulbench_paths import get_miles_upstream_root  # noqa: E402
from graph_builder import csr_to_torch_coo, rewire_edges, sym_normalize_offdiag  # noqa: E402

DEFAULT_RESULTS_DIR = Path(
    os.environ.get(
        "TSAS_GCN_RESULTS_DIR",
        str(REPO_ROOT / "results" / "fits"),
    )
)
MILES_UPSTREAM = get_miles_upstream_root()
_CLUSTER_PATH_RE = re.compile(r"(?:/" + "work/hdd/|/" + "scratch/|/" + "u/[A-Za-z0-9_.-]+)")

RING1_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
RING2_DIRS = [
    (2, 0), (-2, 0), (0, 2), (0, -2), (2, -2), (-2, 2),
    (2, -1), (1, -2), (-1, -1), (-2, 1), (-1, 2), (1, 1),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if _CLUSTER_PATH_RE.search(text):
        raise RuntimeError("Cluster path detected in JSON!")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class OnlineGroundedGCNTulhor(nn.Module):
    """Strictly Causal Prequential Online Multi-Relational Grounded GCN-TULHOR."""

    def __init__(
        self,
        max_nodes: int,
        n_users: int,
        n_times: int,
        graph_mode: str,
        dim: int = 160,
        max_seq_len: int = 305,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.n_nodes = max_nodes
        self.n_users = n_users
        self.n_times = n_times + 2
        self.graph_mode = graph_mode
        self.dim = dim
        self.dev = device

        self.rel_names = ("hex_r1", "hex_r2", "hex_hier")
        empty_coo = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
            (max_nodes, max_nodes),
            device=device,
        ).coalesce()
        for k in self.rel_names:
            self.register_buffer(f"op_{k}", empty_coo.clone(), persistent=False)

        # Neural R-GCN + Positional + Coordinate + Time Sequence Encoder
        self.cell_emb = nn.Embedding(max_nodes, dim, padding_idx=0)
        self.register_buffer("seen_cell_mask", torch.zeros(max_nodes, 1, dtype=torch.float32), persistent=False)
        self.time_emb = nn.Embedding(self.n_times, 32, padding_idx=0)
        self.xy_proj = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32))
        self.in_fusion = nn.Sequential(
            nn.Linear(dim + 64, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )

        # Sinusoidal + Relative-Progress Positional Encodings (strict order sensitivity)
        pos = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_seq_len, dim)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pos_table", pe, persistent=False)
        self.rel_pos_mlp = nn.Sequential(nn.Linear(1, dim), nn.Tanh())

        self.rgcn_self = nn.Linear(dim, dim)
        self.rgcn_rels = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in self.rel_names})
        self.rgcn_norm = nn.LayerNorm(dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=4,
            dim_feedforward=2 * dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.seq_head = nn.Linear(dim, n_users)

        # Learnable multi-hop grounded diffusion weights & stream fusion parameters
        self.hop1_w = nn.Parameter(torch.tensor([0.32, 0.14, 0.16], dtype=torch.float32))
        self.hop2_w = nn.Parameter(torch.tensor([0.12, 0.05, 0.05], dtype=torch.float32))
        self.flow_w = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
        self.mem_temp = nn.Parameter(torch.tensor(18.0, dtype=torch.float32))
        self.time_mem_weight = nn.Parameter(torch.tensor(4.5, dtype=torch.float32))
        self.seq_weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Strictly past-only (< t) causal online graph & memory buffers
        self.coord_to_id: Dict[Tuple[int, int], int] = {}
        self.seen_coords: set[Tuple[int, int]] = set()
        self.next_node_id = 1
        self.dirty_static_graph = False

        self.register_buffer("doc_count", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("cell_df", torch.zeros(max_nodes, dtype=torch.float32), persistent=False)
        self.register_buffer("user_cell_mass", torch.zeros(max_nodes, n_users, dtype=torch.float32), persistent=False)
        self.register_buffer("user_hour_mass", torch.zeros(26, n_users, dtype=torch.float32), persistent=False)
        self.register_buffer("user_seen", torch.zeros(n_users, dtype=torch.float32), persistent=False)

        self.flow_counts: Counter = Counter()
        self.steps_since_rebuild = 0
        self.flow_op: torch.Tensor = empty_coo.clone()
        self.last_nnz_stats: Dict[str, int] = {k: 0 for k in self.rel_names}

    def _get_or_alloc_coord(self, qr: Tuple[int, int]) -> int:
        nid = self.coord_to_id.get(qr)
        if nid is not None:
            return nid
        if self.next_node_id >= self.n_nodes:
            return 0
        nid = self.next_node_id
        self.next_node_id += 1
        self.coord_to_id[qr] = nid
        self.dirty_static_graph = True
        return nid

    def _rebuild_causal_operators(self, seed: int) -> None:
        """Rebuild static axial hex operators + flow operator strictly over past-registered V_{<t}."""
        if self.graph_mode == "identity":
            return
        if self.dirty_static_graph and len(self.coord_to_id) >= 4:
            e_r1: Dict[Tuple[int, int], float] = {}
            e_r2: Dict[Tuple[int, int], float] = {}
            tile_groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)

            for (q, r), u in self.coord_to_id.items():
                for dq, dr in RING1_DIRS:
                    v = self.coord_to_id.get((q + dq, r + dr))
                    if v is not None and u < v:
                        e_r1[(u, v)] = 1.0
                for dq, dr in RING2_DIRS:
                    v = self.coord_to_id.get((q + dq, r + dr))
                    if v is not None and u < v:
                        e_r2[(u, v)] = 1.0
                tq = (q + r // 2) // 3
                tr = r // 3
                tile_groups[(tq, tr)].append(u)

            e_hier: Dict[Tuple[int, int], float] = defaultdict(float)
            for grp in tile_groups.values():
                if 1 < len(grp) <= 32:
                    w = 1.0 / (len(grp) - 1)
                    for i in range(len(grp)):
                        for j in range(i + 1, len(grp)):
                            a, b = grp[i], grp[j]
                            e_hier[(a, b) if a < b else (b, a)] += w

            raw_ops = {"hex_r1": e_r1, "hex_r2": e_r2, "hex_hier": dict(e_hier)}
            for idx, (name, edges) in enumerate(raw_ops.items()):
                if self.graph_mode == "rewired":
                    edges, _ = rewire_edges(edges, seed=seed + 313 * idx + len(edges))
                csr = sym_normalize_offdiag(edges, self.n_nodes)
                self.last_nnz_stats[name] = int(csr.nnz)
                setattr(self, f"op_{name}", csr_to_torch_coo(csr, self.dev))
            self.dirty_static_graph = False

        if len(self.flow_counts) >= 4:
            f_edges = {k: math.log1p(v) for k, v in self.flow_counts.items()}
            if self.graph_mode == "rewired":
                f_edges, _ = rewire_edges(f_edges, seed=seed + len(f_edges))
            csr_f = sym_normalize_offdiag(f_edges, self.n_nodes)
            self.flow_op = csr_to_torch_coo(csr_f, self.dev)

    def _node_representations(self) -> torch.Tensor:
        # Mask untrained embeddings on unseen ring cells so w/o GCN never injects random OOV noise
        e = self.cell_emb.weight * self.seen_cell_mask
        msg = torch.zeros_like(e)
        has_e = False
        for k in self.rel_names:
            op = getattr(self, f"op_{k}")
            if op._nnz() > 0:
                has_e = True
                msg = msg + torch.sparse.mm(op, self.rgcn_rels[k](e))
        delta = F.gelu(self.rgcn_self(e) + (msg if has_e else 0.0))
        out = self.rgcn_norm(e + delta)
        out[0] = 0.0
        return out

    def _encode_qr_sequences(self, qr_list: List[List[Tuple[int, int]]]) -> List[torch.Tensor]:
        """Map query (q, r) sequences strictly through past-registered coord_to_id (0=PAD, unknown->0 masked or OOV)."""
        seqs = []
        for qrs in qr_list:
            # Keep 1..next_node_id-1 if in causal V_{<t}, else 0 (unseen outside 2-ring of all past visits)
            # Ensure sequence has length >= 1 for padding mask tracking by separating token ID from length
            mapped = [self.coord_to_id.get(qr, 0) for qr in qrs[:300]]
            seqs.append(torch.tensor(mapped, dtype=torch.long))
        return seqs

    def forward_logits(
        self,
        qr_list: List[List[Tuple[int, int]]],
        t_list: List[torch.Tensor],
        xy_list: List[torch.Tensor],
    ) -> torch.Tensor:
        bsz = len(qr_list)
        lengths = [max(1, min(300, len(qrs))) for qrs in qr_list]
        c_seqs = self._encode_qr_sequences(qr_list)
        h_seqs = [t[:300, 0].long().clamp(0, self.n_times - 1) for t in t_list]
        xy_seqs = [xy[:300].float() for xy in xy_list]

        c_pad_t = pad_sequence(c_seqs, batch_first=True, padding_value=0).to(self.dev)
        h_pad_t = pad_sequence(h_seqs, batch_first=True, padding_value=0).to(self.dev)
        xy_pad_t = pad_sequence(xy_seqs, batch_first=True, padding_value=0.0).to(self.dev)
        max_t = c_pad_t.size(1)
        len_t = torch.tensor(lengths, dtype=torch.long, device=self.dev).unsqueeze(1)
        pos_idx = torch.arange(max_t, device=self.dev).unsqueeze(0)
        pad_mask = pos_idx >= len_t

        nodes = self._node_representations()
        rel_prog = (pos_idx.float() / (len_t.float() - 1.0).clamp_min(1.0)).clamp(0.0, 1.0).unsqueeze(-1)
        pos_enc = self.pos_table[:max_t].unsqueeze(0) + self.rel_pos_mlp(rel_prog)

        tok_in = self.in_fusion(
            torch.cat([nodes[c_pad_t], self.time_emb(h_pad_t), self.xy_proj(xy_pad_t)], dim=-1)
        )
        tok_in = (tok_in + pos_enc).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        enc = self.encoder(tok_in, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (enc * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        s_seq = self.seq_head(pooled)

        if float(self.doc_count.item()) < 1.0:
            return s_seq

        idf = torch.log((1.0 + self.doc_count) / (1.0 + self.cell_df)) + 1.0
        idf[0] = 0.0

        valid_cell_f = ((~pad_mask) & (c_pad_t > 0)).float()
        cnt_c = torch.zeros((bsz, self.n_nodes), dtype=torch.float32, device=self.dev)
        cnt_c.scatter_add_(1, c_pad_t, valid_cell_f)
        cnt_c[:, 0] = 0.0
        w_c = torch.where(cnt_c > 0.0, (1.0 + torch.log(cnt_c.clamp_min(1.0))) * idf.unsqueeze(0), 0.0)
        xq = w_c / w_c.norm(dim=1, keepdim=True).clamp_min(1e-8)

        valid_f = (~pad_mask).float()
        h_clamped = h_pad_t.clamp(0, 25).masked_fill(pad_mask, 0)
        cnt_h = torch.zeros((bsz, 26), dtype=torch.float32, device=self.dev)
        cnt_h.scatter_add_(1, h_clamped, valid_f)
        cnt_h[:, 0] = 0.0
        w_h = torch.where(cnt_h > 0.0, 1.0 + torch.log(cnt_h.clamp_min(1.0)), 0.0)
        hq = w_h / w_h.norm(dim=1, keepdim=True).clamp_min(1e-8)

        dq = xq
        xq_t = xq.transpose(0, 1)
        w1 = F.softplus(self.hop1_w)
        w2 = F.softplus(self.hop2_w)
        for idx, k in enumerate(self.rel_names):
            op = getattr(self, f"op_{k}")
            if op._nnz() > 0:
                d1_t = torch.sparse.mm(op, xq_t)
                d2_t = torch.sparse.mm(op, d1_t)
                dq = dq + w1[idx] * d1_t.transpose(0, 1) + w2[idx] * d2_t.transpose(0, 1)

        if self.flow_op._nnz() > 0:
            dflow_t = torch.sparse.mm(self.flow_op, xq_t)
            dq = dq + F.softplus(self.flow_w) * dflow_t.transpose(0, 1)

        weighted_user_cells = self.user_cell_mass * idf.unsqueeze(1)
        u_norms = weighted_user_cells.norm(dim=0, keepdim=True).clamp_min(1e-6)
        p_users = weighted_user_cells / u_norms

        uh_norms = self.user_hour_mass.norm(dim=0, keepdim=True).clamp_min(1e-6)
        p_hours = self.user_hour_mass / uh_norms

        s_mem = F.softplus(self.mem_temp) * (dq @ p_users) + F.softplus(self.time_mem_weight) * (hq @ p_hours)
        seen_u_mask = (self.user_seen > 0).float().unsqueeze(0)
        return F.softplus(self.seq_weight) * s_seq + s_mem * seen_u_mask

    @torch.no_grad()
    def register_batch_coords_for_train(self, qr_list: List[List[Tuple[int, int]]]) -> None:
        """Called AFTER prequential prediction so current batch's training forward sees its own visited cells."""
        new_seen_ids = []
        for qrs in qr_list:
            for q, r in qrs[:300]:
                nid = self._get_or_alloc_coord((q, r))
                if (q, r) not in self.seen_coords and nid > 0:
                    self.seen_coords.add((q, r))
                    new_seen_ids.append(nid)
                # Causally expand deterministic 1-ring and 2-ring hex neighbors around visited cell
                for dq, dr in RING1_DIRS:
                    self._get_or_alloc_coord((q + dq, r + dr))
                for dq, dr in RING2_DIRS:
                    self._get_or_alloc_coord((q + dq, r + dr))
        if new_seen_ids:
            idx_t = torch.tensor(new_seen_ids, dtype=torch.long, device=self.dev)
            self.seen_cell_mask[idx_t, 0] = 1.0

    @torch.no_grad()
    def update_memory(
        self,
        qr_list: List[List[Tuple[int, int]]],
        t_list: List[torch.Tensor],
        u_labels: torch.Tensor,
        seed: int,
    ) -> None:
        """Strictly called AFTER prequential prediction & loss computation on current batch."""
        self.doc_count += float(len(qr_list))
        for qrs, t, u_t in zip(qr_list, t_list, u_labels):
            u = int(u_t.item())
            self.user_seen[u] += 1.0
            c_ids = [self.coord_to_id[qr] for qr in qrs[:300] if qr in self.coord_to_id and self.coord_to_id[qr] > 0]
            if c_ids:
                cs = torch.tensor(c_ids, dtype=torch.long, device=self.dev)
                uniq_c, cnt_c = torch.unique(cs, return_counts=True)
                self.cell_df[uniq_c] += 1.0
                tf_c = 1.0 + torch.log(cnt_c.float())
                self.user_cell_mass[uniq_c, u] += tf_c / tf_c.norm().clamp_min(1e-8)

                if self.graph_mode != "identity":
                    for a, b in zip(c_ids, c_ids[1:]):
                        if a != b:
                            self.flow_counts[(a, b) if a < b else (b, a)] += 1

            hs = t[:300, 0].long().clamp(0, 25).to(self.dev)
            uniq_h, cnt_h = torch.unique(hs, return_counts=True)
            tf_h = 1.0 + torch.log(cnt_h.float())
            self.user_hour_mass[uniq_h, u] += tf_h / tf_h.norm().clamp_min(1e-8)

        self.steps_since_rebuild += 1
        if self.graph_mode != "identity" and (self.steps_since_rebuild >= 25 or self.doc_count.item() <= 64.0):
            self._rebuild_causal_operators(seed)
            self.steps_since_rebuild = 0


class OnlineSparseLinearScorer:
    """Strictly Past-Only Online TF-IDF Cell + Transition Bigram + Hour Cosine/Linear Baseline."""

    def __init__(self, max_features: int, n_users: int, device: torch.device):
        self.max_f = max_features
        self.n_users = n_users
        self.dev = device
        self.feat_to_id: Dict[str, int] = {}
        self.next_id = 1
        self.doc_count = 0.0
        self.df = torch.zeros(max_features, dtype=torch.float32, device=device)
        self.user_mass = torch.zeros(max_features, n_users, dtype=torch.float32, device=device)
        self.user_hour = torch.zeros(26, n_users, dtype=torch.float32, device=device)
        self.user_seen = torch.zeros(n_users, dtype=torch.float32, device=device)

    def _tokens(self, qrs: List[Tuple[int, int]]) -> List[str]:
        toks = [f"u:{q}:{r}" for q, r in qrs[:300]]
        toks.extend(f"b:{a[0]}:{a[1]}>{b[0]}:{b[1]}" for a, b in zip(qrs[:300], qrs[1:300]) if a != b)
        return toks

    @torch.no_grad()
    def predict_logits(self, qr_list: List[List[Tuple[int, int]]], t_list: List[torch.Tensor]) -> torch.Tensor:
        bsz = len(qr_list)
        if self.doc_count < 1.0:
            return torch.zeros((bsz, self.n_users), dtype=torch.float32, device=self.dev)
        idf = torch.log((1.0 + self.doc_count) / (1.0 + self.df)) + 1.0
        idf[0] = 0.0
        w_users = self.user_mass * idf.unsqueeze(1)
        p_users = w_users / w_users.norm(dim=0, keepdim=True).clamp_min(1e-6)
        p_hours = self.user_hour / self.user_hour.norm(dim=0, keepdim=True).clamp_min(1e-6)

        xq = torch.zeros((bsz, self.max_f), dtype=torch.float32, device=self.dev)
        hq = torch.zeros((bsz, 26), dtype=torch.float32, device=self.dev)
        for b_i, (qrs, t) in enumerate(zip(qr_list, t_list)):
            cnt = Counter(self.feat_to_id[tk] for tk in self._tokens(qrs) if tk in self.feat_to_id)
            if cnt:
                cols = torch.tensor(list(cnt.keys()), dtype=torch.long, device=self.dev)
                vals = torch.tensor(list(cnt.values()), dtype=torch.float32, device=self.dev)
                w = (1.0 + torch.log(vals)) * idf[cols]
                xq[b_i, cols] = w / w.norm().clamp_min(1e-8)
            hs = t[:300, 0].long().clamp(0, 25).to(self.dev)
            uh, ch = torch.unique(hs, return_counts=True)
            wh = 1.0 + torch.log(ch.float())
            hq[b_i, uh] = wh / wh.norm().clamp_min(1e-8)

        scores = 18.0 * (xq @ p_users) + 4.0 * (hq @ p_hours)
        # Untouched cold-start users get -1e-3 so unseen users don't block seen matches, breaking ties stably
        seen_mask = (self.user_seen > 0).float().unsqueeze(0)
        return scores * seen_mask - 1e-4 * (1.0 - seen_mask)

    @torch.no_grad()
    def update(self, qr_list: List[List[Tuple[int, int]]], t_list: List[torch.Tensor], u_labels: torch.Tensor) -> None:
        self.doc_count += float(len(qr_list))
        for qrs, t, u_t in zip(qr_list, t_list, u_labels):
            u = int(u_t.item())
            self.user_seen[u] += 1.0
            f_ids = []
            for tk in self._tokens(qrs):
                fid = self.feat_to_id.get(tk)
                if fid is None and self.next_id < self.max_f:
                    fid = self.next_id
                    self.next_id += 1
                    self.feat_to_id[tk] = fid
                if fid is not None:
                    f_ids.append(fid)
            if f_ids:
                fs = torch.tensor(f_ids, dtype=torch.long, device=self.dev)
                uf, cf = torch.unique(fs, return_counts=True)
                self.df[uf] += 1.0
                tf = 1.0 + torch.log(cf.float())
                self.user_mass[uf, u] += tf / tf.norm().clamp_min(1e-8)
            hs = t[:300, 0].long().clamp(0, 25).to(self.dev)
            uh, ch = torch.unique(hs, return_counts=True)
            tfh = 1.0 + torch.log(ch.float())
            self.user_hour[uh, u] += tfh / tfh.norm().clamp_min(1e-8)


@lru_cache(maxsize=4)
def _load_miles_cached(dataset: str):
    sys.path.insert(0, str(MILES_UPSTREAM.parent / "deps"))
    sys.path.insert(0, str(MILES_UPSTREAM))
    from src.data.discretization import discretize_coordinates
    from src.data.utils import get_trajectories, load_data

    raw_gz = MILES_UPSTREAM / "data/processed" / f"{dataset}_800.csv.gz"
    raw_sha = sha256_file(raw_gz)
    df, _, t_features, _ = load_data(dataset, 800)
    dfd = discretize_coordinates(df, n_rows=300, shape="hex", col_suffix=0)
    dfd["cell0"] = dfd.groupby(["q0", "r0"], sort=False).ngroup() + 1
    cell_id_to_qr = {
        int(cid): (int(q), int(r))
        for cid, q, r in dfd[["cell0", "q0", "r0"]].drop_duplicates().to_numpy().tolist()
    }
    expected_labels = dfd.groupby("t_idx", sort=False)["user"].first().to_numpy()
    n_time0 = int(dfd[t_features[0]].nunique() + 1)
    trajectories = get_trajectories(dfd, ["point", "cell0"], t_features)
    return raw_sha, cell_id_to_qr, expected_labels, n_time0, trajectories


def _run_miles_native_upstream(
    dataset: str,
    seed: int,
    batch_size: int,
    smoke: bool,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, str, int]:
    """Run upstream MiLES (Cazzonelli & Thoma 2026): multi-scale hex MilesEmbedding + T3S Transformer-LSTM."""
    sys.path.insert(0, str(MILES_UPSTREAM.parent / "deps"))
    sys.path.insert(0, str(MILES_UPSTREAM))
    from src.data.utils import get_discretization, get_trajectories, load_data
    from src.models.t3s import T3S

    raw_gz = MILES_UPSTREAM / "data/processed" / f"{dataset}_800.csv.gz"
    raw_sha = sha256_file(raw_gz)
    df, _, t_features, _ = load_data(dataset, 800)
    q_df = get_discretization(df, 300, shape="hex", aggregation_mode="grow", grow_factor=2)
    cell_cols = [c for c in q_df.columns if c.startswith("cell")][:4]
    n_locs = [int(q_df[c].max()) + 2 for c in cell_cols]
    n_times = [int(q_df[t_features[0]].max()) + 2]
    full_labels = q_df.groupby("t_idx", sort=False)["user"].first().to_numpy()
    full_trajs = get_trajectories(q_df, cell_cols, [t_features[0]])

    ds_items = full_trajs[:320] if smoke else full_trajs
    expected_labels = full_labels[:320] if smoke else full_labels

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = T3S(
        n_locs=n_locs,
        n_users=800,
        n_times=n_times,
        embedding_type="lookup_weighted_concat",
        embedding_weight_factor=2,
        loc_embedding_dim=128,
        time_embedding_dim=16,
        n_layers=1,
        n_heads=16,
        device=device,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    all_true: List[int] = []
    all_top5: List[np.ndarray] = []
    n_total = len(ds_items)

    for start in range(0, n_total, batch_size):
        chunk = [ds_items[i] for i in range(start, min(n_total, start + batch_size))]
        xc = [torch.from_numpy(np.array(row[0], copy=True)).long()[:300] + 1 for row in chunk]
        tc = [torch.from_numpy(np.array(row[1], copy=True)).long()[:300] for row in chunk]
        llc = [torch.from_numpy(np.array(row[2], copy=True)).float()[:300] for row in chunk]
        uc = torch.tensor([int(row[3]) for row in chunk], dtype=torch.long, device=device)
        seq_lens = torch.tensor([len(x) for x in xc], dtype=torch.long)

        x_pad = pad_sequence(xc, batch_first=True, padding_value=0).to(device)
        t_pad = pad_sequence(tc, batch_first=True, padding_value=0).to(device)
        ll_pad = pad_sequence(llc, batch_first=True, padding_value=0.0).to(device)

        model.eval()
        with torch.inference_mode():
            pred_logits = model(x_pad, t_pad, ll_pad, seq_lens)
            top5 = pred_logits.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().numpy()
        all_true.extend(uc.cpu().tolist())
        all_top5.append(top5)

        model.train()
        train_logits = model(x_pad, t_pad, ll_pad, seq_lens)
        loss = F.cross_entropy(train_logits, uc)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    y_arr = np.asarray(all_true, dtype=np.int64)
    ranks_arr = np.concatenate(all_top5, axis=0)
    np.testing.assert_array_equal(y_arr, expected_labels)
    return y_arr, ranks_arr, raw_sha, int(n_locs[0])


def run_miles_streaming(
    dataset: str,
    graph_mode: str = "full",  # 'full' | 'identity' | 'rewired' | 'online_sparse' | 'miles_native'
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    smoke: bool = False,
    device_str: str = "cuda",
    force: bool = False,
) -> dict:
    t0 = time.monotonic()
    mode_sub = Path("val_runs") / "miles_smoke" if smoke else Path("fits") / "miles_streaming"
    out_dir = DEFAULT_RESULTS_DIR / mode_sub / dataset / graph_mode / str(seed)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text())
        print(f"[SKIP EXISTING] MiLES {dataset} | {graph_mode} | seed={seed} -> F1={existing['macro_f1']*100:.2f}%", flush=True)
        return existing

    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    if graph_mode == "miles_native":
        y_arr, ranks_arr, raw_sha, n_cells = _run_miles_native_upstream(dataset, seed, batch_size, smoke, device)
        nnz_stats: Dict[str, int] = {}
    else:
        raw_sha, cell_id_to_qr, full_labels, n_time0, full_trajs = _load_miles_cached(dataset)
        ds_items = full_trajs[:320] if smoke else full_trajs
        expected_labels = full_labels[:320] if smoke else full_labels

        if graph_mode == "online_sparse":
            sp_model = OnlineSparseLinearScorer(max_features=120000, n_users=800, device=device)
            all_true_s: List[int] = []
            all_top5_s: List[np.ndarray] = []
            n_total = len(ds_items)
            for start in range(0, n_total, batch_size):
                chunk = [ds_items[i] for i in range(start, min(n_total, start + batch_size))]
                qr_b = [[cell_id_to_qr[int(cid)] for cid in row[0][:, 1][:300]] for row in chunk]
                t_b = [torch.from_numpy(np.array(row[1][:, 0:1], copy=True)).long() for row in chunk]
                u_b = torch.tensor([int(row[3]) for row in chunk], dtype=torch.long, device=device)

                pred_logits = sp_model.predict_logits(qr_b, t_b)
                top5 = pred_logits.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().numpy()
                all_true_s.extend(u_b.cpu().tolist())
                all_top5_s.append(top5)
                sp_model.update(qr_b, t_b, u_b)

            y_arr = np.asarray(all_true_s, dtype=np.int64)
            ranks_arr = np.concatenate(all_top5_s, axis=0)
            np.testing.assert_array_equal(y_arr, expected_labels)
            n_cells = len(cell_id_to_qr)
            nnz_stats = {"online_features": int(sp_model.next_id - 1)}
        else:
            model = OnlineGroundedGCNTulhor(
                max_nodes=48000,
                n_users=800,
                n_times=n_time0,
                graph_mode=graph_mode,
                dim=160,
                device=device,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            all_true: List[int] = []
            all_top5: List[np.ndarray] = []
            n_total = len(ds_items)
            for start in range(0, n_total, batch_size):
                chunk = [ds_items[i] for i in range(start, min(n_total, start + batch_size))]
                qr_b = [[cell_id_to_qr[int(cid)] for cid in row[0][:, 1][:300]] for row in chunk]
                t_b = [torch.from_numpy(np.array(row[1][:, 0:1], copy=True)).long() for row in chunk]
                xy_b = [torch.from_numpy(np.array(row[2], copy=True)).float() for row in chunk]
                u_b = torch.tensor([int(row[3]) for row in chunk], dtype=torch.long, device=device)

                # 1. STRICT CAUSAL PREQUENTIAL TEST STEP (strictly < t graph & memory!)
                model.eval()
                with torch.inference_mode():
                    pred_logits = model.forward_logits(qr_b, t_b, xy_b)
                    top5 = pred_logits.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().numpy()
                all_true.extend(u_b.cpu().tolist())
                all_top5.append(top5)

                # 2. CAUSAL REGISTRATION + ONLINE TRAIN STEP + MEMORY UPDATE
                model.register_batch_coords_for_train(qr_b)
                model.train()
                train_logits = model.forward_logits(qr_b, t_b, xy_b)
                loss = F.cross_entropy(train_logits, u_b)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                model.update_memory(qr_b, t_b, u_b, seed=202699 + 31 * seed)

            y_arr = np.asarray(all_true, dtype=np.int64)
            ranks_arr = np.concatenate(all_top5, axis=0)
            np.testing.assert_array_equal(y_arr, expected_labels)
            n_cells = int(model.next_node_id - 1)
            nnz_stats = dict(model.last_nnz_stats)

    macro_f1 = float(f1_score(y_arr, ranks_arr[:, 0], labels=np.arange(800), average="macro", zero_division=0))
    acc1 = float((ranks_arr[:, 0] == y_arr).mean())
    acc5 = float((ranks_arr == y_arr[:, None]).any(axis=1).mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    tmp_pred = out_dir / f"predictions.tmp{os.getpid()}.csv"
    with tmp_pred.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5"])
        for idx, (u_true, rnk) in enumerate(zip(y_arr, ranks_arr)):
            writer.writerow([f"{dataset}_{idx}", str(u_true), *[str(int(k)) for k in rnk]])
    tmp_pred.replace(pred_path)

    payload = {
        "condition": f"miles_{dataset}",
        "dataset": dataset,
        "track": "miles_streaming",
        "graph_mode": graph_mode,
        "seed": seed,
        "smoke": bool(smoke),
        "tested_before_update": True,
        "causal_lattice_no_future_lookahead": True,
        "users": 800,
        "test_rows": int(len(y_arr)),
        "cells": int(n_cells),
        "macro_f1": macro_f1,
        "acc1": acc1,
        "acc5": acc5,
        "operator_nnz": nnz_stats,
        "raw_sha256": raw_sha,
        "code_sha256": sha256_file(Path(__file__)),
        "artifacts": {"predictions.csv": sha256_file(pred_path)},
        "runtime_seconds": time.monotonic() - t0,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    save_json_atomic(manifest_path, payload)
    print(
        f"[DONE MILES] {dataset} | {graph_mode} | seed={seed} -> F1={macro_f1*100:.2f}% "
        f"acc1={acc1*100:.2f}% acc5={acc5*100:.2f}% ({payload['runtime_seconds']:.1f}s)",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["foursquare_NYC", "foursquare_TKY"])
    p.add_argument(
        "--graph_mode",
        default="full",
        choices=["full", "identity", "rewired", "online_sparse", "miles_native"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    run_miles_streaming(a.dataset, a.graph_mode, a.seed, smoke=a.smoke, device_str=a.device, force=a.force)
