"""Multi-Relational Grounded GCN-TULHOR Architecture (`model.py`).

Eliminates linear free-table reparameterization collapse (E = T^{-1} E') and single-[CLS]
sequence bottlenecks via a Dual-Stream Multi-Relational Graph-Enhanced Architecture:

  Stream 1 (Grounded Multi-Hop Graph-Diffusion & Relational Evidence Stream):
    - Specificity/entropy-gated multi-hop propagation (S_r^k, k=1,2) of grounded query
      visitation, daily-anchor, and route activations over V = V_train U N_1^H3 U N_2^H3.
    - Parameter-shared seen-cell discriminative classifier (tying k=0 and k>=1 weights so
      unseen V \\ V_train cells and shifted H3 neighbors transfer directly while degree-rewired
      graphs cannot invert the operator).
    - Cross-fitted novel-neighbor & full-neighbor relational graph kernel MLP.

  Stream 2 (Graph-Enhanced Dual-Channel Cross-Attention Conformer Stream):
    - 2-layer nonlinear Typed Relational-GCN (with seen-cell ID masking so w/o GCN never
      injects untrained random noise on V \\ V_train).
    - Separate Visit and Higher-Order Route Conformer encoders (Pre-LN Multi-Head Attention +
      padding-masked local-transition depthwise Conv1d k=3).
    - Gated Visit-to-Route Cross-Attention + Multi-Query Attentive Pooling.

Strictly invariant to evaluation batch ordering and sequence padding (`eval()` mode uses
LayerNorm only, explicit pad zeroing around Conv1d, and float32 scoring).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graph_builder import N_SPECIAL, PAD, UNK


@dataclass
class BatchInputs:
    x_visit: torch.Tensor  # float32 [B, V] (sparse COO or dense)
    x_end: torch.Tensor  # float32 [B, V] (sparse COO or dense)
    x_route: torch.Tensor  # float32 [B, V] (sparse COO or dense)
    x_lex: torch.Tensor  # float32 [B, F_lex] (sparse COO or dense)
    query_stats: torch.Tensor  # float32 [B, 4]
    fold_ids: torch.Tensor  # int64 [B] (-1 for val/test, 0..K-1 for train)
    visit_tokens: torch.Tensor  # int64 [B, T_v]
    visit_pad: torch.Tensor  # bool [B, T_v]
    route_tokens: Optional[torch.Tensor] = None  # int64 [B, T_r]
    route_pad: Optional[torch.Tensor] = None  # bool [B, T_r]
    route_in_visit: Optional[torch.Tensor] = None  # float32 [B, T_r]
    fine_tokens: Optional[torch.Tensor] = None  # int64 [B, T_v]
    poi_tokens: Optional[torch.Tensor] = None  # int64 [B, T_v]
    cat_tokens: Optional[torch.Tensor] = None  # int64 [B, T_v]
    clock_seconds: Optional[torch.Tensor] = None  # float32 [B, T_v]
    log_gaps: Optional[torch.Tensor] = None  # float32 [B, T_v]
    weekday: Optional[torch.Tensor] = None  # int64 [B]
    labels: Optional[torch.Tensor] = None  # int64 [B]
    # Optional exact precomputed basis relational similarities [B, U, K_sim] for 50x faster training
    precomp_rel_feats: Optional[torch.Tensor] = None
    # Optional 2D GPU-resident (cols [B, K], vals [B, K]) bags for F.embedding_bag acceleration
    bag_visit: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    bag_end: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    bag_route: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    bag_lex: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    x_fine: Optional[torch.Tensor] = None
    bag_fine: Optional[Tuple[torch.Tensor, torch.Tensor]] = None


class _CsrDenseMM(torch.autograd.Function):
    """Atomic-free cuSPARSE CSR forward and backward matrix product for large-roster sparse bags."""

    @staticmethod
    def forward(ctx, x_csr: torch.Tensor, xt_csr: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(xt_csr)
        return torch.sparse.mm(x_csr, weight)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (xt_csr,) = ctx.saved_tensors
        return None, None, torch.sparse.mm(xt_csr, grad_out.contiguous())


def _csr_bag_mm(
    cols: torch.Tensor,
    vals: torch.Tensor,
    weight: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    bsz = cols.size(0)
    n_feat = weight.size(0)
    if cols.size(1) == 0 or n_feat == 0:
        return weight.new_zeros((bsz, weight.size(1)))
    if training and drop_prob > 0.0:
        keep = (torch.rand_like(vals) >= drop_prob).float() / (1.0 - drop_prob)
        vals = vals * keep
    r_nz, k_nz = torch.nonzero(vals.ne(0), as_tuple=True)
    if r_nz.numel() == 0:
        return weight.new_zeros((bsz, weight.size(1)))
    c_nz = cols[r_nz, k_nz]
    v_nz = vals[r_nz, k_nz]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x_csr = torch.sparse_coo_tensor(torch.stack([r_nz, c_nz]), v_nz, (bsz, n_feat), device=vals.device).to_sparse_csr()
        xt_csr = torch.sparse_coo_tensor(torch.stack([c_nz, r_nz]), v_nz, (n_feat, bsz), device=vals.device).to_sparse_csr()
    return _CsrDenseMM.apply(x_csr, xt_csr, weight)


def _bag_mm(
    bag: Tuple[torch.Tensor, torch.Tensor],
    weight: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    cols, vals = bag
    if cols.size(1) == 0:
        return weight.new_zeros((cols.size(0), weight.size(1)))
    if training and drop_prob > 0.0:
        keep = (torch.rand_like(vals) >= drop_prob).float() / (1.0 - drop_prob)
        vals = vals * keep
    return F.embedding_bag(cols, weight, per_sample_weights=vals, mode="sum")


def _sparse_or_dense_dropout(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if not training or drop_prob <= 0.0:
        return x
    if x.is_sparse:
        x_c = x.coalesce()
        vals = x_c.values()
        keep = (torch.rand_like(vals) >= drop_prob).float() / (1.0 - drop_prob)
        return torch.sparse_coo_tensor(
            x_c.indices(), vals * keep, x_c.shape, device=x.device, check_invariants=False
        ).coalesce()
    keep = (torch.rand_like(x) >= drop_prob).float() / (1.0 - drop_prob)
    return x * keep


def _sp_or_dense_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.is_sparse:
        return torch.sparse.mm(a, b)
    return a @ b


def _fast_edge_mm(op: torch.Tensor, x: torch.Tensor, drop_edge: float = 0.0, training: bool = False) -> torch.Tensor:
    """Fast coalesced-free message passing over sparse COO operator with exact per-edge DropEdge."""
    if op._nnz() == 0:
        return torch.zeros_like(x)
    if not training or drop_edge <= 0.0:
        return torch.sparse.mm(op, x)
    idx = op.indices()
    vals = op.values()
    keep = (torch.rand_like(vals) >= drop_edge).float() / (1.0 - drop_edge)
    if idx.size(1) * x.size(1) > 20_000_000:
        op_drop = torch.sparse_coo_tensor(idx, vals * keep, op.shape, device=x.device, check_invariants=False)
        return torch.sparse.mm(op_drop, x)
    msg = x[idx[1]] * (vals * keep).unsqueeze(1)
    out = torch.zeros_like(x)
    out.index_add_(0, idx[0], msg)
    return out


class CyclicalTimeEncoder(nn.Module):
    """Multi-scale Fourier encoding of time-of-day (seconds in [0, 86400)) + log inter-visit gap."""

    def __init__(self, out_dim: int):
        super().__init__()
        periods = torch.tensor([86400.0, 43200.0, 28800.0, 21600.0, 14400.0, 7200.0, 3600.0, 1800.0])
        omegas = 2.0 * math.pi / periods
        self.register_buffer("omegas", omegas, persistent=False)
        in_feats = 2 * len(periods) + 1
        self.net = nn.Sequential(
            nn.Linear(in_feats, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, seconds: torch.Tensor, log_gaps: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        phases = seconds.float().unsqueeze(-1) * self.omegas
        feats = torch.cat([torch.sin(phases), torch.cos(phases), log_gaps.float().unsqueeze(-1)], dim=-1)
        out = self.net(feats)
        return out.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class RelationalCellGCN(nn.Module):
    """Nonlinear Typed Relational-GCN over V with seen-cell masking and DropEdge."""

    def __init__(
        self,
        n_nodes: int,
        dim: int,
        relation_names: Sequence[str],
        is_seen: np.ndarray,
        node_meta: np.ndarray,
        n_layers: int = 2,
        dropout: float = 0.15,
        drop_edge: float = 0.22,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.dim = dim
        self.relation_names = tuple(relation_names)
        self.n_layers = n_layers
        self.drop_edge = drop_edge

        self.cell_emb = nn.Embedding(n_nodes, dim, padding_idx=PAD)
        nn.init.normal_(self.cell_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.cell_emb.weight[PAD].zero_()

        seen_mask = torch.as_tensor(is_seen.astype(np.float32), dtype=torch.float32).unsqueeze(1)
        valid_node_mask = (torch.arange(n_nodes) >= N_SPECIAL).float().unsqueeze(1)
        self.register_buffer("seen_mask", seen_mask, persistent=False)
        self.register_buffer("valid_node_mask", valid_node_mask, persistent=False)
        self.register_buffer(
            "node_meta", torch.as_tensor(node_meta, dtype=torch.float32), persistent=False
        )

        self.oov_emb = nn.Parameter(torch.zeros(1, dim))
        self.meta_proj = nn.Sequential(
            nn.Linear(node_meta.shape[1], dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        self.self_projs = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_layers))
        self.msg_projs = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(n_layers))
        self.rel_scales = nn.Parameter(torch.ones(n_layers, max(1, len(self.relation_names)), dim))
        self.spec_gates = nn.ModuleList(nn.Linear(node_meta.shape[1], 1) for _ in range(n_layers))
        for sg in self.spec_gates:
            nn.init.zeros_(sg.weight)
            nn.init.constant_(sg.bias, 0.0)

        self.rel_logits = nn.Parameter(torch.zeros(n_layers, max(1, len(self.relation_names))))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(n_layers))
        self.drop = nn.Dropout(dropout)

    def _drop_sparse(self, sp_mat: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_edge <= 0.0 or sp_mat._nnz() == 0:
            return sp_mat
        vals = sp_mat.values()
        keep = torch.rand_like(vals) >= self.drop_edge
        scaled = vals * keep.float() / (1.0 - self.drop_edge)
        return torch.sparse_coo_tensor(
            sp_mat.indices(), scaled, sp_mat.shape, device=sp_mat.device, check_invariants=False
        ).coalesce()

    def forward(self, operators: Dict[str, torch.Tensor]) -> torch.Tensor:
        base_id = self.cell_emb.weight * self.seen_mask + self.oov_emb * (
            (1.0 - self.seen_mask) * self.valid_node_mask
        )
        h = (base_id + 0.25 * self.meta_proj(self.node_meta)) * self.valid_node_mask

        for layer_idx in range(self.n_layers):
            msg = torch.zeros_like(h)
            has_any_edge = False
            rel_weights = torch.softmax(self.rel_logits[layer_idx], dim=0)
            h_shared = self.msg_projs[layer_idx](h)
            for r_idx, r_name in enumerate(self.relation_names):
                op = operators[r_name]
                if op._nnz() > 0:
                    has_any_edge = True
                    propagated = _fast_edge_mm(
                        op, h_shared * self.rel_scales[layer_idx, r_idx], self.drop_edge, self.training
                    )
                    msg = msg + rel_weights[r_idx] * propagated

            if has_any_edge:
                alpha = torch.sigmoid(self.spec_gates[layer_idx](self.node_meta))
                delta = self.drop(F.gelu(self.self_projs[layer_idx](h) + (0.5 + alpha) * msg))
            else:
                delta = self.drop(F.gelu(self.self_projs[layer_idx](h)))

            h = self.norms[layer_idx](h + delta) * self.valid_node_mask
        return h


class PaddingSafeConformerBlock(nn.Module):
    """Pre-LN Transformer + Padding-Zeroed Local-Transition Depthwise Conv1d(k=3) + FFN."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.15):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv_pw1 = nn.Linear(dim, 2 * dim)
        self.conv_dw = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv_norm_inner = nn.LayerNorm(dim)
        self.conv_pw2 = nn.Linear(dim, dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        q = self.norm_attn(x)
        attn_out, _ = self.attn(q, q, q, key_padding_mask=pad_mask, need_weights=False)
        x = (x + self.drop(attn_out)).masked_fill(pad_mask.unsqueeze(-1), 0.0)

        c = self.norm_conv(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        u, v = self.conv_pw1(c).chunk(2, dim=-1)
        c_gated = (u * torch.sigmoid(v)).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        c_dw = self.conv_dw(c_gated.transpose(1, 2)).transpose(1, 2)
        c_dw = c_dw.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        c_out = self.conv_pw2(F.gelu(self.conv_norm_inner(c_dw)))
        x = (x + self.drop(c_out)).masked_fill(pad_mask.unsqueeze(-1), 0.0)

        f_out = self.ffn(self.norm_ffn(x))
        x = (x + self.drop(f_out)).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x


class MultiQueryAttentivePool(nn.Module):
    """Multi-head attentive pooling with M learnable queries + masked mean pooling."""

    def __init__(self, dim: int, n_queries: int = 4, dropout: float = 0.15):
        super().__init__()
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_queries, dim) * (dim ** -0.5))
        self.key_proj = nn.Linear(dim, dim)
        self.val_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Sequential(
            nn.Linear((n_queries + 1) * dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.scale = dim ** -0.5

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        keys = self.key_proj(h)
        vals = self.val_proj(h)
        scores = torch.einsum("qd,btd->bqt", self.queries, keys) * self.scale
        scores = scores.masked_fill(pad_mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        pooled_q = torch.einsum("bqt,btd->bqd", attn, vals).reshape(h.size(0), -1)

        valid = (~pad_mask).float().unsqueeze(-1)
        mean_pool = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.out_proj(torch.cat([pooled_q, mean_pool], dim=-1))


class GroundedMultiHopDiffusionStream(nn.Module):
    """Stream 1: Specificity-Gated Multi-Hop Graph Diffusion + Shared Seen-Cell & Kernel Scorer."""

    def __init__(
        self,
        n_nodes: int,
        n_users: int,
        relation_names: Sequence[str],
        is_seen: np.ndarray,
        node_meta: np.ndarray,
        n_lex_features: int,
        lex_block_ids: np.ndarray,
        n_lex_blocks: int,
        has_route: bool,
        oof_profiles: Dict[str, object],
        operators_csr: Dict[str, object],
        dropout: float = 0.15,
        n_fine_nodes: int = 0,
        is_seen_fine: Optional[np.ndarray] = None,
        fine_node_meta: Optional[np.ndarray] = None,
        fine_relation_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_users = n_users
        self.relation_names = tuple(relation_names)
        self.n_rels = len(self.relation_names)
        self.has_route = has_route
        self.n_lex_blocks = max(1, n_lex_blocks)
        self.large_roster_mode = (n_nodes * n_users) > 6_000_000
        self.has_fine_gcn = (
            n_fine_nodes > 0 and is_seen_fine is not None and fine_node_meta is not None and bool(fine_relation_names)
        )
        self.n_fine_nodes = n_fine_nodes
        self.fine_relation_names = tuple(fine_relation_names or ())

        seen_idx = np.flatnonzero(is_seen)
        # Map full node index [0..n_nodes) -> seen index [0..n_seen) or -1
        node_to_seen = np.full(n_nodes, -1, dtype=np.int64)
        node_to_seen[seen_idx] = np.arange(len(seen_idx), dtype=np.int64)

        self.register_buffer("seen_idx", torch.as_tensor(seen_idx, dtype=torch.long), persistent=False)
        self.register_buffer("node_to_seen", torch.as_tensor(node_to_seen, dtype=torch.long), persistent=False)
        self.register_buffer(
            "node_meta", torch.as_tensor(node_meta, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "lex_block_ids", torch.as_tensor(lex_block_ids, dtype=torch.long), persistent=False
        )

        # Shared cell-specificity donor gate over [log_df_v, log_df_r, user_entropy, deg_geo, is_seen]
        self.donor_mlp = nn.Sequential(
            nn.Linear(node_meta.shape[1], 16),
            nn.GELU(),
            nn.Linear(16, self.n_rels),
        )
        nn.init.zeros_(self.donor_mlp[-1].weight)
        nn.init.constant_(self.donor_mlp[-1].bias, 1.0)

        # Learnable hop diffusion weights (relation-aware init: crisp on 1-ring & flows, gentle on coarse hier)
        init_h1 = [0.22 if "ring1" in r else (0.03 if "hier" in r else (0.08 if "ring2" in r else 0.16)) for r in self.relation_names]
        init_h2 = [0.06 if "ring1" in r else (0.01 if "hier" in r else 0.04) for r in self.relation_names]
        init_he = [0.18 if "ring1" in r else (0.02 if "hier" in r else 0.10) for r in self.relation_names]
        init_hr = [0.12 if "ring1" in r else (0.02 if "hier" in r else 0.10) for r in self.relation_names]
        self.hop1_visit_w = nn.Parameter(torch.tensor(init_h1, dtype=torch.float32))
        self.hop2_visit_w = nn.Parameter(torch.tensor(init_h2, dtype=torch.float32))
        self.hop1_end_w = nn.Parameter(torch.tensor(init_he, dtype=torch.float32))
        if has_route:
            self.hop1_route_w = nn.Parameter(torch.tensor(init_hr, dtype=torch.float32))

        n_seen = len(seen_idx)
        self.w_cell_visit = nn.Parameter(torch.zeros(n_seen, n_users))
        self.w_cell_end = nn.Parameter(torch.zeros(n_seen, n_users))
        if has_route:
            self.w_cell_route = nn.Parameter(torch.zeros(n_seen, n_users))

        self.w_lex = nn.Parameter(torch.zeros(n_lex_features, n_users))
        self.b_disc = nn.Parameter(torch.zeros(n_users))
        self.lex_block_LogScale = nn.Parameter(torch.zeros(self.n_lex_blocks))
        self.channel_scales = nn.Parameter(torch.ones(3 if has_route else 2))

        if self.has_fine_gcn:
            f_seen_idx = np.flatnonzero(is_seen_fine)
            self.register_buffer("fine_seen_idx", torch.as_tensor(f_seen_idx, dtype=torch.long), persistent=False)
            self.register_buffer("fine_node_meta", torch.as_tensor(fine_node_meta, dtype=torch.float32), persistent=False)
            self.fine_donor_mlp = nn.Sequential(
                nn.Linear(fine_node_meta.shape[1], 16),
                nn.GELU(),
                nn.Linear(16, len(self.fine_relation_names)),
            )
            nn.init.zeros_(self.fine_donor_mlp[-1].weight)
            nn.init.constant_(self.fine_donor_mlp[-1].bias, 1.0)
            init_hf1 = [0.24 if "ring1" in r else (0.08 if "hier" in r else 0.16) for r in self.fine_relation_names]
            init_hf2 = [0.07 if "ring1" in r else (0.02 if "hier" in r else 0.04) for r in self.fine_relation_names]
            self.hop1_fine_w = nn.Parameter(torch.tensor(init_hf1, dtype=torch.float32))
            self.hop2_fine_w = nn.Parameter(torch.tensor(init_hf2, dtype=torch.float32))
            self.w_cell_fine = nn.Parameter(torch.zeros(len(f_seen_idx), n_users))
            self.fine_scale = nn.Parameter(torch.tensor(1.15))

        # Precompute cross-fitted & full-train diffused unseen-user reference matrices
        fold_profiles = oof_profiles["fold_profiles"]
        full_profile = oof_profiles["full_profiles"]
        if self.large_roster_mode:
            # Memory-frugal associative mode for 9,489+ classes (< 1 GB VRAM instead of 65 GB)
            self.n_packs = 1
            pv_f, pe_f, pr_f, uns_f = full_profile
            self.register_buffer("pv_full_bf16", torch.as_tensor(pv_f, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("pe_full_bf16", torch.as_tensor(pe_f, dtype=torch.bfloat16), persistent=False)
            if has_route:
                self.register_buffer("pr_full_bf16", torch.as_tensor(pr_f, dtype=torch.bfloat16), persistent=False)
            self.register_buffer("unseen_full_bf16", torch.as_tensor(uns_f, dtype=torch.bfloat16), persistent=False)
        else:
            all_packs = list(fold_profiles) + [full_profile]
            self.n_packs = len(all_packs)

            pv_stack = np.stack([p[0] for p in all_packs], axis=0)
            pe_stack = np.stack([p[1] for p in all_packs], axis=0)
            pr_stack = np.stack([p[2] for p in all_packs], axis=0)
            self.register_buffer("pv_bank", torch.as_tensor(pv_stack, dtype=torch.float32), persistent=False)
            self.register_buffer("pe_bank", torch.as_tensor(pe_stack, dtype=torch.float32), persistent=False)
            self.register_buffer("pr_bank", torch.as_tensor(pr_stack, dtype=torch.float32), persistent=False)

            rel_v_packs = []
            rel_e_packs = []
            for pv, pe, pr, unseen_mask in all_packs:
                rv_rels = []
                re_rels = []
                for r_name in self.relation_names:
                    s_csr = operators_csr[r_name]
                    if s_csr.nnz > 0:
                        sp1 = (s_csr @ pv).astype(np.float32)
                        sp2 = (s_csr @ sp1).astype(np.float32)
                        spe1 = (s_csr @ pe).astype(np.float32)
                    else:
                        sp1 = np.zeros_like(pv)
                        sp2 = np.zeros_like(pv)
                        spe1 = np.zeros_like(pe)
                    rv_rels.append(np.concatenate([sp1, sp2, unseen_mask * sp1, unseen_mask * sp2], axis=1))
                    re_rels.append(np.concatenate([spe1, unseen_mask * spe1], axis=1))
                rel_v_packs.append(np.stack(rv_rels, axis=0))
                rel_e_packs.append(np.stack(re_rels, axis=0))

            self.register_buffer(
                "rel_v_bank",
                torch.as_tensor(np.stack(rel_v_packs, axis=0), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "rel_e_bank",
                torch.as_tensor(np.stack(rel_e_packs, axis=0), dtype=torch.float32),
                persistent=False,
            )

        n_exact = 3 if has_route else 2
        rel_in_dim = n_exact + 6 * self.n_rels + 4
        # Magnitude-preserving relational kernel scorer (NO per-(query,user) LayerNorm that erases cosine scale!)
        self.rel_linear = nn.Linear(rel_in_dim, 1)
        self.rel_mlp = nn.Sequential(
            nn.Linear(rel_in_dim, 24),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(24, 1),
        )
        with torch.no_grad():
            self.rel_linear.weight.zero_()
            self.rel_linear.bias.zero_()
            # Pure novel-neighbor prior: zero centroid dilution on already-seen cells (handled by max-margin s_disc),
            # strong calibrated signal on unseen/shifted 1-ring & 2-ring neighbor matches (M_unseen * S_r^k P_v)!
            for r_i, r_nm in enumerate(self.relation_names):
                base_col = n_exact + 6 * r_i
                r_scale = 0.25 if "hier" in r_nm else (1.0 if "ring1" in r_nm else 0.70)
                self.rel_linear.weight[0, base_col + 3] = 2.0 * r_scale  # n1 (unseen 1-hop neighbor!)
                self.rel_linear.weight[0, base_col + 4] = 0.8 * r_scale  # n2 (unseen 2-hop neighbor!)
                self.rel_linear.weight[0, base_col + 5] = 1.0 * r_scale  # ne1 (unseen endpoint neighbor!)
            self.rel_linear.weight[0, -2] = 1.2  # novel_sum - roster mean
        nn.init.zeros_(self.rel_mlp[-1].weight)
        nn.init.zeros_(self.rel_mlp[-1].bias)

    def _static_specificity_gates(self) -> torch.Tensor:
        """Deterministic training-only specificity gates (exact across cached & live batches)."""
        is_seen_col = self.node_meta[:, 4:5]
        df_proxy = torch.expm1(self.node_meta[:, 0:1].clamp(0.0, 1.0) * 7.5)
        attenuation = (1.0 - is_seen_col) + (0.35 * is_seen_col) / (1.0 + df_proxy)
        return 0.73105858 * attenuation.expand(-1, self.n_rels)

    def _compute_specificity_gates(self) -> torch.Tensor:
        """Unseen cells (is_seen=0) get full gate; rare seen cells get gentle transfer; frequent hubs stay crisp."""
        raw = torch.sigmoid(self.donor_mlp(self.node_meta))
        is_seen_col = self.node_meta[:, 4:5]
        df_proxy = torch.expm1(self.node_meta[:, 0:1].clamp(0.0, 1.0) * 7.5)
        attenuation = (1.0 - is_seen_col) + (0.35 * is_seen_col) / (1.0 + df_proxy)
        return raw * attenuation

    def score_rel_tensor(self, feat_tensor: torch.Tensor, self_drop_prob: float = 0.0) -> torch.Tensor:
        if self.training and self_drop_prob > 0.0:
            # Stochastic k=0 exact-profile holdout so model learns calibrated reliance on novel-neighbor channels
            ft = feat_tensor.clone()
            keep0 = (torch.rand((ft.size(0), 1), device=ft.device) >= self_drop_prob).float() / (1.0 - self_drop_prob)
            ft[:, :, 0] = ft[:, :, 0] * keep0
            ft[:, :, -4] = ft[:, :, -4] * keep0
            ft[:, :, -3] = ft[:, :, -3] * keep0
            return (self.rel_linear(ft) + self.rel_mlp(ft)).squeeze(-1)
        return (self.rel_linear(feat_tensor) + self.rel_mlp(feat_tensor)).squeeze(-1)

    def build_effective_cell_weights(
        self,
        donor_gates: torch.Tensor,
        operators: Dict[str, torch.Tensor],
        detach_source_for_neighbors: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compute exact k=0 and k>=1 multi-hop diffused [V, U] weight matrices in a single batched pass.

        Detaching W_seen inside the k>=1 neighbor branch ensures W_seen is learned strictly on direct
        k=0 training cells, completely preventing free-table inversion (I + gamma S_tilde)^{-1} on rewired graphs!
        """
        u = self.n_users
        if self.large_roster_mode and not self.training:
            eff_v = self.w_cell_visit.new_zeros((self.n_nodes, u))
            eff_e = self.w_cell_visit.new_zeros((self.n_nodes, u))
            eff_r = self.w_cell_visit.new_zeros((self.n_nodes, u)) if self.has_route else None
            wn_v = self.w_cell_visit.new_zeros((self.n_nodes, u))
            wn_e = self.w_cell_visit.new_zeros((self.n_nodes, u))
            wn_r = self.w_cell_visit.new_zeros((self.n_nodes, u)) if self.has_route else None
            eff_v[self.seen_idx] = self.w_cell_visit
            eff_e[self.seen_idx] = self.w_cell_end
            if self.has_route and eff_r is not None:
                eff_r[self.seen_idx] = self.w_cell_route
            u_blk = 2048
            for u0 in range(0, u, u_blk):
                u1 = min(u, u0 + u_blk)
                wv_s = eff_v[:, u0:u1]
                we_s = eff_e[:, u0:u1]
                wr_s = eff_r[:, u0:u1] if eff_r is not None else None
                for r_idx, r_name in enumerate(self.relation_names):
                    op = operators[r_name]
                    if op._nnz() == 0:
                        continue
                    g_r = donor_gates[:, r_idx : r_idx + 1]
                    sw1_v = torch.sparse.mm(op, wv_s)
                    sw2_v = torch.sparse.mm(op, sw1_v)
                    wn_v[:, u0:u1].add_(g_r * (self.hop1_visit_w[r_idx] * sw1_v + self.hop2_visit_w[r_idx] * sw2_v))
                    sw1_e = torch.sparse.mm(op, we_s)
                    wn_e[:, u0:u1].add_(g_r * (self.hop1_end_w[r_idx] * sw1_e))
                    if wr_s is not None and wn_r is not None:
                        sw1_r = torch.sparse.mm(op, wr_s)
                        wn_r[:, u0:u1].add_(g_r * (self.hop1_route_w[r_idx] * sw1_r))
            return eff_v, eff_e, eff_r, wn_v, wn_e, wn_r

        n_ch = 3 if self.has_route else 2
        w_cat = self.w_cell_visit.new_zeros((self.n_nodes, n_ch * u))
        w_cat[self.seen_idx, :u] = self.w_cell_visit
        w_cat[self.seen_idx, u : 2 * u] = self.w_cell_end
        if self.has_route:
            w_cat[self.seen_idx, 2 * u : 3 * u] = self.w_cell_route

        w_src = w_cat.detach() if detach_source_for_neighbors else w_cat
        neigh_cat = w_cat.new_zeros((self.n_nodes, n_ch * u))
        for r_idx, r_name in enumerate(self.relation_names):
            op = operators[r_name]
            if op._nnz() == 0:
                continue
            sw1_cat = _fast_edge_mm(op, w_src, drop_edge=0.20, training=self.training)
            sw2_v = _fast_edge_mm(op, sw1_cat[:, :u], drop_edge=0.20, training=self.training)
            g_r = donor_gates[:, r_idx : r_idx + 1]

            neigh_cat[:, :u] = neigh_cat[:, :u] + g_r * (
                self.hop1_visit_w[r_idx] * sw1_cat[:, :u] + self.hop2_visit_w[r_idx] * sw2_v
            )
            neigh_cat[:, u : 2 * u] = neigh_cat[:, u : 2 * u] + g_r * (
                self.hop1_end_w[r_idx] * sw1_cat[:, u : 2 * u]
            )
            if self.has_route:
                neigh_cat[:, 2 * u : 3 * u] = neigh_cat[:, 2 * u : 3 * u] + g_r * (
                    self.hop1_route_w[r_idx] * sw1_cat[:, 2 * u : 3 * u]
                )

        w0_v = w_cat[:, :u]
        w0_e = w_cat[:, u : 2 * u]
        w0_r = w_cat[:, 2 * u : 3 * u] if self.has_route else None
        wn_v = neigh_cat[:, :u]
        wn_e = neigh_cat[:, u : 2 * u]
        wn_r = neigh_cat[:, 2 * u : 3 * u] if self.has_route else None
        return w0_v, w0_e, w0_r, wn_v, wn_e, wn_r

    def build_effective_fine_weights(
        self,
        fine_operators: Dict[str, torch.Tensor],
        detach_source_for_neighbors: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_fg = torch.sigmoid(self.fine_donor_mlp(self.fine_node_meta))
        is_seen_f = self.fine_node_meta[:, 4:5]
        df_proxy_f = torch.expm1(self.fine_node_meta[:, 0:1].clamp(0.0, 1.0) * 7.5)
        fg = raw_fg * ((1.0 - is_seen_f) + (0.35 * is_seen_f) / (1.0 + df_proxy_f))

        w0_f = self.w_cell_fine.new_zeros((self.n_fine_nodes, self.n_users))
        w0_f[self.fine_seen_idx] = self.w_cell_fine
        w_src_f = w0_f.detach() if detach_source_for_neighbors else w0_f
        wn_f = w0_f.new_zeros((self.n_fine_nodes, self.n_users))
        for r_idx, r_name in enumerate(self.fine_relation_names):
            op = fine_operators[r_name]
            if op._nnz() == 0:
                continue
            sf1 = _fast_edge_mm(op, w_src_f, drop_edge=0.20, training=self.training)
            sf2 = _fast_edge_mm(op, sf1, drop_edge=0.20, training=self.training)
            wn_f = wn_f + fg[:, r_idx : r_idx + 1] * (self.hop1_fine_w[r_idx] * sf1 + self.hop2_fine_w[r_idx] * sf2)
        return w0_f, wn_f

    def compute_cell_logits_large_roster_train(
        self,
        batch: BatchInputs,
        donor_gates: torch.Tensor,
        operators: Dict[str, torch.Tensor],
        ch_scales: torch.Tensor,
        self_drop: float,
        drop_prob: float,
    ) -> torch.Tensor:
        """Exact left-associative batch scoring for large rosters (B << U), avoiding [N, U] autograd buffers."""
        bsz = batch.query_stats.size(0)
        dev = batch.query_stats.device

        seen_map = torch.zeros(self.n_nodes, dtype=torch.long, device=dev)
        seen_map[self.seen_idx] = torch.arange(1, self.seen_idx.numel() + 1, dtype=torch.long, device=dev)

        def _direct_seen_mm(bag_t: Tuple[torch.Tensor, torch.Tensor], w_seen: torch.Tensor, dp: float) -> torch.Tensor:
            cols, vals = bag_t
            if cols.size(1) == 0 or w_seen.size(0) == 0:
                return w_seen.new_zeros((bsz, self.n_users))
            sm = seen_map[cols]
            vals = vals * (sm > 0).float()
            return _csr_bag_mm((sm - 1).clamp_min(0), vals, w_seen, dp, self.training)

        def _bag_dense(bag_opt: Optional[Tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            out = torch.zeros((bsz, self.n_nodes), dtype=torch.float32, device=dev)
            if bag_opt is not None and bag_opt[0].size(1) > 0:
                cols, vals = bag_opt
                out.scatter_add_(1, cols, vals)
                out[:, 0] = 0.0
            return out

        s0_v = _direct_seen_mm(batch.bag_visit, self.w_cell_visit, self_drop)
        s0_e = _direct_seen_mm(batch.bag_end, self.w_cell_end, drop_prob * 0.5)
        s0_r = (
            _direct_seen_mm(batch.bag_route, self.w_cell_route, drop_prob)
            if (self.has_route and batch.bag_route is not None)
            else None
        )

        qv_t = _bag_dense(batch.bag_visit).transpose(0, 1)
        qe_t = _bag_dense(batch.bag_end).transpose(0, 1)
        qr_t = _bag_dense(batch.bag_route).transpose(0, 1) if (self.has_route and batch.bag_route is not None) else None

        pv_t = qv_t.new_zeros((self.n_nodes, bsz))
        pe_t = qe_t.new_zeros((self.n_nodes, bsz))
        pr_t = qr_t.new_zeros((self.n_nodes, bsz)) if qr_t is not None else None

        for r_idx, r_name in enumerate(self.relation_names):
            op = operators[r_name]
            if op._nnz() == 0:
                continue
            idx_t = op.indices().flip(0)
            vals = op.values()
            if self.training:
                v1 = vals * ((torch.rand_like(vals) >= 0.20).float() / 0.80)
                v2 = vals * ((torch.rand_like(vals) >= 0.20).float() / 0.80)
            else:
                v1 = vals
                v2 = vals
            op_t1 = torch.sparse_coo_tensor(idx_t, v1, (op.size(1), op.size(0)), device=dev, check_invariants=False)
            op_t2 = torch.sparse_coo_tensor(idx_t, v2, (op.size(1), op.size(0)), device=dev, check_invariants=False)
            g_r = donor_gates[:, r_idx : r_idx + 1]

            qv_g = qv_t * g_r
            h1_v = torch.sparse.mm(op_t1, qv_g)
            m2_v = torch.sparse.mm(op_t2, qv_g)
            h2_v = torch.sparse.mm(op_t1, m2_v)
            pv_t = pv_t + self.hop1_visit_w[r_idx] * h1_v + self.hop2_visit_w[r_idx] * h2_v

            qe_g = qe_t * g_r
            h1_e = torch.sparse.mm(op_t1, qe_g)
            pe_t = pe_t + self.hop1_end_w[r_idx] * h1_e

            if qr_t is not None and pr_t is not None:
                qr_g = qr_t * g_r
                h1_r = torch.sparse.mm(op_t1, qr_g)
                pr_t = pr_t + self.hop1_route_w[r_idx] * h1_r

        sn_v = pv_t[self.seen_idx].transpose(0, 1) @ self.w_cell_visit.detach()
        sn_e = pe_t[self.seen_idx].transpose(0, 1) @ self.w_cell_end.detach()
        s_cell = ch_scales[0] * (s0_v + sn_v) + 0.5 * ch_scales[1] * (s0_e + sn_e)
        if self.has_route and s0_r is not None and pr_t is not None:
            sn_r = pr_t[self.seen_idx].transpose(0, 1) @ self.w_cell_route.detach()
            s_cell = s_cell + ch_scales[2] * (s0_r + sn_r)
        return s_cell

    def compute_rel_logits_large_roster(
        self,
        batch: BatchInputs,
        operators: Dict[str, torch.Tensor],
        donor_gates: torch.Tensor,
        self_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """Memory-bounded associative relational kernel scorer for large rosters (e.g. 9,489 T-Drive taxis)."""
        with torch.no_grad():
            bsz = batch.query_stats.size(0)
            dev = batch.query_stats.device
            dg = donor_gates.detach()

            def _bag_to_dense(bag_opt, x_sp, n_cols):
                if bag_opt is not None and bag_opt[0].size(1) > 0:
                    cols, vals = bag_opt
                    out = torch.zeros((bsz, n_cols), dtype=torch.float32, device=dev)
                    out.scatter_add_(1, cols, vals)
                    out[:, 0] = 0.0
                    return out
                if x_sp is not None and x_sp.numel() > 0:
                    return x_sp.to_dense() if x_sp.is_sparse else x_sp
                return torch.zeros((bsz, n_cols), dtype=torch.float32, device=dev)

            xv_d = _bag_to_dense(batch.bag_visit, batch.x_visit, self.n_nodes)
            xe_d = _bag_to_dense(batch.bag_end, batch.x_end, self.n_nodes)
            if self.training and self_drop_prob > 0.0:
                keep = (torch.rand_like(xv_d) >= self_drop_prob).float() / (1.0 - self_drop_prob)
                xv_self = xv_d * keep
            else:
                xv_self = xv_d

            pv_f = self.pv_full_bf16
            pe_f = self.pe_full_bf16
            uns_f = self.unseen_full_bf16

            def _sparse_row_bf16_mm(q_bn: torch.Tensor, mat_nu: torch.Tensor) -> torch.Tensor:
                nz = torch.nonzero(q_bn.ne(0).any(dim=0), as_tuple=True)[0]
                if nz.numel() == 0:
                    return q_bn.new_zeros((q_bn.size(0), mat_nu.size(1)))
                return (q_bn[:, nz].to(torch.bfloat16) @ mat_nu[nz]).float()

            s0_v = _sparse_row_bf16_mm(xv_self, pv_f)
            s0_e = _sparse_row_bf16_mm(xe_d, pe_f)
            sims = [s0_v, s0_e]
            if self.has_route:
                xr_d = _bag_to_dense(batch.bag_route, batch.x_route, self.n_nodes)
                sims.append(_sparse_row_bf16_mm(xr_d, self.pr_full_bf16))

            # Masks: user never visited query cell ~ query cell diffused from neighbors minus seen overlap
            nz_xv = torch.nonzero(xv_d.ne(0).any(dim=0), as_tuple=True)[0]
            if nz_xv.numel() > 0:
                seen_u_approx = (xv_d[:, nz_xv].to(torch.bfloat16) @ (1.0 - uns_f[nz_xv])).float().clamp(0.0, 1.0)
            else:
                seen_u_approx = torch.zeros_like(s0_v)
            unseen_factor = 1.0 - 0.85 * seen_u_approx
            novel_sum = torch.zeros_like(s0_v)
            for r_idx, r_name in enumerate(self.relation_names):
                op = operators[r_name]
                g_r = dg[:, r_idx].unsqueeze(0)
                if op._nnz() > 0:
                    q_v1_t = torch.sparse.mm(op, (xv_d * g_r).transpose(0, 1))
                    q_v2_t = torch.sparse.mm(op, q_v1_t)
                    q_e1_t = torch.sparse.mm(op, (xe_d * g_r).transpose(0, 1))
                    f1 = _sparse_row_bf16_mm(q_v1_t.transpose(0, 1), pv_f)
                    f2 = _sparse_row_bf16_mm(q_v2_t.transpose(0, 1), pv_f)
                    fe1 = _sparse_row_bf16_mm(q_e1_t.transpose(0, 1), pe_f)
                else:
                    f1 = torch.zeros_like(s0_v)
                    f2 = torch.zeros_like(s0_v)
                    fe1 = torch.zeros_like(s0_v)
                n1 = f1 * unseen_factor
                n2 = f2 * unseen_factor
                ne1 = fe1 * unseen_factor
                sims.extend([f1, f2, fe1, n1, n2, ne1])
                novel_sum = novel_sum + n1 + 0.5 * n2 + 0.5 * ne1

            sims.extend([
                s0_v - s0_v.mean(dim=1, keepdim=True),
                s0_v - s0_v.amax(dim=1, keepdim=True),
                novel_sum - novel_sum.mean(dim=1, keepdim=True),
                novel_sum - novel_sum.amax(dim=1, keepdim=True),
            ])
            use_bf = feat_bf_ok = s0_v.is_cuda and torch.cuda.is_bf16_supported()
            if feat_bf_ok:
                feat_t = torch.stack([s.to(torch.bfloat16) for s in sims], dim=-1)
            else:
                feat_t = torch.stack(sims, dim=-1)
        if use_bf:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return self.score_rel_tensor(feat_t, self_drop_prob=0.0).float()
        return self.score_rel_tensor(feat_t, self_drop_prob=0.0)

    @staticmethod
    def _bag_or_sp_to_coo(
        bag_opt: Optional[Tuple[torch.Tensor, torch.Tensor]],
        x_sp: torch.Tensor,
        bsz: int,
        n_cols: int,
        dev: torch.device,
    ) -> torch.Tensor:
        if x_sp is not None and x_sp.size(0) == bsz:
            return (x_sp if x_sp.is_sparse else x_sp.to_sparse_coo()).coalesce()
        if bag_opt is not None and bag_opt[0].size(1) > 0:
            cols, vals = bag_opt
            nz = (cols > 0) & (vals != 0)
            r_idx, k_idx = torch.nonzero(nz, as_tuple=True)
            c_idx = cols[r_idx, k_idx]
            v_nz = vals[r_idx, k_idx]
            return torch.sparse_coo_tensor(
                torch.stack([r_idx, c_idx], dim=0), v_nz, (bsz, n_cols), device=dev
            ).coalesce()
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=dev),
            torch.zeros((0,), dtype=torch.float32, device=dev),
            (bsz, n_cols),
            device=dev,
        ).coalesce()

    @staticmethod
    def _slice_sparse_rows(sp_t: torch.Tensor, row_to_local: torch.Tensor, n_sub: int) -> torch.Tensor:
        sp_c = (sp_t if sp_t.is_sparse else sp_t.to_sparse_coo()).coalesce()
        idx = sp_c.indices()
        loc_r = row_to_local[idx[0]]
        keep = loc_r >= 0
        new_idx = torch.stack([loc_r[keep], idx[1, keep]], dim=0)
        return torch.sparse_coo_tensor(
            new_idx, sp_c.values()[keep], (n_sub, sp_c.size(1)), device=sp_c.device
        ).coalesce()

    def extract_rel_tensor_no_grad(
        self,
        x_v: torch.Tensor,
        x_e: torch.Tensor,
        x_r: torch.Tensor,
        donor_gates: torch.Tensor,
        fold_ids: torch.Tensor,
        self_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """Extract [B, U, D_rel] relational & novel-neighbor feature tensor without autograd overhead."""
        bsz = x_v.size(0)
        u = self.n_users
        r_cnt = self.n_rels
        with torch.no_grad():
            dg = donor_gates.detach()
            pack_idx = torch.where(fold_ids < 0, self.n_packs - 1, fold_ids)
            unique_packs = torch.unique(pack_idx)

            xv_coo = (x_v if x_v.is_sparse else x_v.to_sparse_coo()).coalesce()
            xe_coo = (x_e if x_e.is_sparse else x_e.to_sparse_coo()).coalesce()
            xr_coo = (x_r if x_r.is_sparse else x_r.to_sparse_coo()).coalesce() if self.has_route else x_r
            xv_self_coo = _sparse_or_dense_dropout(xv_coo, self_drop_prob, self.training and self_drop_prob > 0.0)

            feat_parts: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for p_id_t in unique_packs:
                p_id = int(p_id_t.item())
                if len(unique_packs) == 1:
                    rows = torch.arange(bsz, device=x_v.device)
                    xv_sub, xv_self_sub, xe_sub, xr_sub = xv_coo, xv_self_coo, xe_coo, xr_coo
                else:
                    rows = torch.nonzero(pack_idx == p_id, as_tuple=True)[0]
                    row_to_local = torch.full((bsz,), -1, dtype=torch.long, device=x_v.device)
                    row_to_local[rows] = torch.arange(len(rows), dtype=torch.long, device=x_v.device)
                    xv_sub = self._slice_sparse_rows(xv_coo, row_to_local, len(rows))
                    xv_self_sub = self._slice_sparse_rows(xv_self_coo, row_to_local, len(rows))
                    xe_sub = self._slice_sparse_rows(xe_coo, row_to_local, len(rows))
                    xr_sub = self._slice_sparse_rows(xr_coo, row_to_local, len(rows)) if self.has_route else xr_coo

                n_sub = len(rows)
                s0_v = torch.sparse.mm(xv_self_sub, self.pv_bank[p_id])
                s0_e = torch.sparse.mm(xe_sub, self.pe_bank[p_id])
                sims = [s0_v, s0_e]
                if self.has_route:
                    sims.append(torch.sparse.mm(xr_sub, self.pr_bank[p_id]))

                idx_v = xv_sub.indices()
                val_v = xv_sub.values()
                col_v = idx_v[1]
                idx_e = xe_sub.indices()
                val_e = xe_sub.values()
                col_e = idx_e[1]

                novel_sum = dg.new_zeros((n_sub, u))
                for r_idx in range(r_cnt):
                    xv_r = torch.sparse_coo_tensor(
                        idx_v, val_v * dg[col_v, r_idx], xv_sub.shape, device=x_v.device
                    )
                    xe_r = torch.sparse_coo_tensor(
                        idx_e, val_e * dg[col_e, r_idx], xe_sub.shape, device=x_v.device
                    )
                    sv_r = torch.sparse.mm(xv_r, self.rel_v_bank[p_id, r_idx])
                    se_r = torch.sparse.mm(xe_r, self.rel_e_bank[p_id, r_idx])
                    f1, f2, n1, n2 = sv_r.chunk(4, dim=1)
                    fe1, ne1 = se_r.chunk(2, dim=1)
                    sims.extend([f1, f2, fe1, n1, n2, ne1])
                    novel_sum = novel_sum + n1 + 0.5 * n2 + 0.5 * ne1

                sims.extend([
                    s0_v - s0_v.mean(dim=1, keepdim=True),
                    s0_v - s0_v.amax(dim=1, keepdim=True),
                    novel_sum - novel_sum.mean(dim=1, keepdim=True),
                    novel_sum - novel_sum.amax(dim=1, keepdim=True),
                ])
                feat_parts.append((rows, torch.stack(sims, dim=-1)))

            if len(feat_parts) == 1:
                return feat_parts[0][1]
            d_rel = feat_parts[0][1].size(-1)
            out_f = dg.new_empty((bsz, u, d_rel))
            for rows, st in feat_parts:
                out_f[rows] = st
            return out_f

    def compute_rel_features_live(
        self,
        x_v: torch.Tensor,
        x_e: torch.Tensor,
        x_r: torch.Tensor,
        donor_gates: torch.Tensor,
        fold_ids: torch.Tensor,
        self_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """Compute [B, U] relational kernel logits on the fly (fallback when not pre-cached)."""
        feat_t = self.extract_rel_tensor_no_grad(
            x_v, x_e, x_r, donor_gates, fold_ids, self_drop_prob=self_drop_prob
        )
        return self.score_rel_tensor(feat_t, self_drop_prob=0.0)

    def forward(
        self,
        batch: BatchInputs,
        operators: Dict[str, torch.Tensor],
        drop_prob: float = 0.0,
        cached_eff_w: Optional[Tuple] = None,
        compute_disc: bool = True,
        fine_operators: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        donor_gates = self._compute_specificity_gates()  # [V, R]
        self_drop = min(0.28, drop_prob * 1.6) if self.training else 0.0

        bsz = batch.query_stats.size(0)
        dev = batch.query_stats.device

        if not compute_disc:
            if self.large_roster_mode:
                s_rel = self.compute_rel_logits_large_roster(batch, operators, donor_gates, self_drop_prob=self_drop)
            elif batch.precomp_rel_feats is not None:
                s_rel = self.score_rel_tensor(batch.precomp_rel_feats, self_drop_prob=self_drop)
            else:
                xv_live = self._bag_or_sp_to_coo(batch.bag_visit, batch.x_visit, bsz, self.n_nodes, dev)
                xe_live = self._bag_or_sp_to_coo(batch.bag_end, batch.x_end, bsz, self.n_nodes, dev)
                xr_live = self._bag_or_sp_to_coo(batch.bag_route, batch.x_route, bsz, self.n_nodes, dev) if self.has_route else batch.x_route
                s_rel = self.compute_rel_features_live(
                    xv_live, xe_live, xr_live, donor_gates, batch.fold_ids, self_drop_prob=self_drop
                )
            return torch.zeros_like(s_rel), s_rel

        ch_scales = F.softplus(self.channel_scales)

        if batch.bag_visit is not None and batch.bag_end is not None:
            if cached_eff_w is not None:
                eff_v, eff_e, eff_r = cached_eff_w[:3]
                eff_f = cached_eff_w[3] if len(cached_eff_w) > 3 else None
                s_cell = (
                    ch_scales[0] * _bag_mm(batch.bag_visit, eff_v)
                    + 0.5 * ch_scales[1] * _bag_mm(batch.bag_end, eff_e)
                )
                if self.has_route and eff_r is not None and batch.bag_route is not None:
                    s_cell = s_cell + ch_scales[2] * _bag_mm(batch.bag_route, eff_r)
                if self.has_fine_gcn and eff_f is not None and batch.bag_fine is not None:
                    s_cell = s_cell + F.softplus(self.fine_scale) * _bag_mm(batch.bag_fine, eff_f)
            else:
                if self.large_roster_mode and self.training:
                    s_cell = self.compute_cell_logits_large_roster_train(
                        batch, donor_gates, operators, ch_scales, self_drop, drop_prob
                    )
                    if self.has_fine_gcn and fine_operators is not None and batch.bag_fine is not None:
                        w0_f, wn_f = self.build_effective_fine_weights(fine_operators)
                        s_cell = s_cell + F.softplus(self.fine_scale) * (
                            _bag_mm(batch.bag_fine, w0_f, self_drop, True) + _bag_mm(batch.bag_fine, wn_f)
                        )
                else:
                    w0_v, w0_e, w0_r, wn_v, wn_e, wn_r = self.build_effective_cell_weights(donor_gates, operators)
                    if self.training:
                        s_cell = (
                            ch_scales[0] * (
                                _bag_mm(batch.bag_visit, w0_v, self_drop, True) + _bag_mm(batch.bag_visit, wn_v)
                            )
                            + 0.5 * ch_scales[1] * (
                                _bag_mm(batch.bag_end, w0_e, drop_prob * 0.5, True) + _bag_mm(batch.bag_end, wn_e)
                            )
                        )
                        if self.has_route and w0_r is not None and wn_r is not None and batch.bag_route is not None:
                            s_cell = s_cell + ch_scales[2] * (
                                _bag_mm(batch.bag_route, w0_r, drop_prob, True) + _bag_mm(batch.bag_route, wn_r)
                            )
                        if self.has_fine_gcn and fine_operators is not None and batch.bag_fine is not None:
                            w0_f, wn_f = self.build_effective_fine_weights(fine_operators)
                            s_cell = s_cell + F.softplus(self.fine_scale) * (
                                _bag_mm(batch.bag_fine, w0_f, self_drop, True) + _bag_mm(batch.bag_fine, wn_f)
                            )
                    else:
                        s_cell = (
                            ch_scales[0] * _bag_mm(batch.bag_visit, w0_v + wn_v)
                            + 0.5 * ch_scales[1] * _bag_mm(batch.bag_end, w0_e + wn_e)
                        )
                        if self.has_route and w0_r is not None and wn_r is not None and batch.bag_route is not None:
                            s_cell = s_cell + ch_scales[2] * _bag_mm(batch.bag_route, w0_r + wn_r)
                        if self.has_fine_gcn and fine_operators is not None and batch.bag_fine is not None:
                            w0_f, wn_f = self.build_effective_fine_weights(fine_operators)
                            s_cell = s_cell + F.softplus(self.fine_scale) * _bag_mm(batch.bag_fine, w0_f + wn_f)

            if batch.bag_lex is not None and batch.bag_lex[0].size(1) > 0 and self.w_lex.size(0) > 0:
                cols_l, vals_l = batch.bag_lex
                if self.large_roster_mode and self.training:
                    if self_drop > 0.0:
                        keep_l = (torch.rand_like(vals_l) >= self_drop).float() / (1.0 - self_drop)
                        vals_l_d = vals_l * keep_l
                    else:
                        vals_l_d = vals_l
                    blk_of_col = self.lex_block_ids[cols_l]
                    b_exp = torch.exp(self.lex_block_LogScale.clamp(-2.0, 2.0))
                    s_lex = self.w_lex.new_zeros((bsz, self.n_users))
                    for b_id in range(self.n_lex_blocks):
                        v_b = vals_l_d * (blk_of_col == b_id).float()
                        s_lex = s_lex + b_exp[b_id] * _csr_bag_mm(cols_l, v_b, self.w_lex, 0.0, False)
                else:
                    b_scales = torch.exp(self.lex_block_LogScale.clamp(-2.0, 2.0))[self.lex_block_ids]
                    w_vals_l = vals_l * b_scales[cols_l]
                    s_lex = _bag_mm((cols_l, w_vals_l), self.w_lex, self_drop, self.training)
            else:
                s_lex = 0.0
        else:
            # Fallback sparse COO / dense path (used by standalone invariance probes)
            x_v_self = _sparse_or_dense_dropout(batch.x_visit, self_drop, self.training)
            x_e_self = _sparse_or_dense_dropout(batch.x_end, drop_prob * 0.5, self.training)
            x_r_self = _sparse_or_dense_dropout(batch.x_route, drop_prob, self.training) if self.has_route else batch.x_route
            x_lex = _sparse_or_dense_dropout(batch.x_lex, self_drop, self.training)

            if cached_eff_w is not None:
                eff_v, eff_e, eff_r = cached_eff_w[:3]
                eff_f = cached_eff_w[3] if len(cached_eff_w) > 3 else None
                s_cell = ch_scales[0] * _sp_or_dense_mm(batch.x_visit, eff_v) + 0.5 * ch_scales[1] * _sp_or_dense_mm(batch.x_end, eff_e)
                if self.has_route and eff_r is not None:
                    s_cell = s_cell + ch_scales[2] * _sp_or_dense_mm(batch.x_route, eff_r)
                if self.has_fine_gcn and eff_f is not None and batch.x_fine is not None:
                    s_cell = s_cell + F.softplus(self.fine_scale) * _sp_or_dense_mm(batch.x_fine, eff_f)
            else:
                if self.large_roster_mode and self.training:
                    from torch.utils.checkpoint import checkpoint
                    w0_v, w0_e, w0_r, wn_v, wn_e, wn_r = checkpoint(
                        lambda dg: self.build_effective_cell_weights(dg, operators),
                        donor_gates,
                        use_reentrant=False,
                    )
                else:
                    w0_v, w0_e, w0_r, wn_v, wn_e, wn_r = self.build_effective_cell_weights(donor_gates, operators)
                if self.training:
                    s_cell = (
                        ch_scales[0] * (_sp_or_dense_mm(x_v_self, w0_v) + _sp_or_dense_mm(batch.x_visit, wn_v))
                        + 0.5 * ch_scales[1] * (_sp_or_dense_mm(x_e_self, w0_e) + _sp_or_dense_mm(batch.x_end, wn_e))
                    )
                    if self.has_route and w0_r is not None and wn_r is not None:
                        s_cell = s_cell + ch_scales[2] * (_sp_or_dense_mm(x_r_self, w0_r) + _sp_or_dense_mm(batch.x_route, wn_r))
                    if self.has_fine_gcn and fine_operators is not None and batch.x_fine is not None:
                        x_f_self = _sparse_or_dense_dropout(batch.x_fine, self_drop, self.training)
                        w0_f, wn_f = self.build_effective_fine_weights(fine_operators)
                        s_cell = s_cell + F.softplus(self.fine_scale) * (_sp_or_dense_mm(x_f_self, w0_f) + _sp_or_dense_mm(batch.x_fine, wn_f))
                else:
                    s_cell = (
                        ch_scales[0] * _sp_or_dense_mm(batch.x_visit, w0_v + wn_v)
                        + 0.5 * ch_scales[1] * _sp_or_dense_mm(batch.x_end, w0_e + wn_e)
                    )
                    if self.has_route and w0_r is not None and wn_r is not None:
                        s_cell = s_cell + ch_scales[2] * _sp_or_dense_mm(batch.x_route, w0_r + wn_r)
                    if self.has_fine_gcn and fine_operators is not None and batch.x_fine is not None:
                        w0_f, wn_f = self.build_effective_fine_weights(fine_operators)
                        s_cell = s_cell + F.softplus(self.fine_scale) * _sp_or_dense_mm(batch.x_fine, w0_f + wn_f)

            if x_lex.size(1) > 0:
                b_scales = torch.exp(self.lex_block_LogScale.clamp(-2.0, 2.0))[self.lex_block_ids]
                s_lex = _sp_or_dense_mm(x_lex, b_scales.unsqueeze(1) * self.w_lex)
            else:
                s_lex = 0.0

        s_disc = s_cell + s_lex + self.b_disc

        # 3. Cross-fitted multi-hop relational & unseen-neighbor kernel logits
        if self.large_roster_mode:
            static_dg = self._static_specificity_gates()
            s_rel = self.compute_rel_logits_large_roster(batch, operators, static_dg, self_drop_prob=self_drop)
        elif batch.precomp_rel_feats is not None:
            s_rel = self.score_rel_tensor(batch.precomp_rel_feats, self_drop_prob=self_drop)
        else:
            static_dg = self._static_specificity_gates()
            xv_live = self._bag_or_sp_to_coo(batch.bag_visit, batch.x_visit, bsz, self.n_nodes, dev)
            xe_live = self._bag_or_sp_to_coo(batch.bag_end, batch.x_end, bsz, self.n_nodes, dev)
            xr_live = self._bag_or_sp_to_coo(batch.bag_route, batch.x_route, bsz, self.n_nodes, dev) if self.has_route else batch.x_route
            s_rel = self.compute_rel_features_live(
                xv_live, xe_live, xr_live, static_dg, batch.fold_ids, self_drop_prob=self_drop
            )
        return s_disc, s_rel


class DualChannelGraphConformerStream(nn.Module):
    """Stream 2: R-GCN Node Embeddings -> Visit/Route Conformers + Cross-Attention -> Cosine Head."""

    def __init__(
        self,
        n_nodes: int,
        n_users: int,
        relation_names: Sequence[str],
        is_seen: np.ndarray,
        node_meta: np.ndarray,
        has_route: bool,
        n_fine_nodes: int = 0,
        n_pois: int = 0,
        n_cats: int = 0,
        dim: int = 128,
        heads: int = 4,
        visit_layers: int = 2,
        route_layers: int = 1,
        dropout: float = 0.15,
        max_len: int = 520,
        is_seen_fine: Optional[np.ndarray] = None,
        fine_node_meta: Optional[np.ndarray] = None,
        fine_relation_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.dim = dim
        self.has_route = has_route
        self.has_fine = n_fine_nodes > 0
        self.has_fine_gcn = (
            self.has_fine and is_seen_fine is not None and fine_node_meta is not None and bool(fine_relation_names)
        )
        self.has_rich = n_pois > 0

        self.rgcn = RelationalCellGCN(
            n_nodes=n_nodes,
            dim=dim,
            relation_names=relation_names,
            is_seen=is_seen,
            node_meta=node_meta,
            n_layers=2,
            dropout=dropout,
        )

        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pos_table", pe, persistent=False)

        self.rel_pos_mlp = nn.Sequential(nn.Linear(1, dim), nn.Tanh())
        self.anchor_emb = nn.Embedding(3, dim)

        if self.has_fine_gcn:
            self.fine_rgcn = RelationalCellGCN(
                n_nodes=n_fine_nodes,
                dim=dim,
                relation_names=fine_relation_names,
                is_seen=is_seen_fine,
                node_meta=fine_node_meta,
                n_layers=1,
                dropout=dropout,
            )
        elif self.has_fine:
            self.fine_emb = nn.Embedding(n_fine_nodes, dim, padding_idx=PAD)
            nn.init.normal_(self.fine_emb.weight, std=0.02)
            with torch.no_grad():
                self.fine_emb.weight[PAD].zero_()

        if self.has_rich:
            self.poi_emb = nn.Embedding(n_pois, dim, padding_idx=0)
            self.cat_emb = nn.Embedding(n_cats, dim // 2, padding_idx=0)
            self.cat_proj = nn.Linear(dim // 2, dim)
            self.time_enc = CyclicalTimeEncoder(dim)
            self.wkday_emb = nn.Embedding(7, dim)
            self.rich_fusion = nn.Sequential(
                nn.Linear(3 * dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(dim),
            )

        self.visit_in_norm = nn.LayerNorm(dim)
        self.visit_blocks = nn.ModuleList(
            PaddingSafeConformerBlock(dim, heads, dropout) for _ in range(visit_layers)
        )

        if self.has_route:
            self.overlap_emb = nn.Linear(1, dim)
            self.route_in_norm = nn.LayerNorm(dim)
            self.route_blocks = nn.ModuleList(
                PaddingSafeConformerBlock(dim, heads, dropout) for _ in range(route_layers)
            )
            self.cross_q_norm = nn.LayerNorm(dim)
            self.cross_kv_norm = nn.LayerNorm(dim)
            self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.cross_gate = nn.Parameter(torch.tensor(0.25))
            self.route_pool = MultiQueryAttentivePool(dim, n_queries=2, dropout=dropout)

        self.visit_pool = MultiQueryAttentivePool(dim, n_queries=4, dropout=dropout)
        joint_in = 2 * dim if self.has_route else dim
        self.traj_proj = nn.Sequential(
            nn.Linear(joint_in, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.supcon_proj = nn.Sequential(
            nn.Linear(joint_in, dim),
            nn.GELU(),
            nn.Linear(dim, 128),
        )
        self.user_prototypes = nn.Parameter(torch.randn(n_users, dim) * (dim ** -0.5))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def _relative_progress(self, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = pad_mask.shape
        lengths = (~pad_mask).sum(dim=1, keepdim=True).clamp_min(1).float()
        idx = torch.arange(seq_len, device=pad_mask.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        prog = (idx / (lengths - 1.0).clamp_min(1.0)).clamp(0.0, 1.0).unsqueeze(-1)
        return self.rel_pos_mlp(prog).masked_fill(pad_mask.unsqueeze(-1), 0.0)

    def _anchor_tags(self, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = pad_mask.shape
        tags = torch.zeros((bsz, seq_len), dtype=torch.long, device=pad_mask.device)
        tags[:, 0] = 1
        last_idx = ((~pad_mask).sum(dim=1) - 1).clamp_min(0)
        tags[torch.arange(bsz, device=pad_mask.device), last_idx] = 2
        tags = tags.masked_fill(pad_mask, 0)
        return self.anchor_emb(tags).masked_fill(pad_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        batch: BatchInputs,
        operators: Dict[str, torch.Tensor],
        token_mask_prob: float = 0.0,
        cached_cell_table: Optional[torch.Tensor] = None,
        fine_operators: Optional[Dict[str, torch.Tensor]] = None,
        cached_fine_table: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cell_table = cached_cell_table if cached_cell_table is not None else self.rgcn(operators)
        fine_table = None
        if self.has_fine_gcn:
            fine_table = (
                cached_fine_table
                if cached_fine_table is not None
                else (self.fine_rgcn(fine_operators) if fine_operators is not None else None)
            )

        v_tok = batch.visit_tokens
        v_pad = batch.visit_pad
        if self.training and token_mask_prob > 0.0:
            drop = (torch.rand(v_tok.shape, device=v_tok.device) < token_mask_prob) & (~v_pad)
            all_dropped = (~v_pad & ~drop).sum(dim=1) == 0
            if all_dropped.any():
                drop[all_dropped, 0] = False
            v_tok = v_tok.masked_fill(drop, UNK)

        t_v = v_tok.size(1)
        use_bf16 = self.training and v_tok.is_cuda and torch.cuda.is_bf16_supported()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            h_v = cell_table[v_tok] + self.pos_table[:t_v].unsqueeze(0) + self._relative_progress(v_pad) + self._anchor_tags(v_pad)

            if self.has_fine and batch.fine_tokens is not None:
                if self.has_fine_gcn and fine_table is not None:
                    h_v = h_v + 0.65 * fine_table[batch.fine_tokens]
                elif hasattr(self, "fine_emb"):
                    h_v = h_v + 0.5 * self.fine_emb(batch.fine_tokens)

            if self.has_rich and batch.poi_tokens is not None and batch.cat_tokens is not None:
                p_tok = batch.poi_tokens
                if self.training and token_mask_prob > 0.0:
                    p_drop = (torch.rand(p_tok.shape, device=p_tok.device) < token_mask_prob) & (~v_pad)
                    p_tok = p_tok.masked_fill(p_drop, 1)
                e_poi = self.poi_emb(p_tok)
                e_cat = self.cat_proj(self.cat_emb(batch.cat_tokens))
                e_time = self.time_enc(batch.clock_seconds, batch.log_gaps, v_pad) + self.wkday_emb(batch.weekday).unsqueeze(1)
                h_rich = self.rich_fusion(torch.cat([e_poi, e_cat, e_time], dim=-1))
                h_v = h_v + h_rich

            h_v = self.visit_in_norm(h_v).masked_fill(v_pad.unsqueeze(-1), 0.0)
            for blk in self.visit_blocks:
                h_v = blk(h_v, v_pad)

            if self.has_route and batch.route_tokens is not None and batch.route_pad is not None:
                r_tok = batch.route_tokens
                r_pad = batch.route_pad
                t_r = r_tok.size(1)
                ov = batch.route_in_visit.unsqueeze(-1) if batch.route_in_visit is not None else torch.zeros((r_tok.size(0), t_r, 1), device=r_tok.device)
                h_r = cell_table[r_tok] + self.pos_table[:t_r].unsqueeze(0) + self._relative_progress(r_pad) + self.overlap_emb(ov)
                h_r = self.route_in_norm(h_r).masked_fill(r_pad.unsqueeze(-1), 0.0)
                for blk in self.route_blocks:
                    h_r = blk(h_r, r_pad)

                ca_out, _ = self.cross_attn(
                    self.cross_q_norm(h_v),
                    self.cross_kv_norm(h_r),
                    self.cross_kv_norm(h_r),
                    key_padding_mask=r_pad,
                    need_weights=False,
                )
                h_v = (h_v + torch.tanh(self.cross_gate) * ca_out).masked_fill(v_pad.unsqueeze(-1), 0.0)
                pooled_v = self.visit_pool(h_v, v_pad)
                pooled_r = self.route_pool(h_r, r_pad)
                pooled = torch.cat([pooled_v, pooled_r], dim=-1)
            else:
                pooled = self.visit_pool(h_v, v_pad)

            z_seq = F.normalize(self.traj_proj(pooled).float(), dim=-1)
            z_supcon = F.normalize(self.supcon_proj(pooled).float(), dim=-1)
            w_proto = F.normalize(self.user_prototypes.float(), dim=-1)
            scale = self.logit_scale.float().exp().clamp(1.0, 50.0)
            s_seq = scale * (z_seq @ w_proto.T)
        return s_seq.float(), z_supcon.float()


class GCNTulhorModel(nn.Module):
    """Complete Multi-Relational Grounded GCN-TULHOR Model."""

    def __init__(
        self,
        n_nodes: int,
        n_users: int,
        relation_names: Sequence[str],
        operators_coo: Dict[str, torch.Tensor],
        operators_csr: Dict[str, object],
        is_seen: np.ndarray,
        node_meta: np.ndarray,
        n_lex_features: int,
        lex_block_ids: np.ndarray,
        n_lex_blocks: int,
        oof_profiles: Dict[str, object],
        has_route: bool,
        n_fine_nodes: int = 0,
        n_pois: int = 0,
        n_cats: int = 0,
        seq_dim: int = 128,
        seq_heads: int = 4,
        visit_layers: int = 2,
        dropout: float = 0.15,
        stream_mode: str = "joint",
        is_seen_fine: Optional[np.ndarray] = None,
        fine_node_meta: Optional[np.ndarray] = None,
        fine_operators_coo: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        if stream_mode not in ("joint", "no_disc", "no_seq"):
            raise ValueError(f"Unknown stream_mode: {stream_mode}")
        self.stream_mode = stream_mode
        self.relation_names = tuple(relation_names)
        for r_name, sp_t in operators_coo.items():
            self.register_buffer(f"op_{r_name}", sp_t, persistent=False)

        self.fine_relation_names = tuple(fine_operators_coo.keys()) if fine_operators_coo else ()
        for fr_name, fsp_t in (fine_operators_coo or {}).items():
            self.register_buffer(f"fop_{fr_name}", fsp_t, persistent=False)

        self.diff_stream = GroundedMultiHopDiffusionStream(
            n_nodes=n_nodes,
            n_users=n_users,
            relation_names=relation_names,
            is_seen=is_seen,
            node_meta=node_meta,
            n_lex_features=n_lex_features,
            lex_block_ids=lex_block_ids,
            n_lex_blocks=n_lex_blocks,
            has_route=has_route,
            oof_profiles=oof_profiles,
            operators_csr=operators_csr,
            dropout=dropout,
            n_fine_nodes=n_fine_nodes,
            is_seen_fine=is_seen_fine,
            fine_node_meta=fine_node_meta,
            fine_relation_names=self.fine_relation_names,
        )

        self.seq_stream = DualChannelGraphConformerStream(
            n_nodes=n_nodes,
            n_users=n_users,
            relation_names=relation_names,
            is_seen=is_seen,
            node_meta=node_meta,
            has_route=has_route,
            n_fine_nodes=n_fine_nodes,
            n_pois=n_pois,
            n_cats=n_cats,
            dim=seq_dim,
            heads=seq_heads,
            visit_layers=visit_layers,
            dropout=dropout,
            is_seen_fine=is_seen_fine,
            fine_node_meta=fine_node_meta,
            fine_relation_names=self.fine_relation_names,
        )

        self.stream_gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 2),
        )
        nn.init.zeros_(self.stream_gate[-1].weight)
        with torch.no_grad():
            self.stream_gate[-1].bias.copy_(torch.tensor([-1.50, 1.35]))

    def _ops(self) -> Dict[str, torch.Tensor]:
        return {r: getattr(self, f"op_{r}") for r in self.relation_names}

    def _fine_ops(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self.fine_relation_names:
            return None
        return {r: getattr(self, f"fop_{r}") for r in self.fine_relation_names}

    def precompute_eval_caches(self):
        ops = self._ops()
        f_ops = self._fine_ops()
        cached_eff_w = None
        if self.stream_mode != "no_disc":
            donor_gates = self.diff_stream._compute_specificity_gates()
            w0_v, w0_e, w0_r, wn_v, wn_e, wn_r = self.diff_stream.build_effective_cell_weights(donor_gates, ops)
            eff_r = (w0_r + wn_r) if (w0_r is not None and wn_r is not None) else None
            eff_f = None
            if self.diff_stream.has_fine_gcn and f_ops is not None:
                w0_f, wn_f = self.diff_stream.build_effective_fine_weights(f_ops)
                eff_f = w0_f + wn_f
            cached_eff_w = (w0_v + wn_v, w0_e + wn_e, eff_r, eff_f)
        cached_cell_table = self.seq_stream.rgcn(ops) if self.stream_mode != "no_seq" else None
        cached_fine_table = (
            self.seq_stream.fine_rgcn(f_ops)
            if (self.stream_mode != "no_seq" and self.seq_stream.has_fine_gcn and f_ops is not None)
            else None
        )
        return cached_eff_w, cached_cell_table, cached_fine_table

    def forward(
        self,
        batch: BatchInputs,
        drop_prob: float = 0.0,
        return_parts: bool = False,
        eval_caches: Optional[Tuple] = None,
    ):
        ops = self._ops()
        f_ops = self._fine_ops()
        c_eff = eval_caches[0] if eval_caches is not None else None
        c_ct = eval_caches[1] if eval_caches is not None else None
        c_ft = eval_caches[2] if (eval_caches is not None and len(eval_caches) > 2) else None

        s_disc, s_rel = self.diff_stream(
            batch,
            ops,
            drop_prob=drop_prob,
            cached_eff_w=c_eff,
            compute_disc=(self.stream_mode != "no_disc"),
            fine_operators=f_ops,
        )
        if self.stream_mode != "no_seq":
            s_seq, z_supcon = self.seq_stream(
                batch,
                ops,
                token_mask_prob=drop_prob,
                cached_cell_table=c_ct,
                fine_operators=f_ops,
                cached_fine_table=c_ft,
            )
        else:
            s_seq = torch.zeros_like(s_disc)
            z_supcon = None

        gates = F.softplus(self.stream_gate(batch.query_stats))
        # Sparsity & unseen-cell aware modulation for novel-neighbor kernel stream
        sparsity_mod = (1.0 / (1.0 + 0.5 * batch.query_stats[:, 0:1])) + 2.5 * batch.query_stats[:, 2:3]
        g_rel = gates[:, 0:1] * sparsity_mod
        g_seq = gates[:, 1:2]

        if self.stream_mode == "no_disc":
            s_joint = s_seq + (3.5 + 4.0 * g_rel) * s_rel
        elif self.stream_mode == "no_seq":
            s_joint = s_disc + g_rel * s_rel
        else:
            s_joint = s_disc + g_rel * s_rel + 0.35 * g_seq * s_seq

        if return_parts:
            return s_joint, s_disc, s_rel, s_seq, z_supcon
        return s_joint
