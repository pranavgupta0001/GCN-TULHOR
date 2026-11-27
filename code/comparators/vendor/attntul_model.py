"""Inductive AttnTUL layers adapted from Chen et al.'s MIT-licensed reference."""
from __future__ import annotations

import math

import torch
from torch import nn

TIME_DIM = 32
spmm = torch.sparse.mm


def masked_max(values: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    return values.masked_fill(padding.unsqueeze(-1), float("-inf")).amax(dim=1)


def sparsemax(scores: torch.Tensor) -> torch.Tensor:
    """Sparsemax along the last dimension (Martins & Astudillo, ICML 2016)."""
    ordered, _ = torch.sort(scores, dim=-1, descending=True)
    cumulative = ordered.cumsum(dim=-1) - 1.0
    rank = torch.arange(1, scores.size(-1) + 1, device=scores.device, dtype=scores.dtype)
    support = (rank * ordered > cumulative).sum(dim=-1, keepdim=True)
    tau = cumulative.gather(-1, support - 1) / support.to(scores.dtype)
    return torch.clamp(scores - tau, min=0.0)


class GCN(nn.Module):
    """Two-layer GCN with ReLU and dropout."""

    def __init__(self, n_features: int, hidden: int, out: int, dropout: float) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(n_features, hidden).uniform_(-1 / math.sqrt(hidden), 1 / math.sqrt(hidden)))
        self.b1 = nn.Parameter(torch.empty(hidden).uniform_(-1 / math.sqrt(hidden), 1 / math.sqrt(hidden)))
        self.w2 = nn.Parameter(torch.empty(hidden, out).uniform_(-1 / math.sqrt(out), 1 / math.sqrt(out)))
        self.b2 = nn.Parameter(torch.empty(out).uniform_(-1 / math.sqrt(out), 1 / math.sqrt(out)))
        self.dropout = nn.Dropout(dropout)

    def project(self, features) -> torch.Tensor:
        return self.w1 if features is None else spmm(features, self.w1)

    def forward(self, adj, features=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        support1 = self.project(features)
        support2 = self.dropout(torch.relu(spmm(adj, support1) + self.b1)) @ self.w2
        return support1, support2, spmm(adj, support2) + self.b2

    def attach(self, edges, self_weight, features, support1, support2) -> torch.Tensor:
        hidden = torch.relu(spmm(edges, support1) + self_weight * self.project(features) + self.b1)
        return spmm(edges, support2) + self_weight * (self.dropout(hidden) @ self.w2) + self.b2


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : d_model // 2]
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"sequence of {x.size(1)} tokens exceeds positional table ({self.pe.size(1)})")
        return self.dropout(x + self.pe[:, : x.size(1)])


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_k: int, d_ff: int, n_heads: int) -> None:
        super().__init__()
        self.d_k, self.n_heads = d_k, n_heads
        self.w_q = nn.Linear(d_model, d_k * n_heads)
        self.w_k = nn.Linear(d_model, d_k * n_heads)
        self.w_v = nn.Linear(d_model, d_k * n_heads)
        self.fc = nn.Linear(n_heads * d_k, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        split = lambda y: y.view(b, t, self.n_heads, self.d_k).transpose(1, 2)
        scores = split(self.w_q(x)) @ split(self.w_k(x)).transpose(-1, -2) / math.sqrt(self.d_k)
        scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
        context = (torch.softmax(scores, dim=-1) @ split(self.w_v(x))).transpose(1, 2).reshape(b, t, -1)
        x = self.norm1(self.fc(context) + x)
        return self.norm2(self.ffn(x) + x)


class AttnTUL(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_users: int,
        *,
        d_model: int = 128,
        d_k: int = 64,
        d_ff: int = 512,
        n_heads: int = 5,
        n_layers: int = 2,
        gcn_hidden: int = 512,
        gcn_dropout: float = 0.5,
        n_slots: int = 0,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.local_gcn = GCN(vocab_size, gcn_hidden, d_model, gcn_dropout)
        self.global_gcn = GCN(vocab_size, gcn_hidden, d_model, gcn_dropout)
        self.n_slots = n_slots
        self.slot = nn.Embedding(n_slots + 1, TIME_DIM, padding_idx=n_slots) if n_slots else None
        self.fuse = nn.Linear(d_model + (TIME_DIM if n_slots else 0), d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, d_k, d_ff, n_heads) for _ in range(n_layers)])
        self.classifier = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, n_users))

    def gcn_parameters(self) -> list[nn.Parameter]:
        return list(self.local_gcn.parameters()) + list(self.global_gcn.parameters())

    def encoder_parameters(self) -> list[nn.Parameter]:
        owned = {id(p) for p in self.gcn_parameters()}
        return [p for p in self.parameters() if id(p) not in owned]

    def graphs(self, graph) -> tuple:
        cells = self.local_gcn(graph.local_adj)[2] * graph.cell_mask
        support1, support2, nodes = self.global_gcn(graph.adj, graph.features)
        return cells, (support1, support2), nodes

    def local(self, cells: torch.Tensor, tokens: torch.Tensor, pad_mask: torch.Tensor, clock=None) -> torch.Tensor:
        x = cells[tokens]
        if self.slot is not None:
            slot = (clock / (86400.0 / self.n_slots)).floor().long().clamp(0, self.n_slots - 1)
            x = torch.cat([x, self.slot(slot.masked_fill(pad_mask, self.n_slots))], dim=-1)
        x = self.pos(torch.tanh(self.fuse(x)))
        for layer in self.layers:
            x = layer(x, pad_mask)
        return masked_max(x, pad_mask)

    @staticmethod
    def context(query: torch.Tensor, keys: torch.Tensor, self_key: bool) -> torch.Tensor:
        unit = lambda z: z / z.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        scores = unit(query) @ unit(keys).t()
        if not self_key:
            return sparsemax(scores) @ keys
        weights = sparsemax(torch.cat([scores, (unit(query) * unit(query)).sum(-1, keepdim=True)], dim=-1))
        return weights[:, :-1] @ keys + weights[:, -1:] * query
