"""Single-layer ST-NOVA classifier from the MDM 2023 TULHOR supervised release."""
from __future__ import annotations

import math

import torch
from torch import nn


def head_parameter(heads: int, inputs: int, outputs: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(heads, outputs, inputs).uniform_(-1 / math.sqrt(inputs), 1 / math.sqrt(inputs)))


def head_bias(heads: int, inputs: int, outputs: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(heads, outputs).uniform_(-1 / math.sqrt(inputs), 1 / math.sqrt(inputs)))


class NativeSTNOVA(nn.Module):
    def __init__(self, vectors: torch.Tensor, n_poi: int, n_classes: int, width: int, hidden: int = 256, heads: int = 16) -> None:
        super().__init__()
        d = vectors.shape[1]
        self.cell = nn.Embedding(vectors.shape[0], d)
        self.frozen = nn.Embedding.from_pretrained(vectors)
        self.poi = nn.Embedding(n_poi, d)
        self.w = nn.Parameter(torch.pow(10.0, -torch.linspace(0, 9, d)))
        self.b = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        positions = torch.arange(width)[:, None] * 1.0 / (1e4 ** (2 * torch.arange(d) / d))
        positions[:, ::2] = positions[:, ::2].sin()
        positions[:, 1::2] = positions[:, 1::2].cos()
        self.register_buffer("positions", positions)
        self.fusion = head_parameter(heads, 5 * d, d)
        self.fusion_b = head_bias(heads, 5 * d, d)
        self.q = head_parameter(heads, d, hidden)
        self.q_b = head_bias(heads, d, hidden)
        self.k = head_parameter(heads, d, hidden)
        self.v = head_parameter(heads, d, hidden)
        self.v_b = head_bias(heads, d, hidden)
        self.proj = nn.Linear(hidden * heads, d)
        self.attention_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, hidden), nn.Dropout(0.1), nn.GELU(), nn.Linear(hidden, d), nn.Dropout(0.1))
        self.out_norm = nn.LayerNorm(d)
        self.classifier = nn.Linear(d, n_classes)

    def forward(self, cells: torch.Tensor, poi: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        batch, width = cells.shape
        ids = self.norm(self.cell(cells))
        position = self.norm(self.positions).expand(batch, -1, -1)
        temporal = self.norm((times[:, :, None] * self.w + self.b).cos() / math.sqrt(ids.shape[-1]))
        context = torch.cat((ids, position, temporal, self.norm(self.frozen(cells)), self.norm(self.poi(poi))), -1)
        cls = context[0, 0]
        f_cls = self.fusion @ cls + self.fusion_b
        query = (self.q @ f_cls.unsqueeze(-1)).squeeze(-1) + self.q_b
        score_direction = self.fusion.transpose(1, 2) @ (self.k.transpose(1, 2) @ query.unsqueeze(-1))
        scores = (context @ score_direction.squeeze(-1).T).transpose(1, 2) / math.sqrt(width)
        weights = scores.masked_fill(cells[:, None, :] == 0, -1e9).softmax(-1)
        pooled = weights @ ids
        value = torch.bmm(pooled.transpose(0, 1), self.v.transpose(1, 2)).transpose(0, 1) + self.v_b
        y = self.attention_norm(self.proj(value.reshape(batch, -1)))
        return self.classifier(self.out_norm(self.ffn(y)))
