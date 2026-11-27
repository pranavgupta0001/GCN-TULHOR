"""Standalone vendored implementations of TULER-BiLSTM and TULMGAT-H3."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch_geometric.nn import GATConv, global_mean_pool


class Tuler(nn.Module):
    """BiLSTM -> dropout -> last valid chronological output -> linear head."""

    def __init__(self, weights: torch.Tensor, classes: int) -> None:
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(weights, freeze=True)
        self.rnn = nn.LSTM(weights.shape[1], 300, bidirectional=True, batch_first=True)
        for names in self.rnn._all_weights:
            for name in names:
                if "bias" in name:
                    bias = getattr(self.rnn, name)
                    bias.data[len(bias) // 4 : len(bias) // 2].fill_(1.0)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(600, classes)

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        ids, lengths = inputs
        packed = pack_padded_sequence(self.emb(ids), lengths, batch_first=True, enforce_sorted=False)
        output, _ = self.rnn(packed)
        padded, _ = pad_packed_sequence(output, batch_first=True)
        row = torch.arange(len(lengths), device=ids.device)
        return self.fc(self.dropout(padded[row, lengths.to(ids.device) - 1]))


class RecurrentBatches:
    def __init__(self, tokens: list[list[int]], device: torch.device) -> None:
        self.tokens = [torch.tensor(s, dtype=torch.long) for s in tokens]
        self.device = device

    def make(self, ix) -> tuple[torch.Tensor, torch.Tensor]:
        seq = [self.tokens[int(i)] for i in ix]
        return (
            pad_sequence(seq, batch_first=True).to(self.device),
            torch.tensor([len(s) for s in seq], dtype=torch.long),
        )


class GraphBatches:
    def __init__(self, tokens: list[list[int]], graph: dict[int, set[int]], weights: torch.Tensor, device: torch.device) -> None:
        self.views = []
        self.weights = weights.to(device)
        self.device = device
        for seq in tokens:
            row_views = []
            for stride in (1, 2, 3):
                nodes = seq[::stride] or [0]
                local = {node: i for i, node in enumerate(nodes)}
                edges = sorted((local[a], local[b]) for a in local for b in graph.get(a, ()) if b in local)
                edge = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
                row_views.append((np.asarray(nodes, dtype=np.int64), edge))
            self.views.append(row_views)

    def make(self, ix):
        feats, edges, batch = [], [], []
        for level in range(3):
            nodes_at_level, edges_at_level = zip(*(self.views[int(i)][level] for i in ix))
            lengths = np.fromiter(map(len, nodes_at_level), dtype=np.int64)
            offsets = np.r_[0, np.cumsum(lengths[:-1])]
            joined = np.concatenate([e + offset for e, offset in zip(edges_at_level, offsets)], axis=1)
            nodes = torch.as_tensor(np.concatenate(nodes_at_level), device=self.device, dtype=torch.long)
            feats.append(self.weights[nodes])
            edges.append(torch.as_tensor(joined, device=self.device, dtype=torch.long))
            batch.append(torch.as_tensor(np.repeat(np.arange(len(ix)), lengths), device=self.device, dtype=torch.long))
        return tuple(feats + edges + batch)


class GAT(nn.Module):
    def __init__(self, input_size: int = 128, hidden_size: int = 32, n_head: int = 12, output_size: int = 64, d: float = 0.25) -> None:
        super().__init__()
        self.conv1 = GATConv(input_size, hidden_size, heads=n_head, dropout=d)
        self.conv2 = GATConv(hidden_size * n_head, output_size, dropout=d)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return global_mean_pool(x, batch)


class GATmodel(nn.Module):
    """Multi-Scale GAT + BiLSTM classifier (TULMGAT)."""

    def __init__(
        self,
        n_class: int,
        hidden_channels2: int = 32,
        input_size: int = 128,
        hidden_size: int = 32,
        n_head: int = 12,
        output_size: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_channels2
        self.GAT1 = GAT(input_size, hidden_size, n_head, output_size)
        self.GAT2 = GAT(input_size, hidden_size, n_head, output_size)
        self.GAT3 = GAT(input_size, hidden_size, n_head, output_size)
        self.lstm = nn.LSTM(output_size * 3, hidden_channels2, batch_first=True, bidirectional=True)
        self.lin = nn.Linear(hidden_channels2 * 2, n_class)

    def forward(self, x, x2, x3, edge_index, edge_index2, edge_index3, batch, batch2, batch3) -> torch.Tensor:
        x = self.GAT1(x, edge_index, batch)
        x2 = self.GAT2(x2, edge_index2, batch2)
        x3 = self.GAT3(x3, edge_index3, batch3)
        x = torch.cat((x, x2, x3), dim=1)
        h0 = x.new_zeros(2, x.size(0), self.hidden_size)
        c0 = x.new_zeros(2, x.size(0), self.hidden_size)
        x, _ = self.lstm(x.view(len(x), 1, -1), (h0, c0))
        x = F.dropout(x[:, -1, :], p=0.25, training=self.training)
        return self.lin(x)
