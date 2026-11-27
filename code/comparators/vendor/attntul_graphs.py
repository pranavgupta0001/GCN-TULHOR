"""Exact inductive AttnTUL cell and trajectory graphs; query attachment never consumes its owner."""
from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support.*")
warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")


def tensor(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:
    csr = matrix.tocsr().astype(np.float32)
    csr.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(csr.indptr),
        torch.from_numpy(csr.indices),
        torch.from_numpy(csr.data),
        size=csr.shape,
        device=device,
    )


def normalized(weights: sp.spmatrix) -> tuple[sp.csr_matrix, np.ndarray]:
    summed = weights + sp.eye(weights.shape[0], dtype=np.float32, format="csr")
    degree = np.asarray(summed.sum(1)).ravel()
    scale = sp.diags(degree ** -0.5)
    return (scale @ summed @ scale).tocsr(), degree


def local_graph(tokens: list[list[int]], ncells: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    counts: Counter[tuple[int, int]] = Counter()
    for row in tokens:
        counts.update(tuple(sorted((a, b))) for a, b in zip(row, row[1:]) if a != b)
    pairs = list(counts)
    if pairs:
        a = sp.csr_matrix(([counts[p] for p in pairs], tuple(zip(*pairs))), shape=(ncells, ncells), dtype=np.float32)
    else:
        a = sp.csr_matrix((ncells, ncells), dtype=np.float32)
    mat, _ = normalized(a + a.T)
    mask = torch.ones(ncells, 1, device=device)
    mask[:1] = 0
    return tensor(mat, device), mask, len(counts)


class Counts:
    """Binary threshold features make dot products equal exact histogram intersections."""

    def __init__(self, train: list[list[int]], ncells: int) -> None:
        self.ncells = ncells
        self.levels: dict[tuple[int, int], int] = {}
        for row in train:
            for cell, n in Counter(row).items():
                for level in range(n):
                    self.levels.setdefault((cell, level), len(self.levels))

    def encode(self, rows: list[list[int]]) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        counts_rows: list[int] = []
        counts_cols: list[int] = []
        counts_vals: list[int] = []
        therm_rows: list[int] = []
        therm_cols: list[int] = []
        for i, tokens in enumerate(rows):
            for cell, n in Counter(tokens).items():
                if cell == 0:
                    continue
                counts_rows.append(i)
                counts_cols.append(cell)
                counts_vals.append(n)
                for level in range(n):
                    key = (cell, level)
                    if key in self.levels:
                        therm_rows.append(i)
                        therm_cols.append(self.levels[key])
        counts = sp.csr_matrix(
            (np.asarray(counts_vals, np.float32), (counts_rows, counts_cols)),
            shape=(len(rows), self.ncells),
        )
        levels = sp.csr_matrix(
            (np.ones(len(therm_rows), np.float32), (therm_rows, therm_cols)),
            shape=(len(rows), len(self.levels)),
        )
        return counts, levels


@dataclass
class Reference:
    adj: torch.Tensor
    features: torch.Tensor
    degree: np.ndarray
    history_levels: sp.csr_matrix
    local_adj: torch.Tensor
    cell_mask: torch.Tensor
    n_users: int
    n_refs: int
    edge_count: int


def make_reference(counts, levels, owner: np.ndarray, n_users: int, local, device: torch.device) -> Reference:
    m = len(owner)
    assert counts.shape[0] == levels.shape[0] == m and set(owner) == set(range(n_users))
    overlap = (levels @ levels.T).tocsr()
    overlap.setdiag(0)
    overlap.eliminate_zeros()
    maximum = float(overlap.max()) if overlap.nnz else 1.0
    labels = sp.csr_matrix((np.ones(m, np.float32), (owner, np.arange(m))), shape=(n_users, m))
    adj, degree = normalized(sp.bmat([[overlap, maximum * labels.T], [maximum * labels, None]], format="csr"))
    ref_features = sp.vstack([counts, labels @ counts])
    return Reference(
        tensor(adj, device),
        tensor(ref_features, device),
        degree,
        levels,
        local[0],
        local[1],
        n_users,
        m,
        overlap.nnz // 2,
    )


def attach(reference: Reference, counts, levels, device: torch.device):
    """One-way normalized query->reference messages; no query-user or query-query edges."""
    near = (levels @ reference.history_levels.T).tocsr()
    own_degree = 1.0 + np.asarray(near.sum(1)).ravel()
    weights = sp.diags(own_degree ** -0.5) @ near @ sp.diags(reference.degree[: reference.n_refs] ** -0.5)
    weights = sp.hstack([weights, sp.csr_matrix((counts.shape[0], reference.n_users), dtype=np.float32)])
    return (
        tensor(weights, device),
        torch.from_numpy((1.0 / own_degree).astype(np.float32)).to(device)[:, None],
        tensor(counts, device),
    )
