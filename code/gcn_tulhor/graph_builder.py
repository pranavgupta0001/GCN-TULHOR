"""Training-only Multi-Relational Spatial & Mobility Graph Builder for GCN-TULHOR.

Constructs V = V_train U N_1^H3(V_train) U N_2^H3(V_train) and typed normalized operators:
  - h3_ring1: 1-ring H3 hexagonal adjacency (d_H3 = 1)
  - h3_ring2: 2-ring H3 shell adjacency (d_H3 = 2)
  - h3_hier:  Multi-resolution H3 sibling/parent projection (res-1 and res-2 shared parents)
  - visit_flow: IDF-weighted training observed check-in transition operator
  - route_flow: Training higher-order OSRM corridor transition operator

Strictly fitted on `train` records ONLY (asserts zero `val`/`test` records).
Supports exact topology ablations: `full`, `identity`, `rewired`, `geo`, `flow`.
"""
from __future__ import annotations

import collections
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import sys
import warnings
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
import tulbench_paths as _tulbench_paths  # noqa: F401,E402

import h3  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402

warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")

from data_loader import TrajectoryRecord

PAD, CLS, MASK, UNK = 0, 1, 2, 3
N_SPECIAL = 4


@dataclass
class GraphArtifacts:
    vocab: Dict[str, int]  # H3 cell -> index in [4, N_nodes)
    itos: List[str]
    n_nodes: int
    is_seen: np.ndarray  # bool [n_nodes], True iff cell appeared in train
    idf_visit: np.ndarray  # float32 [n_nodes]
    idf_route: np.ndarray  # float32 [n_nodes]
    node_meta: np.ndarray  # float32 [n_nodes, 5]: [log_df_v, log_df_r, user_entropy, deg_geo, is_seen]
    operators: Dict[str, sp.csr_matrix]  # Off-diagonal symmetric normalized operators [n_nodes, n_nodes]
    fine_vocab: Optional[Dict[str, int]]
    fine_to_parent: Optional[np.ndarray]  # Maps fine cell idx -> parent idx in `vocab`
    idf_fine: Optional[np.ndarray]
    lex_vocab: Dict[str, int]  # Multi-scale train-only lexical/transition features -> col idx
    lex_idf: np.ndarray  # float32 [n_lex]
    lex_block_ids: np.ndarray  # int64 [n_lex] block type index
    n_lex_blocks: int
    poi_vocab: Optional[Dict[str, int]]
    cat_vocab: Optional[Dict[str, int]]
    oof_profiles: Dict[str, np.ndarray]  # Cross-fitted train user profiles & full train user profiles
    stats: Dict[str, object]
    is_seen_fine: Optional[np.ndarray] = None
    fine_node_meta: Optional[np.ndarray] = None
    fine_operators: Optional[Dict[str, sp.csr_matrix]] = None


def rewire_edges(
    edges: Dict[Tuple[int, int], float],
    seed: int,
) -> Tuple[Dict[Tuple[int, int], float], Dict[str, int]]:
    """Maslov-Sneppen degree- and weight-multiset-preserving 2-edge switching."""
    if len(edges) < 4:
        return dict(edges), {"swaps": 0, "total": len(edges), "retained": len(edges)}
    rng = random.Random(seed)
    links = sorted(edges.keys())
    values = [edges[e] for e in links]
    current = set(links)
    swaps = 0
    max_trials = 40 * len(links)
    target_swaps = 5 * len(links)
    n_links = len(links)

    for _ in range(max_trials):
        if swaps >= target_swaps:
            break
        i = rng.randrange(n_links)
        j = rng.randrange(n_links - 1)
        if j >= i:
            j += 1
        a, b = links[i]
        c, d = links[j]
        if a == c or a == d or b == c or b == d:
            continue
        if rng.random() < 0.5:
            c, d = d, c
        e1 = (a, c) if a < c else (c, a)
        e2 = (b, d) if b < d else (d, b)
        if e1 in current or e2 in current:
            continue
        current.remove(links[i])
        current.remove(links[j])
        current.add(e1)
        current.add(e2)
        links[i] = e1
        links[j] = e2
        swaps += 1

    rewired = dict(zip(links, values))
    return rewired, {
        "swaps": swaps,
        "total": len(edges),
        "retained": len(set(edges.keys()) & set(rewired.keys())),
    }


def sym_normalize_offdiag(edges: Dict[Tuple[int, int], float], n: int) -> sp.csr_matrix:
    """Build symmetric normalized off-diagonal matrix D^{-1/2} A D^{-1/2} (zero diagonal)."""
    if not edges:
        return sp.csr_matrix((n, n), dtype=np.float32)
    rows = np.empty(2 * len(edges), dtype=np.int32)
    cols = np.empty(2 * len(edges), dtype=np.int32)
    vals = np.empty(2 * len(edges), dtype=np.float32)
    idx = 0
    for (u, v), w in edges.items():
        if u == v or w <= 0.0:
            continue
        rows[idx] = u
        cols[idx] = v
        vals[idx] = w
        rows[idx + 1] = v
        cols[idx + 1] = u
        vals[idx + 1] = w
        idx += 2
    rows, cols, vals = rows[:idx], cols[:idx], vals[:idx]
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    pos = deg > 1e-12
    inv_sqrt[pos] = (deg[pos]) ** -0.5
    d_mat = sp.diags(inv_sqrt)
    return (d_mat @ mat @ d_mat).tocsr().astype(np.float32)


def csr_to_torch_coo(mat: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    indices = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.long, device=device)
    values = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices, values, coo.shape, device=device, check_invariants=False
    ).coalesce()


def _clock_bin30(sec: int) -> int:
    return (sec % 86400) // 1800  # 48 half-hour bins


def _clock_bin120(sec: int) -> int:
    return (sec % 86400) // 7200  # 12 two-hour bins


_GAP_BOUNDS = (0.0, 5.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0)


def _gap_bin(gap_minutes: float) -> int:
    for idx, b in enumerate(_GAP_BOUNDS):
        if gap_minutes <= b:
            return idx
    return len(_GAP_BOUNDS)


def extract_lexical_tokens_by_block(
    rec: TrajectoryRecord,
    use_hier_lex: bool,
) -> List[List[str]]:
    """Extract deterministic multi-scale tokens per block for one trajectory.

    Note: Hierarchical H3 coarsening tokens (block 3) are ONLY active when `use_hier_lex=True`
    (i.e. when H3 spatial/hierarchical structure is enabled: `full` or `geo`, disabled in
    `identity`, `flow`, and randomized via parent mapping if `rewired`!).
    Wait: even cleaner — we put ALL spatial/hierarchical coarsening strictly inside the
    graph operators (`h3_hier`, `h3_ring1`, `h3_ring2`) so lexical features are 100% IDENTICAL
    across `full`, `identity`, `rewired`, `geo`, and `flow`! That guarantees a 100% pure
    apples-to-apples graph ablation with identical parameter counts and lexical inputs!
    """
    _ = use_hier_lex  # Kept identical across all graph modes for strict causal fairness!
    blocks: List[List[str]] = []

    # Block 0: Visit unigrams + bigrams + skip-1 bigrams
    v = [c for c in rec.visits if c != "UNK_CELL"]
    b0: List[str] = [f"vu:{c}" for c in v]
    b0.extend(f"vb:{a}>{b}" for a, b in zip(v, v[1:]))
    b0.extend(f"vs:{a}>>{b}" for a, b in zip(v, v[2:]) if a != b)
    blocks.append(b0)

    # Block 1: Daily Anchor / Endpoint tokens (first 2 & last 2 visits + start-end OD pair + dedup transitions)
    b1: List[str] = []
    if v:
        b1.append(f"vf0:{v[0]}")
        b1.append(f"vl0:{v[-1]}")
        b1.append(f"vfl:{v[0]}~{v[-1]}")
        if len(v) >= 2:
            b1.append(f"vf1:{v[1]}")
            b1.append(f"vl1:{v[-2]}")
        v_dedup = [v[0]] + [c for a, c in zip(v, v[1:]) if c != a]
        b1.extend(f"vd:{a}>{b}" for a, b in zip(v_dedup, v_dedup[1:]))
    blocks.append(b1)

    # Block 2: Higher-order route unigrams + bigrams + deduplicated corridor transitions
    if rec.route is not None:
        r = [c for c in rec.route if c != "UNK_CELL"]
        b2: List[str] = [f"ru:{c}" for c in r]
        b2.extend(f"rb:{a}>{b}" for a, b in zip(r, r[1:]))
        if r:
            r_dedup = [r[0]] + [c for a, c in zip(r, r[1:]) if c != a]
            b2.extend(f"rd:{a}>{b}" for a, b in zip(r_dedup, r_dedup[1:]))
        blocks.append(b2)

    # Block 3: Fine resolution-9 visits (when present in precision or rich mode)
    if rec.visits_fine is not None:
        vf = rec.visits_fine
        b_fine = [f"f9u:{c}" for c in vf]
        b_fine.extend(f"f9b:{a}>{b}" for a, b in zip(vf, vf[1:]))
        if vf:
            b_fine.append(f"f9f:{vf[0]}")
            b_fine.append(f"f9l:{vf[-1]}")
        blocks.append(b_fine)

    # Blocks 4..6: Context-Enriched POI, Category, Clock Time & Elapsed Gap interactions (Track 2)
    if rec.pois is not None and rec.categories is not None and rec.clock_seconds is not None:
        pois = rec.pois
        cats = rec.categories
        secs = rec.clock_seconds
        wk = rec.weekday if rec.weekday is not None else 0
        is_wknd = 1 if wk in (5, 6) else 0

        # Block: POI unigrams, bigrams, skip-bigrams, endpoints
        b_poi = [f"pu:{p}" for p in pois]
        b_poi.extend(f"pb:{a}>{b}" for a, b in zip(pois, pois[1:]))
        b_poi.extend(f"ps:{a}>>{b}" for a, b in zip(pois, pois[2:]) if a != b)
        if pois:
            b_poi.append(f"pf0:{pois[0]}")
            b_poi.append(f"pl0:{pois[-1]}")
        blocks.append(b_poi)

        # Block: Temporal x POI & Temporal x H3 interactions + Gap x POI
        gaps_min = [0.0] + [((b - a) % 86400) / 60.0 for a, b in zip(secs, secs[1:])]
        b_time: List[str] = []
        for p, c, h_cell, s, g_m in zip(pois, cats, rec.visits, secs, gaps_min):
            tb30 = _clock_bin30(s)
            tb120 = _clock_bin120(s)
            gb = _gap_bin(g_m)
            b_time.append(f"pt120:{p}@{tb120}")
            b_time.append(f"pt30:{p}@{tb30}")
            b_time.append(f"pg:{p}#d{gb}")
            b_time.append(f"pw:{p}#w{is_wknd}")
            b_time.append(f"ht120:{h_cell}@{tb120}")
            b_time.append(f"ct120:{c}@{tb120}")
            b_time.append(f"dg:d{gb}")
        blocks.append(b_time)

        # Block: Category sequence & transitions
        b_cat = [f"cu:{c}" for c in cats]
        b_cat.extend(f"cb:{a}>{b}" for a, b in zip(cats, cats[1:]))
        blocks.append(b_cat)

    return blocks


def encode_lexical_matrix(
    records: Sequence[TrajectoryRecord],
    lex_vocab: Dict[str, int],
    lex_idf: np.ndarray,
    lex_block_ids: np.ndarray,
    n_blocks: int,
) -> sp.csr_matrix:
    """Transform records into block-L2-normalized sublinear TF-IDF CSR matrix using train vocab."""
    n_rows = len(records)
    n_cols = len(lex_vocab)
    if n_cols == 0:
        return sp.csr_matrix((n_rows, 0), dtype=np.float32)

    rows_l: List[int] = []
    cols_l: List[int] = []
    vals_l: List[float] = []
    block_scale = 1.0 / math.sqrt(max(1, n_blocks))

    for row_idx, rec in enumerate(records):
        blocks = extract_lexical_tokens_by_block(rec, use_hier_lex=False)
        for b_tokens in blocks:
            counts = collections.Counter(t for t in b_tokens if t in lex_vocab)
            if not counts:
                continue
            first_tok = next(iter(counts))
            b_mult = 1.0
            if first_tok.startswith(("pu:", "pb:", "ps:", "pf0:", "pl0:")):
                b_mult = 1.55
            elif first_tok.startswith(("pt120:", "pt30:", "pg:", "pw:", "ht120:")):
                b_mult = 1.15
            elif first_tok.startswith(("cu:", "cb:")):
                b_mult = 0.30
            idxs = [lex_vocab[t] for t in counts]
            raw_w = [(1.0 + math.log(cnt)) * float(lex_idf[col]) for col, cnt in zip(idxs, counts.values())]
            norm = math.sqrt(sum(w * w for w in raw_w))
            if norm > 1e-12:
                inv = (block_scale * b_mult) / norm
                for col, w in zip(idxs, raw_w):
                    rows_l.append(row_idx)
                    cols_l.append(col)
                    vals_l.append(w * inv)

    return sp.coo_matrix((vals_l, (rows_l, cols_l)), shape=(n_rows, n_cols), dtype=np.float32).tocsr()


def encode_grounded_cell_vectors(
    records: Sequence[TrajectoryRecord],
    vocab: Dict[str, int],
    n_nodes: int,
    idf_visit: np.ndarray,
    idf_route: np.ndarray,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Build L2-normalized grounded query cell vectors over V (including unseen ring-1/ring-2 cells!).

    Returns:
      X_visit: [B, n_nodes] sublinear TF-IDF over observed visits
      X_end:   [B, n_nodes] anchor/endpoint visit vector (first 2 & last 2 visits)
      X_route: [B, n_nodes] sublinear TF-IDF over higher-order route cells
      query_stats: [B, 4] float32 [log1p(len_v), log1p(len_r), unseen_visit_frac, visit_in_route_frac]
    """
    n_rows = len(records)

    def _build_channel(seq_getter, idf_arr) -> sp.csr_matrix:
        r_idx, c_idx, v_val = [], [], []
        for i, rec in enumerate(records):
            seq = seq_getter(rec)
            if not seq:
                continue
            counts = collections.Counter(vocab[c] for c in seq if c in vocab)
            if not counts:
                continue
            cols = list(counts.keys())
            weights = [(1.0 + math.log(cnt)) * float(idf_arr[col]) for col, cnt in counts.items()]
            norm = math.sqrt(sum(w * w for w in weights))
            if norm > 1e-12:
                for col, w in zip(cols, weights):
                    r_idx.append(i)
                    c_idx.append(col)
                    v_val.append(w / norm)
        return sp.coo_matrix((v_val, (r_idx, c_idx)), shape=(n_rows, n_nodes), dtype=np.float32).tocsr()

    x_visit = _build_channel(lambda r: r.visits, idf_visit)
    x_route = _build_channel(lambda r: r.route if r.route is not None else [], idf_route)

    # Endpoint channel: first & last visits weighted 1.0, second & second-last weighted 0.5
    er, ec, ev = [], [], []
    q_stats = np.zeros((n_rows, 4), dtype=np.float32)

    for i, rec in enumerate(records):
        v = [c for c in rec.visits if c != "UNK_CELL"]
        rt = [c for c in (rec.route or []) if c != "UNK_CELL"]
        q_stats[i, 0] = math.log1p(len(v))
        q_stats[i, 1] = math.log1p(len(rt))
        if v:
            end_w: Dict[int, float] = collections.defaultdict(float)
            if v[0] in vocab:
                end_w[vocab[v[0]]] += 1.0
            if v[-1] in vocab:
                end_w[vocab[v[-1]]] += 1.0
            if len(v) >= 2:
                if v[1] in vocab:
                    end_w[vocab[v[1]]] += 0.5
                if v[-2] in vocab:
                    end_w[vocab[v[-2]]] += 0.5
            if end_w:
                cols = list(end_w.keys())
                ws = [end_w[c] * float(idf_visit[c]) for c in cols]
                norm = math.sqrt(sum(w * w for w in ws))
                if norm > 1e-12:
                    for c, w in zip(cols, ws):
                        er.append(i)
                        ec.append(c)
                        ev.append(w / norm)
            if rt:
                r_set = set(rt)
                q_stats[i, 3] = sum(1 for c in v if c in r_set) / len(v)

    x_end = sp.coo_matrix((ev, (er, ec)), shape=(n_rows, n_nodes), dtype=np.float32).tocsr()
    return x_visit, x_end, x_route, q_stats


def encode_fine_cell_vectors(
    records: Sequence[TrajectoryRecord],
    fine_vocab: Dict[str, int],
    n_fine_nodes: int,
    idf_fine: np.ndarray,
) -> sp.csr_matrix:
    """Build L2-normalized grounded query vectors over fine (Res-9) H3 cells (including unseen 1-ring cells)."""
    n_rows = len(records)
    r_idx, c_idx, v_val = [], [], []
    for i, rec in enumerate(records):
        seq = rec.visits_fine or []
        if not seq:
            continue
        counts = collections.Counter(fine_vocab[c] for c in seq if c in fine_vocab)
        if not counts:
            continue
        cols = list(counts.keys())
        weights = [(1.0 + math.log(cnt)) * float(idf_fine[col]) for col, cnt in counts.items()]
        norm = math.sqrt(sum(w * w for w in weights))
        if norm > 1e-12:
            for col, w in zip(cols, weights):
                r_idx.append(i)
                c_idx.append(col)
                v_val.append(w / norm)
    return sp.coo_matrix((v_val, (r_idx, c_idx)), shape=(n_rows, n_fine_nodes), dtype=np.float32).tocsr()


def _compute_user_profiles(
    x_visit: sp.csr_matrix,
    x_end: sp.csr_matrix,
    x_route: sp.csr_matrix,
    labels: np.ndarray,
    n_users: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute L2-normalized user cell profiles [n_nodes, n_users] and unseen binary mask."""
    n_nodes = x_visit.shape[1]
    one_hot = sp.coo_matrix(
        (np.ones(len(labels), dtype=np.float32), (np.arange(len(labels)), labels)),
        shape=(len(labels), n_users),
    ).tocsr()

    def _norm_cols(mat_dense: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat_dense, axis=0, keepdims=True)
        return np.divide(mat_dense, np.maximum(norms, 1e-8)).astype(np.float32)

    raw_v = (x_visit.T @ one_hot).toarray()
    raw_e = (x_end.T @ one_hot).toarray()
    raw_r = (x_route.T @ one_hot).toarray()
    unseen_mask = (raw_v <= 1e-12).astype(np.float32)  # [n_nodes, n_users]: 1 iff user never visited cell
    return _norm_cols(raw_v), _norm_cols(raw_e), _norm_cols(raw_r), unseen_mask


def build_training_graph_and_features(
    train_records: Sequence[TrajectoryRecord],
    n_users: int,
    graph_mode: str = "full",  # 'full' | 'identity' | 'rewired' | 'geo' | 'flow'
    ring2_max_base_cells: int = 6000,
    rewire_seed: int = 202611,
    enable_fine_gcn: bool = False,
) -> GraphArtifacts:
    """Fit all vocabularies, H3/flow operators, IDF weights, and 5-fold cross-fitted profiles on TRAIN ONLY."""
    if not train_records:
        raise ValueError("Empty train_records")
    if any(r.split != "train" for r in train_records):
        raise ValueError("LEAKAGE GUARD VIOLATION: Non-train record passed to graph builder!")
    if graph_mode not in ("full", "identity", "rewired", "geo", "flow"):
        raise ValueError(f"Unknown graph_mode: {graph_mode}")

    n_train = len(train_records)
    has_route = any(r.route is not None for r in train_records)
    has_fine = any(r.visits_fine is not None for r in train_records)
    has_rich = any(r.pois is not None for r in train_records)

    # 1. Gather training H3 cells and expand 1-ring + 2-ring H3 lattice
    seen_cells = sorted(
        {
            c
            for r in train_records
            for seq in ([r.visits] + ([r.route] if r.route is not None else []))
            for c in seq
            if c != "UNK_CELL" and h3.is_valid_cell(c)
        }
    )
    use_ring2 = len(seen_cells) <= ring2_max_base_cells
    all_cells_set = set(seen_cells)
    for c in seen_cells:
        all_cells_set.update(h3.grid_disk(c, 2 if use_ring2 else 1))

    sorted_cells = sorted(all_cells_set)
    vocab = {c: i + N_SPECIAL for i, c in enumerate(sorted_cells)}
    itos = ["[PAD]", "[CLS]", "[MASK]", "[UNK]"] + sorted_cells
    n_nodes = len(itos)
    seen_set = set(seen_cells)
    is_seen = np.array([False] * N_SPECIAL + [c in seen_set for c in sorted_cells], dtype=bool)

    # 2. Compute training DF, IDF, and cell user-entropy strictly on `train`
    df_visit = np.zeros(n_nodes, dtype=np.float32)
    df_route = np.zeros(n_nodes, dtype=np.float32)
    cell_user_counts: Dict[int, Dict[int, int]] = collections.defaultdict(lambda: collections.defaultdict(int))

    for rec in train_records:
        v_unique = {vocab[c] for c in rec.visits if c in vocab}
        for idx in v_unique:
            df_visit[idx] += 1.0
            cell_user_counts[idx][rec.label] += 1
        if rec.route is not None:
            r_unique = {vocab[c] for c in rec.route if c in vocab}
            for idx in r_unique:
                df_route[idx] += 1.0

    # Smooth sklearn-compatible IDF; unseen ring cells get df=0 -> log((1+N)/1)+1
    idf_visit = (np.log((1.0 + n_train) / (1.0 + df_visit)) + 1.0).astype(np.float32)
    idf_route = (np.log((1.0 + n_train) / (1.0 + df_route)) + 1.0).astype(np.float32)
    idf_visit[:N_SPECIAL] = 0.0
    idf_route[:N_SPECIAL] = 0.0

    user_entropy = np.ones(n_nodes, dtype=np.float32)
    denom_ent = math.log(max(2, n_users))
    for idx, u_dict in cell_user_counts.items():
        tot = sum(u_dict.values())
        if tot > 0:
            ent = -sum((cnt / tot) * math.log(cnt / tot) for cnt in u_dict.values())
            user_entropy[idx] = float(ent / denom_ent)

    # 3. Build typed raw edge sets over V
    edges_r1: Dict[Tuple[int, int], float] = {}
    edges_r2: Dict[Tuple[int, int], float] = {}
    parent1_groups: Dict[str, List[int]] = collections.defaultdict(list)
    parent2_groups: Dict[str, List[int]] = collections.defaultdict(list)

    for c in sorted_cells:
        u = vocab[c]
        disk1 = set(h3.grid_disk(c, 1))
        for nb in disk1:
            if nb != c and nb in vocab:
                v = vocab[nb]
                if u < v:
                    edges_r1[(u, v)] = 1.0
        if use_ring2:
            for nb2 in h3.grid_disk(c, 2):
                if nb2 not in disk1 and nb2 in vocab:
                    v = vocab[nb2]
                    if u < v:
                        edges_r2[(u, v)] = 1.0
        res = h3.get_resolution(c)
        if res >= 2:
            parent1_groups[h3.cell_to_parent(c, res - 1)].append(u)
            parent2_groups[h3.cell_to_parent(c, res - 2)].append(u)

    edges_hier: Dict[Tuple[int, int], float] = collections.defaultdict(float)
    for grp in parent1_groups.values():
        if 1 < len(grp) <= 32:
            w = 1.0 / (len(grp) - 1)
            for i_a in range(len(grp)):
                for i_b in range(i_a + 1, len(grp)):
                    a, b = grp[i_a], grp[i_b]
                    edges_hier[(a, b) if a < b else (b, a)] += w
    for grp in parent2_groups.values():
        if 1 < len(grp) <= 36:
            w = 0.35 / (len(grp) - 1)
            for i_a in range(len(grp)):
                for i_b in range(i_a + 1, len(grp)):
                    a, b = grp[i_a], grp[i_b]
                    edges_hier[(a, b) if a < b else (b, a)] += w

    # Visit & route empirical flow edges (from train ONLY)
    visit_trans_counts: Dict[Tuple[int, int], int] = collections.Counter()
    route_trans_counts: Dict[Tuple[int, int], int] = collections.Counter()
    for rec in train_records:
        v_ids = [vocab[c] for c in rec.visits if c in vocab]
        for a, b in zip(v_ids, v_ids[1:]):
            if a != b:
                visit_trans_counts[(a, b) if a < b else (b, a)] += 1
        for a, b in zip(v_ids, v_ids[2:]):
            if a != b:
                visit_trans_counts[(a, b) if a < b else (b, a)] += 1
        if rec.route is not None:
            r_ids = [vocab[c] for c in rec.route if c in vocab]
            for a, b in zip(r_ids, r_ids[1:]):
                if a != b:
                    route_trans_counts[(a, b) if a < b else (b, a)] += 1

    mean_idf = float(np.mean(idf_visit[is_seen])) if is_seen.any() else 1.0
    edges_visit = {
        (a, b): math.log1p(cnt) * float(idf_visit[a] * idf_visit[b]) / (mean_idf * mean_idf)
        for (a, b), cnt in visit_trans_counts.items()
    }
    edges_route = {(a, b): math.log1p(cnt) for (a, b), cnt in route_trans_counts.items()}

    raw_edge_map: Dict[str, Dict[Tuple[int, int], float]] = {
        "h3_ring1": edges_r1,
        "h3_ring2": edges_r2,
        "h3_hier": dict(edges_hier),
        "visit_flow": edges_visit,
    }
    if has_route:
        raw_edge_map["route_flow"] = edges_route

    rewire_stats: Dict[str, object] = {}
    active_ops: Dict[str, sp.csr_matrix] = {}

    for idx_rel, (r_name, r_edges) in enumerate(raw_edge_map.items()):
        is_geo_rel = r_name in ("h3_ring1", "h3_ring2", "h3_hier")
        if graph_mode == "identity":
            active_ops[r_name] = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        elif graph_mode == "geo" and not is_geo_rel:
            active_ops[r_name] = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        elif graph_mode == "flow" and is_geo_rel:
            active_ops[r_name] = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        elif graph_mode == "rewired":
            rw_edges, rw_info = rewire_edges(r_edges, seed=rewire_seed + 101 * idx_rel)
            rewire_stats[r_name] = rw_info
            active_ops[r_name] = sym_normalize_offdiag(rw_edges, n_nodes)
        else:
            active_ops[r_name] = sym_normalize_offdiag(r_edges, n_nodes)

    deg_r1 = np.zeros(n_nodes, dtype=np.float32)
    for a, b in edges_r1:
        deg_r1[a] += 1.0
        deg_r1[b] += 1.0

    node_meta = np.stack(
        [
            np.log1p(df_visit) / math.log1p(n_train),
            np.log1p(df_route) / math.log1p(n_train),
            user_entropy,
            deg_r1 / 6.0,
            is_seen.astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    node_meta[:N_SPECIAL] = 0.0

    # 4. Optional fine H3 resolution-9 vocabulary, parent bridge & multi-relational fine operators
    fine_vocab: Optional[Dict[str, int]] = None
    fine_to_parent: Optional[np.ndarray] = None
    idf_fine: Optional[np.ndarray] = None
    is_seen_fine: Optional[np.ndarray] = None
    fine_node_meta: Optional[np.ndarray] = None
    fine_operators: Optional[Dict[str, sp.csr_matrix]] = None
    if has_fine:
        seen_fine = sorted({c for r in train_records for c in (r.visits_fine or []) if h3.is_valid_cell(c)})
        seen_fine_set = set(seen_fine)
        fine_set = set(seen_fine)
        for c in seen_fine:
            fine_set.update(h3.grid_disk(c, 1))
        sorted_fine = sorted(fine_set)
        fine_vocab = {c: i + N_SPECIAL for i, c in enumerate(sorted_fine)}
        n_fine = len(sorted_fine) + N_SPECIAL
        fine_to_parent = np.zeros(n_fine, dtype=np.int64)
        df_f = np.zeros(n_fine, dtype=np.float32)
        f_user_counts: Dict[int, Dict[int, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
        for c in sorted_fine:
            f_id = fine_vocab[c]
            p8 = h3.cell_to_parent(c, 8)
            fine_to_parent[f_id] = vocab.get(p8, UNK)
        for rec in train_records:
            for f_id in {fine_vocab[c] for c in (rec.visits_fine or []) if c in fine_vocab}:
                df_f[f_id] += 1.0
                f_user_counts[f_id][rec.label] += 1
        idf_fine = (np.log((1.0 + n_train) / (1.0 + df_f)) + 1.0).astype(np.float32)
        idf_fine[:N_SPECIAL] = 0.0

        if enable_fine_gcn:
            is_seen_fine = np.array([False] * N_SPECIAL + [c in seen_fine_set for c in sorted_fine], dtype=bool)
            f_ent = np.ones(n_fine, dtype=np.float32)
            for idx_f, ud in f_user_counts.items():
                tot_f = sum(ud.values())
                if tot_f > 0:
                    ent_f = -sum((cnt / tot_f) * math.log(cnt / tot_f) for cnt in ud.values())
                    f_ent[idx_f] = float(ent_f / denom_ent)

            f_edges_r1: Dict[Tuple[int, int], float] = {}
            f_parent_groups: Dict[str, List[int]] = collections.defaultdict(list)
            for c in sorted_fine:
                u_f = fine_vocab[c]
                for nb in h3.grid_disk(c, 1):
                    if nb != c and nb in fine_vocab:
                        v_f = fine_vocab[nb]
                        if u_f < v_f:
                            f_edges_r1[(u_f, v_f)] = 1.0
                f_parent_groups[h3.cell_to_parent(c, 8)].append(u_f)

            f_edges_hier: Dict[Tuple[int, int], float] = collections.defaultdict(float)
            for grp in f_parent_groups.values():
                if 1 < len(grp) <= 24:
                    w_h = 1.0 / (len(grp) - 1)
                    for i_a in range(len(grp)):
                        for i_b in range(i_a + 1, len(grp)):
                            a_f, b_f = grp[i_a], grp[i_b]
                            f_edges_hier[(a_f, b_f) if a_f < b_f else (b_f, a_f)] += w_h

            f_flow_counts: Dict[Tuple[int, int], int] = collections.Counter()
            for rec in train_records:
                f_ids = [fine_vocab[c] for c in (rec.visits_fine or []) if c in fine_vocab]
                for a_f, b_f in zip(f_ids, f_ids[1:]):
                    if a_f != b_f:
                        f_flow_counts[(a_f, b_f) if a_f < b_f else (b_f, a_f)] += 1
            mean_idf_f = float(np.mean(idf_fine[is_seen_fine])) if is_seen_fine.any() else 1.0
            f_edges_flow = {
                (a_f, b_f): math.log1p(cnt) * float(idf_fine[a_f] * idf_fine[b_f]) / (mean_idf_f * mean_idf_f)
                for (a_f, b_f), cnt in f_flow_counts.items()
            }

            f_raw_map = {
                "fine_ring1": f_edges_r1,
                "fine_hier": dict(f_edges_hier),
                "fine_flow": f_edges_flow,
            }
            fine_operators = {}
            for idx_fr, (fr_name, fr_edges) in enumerate(f_raw_map.items()):
                is_geo_f = fr_name in ("fine_ring1", "fine_hier")
                if graph_mode == "identity":
                    fine_operators[fr_name] = sp.csr_matrix((n_fine, n_fine), dtype=np.float32)
                elif graph_mode == "geo" and not is_geo_f:
                    fine_operators[fr_name] = sp.csr_matrix((n_fine, n_fine), dtype=np.float32)
                elif graph_mode == "flow" and is_geo_f:
                    fine_operators[fr_name] = sp.csr_matrix((n_fine, n_fine), dtype=np.float32)
                elif graph_mode == "rewired":
                    rw_f, _ = rewire_edges(fr_edges, seed=rewire_seed + 709 + 131 * idx_fr)
                    fine_operators[fr_name] = sym_normalize_offdiag(rw_f, n_fine)
                else:
                    fine_operators[fr_name] = sym_normalize_offdiag(fr_edges, n_fine)

            f_deg_r1 = np.zeros(n_fine, dtype=np.float32)
            for a_f, b_f in f_edges_r1:
                f_deg_r1[a_f] += 1.0
                f_deg_r1[b_f] += 1.0
            fine_node_meta = np.stack(
                [
                    np.log1p(df_f) / math.log1p(n_train),
                    np.zeros_like(df_f),
                    f_ent,
                    f_deg_r1 / 6.0,
                    is_seen_fine.astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            fine_node_meta[:N_SPECIAL] = 0.0

    # 5. Fit multi-scale lexical/transition vocabulary & IDF strictly on `train`
    sample_blocks = extract_lexical_tokens_by_block(train_records[0], use_hier_lex=False)
    n_lex_blocks = len(sample_blocks)
    lex_df: Dict[str, int] = collections.Counter()
    lex_bmap: Dict[str, int] = {}
    for rec in train_records:
        blocks = extract_lexical_tokens_by_block(rec, use_hier_lex=False)
        for b_idx, b_tokens in enumerate(blocks):
            for tok in set(b_tokens):
                lex_df[tok] += 1
                lex_bmap[tok] = b_idx

    if n_users >= 2000 and len(lex_df) > 48000:
        # At fleet scale (U >= 2,000, e.g., 9,489 T-Drive taxis), prune singleton transition n-grams
        # while keeping all seen unigram/anchor tokens and top recurring transition n-grams strictly on train.
        must_keep = {t for t, df_c in lex_df.items() if df_c >= 2 and t.startswith(("vu:", "vf0:", "vl0:", "ru:"))}
        ranked_rest = sorted(
            (t for t, df_c in lex_df.items() if df_c >= 2 and t not in must_keep),
            key=lambda t: (-lex_df[t], t),
        )
        budget = max(0, 48000 - len(must_keep))
        kept_set = must_keep | set(ranked_rest[:budget])
        sorted_lex = sorted(kept_set)
    else:
        sorted_lex = sorted(lex_df.keys())
    lex_vocab = {t: i for i, t in enumerate(sorted_lex)}
    lex_df_arr = np.array([lex_df[t] for t in sorted_lex], dtype=np.float32)
    lex_idf = (np.log((1.0 + n_train) / (1.0 + lex_df_arr)) + 1.0).astype(np.float32)
    lex_block_ids = np.array([lex_bmap[t] for t in sorted_lex], dtype=np.int64)

    # 6. Rich context POI & Category train vocabularies
    poi_vocab: Optional[Dict[str, int]] = None
    cat_vocab: Optional[Dict[str, int]] = None
    if has_rich:
        seen_pois = sorted({p for r in train_records for p in (r.pois or [])})
        seen_cats = sorted({c for r in train_records for c in (r.categories or [])})
        poi_vocab = {p: i + 2 for i, p in enumerate(seen_pois)}  # 0=PAD, 1=UNK
        cat_vocab = {c: i + 2 for i, c in enumerate(seen_cats)}

    # 7. Build 5-fold stratified cross-fitted user profiles on `train` + full `train` profiles
    xv_tr, xe_tr, xr_tr, _ = encode_grounded_cell_vectors(
        train_records, vocab, n_nodes, idf_visit, idf_route
    )
    y_tr = np.array([r.label for r in train_records], dtype=np.int64)
    pv_full, pe_full, pr_full, unseen_full = _compute_user_profiles(
        xv_tr, xe_tr, xr_tr, y_tr, n_users
    )

    # 5-fold stratified split within `train` (sorted chronologically per user so later folds mimic temporal drift!)
    n_folds = 5
    fold_ids = np.zeros(n_train, dtype=np.int64)
    by_u: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, r in enumerate(train_records):
        by_u[r.label].append(idx)
    for u, idxs in by_u.items():
        for pos, row_i in enumerate(idxs):
            fold_ids[row_i] = (pos * n_folds) // max(1, len(idxs))
            if fold_ids[row_i] >= n_folds:
                fold_ids[row_i] = n_folds - 1

    fold_profiles = []
    if n_nodes * n_users <= 25_000_000:
        for f in range(n_folds):
            keep = fold_ids != f
            if not np.any(keep):
                keep = np.ones(n_train, dtype=bool)
            pvf, pef, prf, unsf = _compute_user_profiles(
                xv_tr[keep], xe_tr[keep], xr_tr[keep], y_tr[keep], n_users
            )
            fold_profiles.append((pvf, pef, prf, unsf))

    oof_data = {
        "fold_ids": fold_ids,
        "fold_profiles": fold_profiles,
        "full_profiles": (pv_full, pe_full, pr_full, unseen_full),
    }

    stats = {
        "graph_mode": graph_mode,
        "seen_cells": int(is_seen.sum()),
        "total_nodes": int(n_nodes),
        "ring_unseen_cells": int(n_nodes - N_SPECIAL - is_seen.sum()),
        "use_ring2": bool(use_ring2),
        "operator_nnz": {k: int(v.nnz) for k, v in active_ops.items()},
        "lexical_features": len(lex_vocab),
        "lexical_blocks": n_lex_blocks,
        "rewire": rewire_stats,
    }

    return GraphArtifacts(
        vocab=vocab,
        itos=itos,
        n_nodes=n_nodes,
        is_seen=is_seen,
        idf_visit=idf_visit,
        idf_route=idf_route,
        node_meta=node_meta,
        operators=active_ops,
        fine_vocab=fine_vocab,
        fine_to_parent=fine_to_parent,
        idf_fine=idf_fine,
        lex_vocab=lex_vocab,
        lex_idf=lex_idf,
        lex_block_ids=lex_block_ids,
        n_lex_blocks=n_lex_blocks,
        poi_vocab=poi_vocab,
        cat_vocab=cat_vocab,
        oof_profiles=oof_data,
        stats=stats,
        is_seen_fine=is_seen_fine,
        fine_node_meta=fine_node_meta,
        fine_operators=fine_operators,
    )
