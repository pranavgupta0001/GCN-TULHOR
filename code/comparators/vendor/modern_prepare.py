"""Standalone visit-attribute loader and LLM batch/metric helpers for context-enriched baselines."""
from __future__ import annotations

import ast
import csv
import hashlib
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tulbench_paths import get_stbert_dataset_root  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_modern(city: str, source: Path | None = None, split: Path | None = None):
    stbert_root = get_stbert_dataset_root()
    source = source or (
        stbert_root / f"ST-BERT {city[:3].upper()}/hex8/{city[:3]}_hex8_train+test_108_users.csv"
    )
    assert split is not None, "Explicit split TSV path is required"
    with source.open(encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    with split.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == len(raw) and len({r["source_row"] for r in rows}) == len(raw)
    vocab: dict[str, dict[str, int]] = {"poi": {}, "category": {}}
    users = sorted({r["user"] for r in rows if r["split"] == "train"})
    labels = {u: i for i, u in enumerate(users)}
    dates: dict[tuple[str, str], list] = {}
    for row in rows:
        orig = raw[int(row["source_row"])]
        assert row["row_id"] == f"{city}_{row['source_row']}" and orig["user"] == row["user"]
        dt = datetime.strptime(ast.literal_eval(orig["time_full"])[0], "%a %b %d %H:%M:%S %z %Y").date()
        dates.setdefault((row["user"], row["split"]), []).append(dt)
        row["date"] = dt.isoformat()
        for field in vocab:
            raw_values = orig[field].split()[: len(row["sequence"].split())]
            assert len(raw_values) == len(row["sequence"].split())
            row[field] = raw_values
            if row["split"] == "train":
                for val in raw_values:
                    if val not in vocab[field]:
                        vocab[field][val] = 2 + len(vocab[field])
        times = [tuple(map(int, t.split(":"))) for t in orig["time"].split()[: len(row["sequence"].split())]]
        row["clock"] = [3600 * h + 60 * m + s for h, m, s in times]
        assert len(row["clock"]) == len(row["poi"])
    for r in rows:
        r["tokens"] = list(zip(*[[vocab[k].get(x, 1) for x in r[k]] for k in vocab], r["clock"]))
        r["label"] = labels[r["user"]]
    return rows, users, [len(v) + 1 for v in vocab.values()], {"source_sha256": digest(source), "split_sha256": digest(split)}


def batches(rows: list[dict], device: torch.device):
    ids_list = []
    gaps_list = []
    labels = []
    for r in rows:
        poi, _, seconds = zip(*r["tokens"])
        gaps = [0.0] + [math.log1p(((b - a) % 86400) / 60.0) for a, b in zip(seconds, seconds[1:])]
        ids_list.append(torch.tensor(poi, dtype=torch.long))
        gaps_list.append(torch.tensor(gaps, dtype=torch.float32))
        labels.append(r["label"])
    return (
        pad_sequence(ids_list, batch_first=True, padding_value=0).to(device),
        pad_sequence(gaps_list, batch_first=True, padding_value=0.0).to(device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def compute_llm_metrics(logits: torch.Tensor, labels: torch.Tensor, n_users: int) -> dict[str, float]:
    ranks = torch.argsort(logits, dim=1, descending=True, stable=True)[:, :5].cpu().numpy()
    y = labels.cpu().numpy()
    p1 = ranks[:, 0]
    return {
        "macro_f1": float(f1_score(y, p1, labels=np.arange(n_users), average="macro", zero_division=0)),
        "acc1": float((p1 == y).mean()),
        "acc5": float((ranks == y[:, None]).any(axis=1).mean()),
    }
