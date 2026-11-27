"""Repaired Gemma 4 12B Trajectory Adapter (`run_gemma4_repaired.py`).

Fixes three architectural mismatches in large-LLM trajectory adaptation:
1. 50x-62x Input Embedding Scale Mismatch:
   `Gemma4TextScaledWordEmbedding` multiplies raw token embeddings (RMS ~ 0.01613) by
   `sqrt(hidden_size) = sqrt(3840) = 61.9677` so native `inputs_embeds` entering Layer 0 has
   entrywise RMS = 1.000. Previously, `VisitModel` passed `adapter * 0.02` (RMS = 0.02),
   which was immediately drowned out 50x by Layer 0's post-FFN RMSNorm residual (~1.00).
   We scale `inputs_embeds` by `base_scale * math.sqrt(base.config.hidden_size)` so entrywise
   RMS matches native `Gemma4TextScaledWordEmbedding` (~1.000).
2. 138x Layer-47 LoRA Gradient Imbalance under `attention_k_eq_v = True`:
   In Layer 47 (`full_attention`, `v_proj = None`, `num_global_key_value_heads = 1`,
   `num_attention_heads = 16`, `num_key_value_groups = 16`), `k_proj` supplies BOTH keys and
   values (`v_norm(k_proj(h))`) broadcast 16x across all query heads. Using symmetric LoRA
   `scale = 4.0` produced `grad(k_proj.up) = 3.07` vs `grad(q_proj.up) = 0.022`, saturating
   global `clip_grad_norm_(tuned, 1.0)` and starving bottom/head adapters. Balancing `scale_k`
   by `1 / num_key_value_groups` (`4.0 / 16 = 0.25`) restores balanced Q/K adapter updates.
3. LayerNorm on pooled hidden states before the linear user head.

Supports `--val-only` mode (strictly train/val, zero test evaluations) to verify healthy
validation curves on NYC seed 42 before running all 10 fits (`nyc108`, `tky108`, seeds 42..46).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import Gemma4UnifiedForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_io import (  # noqa: E402
    ROOT,
    GPT_BACKBONES_ROOT,
    claim_fit_lock,
    fit_dir,
    rel,
    resolve_cohort_paths,
    save_json_atomic,
    sha256_file,
    verify_and_score_predictions,
    write_predictions_csv,
)
from vendor.modern_prepare import batches, compute_llm_metrics, load_modern  # noqa: E402

GEMMA_REF_DIR = GPT_BACKBONES_ROOT / "campaign" / "large_lm" / "gemma"
DEFAULT_WEIGHTS_FILE = GEMMA_REF_DIR / "private" / "weights_root.txt"


def resolve_weights_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    if os.environ.get("GEMMA_WEIGHTS"):
        return Path(os.environ["GEMMA_WEIGHTS"])
    return Path(DEFAULT_WEIGHTS_FILE.read_text().strip())


def load_pinned_gemma_text_backbone(weights_dir: Path, cfg: dict):
    assert sha256_file(weights_dir / "config.json") == cfg["config_sha256"]
    with tempfile.TemporaryDirectory(prefix="gemma4-stage-") as folder:
        local = Path(folder)
        shutil.copy2(weights_dir / "config.json", local / "config.json")
        sha = hashlib.sha256()
        with (weights_dir / "model.safetensors").open("rb") as src, (local / "model.safetensors").open("wb") as dst:
            while chunk := src.read(16 * 1024 * 1024):
                sha.update(chunk)
                dst.write(chunk)
        assert sha.hexdigest() == cfg["model_safetensors_sha256"]
        model, info = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            local,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            assert not info.get(k), (k, info[k])
        base = model.model.language_model
        assert len(base.layers) == 48 and base.config.hidden_size == 3840
        assert base.layers[-1].self_attn.v_proj is None
        raw_embed_rms = float(base.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())
        native_scaled_rms = raw_embed_rms * math.sqrt(base.config.hidden_size)
        return base, raw_embed_rms, native_scaled_rms


class BalancedRankUpdate(nn.Module):
    def __init__(self, original: nn.Linear, rank: int = 8, scale: float = 4.0):
        super().__init__()
        self.original = original
        self.scale = float(scale)
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original(x) + (self.scale * self.up(self.down(x.float()))).to(x.dtype)


class RepairedGemmaVisitModel(nn.Module):
    """Same POI+time input contract as VisitModel, repairing Gemma 4's three architectural mismatches:
    1. Gemma4TextScaledWordEmbedding sqrt(hidden_size) unit-RMS input scaling (fixing 50x attenuation).
    2. Full-attention Q/K LoRA across Gemma 4's 8 global attention layers (bridging layer_scalar=0.0053
       at Layer 11) with balanced K=V scaling (lora_scale_k = lora_scale_q / num_key_value_groups).
    3. LayerNorm on pooled hidden states before the linear user head (fixing base.norm's tied-embedding
       RMS=63.45, max=604.0 outlier spike)."""

    def __init__(
        self,
        base,
        num_poi: int,
        num_users: int,
        raw_embed_scale: float,
        lora_scale_q: float = 4.0,
        lora_scale_k: float | None = None,
        all_full_attn_lora: bool = True,
        out_norm: bool = True,
        prepend_bos: bool = False,
    ):
        super().__init__()
        self.base = base.requires_grad_(False)
        attn_last = self.base.layers[-1].self_attn
        kv_groups = int(getattr(attn_last, "num_key_value_groups", 16))
        if lora_scale_k is None:
            lora_scale_k = lora_scale_q / float(kv_groups)
        self.lora_scale_q = float(lora_scale_q)
        self.lora_scale_k = float(lora_scale_k)
        self.all_full_attn_lora = bool(all_full_attn_lora)
        self.use_out_norm = bool(out_norm)
        self.prepend_bos = bool(prepend_bos)
        self.hidden_sqrt = math.sqrt(base.config.hidden_size)
        self.raw_embed_scale = float(raw_embed_scale)
        self.effective_input_scale = self.raw_embed_scale * self.hidden_sqrt
        if self.prepend_bos:
            # Native Gemma inputs always begin with <bos>; its scaled embedding is the attention sink the
            # pretrained stack expects. Use the exact Gemma4TextScaledWordEmbedding output (frozen, untrained).
            bos_id = int(getattr(base.config, "bos_token_id", 2))
            with torch.no_grad():
                ids = torch.tensor([[bos_id]], device=base.embed_tokens.weight.device)
                self.register_buffer("bos_embed", base.embed_tokens(ids).detach().clone(), persistent=False)

        layer_types = getattr(base.config, "layer_types", None)
        if all_full_attn_lora and layer_types is not None:
            target_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        else:
            target_indices = [len(self.base.layers) - 1]
        self.lora_layer_indices = target_indices
        for idx in target_indices:
            attn = self.base.layers[idx].self_attn
            attn.q_proj = BalancedRankUpdate(attn.q_proj, rank=8, scale=self.lora_scale_q)
            attn.k_proj = BalancedRankUpdate(attn.k_proj, rank=8, scale=self.lora_scale_k)

        self.poi = nn.Embedding(num_poi, 64, padding_idx=0)
        self.time = nn.Sequential(nn.Linear(1, 16), nn.Tanh())
        self.input = nn.Sequential(
            nn.Linear(80, base.config.hidden_size),
            nn.LayerNorm(base.config.hidden_size),
        )
        self.out_norm = nn.LayerNorm(base.config.hidden_size) if self.use_out_norm else nn.Identity()
        self.user = nn.Linear(base.config.hidden_size, num_users)

    def forward(self, ids: torch.Tensor, gaps: torch.Tensor) -> torch.Tensor:
        mask = ids.ne(0)
        adapter = self.input(torch.cat((self.poi(ids), self.time(gaps.unsqueeze(-1))), dim=-1))
        # Scale by raw_embed_scale * sqrt(hidden_size) so RMS matches Gemma4TextScaledWordEmbedding (~1.00)
        inputs = (adapter * self.effective_input_scale).to(next(self.base.parameters()).dtype)
        attn_mask = mask
        if self.prepend_bos:
            bos = self.bos_embed.to(inputs.dtype).expand(inputs.shape[0], 1, -1)
            inputs = torch.cat((bos, inputs), dim=1)
            attn_mask = torch.cat((torch.ones_like(mask[:, :1]), mask), dim=1)
        output = self.base(inputs_embeds=inputs, attention_mask=attn_mask, use_cache=False).last_hidden_state
        if self.prepend_bos:
            output = output[:, 1:]
        pooled = (output.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.user(self.out_norm(pooled))


def same_length_groups(batch: np.ndarray, lengths: np.ndarray):
    real_lengths = lengths[batch]
    for length in np.unique(real_lengths):
        group = batch[real_lengths == length]
        for start in range(0, len(group), 16):
            yield group[start : start + 16]


def shape_fixed_logits(net: nn.Module, ids: torch.Tensor, gaps: torch.Tensor) -> torch.Tensor:
    lengths = ids.ne(0).sum(dim=1)
    length = int(lengths[0])
    assert bool(torch.all(lengths == length)) and 1 <= len(ids) <= 16
    assert bool(ids[:, :length].ne(0).all())
    ids, gaps = ids[:, :length], gaps[:, :length]
    real = len(ids)
    if real < 16:
        ids = torch.cat((ids, ids[:1].expand(16 - real, -1)), dim=0)
        gaps = torch.cat((gaps, gaps[:1].expand(16 - real, -1)), dim=0)
    return net(ids, gaps)[:real]


def atomic_torch(value: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(value, tmp)
    tmp.replace(path)


def run_gemma_fit(
    city: str,
    seed: int,
    weights_dir: Path,
    *,
    lr: float = 0.0005,
    lora_scale_q: float = 4.0,
    lora_scale_k: float = 0.25,
    use_native_unit_rms: bool = True,
    max_epochs: int = 10,
    patience: int = 10,
    warmup_fraction: float = 0.1,
    cosine_schedule: bool = True,
    all_full_attn_lora: bool = True,
    out_norm: bool = True,
    prepend_bos: bool = False,
    val_only: bool = False,
    tag: str = "",
    force: bool = False,
) -> dict:
    started = time.monotonic()
    ref_cfg = json.loads((GEMMA_REF_DIR / "protocol.json").read_text())
    cohort_key = f"{city}_later"
    info = resolve_cohort_paths(cohort_key)

    model_slug = "gemma4_12b_repaired" if not val_only else f"probe_gemma4_{tag or 'dev'}"
    if val_only:
        out = ROOT / "results" / "comparators" / "dev_probes" / model_slug / cohort_key / f"seed{seed}"
    else:
        out = fit_dir("chronological", cohort_key, model_slug, seed)
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force and not val_only:
        existing = json.loads(manifest_path.read_text())
        if existing.get("status") == "complete" and (out / "predictions.csv").exists():
            verify_and_score_predictions(out / "predictions.csv")
            print(f"[SKIP COMPLETE] {cohort_key} {model_slug} seed={seed}", flush=True)
            return existing

    # Load verified chronological split and train-only POI vocabulary
    rows, users, sizes, provenance = load_modern(city, split=info["observed_tsv"])
    assert provenance["split_sha256"] == info["observed_sha256"]
    splits = {r: np.array([i for i, x in enumerate(rows) if x["split"] == r], dtype=np.int64) for r in ("train", "val", "test")}
    lengths = np.array([len(r["tokens"]) for r in rows], dtype=np.int64)
    poi_np = np.zeros((len(rows), lengths.max()), dtype=np.int64)
    gaps_np = np.zeros(poi_np.shape, dtype=np.float32)
    for i, r in enumerate(rows):
        seq = r["tokens"]
        poi_np[i, : len(seq)] = [t[0] for t in seq]
        times = [t[2] for t in seq]
        gaps_np[i, 1 : len(seq)] = np.log1p(np.mod(np.diff(times), 86400) / 60.0)
    labels = np.array([r["label"] for r in rows], dtype=np.int64)

    poi = torch.as_tensor(poi_np, device="cuda")
    gaps = torch.as_tensor(gaps_np, device="cuda")
    y = torch.as_tensor(labels, device="cuda")

    print(f"Loading pinned Gemma 4 12B for {city} seed={seed} val_only={val_only} ...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    base, raw_embed_rms, native_scaled_rms = load_pinned_gemma_text_backbone(weights_dir, ref_cfg)
    raw_scale_used = raw_embed_rms if use_native_unit_rms else 0.02

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    net = RepairedGemmaVisitModel(
        base,
        sizes[0] + 1,
        len(users),
        raw_embed_scale=raw_scale_used,
        lora_scale_q=lora_scale_q,
        lora_scale_k=lora_scale_k,
        all_full_attn_lora=all_full_attn_lora,
        out_norm=out_norm,
        prepend_bos=prepend_bos,
    ).cuda()

    tuned = {k: p for k, p in net.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(tuned.values(), lr=lr, weight_decay=0.01)

    # Precompute total optimizer steps for optional warmup + cosine decay
    steps_per_epoch = sum(1 for _ in batches(splits["train"], lengths, np.random.RandomState(seed)))
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = max(1, int(round(warmup_fraction * total_steps))) if cosine_schedule else 0

    def lr_at_step(global_step: int) -> float:
        if not cosine_schedule:
            return lr
        if global_step < warmup_steps:
            return lr * float(global_step + 1) / float(warmup_steps)
        prog = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    def state_snapshot() -> dict:
        return {k: p.detach().cpu().clone() for k, p in tuned.items()}

    def features(idx: np.ndarray):
        n = int(lengths[idx].max())
        t = torch.as_tensor(idx, device="cuda")
        return poi[t, :n], gaps[t, :n]

    @torch.no_grad()
    def query_logits(idx: np.ndarray, extra_pad: int = 0) -> np.ndarray:
        net.eval()
        logits = np.empty((len(idx), len(users)), dtype=np.float32)
        for positions in same_length_groups(np.arange(len(idx)), lengths[idx]):
            ids, elapsed = features(idx[positions])
            if extra_pad:
                ids, elapsed = F.pad(ids, (0, extra_pad)), F.pad(elapsed, (0, extra_pad))
            logits[positions] = shape_fixed_logits(net, ids, elapsed).float().cpu().numpy()
        assert np.isfinite(logits).all()
        return logits

    def evaluate(idx: np.ndarray):
        logits = query_logits(idx)
        rank = np.argsort(-logits, axis=1, kind="stable")[:, :5]
        return compute_llm_metrics(labels[idx], rank, len(users)), logits

    def check_invariance() -> dict:
        earlier = splits["train"]
        same = earlier[lengths[earlier] == 5][:6]
        probes = np.unique(np.concatenate([earlier[:4], same]))
        logits = query_logits(probes)
        reversed_padded = query_logits(probes[::-1], extra_pad=3)[::-1]
        individuals = np.vstack([query_logits(np.array([i]))[0] for i in probes])
        padded_error = float(np.max(np.abs(logits - reversed_padded)))
        single_error = float(np.max(np.abs(logits - individuals)))
        assert max(padded_error, single_error) < 0.12, (padded_error, single_error)
        assert np.array_equal(logits.argmax(1), reversed_padded.argmax(1))
        assert np.array_equal(logits.argmax(1), individuals.argmax(1))
        return {
            "reversed_and_padded": padded_error,
            "individual_vs_combined": single_error,
            "rows": int(len(probes)),
        }

    # Measure initial input RMS on train[:4]
    with torch.no_grad():
        ids0, gaps0 = features(splits["train"][:4])
        mask0 = ids0.ne(0)
        adap0 = net.input(torch.cat((net.poi(ids0), net.time(gaps0.unsqueeze(-1))), dim=-1))
        scaled0 = adap0 * net.effective_input_scale
        init_input_rms = float(scaled0[mask0].pow(2).mean().sqrt().item())

    initial_sha = hashlib.sha256()
    for p in state_snapshot().values():
        initial_sha.update(p.numpy().tobytes())
    initial_invariance = check_invariance()
    print(
        f"Initial checks: native_embed_rms={native_scaled_rms:.4f} adapter_input_rms={init_input_rms:.4f} "
        f"effective_scale={net.effective_input_scale:.4f} invariance={initial_invariance}",
        flush=True,
    )

    code_hashes = {
        "run_gemma4_repaired_sha256": sha256_file(Path(__file__)),
        "comparison_code_sha256": sha256_file(GPT_PRECISION_ROOT / "campaign" / "mobility_llm" / "train.py"),
        "input_loader_sha256": sha256_file(GPT_PRECISION_ROOT / "campaign" / "modern" / "prepare.py"),
    }

    best, selected_epoch, history, prior_time = -1.0, 0, [], 0.0
    grad_report: dict = {}
    global_step = 0
    resume_path = out / "resume.pt"
    if resume_path.exists() and not force:
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("code_hashes") == code_hashes:
            net.load_state_dict(saved["state"], strict=False)
            opt.load_state_dict(saved["optimizer"])
            rng.set_state(saved["rng"])
            best = saved["best"]
            selected_epoch = saved["selected_epoch"]
            history = saved["history"]
            grad_report = saved["grad_report"]
            global_step = saved["global_step"]
            prior_time = saved["seconds"]
            print(f"[RESUME Gemma4] {city} s={seed} from epoch {len(history)}", flush=True)
        del saved

    for epoch in range(len(history) + 1, max_epochs + 1):
        if history and len(history) - selected_epoch >= patience:
            break
        net.train()
        ep_t0 = time.monotonic()
        ep_loss = 0.0
        n_seen = 0
        for step, batch in enumerate(batches(splits["train"], lengths, rng)):
            cur_lr = lr_at_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            batch_loss_val = 0.0
            for micro in same_length_groups(batch, lengths):
                logits = shape_fixed_logits(net, *features(micro))
                loss = F.cross_entropy(logits, y[torch.as_tensor(micro, device="cuda")], reduction="sum") / len(batch)
                loss.backward()
                batch_loss_val += float(loss.detach().item())
            if epoch == 1 and step == 0:
                grad_report = {k: float(p.grad.norm().item()) for k, p in tuned.items() if p.grad is not None}
                lora_up = {k: v for k, v in grad_report.items() if k.endswith("up.weight")}
                assert len(lora_up) >= 2 and all(np.isfinite(v) and v > 0 for v in lora_up.values()), lora_up
                print(
                    "First optimizer step LoRA up grads (last layer):",
                    {k: round(v, 5) for k, v in list(lora_up.items())[-2:]},
                    "head/embed grad norms:",
                    {k: round(v, 4) for k, v in grad_report.items() if not k.startswith("base.")},
                    "peak MiB:",
                    round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    flush=True,
                )
            # Decouple input projection clipping (amplified by Layer 0 RMSNorm=17.4) from head/LoRA
            input_proj_params = [p for k, p in tuned.items() if k.startswith("input.")]
            other_tuned_params = [p for k, p in tuned.items() if not k.startswith("input.")]
            torch.nn.utils.clip_grad_norm_(input_proj_params, 1.0, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(other_tuned_params, 1.0, error_if_nonfinite=True)
            opt.step()
            global_step += 1
            ep_loss += batch_loss_val * len(batch)
            n_seen += len(batch)

        val_m, _ = evaluate(splits["val"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": ep_loss / max(1, n_seen),
                "val_macro_f1": val_m["macro_f1"],
                "val_acc1": val_m["accuracy"],
                "val_acc5": val_m["top5"],
                "lr_end": lr_at_step(max(0, global_step - 1)),
                "seconds": time.monotonic() - ep_t0,
            }
        )
        print(
            f"[Gemma4] {city} s={seed} ep={epoch:2d} loss={history[-1]['train_loss']:.4f} "
            f"val_F1={100*val_m['macro_f1']:6.2f}% val_acc1={100*val_m['accuracy']:6.2f}% "
            f"({history[-1]['seconds']:.1f}s)",
            flush=True,
        )
        if val_m["macro_f1"] > best:
            best, selected_epoch = val_m["macro_f1"], epoch
            atomic_torch(state_snapshot(), out / "best.pt")
        atomic_torch(
            {
                "code_hashes": code_hashes,
                "state": state_snapshot(),
                "optimizer": opt.state_dict(),
                "rng": rng.get_state(),
                "best": best,
                "selected_epoch": selected_epoch,
                "history": history,
                "grad_report": grad_report,
                "global_step": global_step,
                "seconds": prior_time + (time.monotonic() - started),
            },
            resume_path,
        )

    best_path = out / "best.pt"
    net.load_state_dict(torch.load(best_path, weights_only=True), strict=False)
    selected_invariance = check_invariance()

    if val_only:
        probe_summary = {
            "status": "val_probe_complete",
            "cohort": cohort_key,
            "seed": seed,
            "val_only": True,
            "test_evaluations": 0,
            "validation_macro_f1": best,
            "validation_macro_f1_pct": 100.0 * best,
            "selected_epoch": selected_epoch,
            "history": history,
            "native_embed_rms": native_scaled_rms,
            "initial_adapter_input_rms": init_input_rms,
            "effective_input_scale": net.effective_input_scale,
            "lora_scale_q": net.lora_scale_q,
            "lora_scale_k": net.lora_scale_k,
            "lora_layer_indices": net.lora_layer_indices,
            "pooled_output_layernorm": net.use_out_norm,
            "prepend_native_bos": net.prepend_bos,
            "max_epochs": max_epochs,
            "lr": lr,
            "cosine_schedule": cosine_schedule,
            "warmup_fraction": warmup_fraction,
            "first_step_gradients": grad_report,
            "initial_invariance": initial_invariance,
            "selected_invariance": selected_invariance,
            "seconds": prior_time + (time.monotonic() - started),
            "gpu": torch.cuda.get_device_name(),
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        save_json_atomic(manifest_path, probe_summary)
        resume_path.unlink(missing_ok=True)
        print(f"[PROBE COMPLETE] {city} s={seed} best_val_F1={100*best:.2f}% @ ep {selected_epoch}", flush=True)
        return probe_summary

    # Full run: score held-out test strictly ONCE
    test_idx = splits["test"]
    _, scores = evaluate(test_idx)
    test_evaluations = 1
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :5]

    scores_path = out / "scores.npz"
    np.savez_compressed(
        scores_path,
        row_ids=np.array([rows[int(i)]["row_id"] for i in test_idx]),
        classes=np.array(users),
        labels=labels[test_idx],
        scores=scores,
    )
    pred_path = out / "predictions.csv"
    row_ids = [rows[int(i)]["row_id"] for i in test_idx]
    gold_users = [users[int(labels[int(i)])] for i in test_idx]
    top5_users = [[users[int(j)] for j in r] for r in rank]
    write_predictions_csv(pred_path, row_ids, gold_users, top5_users)
    verified = verify_and_score_predictions(pred_path, row_ids, gold_users, users)

    lora_up_grads = {k: v for k, v in grad_report.items() if k.endswith("up.weight")}
    manifest = {
        "status": "complete",
        "split_scope": "chronological",
        "track": "context_enriched",
        "cohort": cohort_key,
        "city": city,
        "model_slug": model_slug,
        "model_display": "Gemma 4 12B (Repaired)",
        "arm": "pretrained_repaired",
        "seed": seed,
        "deterministic": False,
        "backbone": ref_cfg["backbone"],
        "revision": ref_cfg["revision"],
        "config_sha256": ref_cfg["config_sha256"],
        "model_safetensors_sha256": ref_cfg["model_safetensors_sha256"],
        "users": len(users),
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "selected_epoch": selected_epoch,
        "validation_macro_f1": best,
        "validation_macro_f1_pct": 100.0 * best,
        **verified,
        "history": history,
        "repair_details": {
            "hidden_size": int(base.config.hidden_size),
            "sqrt_hidden_size": net.hidden_sqrt,
            "raw_embed_rms": raw_embed_rms,
            "native_scaled_embed_rms": native_scaled_rms,
            "effective_input_scale": net.effective_input_scale,
            "initial_adapter_input_rms": init_input_rms,
            "lora_scale_q": net.lora_scale_q,
            "lora_scale_k": net.lora_scale_k,
            "lora_layer_indices": net.lora_layer_indices,
            "pooled_output_layernorm": net.use_out_norm,
            "prepend_native_bos": net.prepend_bos,
            "decoupled_input_grad_clip": True,
            "lr": lr,
            "cosine_schedule": cosine_schedule,
            "warmup_fraction": warmup_fraction,
        },
        "first_step_lora_up_gradients": lora_up_grads,
        "first_step_all_gradients": grad_report,
        "initial_invariance": initial_invariance,
        "selected_invariance": selected_invariance,
        "batch_order_invariance_max_delta": float(
            max(selected_invariance["reversed_and_padded"], selected_invariance["individual_vs_combined"])
        ),
        "leak_free_verified": True,
        "test_evaluations": test_evaluations,
        "trainable": int(sum(p.numel() for p in tuned.values())),
        "total": int(sum(p.numel() for p in net.parameters())),
        "adapter_init_sha256": initial_sha.hexdigest(),
        "observed_sha256": info["observed_sha256"],
        "source_csv_sha256": provenance["source_sha256"],
        "register_sha256": info["register_sha256"],
        "scores_sha256": sha256_file(scores_path),
        "best_sha256": sha256_file(best_path),
        "predictions_relpath": rel(pred_path),
        **code_hashes,
        "runtime_seconds": prior_time + (time.monotonic() - started),
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    save_json_atomic(manifest_path, manifest)
    resume_path.unlink(missing_ok=True)
    print(
        f"[DONE Gemma4 Repaired] {city} s={seed} ep={selected_epoch} "
        f"val={100*best:.2f}% test_F1={verified['macro_f1_pct']:.2f}% acc1={verified['acc1_pct']:.2f}%",
        flush=True,
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-id", type=int, default=None, help="0..9 for (nyc108, tky108) x seeds 42..46")
    p.add_argument("--city", choices=("nyc108", "tky108"), default="nyc108")
    p.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--lora-scale-q", type=float, default=4.0)
    p.add_argument("--lora-scale-k", type=float, default=0.25)
    p.add_argument("--use-002-sqrt", action="store_true", help="Use 0.02*sqrt(3840)=1.239 instead of native 1.000")
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--no-cosine", action="store_true")
    p.add_argument("--last-layer-lora-only", action="store_true", help="LoRA on Layer 47 only (legacy placement)")
    p.add_argument("--no-out-norm", action="store_true", help="Drop LayerNorm on pooled states (legacy head)")
    p.add_argument("--prepend-bos", action="store_true", help="Prepend native scaled <bos> embedding")
    p.add_argument("--val-only", action="store_true", help="Strict train/val probe only (zero test evaluations)")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    os.umask(0o007)

    weights_dir = resolve_weights_dir(args.weights)
    if args.task_id is not None:
        cities = ("nyc108", "tky108")
        city = cities[args.task_id // 5]
        seed = 42 + (args.task_id % 5)
    else:
        city, seed = args.city, args.seed

    cohort_key = f"{city}_later"
    model_slug = "gemma4_12b_repaired" if not args.val_only else f"probe_gemma4_{args.tag or 'dev'}"
    lock_dir = (
        ROOT / "results" / "comparators" / "dev_probes" / model_slug / cohort_key / f"seed{seed}"
        if args.val_only
        else fit_dir("chronological", cohort_key, model_slug, seed)
    )
    with claim_fit_lock(lock_dir, blocking=False) as got:
        if not got:
            print(f"[SKIP LOCKED] {cohort_key} {model_slug} s={seed}", flush=True)
            return
        run_gemma_fit(
            city,
            seed,
            weights_dir,
            lr=args.lr,
            lora_scale_q=args.lora_scale_q,
            lora_scale_k=args.lora_scale_k,
            use_native_unit_rms=not args.use_002_sqrt,
            max_epochs=args.max_epochs,
            patience=args.patience,
            cosine_schedule=not args.no_cosine,
            all_full_attn_lora=not args.last_layer_lora_only,
            out_norm=not args.no_out_norm,
            prepend_bos=args.prepend_bos,
            val_only=args.val_only,
            tag=args.tag,
            force=args.force,
        )


if __name__ == "__main__":
    main()
