"""VRAM-aware concurrent GPU queue drainer for baseline comparator fits.

Coordinates safely via non-blocking `claim_fit_lock` with SLURM batch arrays so zero fits are
ever duplicated across workers. Packs lightweight CUDA comparators (TULER, TULMGAT, ST-NOVA,
AttnTUL-H3: <0.9 GiB VRAM each) concurrently alongside or around Gemma 4 12B (~27 GiB VRAM)
to maximize single-GPU SM utilization.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_io import ROOT, fit_dir, resolve_cohort_paths  # noqa: E402


def build_external_schedule() -> list[tuple[str, str, int]]:
    tasks: list[tuple[str, str, int]] = []
    for cohort in (
        "nyc108_later",
        "tky108_later",
        "nyc126_later",
        "tky335_later",
        "geolife_gps",
        "gowalla_houston_bridge",
    ):
        for method in ("tuler_bilstm", "tulmgat_h3"):
            for seed in range(42, 47):
                tasks.append((cohort, method, seed))
    for cohort in ("nyc108_later", "tky108_later"):
        for seed in range(42, 47):
            tasks.append((cohort, "tulhor_st_nova", seed))
    return tasks


def build_attntul_schedule() -> list[tuple[str, str, int]]:
    tasks: list[tuple[str, str, int]] = []
    for cohort in ("nyc108_later", "tky108_later"):
        for mode in ("spatial", "timed"):
            for seed in range(42, 47):
                tasks.append((cohort, mode, seed))
    for cohort in ("geolife_gps", "nyc126_later", "tky335_later", "gowalla_houston_bridge"):
        for seed in range(42, 47):
            tasks.append((cohort, "spatial", seed))
    for cohort in ("nyc108_observed", "tky108_observed"):
        for mode in ("spatial", "timed"):
            for seed in range(42, 45):
                tasks.append((cohort, mode, seed))
    return tasks


def build_gemma_probe_commands() -> list[tuple[str, Path, list[str]]]:
    # Once gemma4_locked_config.json is locked from NYC seed 42 validation, skip extra dev probes
    if (HERE / "gemma4_locked_config.json").exists():
        return []
    cmds = []
    specs = [
        ("const5e4", ["--lr", "0.0005", "--lora-scale-q", "4.0", "--lora-scale-k", "0.25", "--no-cosine",
                      "--last-layer-lora-only", "--no-out-norm"]),
        ("cos5e4", ["--lr", "0.0005", "--lora-scale-q", "4.0", "--lora-scale-k", "0.25",
                    "--last-layer-lora-only", "--no-out-norm"]),
        ("cos1e3", ["--lr", "0.001", "--lora-scale-q", "4.0", "--lora-scale-k", "0.25"]),
    ]
    for tag, flags in specs:
        out = ROOT / "results" / "comparators" / "dev_probes" / f"probe_gemma4_{tag}" / "nyc108_later" / "seed42"
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "run_gemma4_repaired.py"),
            "--city",
            "nyc108",
            "--seed",
            "42",
            "--val-only",
            "--tag",
            tag,
            *flags,
        ]
        cmds.append((f"g4_probe:{tag}", out, cmd))
    return cmds


def build_gemma_fit_commands() -> list[tuple[str, Path, list[str]]]:
    lock_cfg_path = HERE / "gemma4_locked_config.json"
    if not lock_cfg_path.exists():
        return []
    cfg = json.loads(lock_cfg_path.read_text())
    flags = [
        "--lr",
        str(cfg["lr"]),
        "--lora-scale-q",
        str(cfg["lora_scale_q"]),
        "--lora-scale-k",
        str(cfg["lora_scale_k"]),
        "--max-epochs",
        str(cfg.get("max_epochs", 14)),
        "--patience",
        str(cfg.get("patience", 3)),
    ]
    if not cfg.get("cosine_schedule", True):
        flags.append("--no-cosine")
    if not cfg.get("use_native_unit_rms", True):
        flags.append("--use-002-sqrt")
    if not cfg.get("all_full_attn_lora", True):
        flags.append("--last-layer-lora-only")
    if not cfg.get("out_norm", True):
        flags.append("--no-out-norm")
    if cfg.get("prepend_bos", False):
        flags.append("--prepend-bos")

    cmds = []
    for task_id in range(10):
        city = ("nyc108", "tky108")[task_id // 5]
        seed = 42 + (task_id % 5)
        out = fit_dir("chronological", f"{city}_later", "gemma4_12b_repaired", seed)
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "run_gemma4_repaired.py"),
            "--task-id",
            str(task_id),
            *flags,
        ]
        cmds.append((f"g4_fit:{city}:s{seed}", out, cmd))
    return cmds


def build_light_commands() -> list[tuple[str, Path, list[str]]]:
    cmds = []
    for cohort, method, seed in build_external_schedule():
        info = resolve_cohort_paths(cohort)
        out = fit_dir(info["split_scope"], cohort, method, seed)
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "run_external_chronological.py"),
            "--cohort",
            cohort,
            "--method",
            method,
            "--seed",
            str(seed),
        ]
        cmds.append((f"ext:{cohort}:{method}:s{seed}", out, cmd))

    for cohort, mode, seed in build_attntul_schedule():
        info = resolve_cohort_paths(cohort)
        out = fit_dir(info["split_scope"], cohort, f"attntul_h3_{mode}_300", seed)
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "run_attntul_converged.py"),
            "--cohort",
            cohort,
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--epochs",
            "300",
        ]
        cmds.append((f"attn:{cohort}:{mode}:s{seed}", out, cmd))

    # Tail-priority sealed 5-split Rome Taxi-308 neural comparators (after all primary splits)
    for sp_idx in range(5):
        cohort = f"rome_taxi_s{sp_idx}"
        seed = 42 + sp_idx
        info = resolve_cohort_paths(cohort)
        for method in ("tuler_bilstm", "tulmgat_h3"):
            out = fit_dir(info["split_scope"], cohort, method, seed)
            cmd = [
                sys.executable,
                "-B",
                str(HERE / "run_external_chronological.py"),
                "--cohort",
                cohort,
                "--method",
                method,
                "--seed",
                str(seed),
            ]
            cmds.append((f"ext:{cohort}:{method}:s{seed}", out, cmd))
        out_a = fit_dir(info["split_scope"], cohort, "attntul_h3_spatial_300", seed)
        cmd_a = [
            sys.executable,
            "-B",
            str(HERE / "run_attntul_converged.py"),
            "--cohort",
            cohort,
            "--mode",
            "spatial",
            "--seed",
            str(seed),
            "--epochs",
            "300",
        ]
        cmds.append((f"attn:{cohort}:spatial:s{seed}", out_a, cmd_a))
    return cmds


def is_locked_or_done(out_dir: Path) -> bool:
    if (out_dir / "manifest.json").exists():
        return True
    lock_file = out_dir / ".fit.lock"
    if not lock_file.exists():
        return False
    import fcntl

    with lock_file.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def main() -> None:
    os.umask(0o007)
    assert torch.cuda.is_available(), "CUDA required for worker_drain"
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    max_heavy = 3 if total_gib >= 120.0 else (2 if total_gib >= 72.0 else 1)
    max_light_with_heavy = 4 if total_gib >= 72.0 else (3 if total_gib >= 44.0 else 2)
    max_light_alone = 8 if total_gib >= 72.0 else (6 if total_gib >= 38.0 else 4)
    print(
        f"[DRAIN START] gpu={gpu_name} vram={total_gib:.1f}GiB "
        f"max_heavy={max_heavy} max_light_alone={max_light_alone}",
        flush=True,
    )

    log_dir = HERE / "logs" / "subprocs"
    log_dir.mkdir(parents=True, exist_ok=True)

    running_heavy: list[tuple[str, subprocess.Popen, object]] = []
    running_light: list[tuple[str, subprocess.Popen, object]] = []
    launched_Set: set[str] = set()
    t0 = time.monotonic()

    while True:
        # Reap finished subprocesses
        still_heavy = []
        for name, proc, fh in running_heavy:
            rc = proc.poll()
            if rc is None:
                still_heavy.append((name, proc, fh))
            else:
                fh.close()
                print(f"[DRAIN REAP HEAVY] {name} rc={rc} t={time.monotonic()-t0:.1f}s", flush=True)
        running_heavy = still_heavy

        still_light = []
        for name, proc, fh in running_light:
            rc = proc.poll()
            if rc is None:
                still_light.append((name, proc, fh))
            else:
                fh.close()
                print(f"[DRAIN REAP LIGHT] {name} rc={rc} t={time.monotonic()-t0:.1f}s", flush=True)
        running_light = still_light

        # Refresh heavy & light candidate queues (separate primary light fits from heavy Gemma-4 fits
        # so zero VRAM contention occurs and all fast primary light fits complete first in ~10 min)
        all_light = [
            item
            for item in build_light_commands()
            if item[0] not in launched_Set and not is_locked_or_done(item[1])
        ]
        primary_light = [item for item in all_light if "rome_taxi_s" not in item[0]]
        tail_light = [item for item in all_light if "rome_taxi_s" in item[0]]
        heavy_candidates = [
            item
            for item in (build_gemma_probe_commands() + build_gemma_fit_commands())
            if item[0] not in launched_Set and not is_locked_or_done(item[1])
        ]

        # Phase 1: Drain all primary light fits first at full concurrency (0 heavy running)
        if primary_light or running_light:
            while not running_heavy and len(running_light) < max_light_alone and primary_light:
                name, out_dir, cmd = primary_light.pop(0)
                if is_locked_or_done(out_dir):
                    continue
                safe_tag = name.replace(":", "_")
                lf = (log_dir / f"{safe_tag}_{os.getpid()}.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE), env={**os.environ, "OMP_NUM_THREADS": "1"})
                running_light.append((name, proc, lf))
                launched_Set.add(name)
                print(f"[DRAIN SPAWN PRIMARY LIGHT] {name} pid={proc.pid}", flush=True)
                time.sleep(0.4)
        else:
            # Phase 2: Run heavy Gemma 4 fits with dedicated VRAM (no light contention on 40GB/48GB GPUs)
            while len(running_heavy) < max_heavy and heavy_candidates:
                name, out_dir, cmd = heavy_candidates.pop(0)
                if is_locked_or_done(out_dir):
                    continue
                safe_tag = name.replace(":", "_")
                lf = (log_dir / f"{safe_tag}_{os.getpid()}.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE))
                running_heavy.append((name, proc, lf))
                launched_Set.add(name)
                print(f"[DRAIN SPAWN HEAVY] {name} pid={proc.pid}", flush=True)
                time.sleep(1.5)

            # Phase 3: Tail Rome light fits (after heavy finishes, or alongside 1 heavy on >=72 GiB GPUs)
            tail_cap = (2 if total_gib >= 72.0 and len(running_heavy) <= 1 else 0) if running_heavy else max_light_alone
            while len(running_light) < tail_cap and tail_light:
                name, out_dir, cmd = tail_light.pop(0)
                if is_locked_or_done(out_dir):
                    continue
                safe_tag = name.replace(":", "_")
                lf = (log_dir / f"{safe_tag}_{os.getpid()}.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE), env={**os.environ, "OMP_NUM_THREADS": "1"})
                running_light.append((name, proc, lf))
                launched_Set.add(name)
                print(f"[DRAIN SPAWN TAIL LIGHT] {name} pid={proc.pid}", flush=True)
                time.sleep(0.4)

        if not running_heavy and not running_light and not primary_light and not heavy_candidates and not tail_light:
            break
        time.sleep(3.0)

    print(f"[DRAIN ALL FINISHED] elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
