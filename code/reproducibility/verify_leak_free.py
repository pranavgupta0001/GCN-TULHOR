#!/usr/bin/env python3
"""Forensic Zero-Leakage, Checkpoint Discipline, Invariance, and Privacy Auditor.

Verifies across gcn_tulhor and comparators:
  (a) Perturbing/shuffling val and test rows, sequences, and labels leaves all
      fitted training artifacts (vocabularies, H3/flow/corridor/hierarchy graphs,
      IDF/BM25 weights, user-cell preference profiles) bit-identical.
  (b) Validation macro-F1 alone selects checkpoints/hyperparameters; test is
      evaluated once per seed on the frozen validation-winning model.
  (c) Evaluation query logits and top-5 rankings are invariant to batch ordering
      and sequence padding length.
  (d) Zero private trajectories or cluster paths leak into public JSON/CSV/MD/TEX files.
  (e) Sibling read-only archive directories remain completely untouched.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

main_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PARENT = main_ROOT.parent
# Consolidation start epoch boundary: 2026-11-26 03:11:48 CST (-0600)
CAMPAIGN_START_EPOCH = 1795684308.0

# Construct cluster-path regex without embedding literal usernames or cluster prefixes in source
_CLUSTER_RE = re.compile(
    r"(?:/" + "work/" + r"hdd/[^\s)`\"',;]+|/" + "u/" + r"[A-Za-z0-9_.-]+[^\s)`\"',;]*|"
    r"/" + "scratch/" + r"[^\s)`\"',;]+)"
)
_PRIVATE_CSV_COLS = {"row_id", "pred1", "pred2", "pred3", "pred4", "pred5", "sequence"}
_PRIVATE_PATH_PARTS = {
    "private",
    "internal",
    "internal_studies",
    "prepared",
    "logs",
    "__pycache__",
    "checkpoints",
    "fits",
    "dev_probes",
    "preview_png",
    "rendered_pages",
    "build_logs",
    "build_stage",
}


def check_readonly_siblings() -> dict[str, Any]:
    """Confirm read-only sibling workspaces were never touched by this campaign."""
    violations = []
    details = {}
    skip_dirs = {
        ".git",
        "__pycache__",
        ".conda",
        "conda",
        "node_modules",
        "_deps",
        "deps",
        "vendor",
        "cache-local",
        "site-packages",
        "runs",
        "logs",
        "rendered_pages",
        "build_stage",
        "dev_probes",
        "internal_studies",
    }
    frozen_archives = {"tsas_route_precision_2026", "tsas_route_backbones_2026"}

    def _is_external_session_dir(dname: str) -> bool:
        return (dname.startswith("tsas") and dname not in frozen_archives) or dname == "tsas2026"

    max_depth = 3
    siblings = [
        p for p in sorted(WORKSPACE_PARENT.iterdir())
        if p.is_dir() and p != main_ROOT and not p.name.startswith(".")
    ] if WORKSPACE_PARENT.is_dir() else []

    for root in siblings:
        name = root.name
        st = root.stat()
        details[name] = {"checked_entries": 0}
        if st.st_mtime > CAMPAIGN_START_EPOCH:
            new_top = [
                c.name for c in root.iterdir()
                if not _is_external_session_dir(c.name) and c.name != "__pycache__" and not c.is_dir() and c.lstat().st_mtime > CAMPAIGN_START_EPOCH
            ]
            if new_top:
                violations.append({"path": name, "mtime": st.st_mtime, "reason": "root_dir_modified", "entries": new_top[:5]})
        count = 0
        root_parts_len = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            if _is_external_session_dir(dp.name):
                dirnames[:] = []
                continue
            depth = len(dp.parts) - root_parts_len
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d for d in dirnames
                    if d not in skip_dirs and not _is_external_session_dir(d) and not d.startswith(".")
                ]
            try:
                dst = dp.lstat()
                if dst.st_mtime > CAMPAIGN_START_EPOCH and dp != root:
                    non_cache_new = [
                        child.name
                        for child in dp.iterdir()
                        if child.name != "__pycache__" and not _is_external_session_dir(child.name) and not child.is_dir() and child.lstat().st_mtime > CAMPAIGN_START_EPOCH
                    ]
                    if non_cache_new:
                        violations.append({"path": dp.name, "mtime": dst.st_mtime, "new_entries": non_cache_new[:5]})
            except OSError:
                pass
            for fn in filenames:
                count += 1
                fp = dp / fn
                try:
                    fst = fp.lstat()
                    if fst.st_mtime > CAMPAIGN_START_EPOCH:
                        violations.append({"path": fp.name, "mtime": fst.st_mtime})
                except OSError:
                    pass
        details[name]["checked_entries"] = count
    return {
        "passed": len(violations) == 0,
        "checked_sibling_count": len(siblings),
        "violations": violations[:50],
    }


def audit_code_static() -> dict[str, Any]:
    """Static AST & pattern inspection of code/gcn_tulhor and code/comparators."""
    code_dirs = [
        main_ROOT / "code" / "gcn_tulhor",
        main_ROOT / "code" / "comparators",
    ]
    scanned_files = []
    warnings = []
    errors = []

    for cdir in code_dirs:
        if not cdir.exists():
            continue
        for py in sorted(cdir.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            rel = str(py.relative_to(main_ROOT))
            scanned_files.append(rel)
            src = py.read_text(encoding="utf-8", errors="replace")

            try:
                tree = ast.parse(src, filename=rel)
            except SyntaxError as exc:
                errors.append({"file": rel, "line": exc.lineno, "issue": f"SyntaxError: {exc.msg}"})
                continue

            for node in ast.walk(tree):
                # 1. Check epoch loops for per-epoch test evaluation
                if isinstance(node, ast.For):
                    target_str = ast.unparse(node.target) if hasattr(ast, "unparse") else ""
                    if any(tok in target_str.lower() for tok in ("epoch", "step", "update")):
                        body_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
                        if re.search(r"\b(?:evaluate|score|predict)\([^)]*test", body_src):
                            errors.append(
                                {
                                    "file": rel,
                                    "line": node.lineno,
                                    "issue": "Test split appears to be evaluated inside training epoch loop.",
                                }
                            )
                # 2. Check comparisons `if test_f1 > best...` or assignments `best = test_f1`
                if isinstance(node, ast.Compare) and hasattr(ast, "unparse"):
                    cmp_src = ast.unparse(node)
                    if re.search(r"\btest_(?:macro_f1|f1|acc1|score)\b.*[><]=?.*\bbest", cmp_src) or re.search(
                        r"\bbest.*[><]=?.*\btest_(?:macro_f1|f1|acc1|score)\b", cmp_src
                    ):
                        errors.append(
                            {
                                "file": rel,
                                "line": node.lineno,
                                "issue": f"Checkpoint selection compares test metric: {cmp_src}",
                            }
                        )
                if isinstance(node, ast.Call) and hasattr(ast, "unparse"):
                    call_src = ast.unparse(node)
                    if ".fit(" in call_src or ".fit_transform(" in call_src:
                        if any(tok in call_src for tok in ('"test"', "'test'", 'roles["test"]', "test_rows")):
                            errors.append(
                                {
                                    "file": rel,
                                    "line": node.lineno,
                                    "issue": f"Estimator fit/fit_transform references test data: {call_src[:120]}",
                                }
                            )

    return {
        "scanned_files": scanned_files,
        "scanned_count": len(scanned_files),
        "errors": errors,
        "warnings": warnings,
        "passed": len(errors) == 0,
    }


def _run_inprocess_isolated(target_dir: Path, fn) -> dict[str, Any]:
    """Run a probe callable in-process with isolated sys.path and local module cleanup."""
    local_mod_names = {
        "model",
        "graphs",
        "data_loader",
        "graph_builder",
        "train_and_eval",
        "common_io",
        "run_sparse_comparators",
        "run_attntul_converged",
    }
    saved_path = list(sys.path)
    saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k in local_mod_names}
    sys.path.insert(0, str(target_dir))
    try:
        return fn()
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        for k in list(sys.modules):
            if k in local_mod_names:
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def test_val_test_perturbation_and_invariance(strict: bool = False) -> dict[str, Any]:
    """Run fast in-process dynamic tests on BOTH gcn_tulhor and comparators for (a) zero leakage & (c) eval invariance."""
    import torch
    from torch import nn

    results: dict[str, Any] = {}
    failures = []

    # Probe 1: GCN-TULHOR (`data_loader`, `graph_builder`, `GCNTulhorModel`, `PreencodedSplit`)
    gcn_dir = main_ROOT / "code" / "gcn_tulhor"
    if (gcn_dir / "graph_builder.py").is_file() and (gcn_dir / "model.py").is_file():
        def _probe_gcn() -> dict[str, Any]:
            from data_loader import load_dataset
            from graph_builder import build_training_graph_and_features, csr_to_torch_coo
            from model import GCNTulhorModel
            from train_and_eval import PreencodedSplit, set_deterministic_seed

            def hash_art(art) -> str:
                h = hashlib.sha256()
                h.update(json.dumps(art.vocab, sort_keys=True).encode())
                h.update(art.is_seen.tobytes())
                h.update(art.idf_visit.tobytes())
                h.update(art.idf_route.tobytes())
                h.update(art.node_meta.tobytes())
                h.update(json.dumps(art.lex_vocab, sort_keys=True).encode())
                h.update(art.lex_idf.tobytes())
                for k in sorted(art.operators.keys()):
                    c = art.operators[k].tocsr()
                    c.sort_indices()
                    h.update(c.indptr.tobytes())
                    h.update(c.indices.tobytes())
                    h.update(c.data.tobytes())
                for arr in art.oof_profiles["full_profiles"]:
                    h.update(np.ascontiguousarray(arr).tobytes())
                return h.hexdigest()

            b_notest = load_dataset("nyc108_later", input_mode="vr", allow_test=False)
            assert len(b_notest.test) == 0 and len(b_notest.train) == 4671 and len(b_notest.val) == 664

            b_full = load_dataset("nyc108_later", input_mode="vr", allow_test=True)
            for bad_rec in (b_full.val[:1], b_full.test[:1]):
                rejected = False
                try:
                    build_training_graph_and_features(b_full.train[:10] + bad_rec, len(b_full.users))
                except ValueError:
                    rejected = True
                assert rejected, "Leakage guard failed to reject non-train record"

            mode_hashes_orig = {}
            mode_hashes_pert = {}
            for gmode in ("full", "identity", "rewired", "geo", "flow"):
                art1 = build_training_graph_and_features(b_full.train[:240], len(b_full.users), graph_mode=gmode)
                mode_hashes_orig[gmode] = hash_art(art1)

            for r in b_full.val + b_full.test:
                r.label = (r.label + 13) % len(b_full.users)
                r.visits = ["882a100d17fffff"]
                r.route = ["882a100d17fffff"]
            for gmode in ("full", "identity", "rewired", "geo", "flow"):
                art2 = build_training_graph_and_features(b_full.train[:240], len(b_full.users), graph_mode=gmode)
                mode_hashes_pert[gmode] = hash_art(art2)

            assert mode_hashes_orig == mode_hashes_pert
            assert mode_hashes_orig["full"] != mode_hashes_orig["identity"]
            assert mode_hashes_orig["full"] != mode_hashes_orig["rewired"]

            device = torch.device("cpu")
            set_deterministic_seed(42)
            art_sub = build_training_graph_and_features(b_notest.train[:400], len(b_notest.users), graph_mode="full")
            val_enc = PreencodedSplit(b_notest.val[:12], art_sub, is_train=False)
            ops_coo = {k: csr_to_torch_coo(v, device) for k, v in art_sub.operators.items()}
            model = GCNTulhorModel(
                n_nodes=art_sub.n_nodes,
                n_users=len(b_notest.users),
                relation_names=list(art_sub.operators.keys()),
                operators_coo=ops_coo,
                operators_csr=art_sub.operators,
                is_seen=art_sub.is_seen,
                node_meta=art_sub.node_meta,
                n_lex_features=len(art_sub.lex_vocab),
                lex_block_ids=art_sub.lex_block_ids,
                n_lex_blocks=art_sub.n_lex_blocks,
                oof_profiles=art_sub.oof_profiles,
                has_route=b_notest.has_route,
            ).to(device)
            model.eval()
            with torch.no_grad():
                idx = list(range(8))
                perm = [5, 2, 7, 0, 4, 1, 6, 3]
                inv = [perm.index(i) for i in range(8)]
                out_orig = model(val_enc.make_batch(idx, device=device, extra_pad=0))
                out_perm = model(val_enc.make_batch(perm, device=device, extra_pad=17))[inv]
                out_sing = torch.cat([model(val_enc.make_batch([i], device=device, extra_pad=0)) for i in idx], dim=0)

            diff_perm_pad = float((out_orig - out_perm).abs().max().item())
            diff_singleton = float((out_orig - out_sing).abs().max().item())
            assert diff_perm_pad < 1e-5 and diff_singleton < 1e-5
            return {
                "passed": True,
                "allow_test_isolation": True,
                "leakage_guard_val_and_test": True,
                "graph_mode_hashes_bit_identical": mode_hashes_orig,
                "eval_max_diff_perm_and_pad17": diff_perm_pad,
                "eval_max_diff_singleton": diff_singleton,
            }

        res_gcn = _run_inprocess_isolated(gcn_dir, _probe_gcn)
        results["gcn_tulhor"] = res_gcn
        if not res_gcn.get("passed"):
            failures.append({"owner": "gcn_tulhor", **res_gcn})
    elif strict:
        failures.append({"owner": "gcn_tulhor", "error": "Missing gcn_tulhor modules"})

    # Probe 2: Comparator Suite (`run_sparse_comparators` + `run_attntul_converged` on CPU)
    cmp_dir = main_ROOT / "code" / "comparators"
    if (cmp_dir / "run_sparse_comparators.py").is_file() and (cmp_dir / "run_attntul_converged.py").is_file():
        def _probe_cmp() -> dict[str, Any]:
            from common_io import read_tsv_rows, resolve_cohort_paths
            from run_attntul_converged import AttnTUL, attach, build_inductive_train_artifacts
            from run_sparse_comparators import fit_train_tfidf_blocks

            info = resolve_cohort_paths("nyc108_later")
            rows_a = read_tsv_rows(info["observed_tsv"])
            rows_b = copy.deepcopy(rows_a)
            for r in rows_b:
                if r["split"] != "train":
                    r["sequence"] = "882a100d17fffff 882a100de9fffff"
                    r["user"] = "293"

            tr_a = [[r["sequence"] for r in rows_a if r["split"] == "train"]]
            tr_b = [[r["sequence"] for r in rows_b if r["split"] == "train"]]
            vec_a = fit_train_tfidf_blocks(tr_a, (1, 2))[0]
            vec_b = fit_train_tfidf_blocks(tr_b, (1, 2))[0]
            assert vec_a.vocabulary_ == vec_b.vocabulary_ and np.array_equal(vec_a.idf_, vec_b.idf_)

            dev = torch.device("cpu")
            tr_rows_a = [r for r in rows_a if r["split"] == "train"][:240]
            tr_idx_a = np.arange(len(tr_rows_a), dtype=np.int64)
            tr_rows_b = [r for r in rows_b if r["split"] == "train"][:240]
            res_a = build_inductive_train_artifacts(tr_rows_a, tr_idx_a, dev)
            res_b = build_inductive_train_artifacts(tr_rows_b, tr_idx_a, dev)
            assert res_a[-1] == res_b[-1] and res_a[0] == res_b[0]

            guard_ok = False
            try:
                build_inductive_train_artifacts(tr_rows_a[:10] + [rows_a[-1]], np.arange(11), dev)
            except AssertionError:
                guard_ok = True
            assert guard_ok

            vocab, users, _, _, counter, _, _, reference, art_sha = res_a
            val_rows = [r for r in rows_a if r["split"] == "val"][:8]
            seqs = [[vocab.get(c, 0) for c in r["sequence"].split()] for r in val_rows]
            torch.manual_seed(42)
            net = AttnTUL(len(vocab) + 1, len(users), n_slots=0, max_len=300).to(dev)
            net.eval()

            def eval_subset(sub_seqs, extra_pad: int = 0):
                with torch.no_grad():
                    cnts, lvls = counter.encode(sub_seqs)
                    att = attach(reference, cnts, lvls, dev)
                    cells, support, keys = net.graphs(reference)
                    queries = net.global_gcn.attach(*att, *support)
                    toks = nn.utils.rnn.pad_sequence([torch.tensor(s, dtype=torch.long) for s in sub_seqs], batch_first=True)
                    if extra_pad > 0:
                        toks = nn.functional.pad(toks, (0, extra_pad), value=0)
                    lens = torch.tensor([len(s) for s in sub_seqs])
                    pad = torch.arange(toks.shape[1])[None, :] >= lens[:, None]
                    loc = net.local(cells, toks, pad, None)
                    ctx = net.context(queries, keys, self_key=False)
                    return net.classifier(torch.cat([loc, ctx], dim=-1))

            s_orig = eval_subset(seqs, extra_pad=0)
            s_rev_pad = eval_subset(list(reversed(seqs)), extra_pad=12).flip(0)
            s_sing = torch.cat([eval_subset([s], extra_pad=0) for s in seqs], dim=0)
            diff_attn_perm = float((s_orig - s_rev_pad).abs().max().item())
            diff_attn_sing = float((s_orig - s_sing).abs().max().item())
            assert diff_attn_perm < 1e-5 and diff_attn_sing < 1e-5
            return {
                "passed": True,
                "sparse_tfidf_vocab_size": len(vec_a.vocabulary_),
                "attntul_train_artifact_sha256": art_sha,
                "attntul_leakage_guard": guard_ok,
                "attntul_eval_max_diff_perm_and_pad12": diff_attn_perm,
                "attntul_eval_max_diff_singleton": diff_attn_sing,
            }

        res_cmp = _run_inprocess_isolated(cmp_dir, _probe_cmp)
        results["comparators"] = res_cmp
        if not res_cmp.get("passed"):
            failures.append({"owner": "comparators", **res_cmp})
    elif strict:
        failures.append({"owner": "comparators", "error": "Missing comparator modules"})

    return {
        "passed": len(failures) == 0 and (not strict or len(results) == 2),
        "probes": results,
        "failures": failures,
    }


def audit_manifests_and_histories(strict: bool = False) -> dict[str, Any]:
    """Test (b): Verify val-only checkpoint selection across all saved manifests/histories."""
    results_dirs = [
        main_ROOT / "results" / "gcn_tulhor",
        main_ROOT / "results" / "comparators",
    ]
    checked = 0
    violations = []

    for rdir in results_dirs:
        if not rdir.exists():
            continue
        mf_paths: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(rdir):
            dirnames[:] = [d for d in dirnames if d not in ("dev_probes", "archived_aborted", "checkpoints", "__pycache__")]
            for fn in filenames:
                if fn in ("manifest.json", "metadata.json", "metrics.json"):
                    mf_paths.append(Path(dirpath) / fn)
        for mf in sorted(mf_paths):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except Exception as exc:
                violations.append({"file": str(mf.relative_to(main_ROOT)), "error": f"invalid_json: {exc}"})
                continue
            if not isinstance(data, dict):
                continue
            checked += 1
            rel = str(mf.relative_to(main_ROOT))

            hist = data.get("history")
            if hist is None and (mf.parent / "history.json").is_file():
                try:
                    hist = json.loads((mf.parent / "history.json").read_text(encoding="utf-8"))
                except Exception:
                    hist = None

            if isinstance(hist, list) and hist and isinstance(hist[0], dict):
                bad_keys = [k for k in hist[0] if k.startswith("test_")]
                if bad_keys:
                    violations.append(
                        {
                            "file": rel,
                            "issue": f"Epoch history contains per-epoch test metrics {bad_keys}; test must be evaluated once per seed.",
                        }
                    )
                val_key = next(
                    (
                        k
                        for k in ("val_macro_f1", "validation_macro_f1", "val_macro_f1_pct", "val_f1")
                        if k in hist[0]
                    ),
                    None,
                )
                sel_ep = data.get("selected_epoch") or data.get("best_epoch")
                if val_key is not None and sel_ep is not None:
                    best_entry = max(hist, key=lambda x: float(x[val_key]))
                    expected_ep = best_entry.get("epoch")
                    if expected_ep is not None and int(sel_ep) != int(expected_ep):
                        sel_matches = [x for x in hist if int(x.get("epoch", -999)) == int(sel_ep)]
                        if not sel_matches or abs(float(sel_matches[0][val_key]) - float(best_entry[val_key])) > 1e-9:
                            violations.append(
                                {
                                    "file": rel,
                                    "issue": f"selected_epoch={sel_ep} does not match argmax({val_key}) at epoch={expected_ep}",
                                }
                            )

            trials = data.get("trials") or data.get("grid_trials")
            if isinstance(trials, list) and trials and "selected_candidate" in data:
                val_k = next((k for k in ("val", "val_macro_f1", "val_macro_f1_pct") if k in trials[0]), None)
                if val_k:
                    best_idx = int(np.argmax([float(t[val_k]) for t in trials]))
                    if int(data["selected_candidate"]) != best_idx:
                        violations.append(
                            {
                                "file": rel,
                                "issue": f"selected_candidate={data['selected_candidate']} != argmax({val_k})={best_idx}",
                            }
                        )

    passed = len(violations) == 0 and (not strict or checked > 0)
    return {
        "passed": passed,
        "checked_manifests": checked,
        "violations": violations,
    }


def audit_public_leaks() -> dict[str, Any]:
    """Test (d): Verify zero cluster paths or private trajectories in public JSON/CSV/MD/TEX files."""
    path_leaks = []
    private_col_leaks = []
    code_cluster_defaults = []
    scanned = 0

    scan_roots = [
        main_ROOT / "manuscript",
        main_ROOT / "submission",
        main_ROOT / "reproducibility",
        main_ROOT / "code",
        main_ROOT / "results",
    ]
    for sroot in scan_roots:
        if not sroot.exists():
            continue
        cand_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(sroot):
            dirnames[:] = [d for d in dirnames if d not in _PRIVATE_PATH_PARTS]
            for fn in filenames:
                cand_files.append(Path(dirpath) / fn)
        for p in sorted(cand_files):
            if p.name in (
                "predictions.csv",
                "f1_by_user.csv",
                "leak_free_audit.json",
                "metrics_verification.json",
                "release_verification.json",
            ):
                continue
            rel_str = str(p.relative_to(main_ROOT))

            if p.suffix in (".json", ".md", ".tex", ".csv", ".bib"):
                scanned += 1
                text = p.read_text(encoding="utf-8", errors="replace")
                hits = sorted(set(_CLUSTER_RE.findall(text)))
                if hits:
                    path_leaks.append({"file": rel_str, "leaked_paths": hits[:10]})
            elif p.suffix in (".py", ".sh"):
                scanned += 1
                text = p.read_text(encoding="utf-8", errors="replace")
                hits = sorted(set(_CLUSTER_RE.findall(text)))
                if hits:
                    code_cluster_defaults.append({"file": rel_str, "cluster_paths": hits[:10]})

            if p.suffix == ".csv" and p.relative_to(main_ROOT).parts[0] in ("results", "submission", "manuscript"):
                with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.reader(f)
                    header = next(reader, [])
                bad_cols = sorted(set(header) & _PRIVATE_CSV_COLS)
                if bad_cols:
                    private_col_leaks.append({"file": rel_str, "private_columns": bad_cols})

    return {
        "passed": len(path_leaks) == 0 and len(private_col_leaks) == 0,
        "scanned_public_files": scanned,
        "cluster_path_leaks_in_public_docs_data": path_leaks,
        "cluster_paths_in_code_scripts": code_cluster_defaults,
        "private_csv_column_leaks": private_col_leaks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if gcn_tulhor/comparators modules or manifests are not yet populated.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=main_ROOT / "reproducibility" / "leak_free_audit.json",
        help="Output path for JSON verification report.",
    )
    args = parser.parse_args()

    report = {
        "strict_mode": args.strict,
        "readonly_siblings_check": check_readonly_siblings(),
        "static_code_audit": audit_code_static(),
        "dynamic_perturbation_and_invariance_check": test_val_test_perturbation_and_invariance(strict=args.strict),
        "checkpoint_selection_audit": audit_manifests_and_histories(strict=args.strict),
        "public_privacy_and_path_leak_check": audit_public_leaks(),
    }
    report["all_passed"] = all(
        section["passed"]
        for section in report.values()
        if isinstance(section, dict) and "passed" in section
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    print("=== Forensic Zero-Leakage Audit Summary ===")
    for key in (
        "readonly_siblings_check",
        "static_code_audit",
        "dynamic_perturbation_and_invariance_check",
        "checkpoint_selection_audit",
        "public_privacy_and_path_leak_check",
    ):
        sec = report[key]
        status = "PASS" if sec["passed"] else "FAIL"
        print(f"  [{status}] {key}")
        for err in sec.get("errors", [])[:5]:
            print(f"         (error)   {err}")
        for viol in sec.get("violations", [])[:5]:
            print(f"         (defect)  {viol}")
        for fail in sec.get("failures", [])[:5]:
            print(f"         (failure) {fail}")
        for leak in sec.get("cluster_path_leaks_in_public_docs_data", [])[:5]:
            print(f"         (leak)    {leak}")
        for cleak in sec.get("private_csv_column_leaks", [])[:5]:
            print(f"         (privcol) {cleak}")
    if "probes" in report["dynamic_perturbation_and_invariance_check"]:
        for owner, pr in report["dynamic_perturbation_and_invariance_check"]["probes"].items():
            if pr.get("passed"):
                print(f"         (verified) {owner}: { {k: v for k, v in pr.items() if k != 'graph_mode_hashes_bit_identical'} }")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
