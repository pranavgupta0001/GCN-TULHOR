#!/usr/bin/env python3
"""Clean-Room Submission Packager, Tectonic Builder, Archive Auditor, and Page Renderer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from tulbench_paths import get_backbones_archive_root  # noqa: E402
from verify_leak_free import check_readonly_siblings  # noqa: E402

main_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_PARENT = main_ROOT.parent
MAN_DIR = main_ROOT / "manuscript"
SUB_DIR = main_ROOT / "submission"
REPRO_DIR = main_ROOT / "reproducibility"
RENDER_DIR = REPRO_DIR / "rendered_pages"
LOG_DIR = REPRO_DIR / "build_logs"

DEFAULT_TECTONIC = get_backbones_archive_root() / "build" / "tools" / "tectonic"
SINGULARITY_LATEX_SIF = Path("/sw/external/containers_other/singularity-latex_latest.sif")

_CLUSTER_RE = re.compile(
    r"(?:/" + "work/" + r"hdd/[^\s)`\"',;]+|/" + "u/" + r"[A-Za-z0-9_.-]+[^\s)`\"',;]*|"
    r"/" + "scratch/" + r"[^\s)`\"',;]+)"
)
_FORBIDDEN_SUPP_PARTS = {
    "private",
    "internal",
    "internal_studies",
    "prepared",
    "logs",
    "__pycache__",
    "checkpoints",
    "fits",
    "dev_probes",
    "archived_aborted",
    "preview_png",
    "rendered_pages",
    "build_logs",
    "build_stage",
    "scratch",
    "_build",
    "build",
}
_FORBIDDEN_SUPP_SUFFIXES = (
    "predictions.csv",
    "f1_by_user.csv",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".npz",
    ".tsv",
    ".joblib",
    ".pkl",
)
_FORBIDDEN_CSV_COLS = {"row_id", "user", "pred1", "pred2", "pred3", "pred4", "pred5", "sequence"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_zip_deterministic(zip_path: Path, items: list[tuple[Path, str]]) -> None:
    """Create a deterministic, zip-verified archive via atomic rename."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    staged = zip_path.with_suffix(".zip.tmp")
    seen_arcnames = set()
    with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arcname in sorted(items, key=lambda pair: pair[1]):
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing archive member source: {src_path}")
            if arcname in seen_arcnames:
                raise ValueError(f"Duplicate archive member name: {arcname}")
            seen_arcnames.add(arcname)
            zf.write(src_path, arcname)
    with zipfile.ZipFile(staged, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt entry in {zip_path}: {bad}")
    staged.replace(zip_path)


def poppler_cmd(tool: str, *args: str | Path) -> str:
    """Run pdftotext / pdfinfo / pdftoppm natively or via Singularity/Apptainer."""
    native = shutil.which(tool)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    if native:
        cmd = [native, *map(str, args)]
    else:
        if not SINGULARITY_LATEX_SIF.is_file():
            raise FileNotFoundError(f"Neither native {tool} nor {SINGULARITY_LATEX_SIF} found.")
        bind_root = "/" + main_ROOT.parts[1]
        cmd = [
            "apptainer",
            "exec",
            "--cleanenv",
            "--bind",
            bind_root,
            str(SINGULARITY_LATEX_SIF),
            tool,
            *map(str, args),
        ]
    return subprocess.check_output(cmd, text=True, env=env, stderr=subprocess.PIPE)


def render_pdf_to_pngs(pdf_path: Path, out_dir: Path, prefix: str, dpi: int = 150) -> list[Path]:
    """Render every page of a PDF to PNG files for visual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(f"{prefix}-*.png"):
        stale.unlink()
    target_prefix = out_dir / prefix
    poppler_cmd("pdftoppm", "-png", "-r", str(dpi), pdf_path, target_prefix)
    rendered = sorted(out_dir.glob(f"{prefix}-*.png"))
    if not rendered:
        raise RuntimeError(f"pdftoppm produced zero PNG pages for {pdf_path}")
    return rendered


def run_tectonic(engine: Path, tex_file: Path, out_dir: Path, log_path: Path, env: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [str(engine), "--keep-logs", "--keep-intermediates", "-o", str(out_dir), str(tex_file)],
            cwd=tex_file.parent,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
        raise RuntimeError(f"Tectonic compilation failed for {tex_file.name} (exit {proc.returncode}):\n{tail}")


def collect_manuscript_sources() -> list[tuple[Path, str]]:
    """Collect clean manuscript source files without modifying manuscript/."""
    skip_dirs = {"build", "_build", ".build", "scratch", "out", "__pycache__", "preview_png"}
    allowed_exts = {".tex", ".bib", ".cls", ".bst", ".dtx", ".ins", ".md"}
    items: list[tuple[Path, str]] = []
    for p in sorted(MAN_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(MAN_DIR)
        if set(rel.parts[:-1]) & skip_dirs:
            continue
        if p.name == "main.bbl":
            # Freshly generated during clean-room pass 1
            continue
        if p.suffix in allowed_exts or (rel.parts[0] == "figures" and p.suffix == ".pdf"):
            items.append((p, rel.as_posix()))
    return items


def collect_supplement_items() -> list[tuple[Path, str]]:
    """Collect public code, aggregate results, and documentation for reproducibility-supplement.zip."""
    items: list[tuple[Path, str]] = []
    supp_md = SUB_DIR / "SUPPLEMENT.md"
    if supp_md.is_file():
        items.append((supp_md, "README.md"))

    scan_folders = [
        main_ROOT / "code",
        main_ROOT / "results",
        main_ROOT / "reproducibility",
    ]
    allowed_code_exts = {".py", ".md", ".json", ".txt", ".csv"}
    skip_repro_files = {"leak_free_audit.json", "metrics_verification.json", "release_verification.json"}

    for folder in scan_folders:
        if not folder.exists():
            continue
        cand_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = [d for d in dirnames if d not in _FORBIDDEN_SUPP_PARTS]
            for fn in filenames:
                cand_files.append(Path(dirpath) / fn)
        for p in sorted(cand_files):
            rel = p.relative_to(main_ROOT)
            if p.name in skip_repro_files or p.name.endswith(_FORBIDDEN_SUPP_SUFFIXES):
                continue
            if p.suffix not in allowed_code_exts:
                continue
            # Exclude Slurm submission scripts if they contain cluster account/paths, or keep clean scripts
            if p.suffix == ".csv":
                with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    hdr = next(csv.reader(f), [])
                if set(hdr) & _FORBIDDEN_CSV_COLS:
                    continue
            items.append((p, rel.as_posix()))

    return items


def audit_latex_log_and_pdf(label: str, tex_log: Path, wrapper_log: Path, pdf_path: Path) -> dict[str, Any]:
    """Verify zero unresolved citations/refs, zero Overfull \\hbox, zero Missing character, clean text."""
    log_text = tex_log.read_text(encoding="utf-8", errors="replace") if tex_log.is_file() else ""
    wrap_text = wrapper_log.read_text(encoding="utf-8", errors="replace") if wrapper_log.is_file() else ""
    combined_log = log_text + "\n" + wrap_text

    pdf_text = poppler_cmd("pdftotext", "-layout", pdf_path, "-")
    pdf_info = poppler_cmd("pdfinfo", pdf_path)
    pages_match = re.search(r"Pages:\s+(\d+)", pdf_info)
    pages = int(pages_match.group(1)) if pages_match else 0

    defects = []

    # 1. Template version check for main manuscript
    if label == "manuscript":
        if "acmart" not in log_text or "2.21" not in log_text:
            defects.append("acmart v2.21 class banner not found in main.log")

    # 2. Undefined citations / references
    undef_hits = re.findall(
        r"(?im)^.*(?:undefined citations|undefined references|Citation [^\n]+undefined|Reference [^\n]+undefined|Warning--I didn't find a database entry for [^\n]+).*$",
        combined_log,
    )
    if undef_hits:
        defects.extend(f"Unresolved ref/citation: {h.strip()}" for h in undef_hits[:10])

    # 3. Overfull \hbox & Missing character warnings
    overfull_hits = re.findall(r"^Overfull \\hbox.*$", log_text, flags=re.MULTILINE)
    if overfull_hits:
        defects.extend(f"Overfull hbox: {h.strip()}" for h in overfull_hits[:15])

    missing_char_hits = re.findall(r"^Missing character:.*$", log_text, flags=re.MULTILINE)
    if missing_char_hits:
        defects.extend(f"Missing character: {h.strip()}" for h in missing_char_hits[:15])

    # 4. Placeholder tokens in rendered PDF text
    for bad_tok in ("??", "XXXXXX", "nnnnnnn", "0000-0000", "TODO", "FIXME", "Working revision"):
        if bad_tok in pdf_text:
            defects.append(f"Placeholder token '{bad_tok}' appears in {label}.pdf text")

    return {
        "document": label,
        "pages": pages,
        "passed": len(defects) == 0,
        "overfull_hbox_count": len(overfull_hits),
        "missing_character_count": len(missing_char_hits),
        "unresolved_count": len(undef_hits),
        "defects": defects,
    }


def audit_supplement_zip(supp_zip: Path) -> dict[str, Any]:
    """Inspect reproducibility-supplement.zip for broken Markdown links, missing CLI scripts, and path leaks."""
    broken_links = []
    missing_scripts = []
    cluster_leaks = []
    private_violations = []

    link_pat = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    py_cmd_pat = re.compile(r"python(?:3)?(?:\s+-[A-Za-z]+)*\s+([A-Za-z0-9_./-]+\.py)")

    with zipfile.ZipFile(supp_zip, "r") as zf:
        names = set(zf.namelist())
        for name in sorted(names):
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or (set(p.parts) & _FORBIDDEN_SUPP_PARTS):
                private_violations.append({"file": name, "reason": "forbidden_path_component"})
            if name.endswith(_FORBIDDEN_SUPP_SUFFIXES):
                private_violations.append({"file": name, "reason": "forbidden_private_suffix"})

            if name.endswith(".csv"):
                text = zf.read(name).decode("utf-8", errors="replace")
                hdr = next(csv.reader(text.splitlines()), [])
                bad = sorted(set(hdr) & _FORBIDDEN_CSV_COLS)
                if bad:
                    private_violations.append({"file": name, "reason": f"private_columns:{bad}"})

            if name.endswith((".md", ".py", ".sh", ".json", ".txt", ".csv")):
                text = zf.read(name).decode("utf-8", errors="replace")
                leaks = sorted(set(_CLUSTER_RE.findall(text)))
                if leaks:
                    cluster_leaks.append({"file": name, "paths": leaks[:10]})

            if name.endswith(".md"):
                text = zf.read(name).decode("utf-8", errors="replace")
                base = Path(name).parent
                for lbl, target in link_pat.findall(text):
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    clean_t = target.split("#")[0].strip()
                    if not clean_t:
                        continue
                    parts: list[str] = []
                    for seg in (base / clean_t).as_posix().split("/"):
                        if seg in ("", "."):
                            continue
                        if seg == "..":
                            if parts:
                                parts.pop()
                        else:
                            parts.append(seg)
                    norm = "/".join(parts)
                    is_dir = any(n.startswith(norm + "/") for n in names)
                    if norm not in names and not is_dir:
                        broken_links.append({"in": name, "label": lbl, "target": target, "resolved": norm})

                for script_ref in py_cmd_pat.findall(text):
                    cand_root = script_ref.lstrip("./")
                    parts = []
                    for seg in (base / script_ref).as_posix().split("/"):
                        if seg in ("", "."):
                            continue
                        if seg == "..":
                            if parts:
                                parts.pop()
                        else:
                            parts.append(seg)
                    cand_rel = "/".join(parts)
                    if cand_root not in names and cand_rel not in names:
                        missing_scripts.append({"in": name, "script": script_ref})

    passed = (
        len(broken_links) == 0
        and len(missing_scripts) == 0
        and len(cluster_leaks) == 0
        and len(private_violations) == 0
    )
    return {
        "passed": passed,
        "member_count": len(names),
        "has_readme": "README.md" in names,
        "broken_markdown_links": broken_links,
        "missing_cli_scripts": missing_scripts,
        "cluster_path_leaks": cluster_leaks,
        "private_violations": private_violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tectonic", type=Path, default=DEFAULT_TECTONIC)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--manuscript-only",
        action="store_true",
        help="Compile and audit manuscript.pdf (and any existing companion tex) without requiring full supplement.",
    )
    parser.add_argument(
        "--full-gate",
        action="store_true",
        help="Also run verify_leak_free.py --strict and verify_all_metrics.py --strict before certifying bundle.",
    )
    args = parser.parse_args()

    engine = Path(os.environ.get("TECTONIC", str(args.tectonic)))
    if not engine.is_file():
        found = shutil.which("tectonic")
        if found:
            engine = Path(found)
        else:
            print(f"[FAIL] Tectonic binary not found at {engine}", file=sys.stderr)
            return 1

    readonly_status = check_readonly_siblings()
    if not readonly_status["passed"]:
        print(f"[FAIL] Read-only sibling directory violation: {readonly_status['violations']}", file=sys.stderr)
        return 1

    if not (MAN_DIR / "main.tex").is_file():
        print(f"[PENDING] {MAN_DIR / 'main.tex'} does not exist yet.")
        return 1

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stage_parent = REPRO_DIR / "build_stage"
    stage_parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    cache_dir = stage_parent / "tectonic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Seed font/format cache from read-only build cache if available so offline nodes never stall
    ro_cache = get_backbones_archive_root() / "build" / "cache-local"
    if ro_cache.is_dir() and not any(cache_dir.iterdir()):
        shutil.copytree(ro_cache, cache_dir, dirs_exist_ok=True)
    env.update(XDG_CACHE_HOME=str(cache_dir), SOURCE_DATE_EPOCH="1795176000")

    source_items = collect_manuscript_sources()
    source_zip = SUB_DIR / "manuscript-source.zip"

    pdf_audits = {}
    rendered_pages = {}

    with tempfile.TemporaryDirectory(prefix="cleanroom-", dir=stage_parent) as td:
        stage = Path(td)
        # Step 1: Initial source zip -> extract -> compile pass 1 to generate main.bbl cleanly
        write_zip_deterministic(source_zip, source_items)
        pass1_src = stage / "pass1_src"
        with zipfile.ZipFile(source_zip, "r") as zf:
            zf.extractall(pass1_src)
        run_tectonic(engine, pass1_src / "main.tex", stage / "pass1_out", stage / "pass1_wrapper.log", env)

        bbl_file = stage / "pass1_out" / "main.bbl"
        final_source_items = list(source_items)
        if bbl_file.is_file():
            final_source_items.append((bbl_file, "main.bbl"))
        write_zip_deterministic(source_zip, final_source_items)

        # Step 2: Clean-room extract of manuscript-source.zip into fresh directory -> compile final PDF
        fresh_src = stage / "fresh_extract"
        with zipfile.ZipFile(source_zip, "r") as zf:
            zf.extractall(fresh_src)
        final_out = stage / "final_out"
        run_tectonic(engine, fresh_src / "main.tex", final_out, LOG_DIR / "manuscript_tectonic.log", env)

        shutil.copy2(final_out / "main.log", LOG_DIR / "main.log")
        if (final_out / "main.blg").is_file():
            shutil.copy2(final_out / "main.blg", LOG_DIR / "main.blg")
        shutil.copy2(final_out / "main.pdf", SUB_DIR / "manuscript.pdf")
        (LOG_DIR / "manuscript_text.txt").write_text(
            poppler_cmd("pdftotext", "-layout", SUB_DIR / "manuscript.pdf", "-"), encoding="utf-8"
        )

        pdf_audits["manuscript"] = audit_latex_log_and_pdf(
            "manuscript",
            LOG_DIR / "main.log",
            LOG_DIR / "manuscript_tectonic.log",
            SUB_DIR / "manuscript.pdf",
        )
        pngs = render_pdf_to_pngs(SUB_DIR / "manuscript.pdf", RENDER_DIR, "manuscript", dpi=args.dpi)
        rendered_pages["manuscript"] = [str(p.relative_to(main_ROOT)) for p in pngs]

        # Step 3: Compile cover_letter.tex in an isolated staging folder
        for companion in ("cover_letter",):
            comp_tex = SUB_DIR / f"{companion}.tex"
            if not comp_tex.is_file():
                if not args.manuscript_only:
                    pdf_audits[companion] = {"document": companion, "passed": False, "defects": ["Missing .tex file"]}
                continue
            comp_src = stage / f"{companion}_src"
            comp_src.mkdir(parents=True, exist_ok=True)
            # Copy acmart.cls + companion tex into clean staging dir so compilation never touches submission/ intermediates
            if (MAN_DIR / "acmart.cls").is_file():
                shutil.copy2(MAN_DIR / "acmart.cls", comp_src / "acmart.cls")
            shutil.copy2(comp_tex, comp_src / f"{companion}.tex")
            comp_out = stage / f"{companion}_out"
            run_tectonic(
                engine,
                comp_src / f"{companion}.tex",
                comp_out,
                LOG_DIR / f"{companion}_tectonic.log",
                env,
            )
            shutil.copy2(comp_out / f"{companion}.log", LOG_DIR / f"{companion}.log")
            shutil.copy2(comp_out / f"{companion}.pdf", SUB_DIR / f"{companion}.pdf")
            pdf_audits[companion] = audit_latex_log_and_pdf(
                companion,
                LOG_DIR / f"{companion}.log",
                LOG_DIR / f"{companion}_tectonic.log",
                SUB_DIR / f"{companion}.pdf",
            )
            c_pngs = render_pdf_to_pngs(SUB_DIR / f"{companion}.pdf", RENDER_DIR, companion, dpi=args.dpi)
            rendered_pages[companion] = [str(p.relative_to(main_ROOT)) for p in c_pngs]

    if args.manuscript_only:
        ok = all(v["passed"] for v in pdf_audits.values())
        print(json.dumps({"pdf_audits": pdf_audits, "rendered_pages": rendered_pages, "passed": ok}, indent=2))
        return 0 if ok else 1

    # Step 4: Build & audit reproducibility-supplement.zip
    supp_items = collect_supplement_items()
    supp_zip = SUB_DIR / "reproducibility-supplement.zip"
    write_zip_deterministic(supp_zip, supp_items)
    supp_audit = audit_supplement_zip(supp_zip)

    # Also check manuscript-source.zip for cluster path leaks and acmart+Tectonic CMEX brace corruption
    src_leaks = []
    cmex_brace_defects = []
    brace_re = re.compile(r"\\(?:under|over)brace\b")
    with zipfile.ZipFile(source_zip, "r") as zf:
        for member in sorted(zf.namelist()):
            if member.endswith((".tex", ".bib", ".md")):
                txt = zf.read(member).decode("utf-8", errors="replace")
                hits = sorted(set(_CLUSTER_RE.findall(txt)))
                if hits:
                    src_leaks.append({"file": member, "paths": hits})
                if member.endswith(".tex"):
                    for lineno, line in enumerate(txt.splitlines(), 1):
                        clean_line = line.split("%")[0]
                        if brace_re.search(clean_line):
                            cmex_brace_defects.append(
                                f"{member}:{lineno} uses \\underbrace/\\overbrace which renders broken CMEX black bars under acmart+Tectonic"
                            )
    if cmex_brace_defects and "manuscript" in pdf_audits:
        pdf_audits["manuscript"]["defects"].extend(cmex_brace_defects)
        pdf_audits["manuscript"]["passed"] = False

    # Optional full gate (verify_leak_free --strict + verify_all_metrics --strict)
    sub_gates = {}
    if args.full_gate:
        for script_name in ("verify_leak_free.py", "verify_all_metrics.py"):
            proc = subprocess.run(
                [sys.executable, str(REPRO_DIR / script_name), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            sub_gates[script_name] = {"returncode": proc.returncode, "passed": proc.returncode == 0}

    required_artifacts = [
        "manuscript.pdf",
        "manuscript-source.zip",
        "cover_letter.pdf",
        "reproducibility-supplement.zip",
    ]
    missing_artifacts = [a for a in required_artifacts if not (SUB_DIR / a).is_file()]
    artifact_hashes = {a: sha256_file(SUB_DIR / a) for a in required_artifacts if (SUB_DIR / a).is_file()}

    # Step 5: Assemble tsas-submission-package.zip + SHA256SUMS.txt + release_verification.json
    bundle_zip = SUB_DIR / "tsas-submission-package.zip"
    if not missing_artifacts:
        # Write inner checksums for the 5 submission artifacts
        inner_sums = stage_parent / "inner_SHA256SUMS.txt"
        inner_sums.write_text(
            "".join(f"{artifact_hashes[a]}  {a}\n" for a in required_artifacts),
            encoding="utf-8",
        )
        write_zip_deterministic(
            bundle_zip,
            [*[(SUB_DIR / a, a) for a in required_artifacts], (inner_sums, "SHA256SUMS.txt")],
        )
        bundle_sha = sha256_file(bundle_zip)
        sums_lines = [f"{artifact_hashes[a]}  {a}\n" for a in required_artifacts]
        sums_lines.append(f"{bundle_sha}  tsas-submission-package.zip\n")
        (SUB_DIR / "SHA256SUMS.txt").write_text("".join(sums_lines), encoding="utf-8")
    else:
        bundle_sha = None

    all_passed = (
        readonly_status["passed"]
        and len(missing_artifacts) == 0
        and all(v["passed"] for v in pdf_audits.values())
        and supp_audit["passed"]
        and len(src_leaks) == 0
        and all(g["passed"] for g in sub_gates.values())
    )

    verification = {
        "all_passed": all_passed,
        "compiler": subprocess.check_output([str(engine), "--version"], text=True).strip(),
        "template": "acmart 2.21",
        "readonly_siblings_untouched": readonly_status["passed"],
        "pdf_audits": pdf_audits,
        "manuscript_source_files": len(source_items) + 1,
        "manuscript_source_cluster_leaks": src_leaks,
        "supplement_audit": supp_audit,
        "forensic_subgates": sub_gates,
        "rendered_pages": rendered_pages,
        "artifacts_sha256": artifact_hashes,
        "complete_bundle_sha256": bundle_sha,
    }
    (SUB_DIR / "release_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    (REPRO_DIR / "release_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")

    print("=== Clean-Room Packaging & Release Verification Summary ===")
    for name, pa in pdf_audits.items():
        print(f"  [{'PASS' if pa['passed'] else 'FAIL'}] {name}.pdf ({pa.get('pages', 0)} pp)")
        for d in pa.get("defects", []):
            print(f"         (defect) {d}")
    print(
        f"  [{'PASS' if supp_audit['passed'] else 'FAIL'}] reproducibility-supplement.zip "
        f"({supp_audit['member_count']} files)"
    )
    for k in ("broken_markdown_links", "missing_cli_scripts", "cluster_path_leaks", "private_violations"):
        for item in supp_audit[k][:5]:
            print(f"         ({k}) {item}")
    if bundle_sha:
        print(f"  Bundle SHA-256: {bundle_sha}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
