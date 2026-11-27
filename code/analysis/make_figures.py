#!/usr/bin/env python3
"""

Generates five grayscale-safe, TrueType-embedded (Type 42) vector PDFs plus 220-DPI inspection PNGs `:

  1. `fig1_h3_mobility_graph.pdf`:
     Three-panel spatial & systems schematic on genuine Uber H3 resolution-8 hexagonal geometry:
       (a) Observed check-in sequence `v` vs. inferred OSRM higher-order route `a`
           (rho(v,a)=1 on 33.1% NYC / 9.0% Tokyo test days) vs. H3 grid bridge.
       (b) Exact H3 Resolution-8 1-ring (emerald, sqrt(3)*e ~ 0.92 km) and 2-ring (amber, ~ 1.84 km)
           centroid-to-centroid step geometry nested inside a coarser Res-7 parent cell + mobility flows.
       (c) Offline folding of five multi-relational operators into a single dense lookup matrix
           `W_cache` (N x U) for O(nnz(x)*U) linear-time query scoring.

  2. `fig2_gcn_tulhor_architecture.pdf`:
     Architectural schematic of Multi-Relational Grounded GCN-TULHOR aligned with Sec. 3.4 & Props. 3.4-3.5.

  3. `fig3_main_benchmarks_and_ablations.pdf`:
     Two-panel empirical comparison on the [Chronological Later-Day Split]:
       (a) Multi-cohort Macro-F1 benchmark including matched Visits-Only GCN-TULHOR (v) beside
           AttnTUL-H3 and TULMGAT-H3 across check-in and GPS cohorts.
       (b) Paired ablation forest plot (Full GCN-TULHOR minus ablated graph, lexical, & channel controls).

  4. `fig4_spatial_generalization_diagnostics.pdf`:
     Three-panel Topological Regime Laws ("When the Graph Helps") & Retention Diagnostics:
       (a) Enrollment scarcity sweep k in {1, 2, 3, 5, 10, all} days/user (Full vs. w/o GCN & Rewired).
       (b) 1-ring H3 spatial boundary perturbation sweep p in {0, 0.25, 0.50, 0.75, 1.00}.
       (c) Ordered visit retention strata rho(v, a) (<50%, 50-<75%, 75-<100%, 100%).

  5. `fig5_privacy_and_scaling.pdf`:
     Three-panel Human-Mobility Privacy Audit & 9,489-Entity Roster Scaling:
       (a) Planar Geo-Indistinguishability Laplace coordinate noise (0..1,000 m on raw NYC coordinates).
       (b) H3 spatial coarsening (Res 9 -> 6) & sub-daily pseudonym rotation (24 h -> 3 h).
       (c) Roster-scale Macro-F1 & offline `W_cache` sub-millisecond query latency (108..1,082 NYC & 9,489 T-Drive).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import tulbench_paths as _tulbench_paths  # noqa: F401,E402

import h3  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon  # noqa: E402
import numpy as np  # noqa: E402

from compute_statistics_and_tables import (  # noqa: E402
    ANALYSIS_OUT_DIR,
    ARCHIVE_ROOT,
    BACKBONES_ROOT,
    _lcs_len,
    load_cohort_register,
    load_supplemental_csv_summaries,
)
from stats_lib import (  # noqa: E402
    DEFAULT_SEED,
    read_delimited,
    stratified_twoway_accuracy_bands,
)

FIG_DIR = ROOT / "manuscript" / "figures"
PREVIEW_DIR = HERE / "preview_png"

# Grayscale-safe & CVD-safe publication palette
BLUE = "#1d63b8"       # Primary: GCN-TULHOR / Observed Visits
ORANGE = "#d95f02"     # Secondary: Higher-Order OSRM Route
EMERALD = "#128a62"    # 1-ring H3 / Visits-only GCN / Bridge
AMBER = "#c97a00"      # 2-ring H3 / w/o GCN (Identity gamma=0)
VIOLET = "#6241a8"     # Hierarchy / Sparse Dual
CRIMSON = "#c43036"    # Degree-Rewired / Route substitution loss
SLATE = "#4b5563"      # TULMGAT-H3 / Neutral comparator
INK = "#111317"
INK2 = "#45484f"
INK3 = "#7d8087"
GRID = "#e5e4e0"
SURFACE = "#ffffff"


def setup_tsas_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 7.4,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.7,
        "axes.edgecolor": INK3,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def halo_text(ax, x: float, y: float, s: str, **kwargs):
    bbox_cfg = kwargs.pop(
        "bbox",
        dict(boxstyle="round,pad=0.14,rounding_size=0.20", facecolor=(1.0, 1.0, 1.0, 0.90), edgecolor="none"),
    )
    return ax.text(x, y, s, bbox=bbox_cfg, **kwargs)


def _pdf_to_png_via_pdftoppm(pdf_path: Path, png_path: Path, dpi: int = 220) -> None:
    import os
    import shutil
    import subprocess

    prefix = str(png_path.with_suffix(""))
    if shutil.which("pdftoppm"):
        cmd = ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), prefix]
    else:
        default_sif = "/" + "sw/external/containers_other/singularity-latex_latest.sif"
        sif = os.environ.get("TSAS_LATEX_SIF", default_sif)
        bind_root = "/" + ROOT.parts[1]
        cmd = [
            "apptainer", "exec", "--bind", bind_root,
            sif, "pdftoppm", "-png", "-r", str(dpi), "-singlefile",
            str(pdf_path), prefix,
        ]
    subprocess.run(cmd, check=True)


def save_pub_figure(fig: plt.Figure, stem: str, write_pdf: bool = True) -> None:
    import tempfile

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    png_path = PREVIEW_DIR / f"{stem}.png"
    if write_pdf:
        pdf_path = FIG_DIR / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
        print(f"  [PDF] {pdf_path.relative_to(ROOT)}")
        _pdf_to_png_via_pdftoppm(pdf_path, png_path, dpi=220)
        print(f"  [PNG] {png_path.relative_to(ROOT)}")
    else:
        with tempfile.TemporaryDirectory(dir=PREVIEW_DIR) as tmpd:
            tmp_pdf = Path(tmpd) / f"{stem}.pdf"
            fig.savefig(tmp_pdf, bbox_inches="tight", pad_inches=0.03)
            _pdf_to_png_via_pdftoppm(tmp_pdf, png_path, dpi=220)
            print(f"  [PNG-PREVIEW] {png_path.relative_to(ROOT)}")
    plt.close(fig)


# ===========================================================================
# FIGURE 1: Dual-Channel Routing, Exact H3 Lattice Geometry & W_cache Folding
# ===========================================================================

def _latlon_to_local_m(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    r_earth = 6371000.0
    x = math.radians(lon - lon0) * r_earth * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * r_earth
    return x, y


def _hex_poly_m(cell: str, lat0: float, lon0: float) -> np.ndarray:
    verts = h3.cell_to_boundary(cell)
    return np.array([_latlon_to_local_m(lat, lon, lat0, lon0) for lat, lon in verts])


def _hex_center_m(cell: str, lat0: float, lon0: float) -> np.ndarray:
    lat, lon = h3.cell_to_latlng(cell)
    return np.array(_latlon_to_local_m(lat, lon, lat0, lon0))


def build_figure1_h3_mobility_graph() -> None:
    """Renders 3-panel Figure 1: (a) Check-ins vs OSRM Route, (b) Exact H3 1-/2-ring Geometry, (c) W_cache Folding."""
    setup_tsas_style()
    c_origin = h3.latlng_to_cell(40.7549, -73.9840, 8)
    lat0, lon0 = h3.cell_to_latlng(c_origin)
    disk3 = sorted(h3.grid_disk(c_origin, 3))
    centers = {c: _hex_center_m(c, lat0, lon0) for c in disk3}
    polys = {c: _hex_poly_m(c, lat0, lon0) for c in disk3}

    def nearest_cell(target_xy: Tuple[float, float], pool: Optional[Sequence[str]] = None) -> str:
        cand = pool if pool is not None else disk3
        tx, ty = target_xy
        return min(cand, key=lambda c: (centers[c][0] - tx) ** 2 + (centers[c][1] - ty) ** 2)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.04, 1.04, 1.08]}
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.19, wspace=0.07)

    # ---------------- PANEL (a): Dual-Channel Views (rho(v,a)=1: 33.1% NYC, 9.0% TKY) ----------------
    g1 = nearest_cell((-1650.0, -950.0))
    g2 = nearest_cell((-680.0, 520.0))
    g3 = nearest_cell((680.0, 950.0))
    g4 = nearest_cell((1680.0, -780.0))
    g3_nbrs = [c for c in h3.grid_ring(g3, 1) if c in centers]
    g3_shift = min(g3_nbrs, key=lambda c: (centers[c][0] - (centers[g3][0] + 220)) ** 2 + (centers[c][1] - (centers[g3][1] - 750)) ** 2)

    leg1 = list(h3.grid_path_cells(g1, g2))
    leg2 = list(h3.grid_path_cells(g2, g3_shift))
    leg3 = list(h3.grid_path_cells(g3_shift, g4))
    osrm_cells: List[str] = []
    for seg in (leg1, leg2[1:], leg3[1:]):
        for c in seg:
            if not osrm_cells or osrm_cells[-1] != c:
                osrm_cells.append(c)

    bridge_cells = (
        list(h3.grid_path_cells(g1, g2))
        + [g2]
        + list(h3.grid_path_cells(g2, g3))[1:]
        + list(h3.grid_path_cells(g3, g4))[1:]
    )
    anchor_set = {g1, g2, g3, g4}
    osrm_set = set(osrm_cells)
    bridge_only_set = set(bridge_cells) - anchor_set - osrm_set

    for c in disk3:
        poly = polys[c]
        if c in anchor_set:
            fc, ec, lw, hatch = "#dceafa", "#5f93cf", 0.9, ""
        elif c == g3_shift:
            fc, ec, lw, hatch = "#fde4d0", ORANGE, 0.9, "///"
        elif c in osrm_set:
            fc, ec, lw, hatch = "#fff1e4", "#e3a678", 0.65, ""
        elif c in bridge_only_set:
            fc, ec, lw, hatch = "#e5f5ee", "#7cc2a7", 0.65, ""
        else:
            fc, ec, lw, hatch = "#f8f8f7", "#dad9d5", 0.45, ""
        ax_a.add_patch(Polygon(poly, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, hatch=hatch, zorder=1))

    p1 = centers[g1] + np.array([-40.0, 20.0])
    p2a = centers[g2] + np.array([-90.0, 50.0])
    p2b = centers[g2] + np.array([80.0, -40.0])
    p3 = 0.63 * centers[g3] + 0.37 * centers[g3_shift]
    p4 = centers[g4] + np.array([35.0, -20.0])
    obs_pts = np.array([p1, p2a, p2b, p3, p4])
    ax_a.plot(obs_pts[:, 0], obs_pts[:, 1], linestyle="--", linewidth=1.35, color=BLUE, alpha=0.88, zorder=4)
    ax_a.scatter(obs_pts[:, 0], obs_pts[:, 1], s=28, facecolor=BLUE, edgecolor=SURFACE, linewidth=0.8, zorder=6)

    osrm_xy = np.array([centers[c] for c in osrm_cells]) + np.array([0.0, -55.0])
    osrm_xy[0] = p1 + np.array([30.0, -35.0])
    osrm_xy[-1] = p4 + np.array([-30.0, -35.0])
    ax_a.plot(osrm_xy[:, 0], osrm_xy[:, 1], linestyle="-", linewidth=1.85, color=ORANGE, zorder=5)
    ax_a.scatter(osrm_xy[1:-1, 0], osrm_xy[1:-1, 1], marker="s", s=13, facecolor=ORANGE, edgecolor=SURFACE, linewidth=0.45, zorder=5)

    ax_a.add_patch(FancyArrowPatch(
        tuple(p3), tuple(centers[g3_shift] + np.array([0.0, -45.0])),
        arrowstyle="-|>", mutation_scale=7.5, linewidth=0.95, linestyle=":", color=CRIMSON, zorder=7
    ))
    unique_bridge = [bridge_cells[0]] + [c for a, c in zip(bridge_cells, bridge_cells[1:]) if c != a]
    bridge_xy = np.array([centers[c] for c in unique_bridge]) + np.array([0.0, 62.0])
    ax_a.plot(bridge_xy[:, 0], bridge_xy[:, 1], linestyle="-.", linewidth=1.35, color=EMERALD, zorder=4)

    halo_text(ax_a, p1[0], p1[1] - 320, "$g_1$", fontsize=6.4, fontweight="bold", color=BLUE, ha="center", va="top", zorder=8)
    halo_text(ax_a, centers[g2][0] - 360, centers[g2][1] + 350, "$2\\times$ dwell $(g_2,g_2)$\ncollapsed in $a$", fontsize=5.7, color=INK, ha="center", va="bottom", zorder=8)
    halo_text(ax_a, centers[g3][0] + 150, centers[g3][1] + 420, "Road snap $g_3{\\to}g_3'$\n($\\rho{=}1$: 33.1% NYC, 9.0% TKY)", fontsize=5.6, color=CRIMSON, ha="center", va="bottom", zorder=8)
    halo_text(ax_a, p4[0], p4[1] - 320, "$g_4$", fontsize=6.4, fontweight="bold", color=BLUE, ha="center", va="top", zorder=8)

    sb_x0, sb_y0 = -2250.0, -2180.0
    ax_a.plot([sb_x0, sb_x0 + 500.0], [sb_y0, sb_y0], color=INK, linewidth=1.6, zorder=8)
    halo_text(ax_a, sb_x0 + 250.0, sb_y0 + 95.0, "500 m", fontsize=5.8, color=INK2, ha="center", va="bottom", zorder=8)

    ax_a.set_aspect("equal")
    ax_a.set_xlim(-2450, 2450)
    ax_a.set_ylim(-2420, 2420)
    ax_a.axis("off")
    ax_a.set_title("(a) Visits $v$ vs. OSRM Route $a$", loc="left", fontsize=7.6, fontweight="bold", pad=4)

    # ---------------- PANEL (b): Exact H3 Res-8 1-Ring (0.92 km) & 2-Ring (1.84 km) Geometry ----------------
    ring1 = set(h3.grid_ring(c_origin, 1))
    ring2 = set(h3.grid_ring(c_origin, 2))
    parent_r7 = h3.cell_to_parent(c_origin, 7)
    c_r1_demo = min(ring1, key=lambda c: (centers[c][0] - 850) ** 2 + (centers[c][1] - 350) ** 2)
    c_r2_demo = min(ring2, key=lambda c: (centers[c][0] - 1700) ** 2 + (centers[c][1] - 700) ** 2)
    c_unseen = min(ring1, key=lambda c: (centers[c][0] + 650) ** 2 + (centers[c][1] - 550) ** 2)
    c_visit_dst = min(ring2, key=lambda c: (centers[c][0] - 900) ** 2 + (centers[c][1] + 1350) ** 2)

    for c in disk3:
        poly = polys[c]
        if c == c_origin:
            fc, ec, lw, hatch = "#bfd9f8", BLUE, 1.2, ""
        elif c == c_unseen:
            fc, ec, lw, hatch = "#ddf5eb", EMERALD, 1.0, "///"
        elif c in ring1:
            fc, ec, lw, hatch = "#e2f5ed", EMERALD, 0.85, ""
        elif c in ring2:
            fc, ec, lw, hatch = "#fef3db", AMBER, 0.70, ""
        else:
            fc, ec, lw, hatch = "#f8f8f7", "#dad9d5", 0.42, ""
        ax_b.add_patch(Polygon(poly, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, hatch=hatch, zorder=1))

    r7_poly = _hex_poly_m(parent_r7, lat0, lon0)
    ax_b.add_patch(Polygon(r7_poly, closed=True, facecolor="none", edgecolor=VIOLET, linewidth=1.45, linestyle=(0, (4, 2)), zorder=4))

    p0 = centers[c_origin]
    for c1 in ring1:
        pn = centers[c1]
        ax_b.plot([p0[0], pn[0]], [p0[1], pn[1]], color=EMERALD, linewidth=1.05, alpha=0.85, zorder=3)
        ax_b.scatter([pn[0]], [pn[1]], s=15, facecolor=EMERALD if c1 != c_unseen else SURFACE, edgecolor=EMERALD, linewidth=0.85, zorder=5)

    # Exact 2-ring step vector & centroid separation annotations
    p_r1 = centers[c_r1_demo]
    p_r2 = centers[c_r2_demo]
    ax_b.plot([p0[0], p_r2[0]], [p0[1], p_r2[1]], color=AMBER, linewidth=1.35, linestyle="--", zorder=5)
    ax_b.scatter([p_r2[0]], [p_r2[1]], s=20, facecolor=AMBER, edgecolor=SURFACE, linewidth=0.6, zorder=6)

    ax_b.add_patch(FancyArrowPatch(
        tuple(p0), tuple(centers[c_visit_dst]),
        connectionstyle="arc3,rad=-0.22", arrowstyle="-|>", mutation_scale=8.5,
        linewidth=1.4, color=BLUE, zorder=6
    ))
    ax_b.scatter([p0[0]], [p0[1]], s=40, facecolor=BLUE, edgecolor=SURFACE, linewidth=0.9, zorder=7)

    halo_text(ax_b, p0[0] + 60, p0[1] - 70, "$g_0$", fontsize=6.4, fontweight="bold", color=INK, ha="left", va="top", zorder=8)
    halo_text(ax_b, -1080, -1480, "1-ring $0.90$–$0.95$ km", fontsize=5.55, fontweight="bold", color=EMERALD, ha="center", va="top", zorder=8)
    halo_text(ax_b, p_r2[0] - 210, p_r2[1] + 310, "2-ring $1.57$–$1.89$ km", fontsize=5.55, fontweight="bold", color=AMBER, ha="center", va="bottom", zorder=8)
    halo_text(ax_b, centers[c_unseen][0] - 260, centers[c_unseen][1] + 330, "Unseen $V{\\setminus}V_{\\mathrm{train}}$", fontsize=5.65, fontweight="bold", color=EMERALD, ha="center", va="bottom", zorder=8)
    halo_text(ax_b, r7_poly[:, 0].mean() - 300, r7_poly[:, 1].max() + 75, "Logical R7 Parent ($S_{\\mathrm{hier}}$)", fontsize=5.55, fontweight="bold", color=VIOLET, ha="center", va="bottom", zorder=8)
    halo_text(ax_b, centers[c_visit_dst][0] - 120, centers[c_visit_dst][1] - 260, "$S_{\\mathrm{visit}}, S_{\\mathrm{route}}$", fontsize=5.65, fontweight="bold", color=BLUE, ha="center", va="top", zorder=8)

    ax_b.set_aspect("equal")
    ax_b.set_xlim(-2450, 2450)
    ax_b.set_ylim(-2420, 2420)
    ax_b.axis("off")
    ax_b.set_title("(b) H3 Lattice & Typed Operators", loc="left", fontsize=7.6, fontweight="bold", pad=4)

    # ---------------- PANEL (c): Offline Caching & Online Dual-Stream Query Scoring ----------------
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 100)
    ax_c.axis("off")
    ax_c.set_title("(c) Offline Cache & Online Scoring", loc="left", fontsize=7.6, fontweight="bold", pad=4)

    def box_c(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, tc: str = INK) -> None:
        ax_c.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=2.2", facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2))
        ax_c.text(x + w / 2, y + h * (0.68 if sub else 0.50), title, ha="center", va="center", fontsize=6.0, fontweight="bold", color=tc, zorder=4)
        if sub:
            ax_c.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=5.25, color=INK2, linespacing=1.22, zorder=4)

    box_c(3, 72, 94, 21, "Offline Checkpoint Cache (Once)", "$\\widetilde{W}_{\\mathrm{cache}}^{(c)} = W_0^{(c)} + \\sum_\\tau \\mathbf{g}_\\tau{\\odot}(\\gamma_{\\tau,1}^{(c)} S_\\tau + \\gamma_{\\tau,2}^{(c)} S_\\tau^2)W_0^{(c)}$", "#eef4fc", BLUE, BLUE)
    box_c(3, 41, 44, 22, "Folded $s_{\\mathrm{disc}}$ Table", "$\\widetilde{W}_{\\mathrm{cache}}^{(c)} \\in \\mathbb{R}^{N\\times U}$\n$O(\\mathrm{nnz}(\\mathbf{x}){\\cdot}U)$ lookup", "#e6f5ef", EMERALD, EMERALD)
    box_c(53, 41, 44, 22, "Cached R-GCN Table", "$Z_{\\mathrm{node}} \\in \\mathbb{R}^{N\\times d}$\nFeeds online Conformer", "#f4effc", VIOLET, VIOLET)
    box_c(3, 8, 94, 23, "Online Dual-Stream Query Pass", "$s_{\\mathrm{disc}}$ lookup $+$ online $s_{\\mathrm{rel}}$ MLP & Conformer $s_{\\mathrm{seq}}$\n$4.65\\times$–$23.44\\times$ speedup ($0.023$–$0.279\\text{ ms/q}$)", "#fcf8ee", AMBER, "#8a5a00")

    for x_arr in (25.0, 75.0):
        ax_c.add_patch(FancyArrowPatch((x_arr, 71.5), (x_arr, 63.8), arrowstyle="-|>", mutation_scale=8.5, lw=1.05, color=BLUE, zorder=5))
        ax_c.add_patch(FancyArrowPatch((x_arr, 40.5), (x_arr, 31.8), arrowstyle="-|>", mutation_scale=8.5, lw=1.05, color=INK2, zorder=5))

    legend_handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, ls="--", marker="o", ms=4.3, label="Observed visits $v$"),
        Line2D([0], [0], color=ORANGE, lw=1.8, ls="-", marker="s", ms=3.8, label="OSRM route $a$"),
        Patch(facecolor="#e2f5ed", edgecolor=EMERALD, lw=0.8, label="1-ring ($0.90$–$0.95$ km)"),
        Patch(facecolor="#fef3db", edgecolor=AMBER, lw=0.8, label="2-ring ($1.57$–$1.89$ km)"),
        Line2D([0], [0], color=VIOLET, lw=1.4, ls=(0, (4, 2)), label="Logical parent $S_{\\mathrm{hier}}$"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01),
        frameon=True, facecolor="#fafaf9", edgecolor="#dcdbd7", fontsize=6.35, columnspacing=1.0, handlelength=1.8,
    )
    save_pub_figure(fig, "fig1_h3_mobility_graph", write_pdf=True)


# ===========================================================================
# FIGURE 2: Multi-Relational Grounded GCN-TULHOR Architecture
# ===========================================================================

def build_figure2_architecture() -> None:
    """Renders crisp vector schematic of Multi-Relational Grounded GCN-TULHOR aligned with Sec. 3.4 & Props. 3.4-3.5."""
    setup_tsas_style()
    fig, ax = plt.subplots(figsize=(7.10, 4.35))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_card(
        x: float, y: float, w: float, h: float,
        title: str, body: str,
        fc: str, ec: str,
        title_color: str = INK,
        title_fs: float = 6.85,
        body_fs: float = 5.65,
        lw: float = 1.0,
        ls: str = "-",
        title_y_frac: float = 0.78,
        body_y_frac: float = 0.35,
        linespacing: float = 1.30,
    ) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.22,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2
        ))
        ax.text(
            x + w / 2.0, y + h * title_y_frac, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4
        )
        if body:
            ax.text(
                x + w / 2.0, y + h * body_y_frac, body,
                ha="center", va="center", fontsize=body_fs, color=INK2, linespacing=linespacing, zorder=4
            )

    def draw_poly_arrow(pts: Sequence[Tuple[float, float]], color: str = "#4b5563", lw: float = 1.15, ls: str = "-") -> None:
        if len(pts) > 2:
            ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=5)
        ax.add_patch(FancyArrowPatch(
            pts[-2], pts[-1], connectionstyle="arc3,rad=0.0", arrowstyle="-|>",
            mutation_scale=9.0, linewidth=lw, linestyle=ls, color=color, shrinkA=0, shrinkB=0, zorder=5
        ))

    ax.add_patch(FancyBboxPatch((24.4, 37.4), 50.6, 23.2, boxstyle="round,pad=0.25,rounding_size=1.3", facecolor="#f2f7fd", edgecolor="#9ec1e8", linewidth=0.95, zorder=1))
    ax.text(49.7, 58.9, "Stream 1: Specificity-Gated Diffusion & Offline $\\widetilde{W}_{\\mathrm{cache}}$ Folding (Prop. 3.4)", ha="center", va="center", fontsize=6.05, fontweight="bold", color=BLUE, zorder=3)

    ax.add_patch(FancyBboxPatch((24.4, 9.0), 50.6, 25.8, boxstyle="round,pad=0.25,rounding_size=1.3", facecolor="#eef8f4", edgecolor="#8ecab4", linewidth=0.95, zorder=1))
    ax.text(49.7, 33.3, "Stream 2: Seen-Masked R-GCN & Dual-Channel Conformer (Prop. 3.5)", ha="center", va="center", fontsize=6.05, fontweight="bold", color=EMERALD, zorder=3)

    draw_card(
        0.8, 37.8, 20.4, 22.4,
        "Training-Only Typed\nGraph Bank ($\\{S_\\tau\\}_{\\tau\\in\\mathcal{R}}$)",
        "$V = V_{\\mathrm{train}} \\cup \\mathcal{N}_{1,2}^{\\mathrm{H3}}(V_{\\mathrm{train}})$\n"
        "$\\bullet\\; S_{\\mathrm{H3}}^{(1)}, S_{\\mathrm{H3}}^{(2)}$ ($0.92, 1.84$ km)\n"
        "$\\bullet\\; S_{\\mathrm{visit}}$ (IDF check-in flow)\n"
        "$\\bullet\\; S_{\\mathrm{route}}, S_{\\mathrm{hier}}$ (corridor & res $6$–$9$)",
        fc="#eef4fc", ec=BLUE, title_color=BLUE, title_fs=6.7, body_fs=5.6, title_y_frac=0.81, body_y_frac=0.36
    )
    draw_card(
        0.8, 9.4, 20.4, 25.0,
        "Trajectory Query $x$",
        "Observed Visits $v=(g_1,\\dots,g_m)$\n"
        "Higher-Order Route $a=(a_1,\\dots,a_L)$\n"
        "────────────────────\n"
        "Track 1: Anonymous H3 / GPS\n"
        "Track 2: $+$ POI, Cat, $t, \\Delta t$",
        fc="#f7f7f5", ec="#8b8d94", title_color=INK, title_fs=6.8, body_fs=5.65, title_y_frac=0.84, body_y_frac=0.39
    )

    draw_card(
        25.8, 38.8, 19.6, 15.6,
        "Grounded Profiles\n$\\mathbf{x}_v, \\mathbf{x}_e, \\mathbf{x}_r, \\mathbf{x}_{\\mathrm{lex}}$",
        "Sublinear TF–IDF visits,\ndaily anchors & route +\ndonor gate $\\mathbf{g}_\\tau(\\mathbf{m}_g)$\n(fixed per query, non-free)",
        fc=SURFACE, ec="#6d9fd6", title_fs=6.5, body_fs=5.55, title_y_frac=0.77, body_y_frac=0.32
    )
    draw_card(
        47.6, 47.0, 26.2, 7.6,
        "Diffused Transfer $s_{\\mathrm{disc}}(x)$ ($\\widetilde{W}_{\\mathrm{cache}}^{(c)}$)",
        "$\\mathbf{x}_c^\\top \\widetilde{W}_{\\mathrm{cache}}^{(c)} + (\\mathbf{x}_{\\mathrm{lex}}{\\odot}\\boldsymbol{\\beta}_{\\mathrm{blk}})^\\top W_{\\mathrm{lex}} + \\mathbf{b}_{\\mathrm{disc}}$",
        fc=SURFACE, ec=BLUE, title_color=BLUE, title_fs=6.15, body_fs=5.45, title_y_frac=0.72, body_y_frac=0.28, linespacing=1.24
    )
    draw_card(
        47.6, 38.4, 26.2, 7.4,
        "Cross-Fitted Neighbor Kernel $s_{\\mathrm{rel}}(x)$",
        "OOF profiles $P_c^{(-f)}$ & novel $M_{\\mathrm{unseen}}{\\odot}S_\\tau^k P_v$ MLP",
        fc=SURFACE, ec="#4c84cc", title_color=BLUE, title_fs=6.2, body_fs=5.45, title_y_frac=0.70, body_y_frac=0.29, linespacing=1.24
    )

    draw_card(
        25.8, 12.4, 14.2, 16.2,
        "Seen-Masked\nR-GCN ($Z_{\\mathrm{node}}$)",
        "$V_{\\mathrm{train}}$ IDs + $\\mathbf{e}_{\\mathrm{oov}}$\n$+$ metadata $\\mathbf{m}_g$\n$\\downarrow$\n2-Layer R-GCN\n(+ Res-9 Fine R-GCN)",
        fc=SURFACE, ec="#5ab294", title_fs=6.4, body_fs=5.35, title_y_frac=0.80, body_y_frac=0.34, linespacing=1.22
    )
    draw_card(42.0, 21.3, 14.8, 9.1, "Visit Conformer $H_v$", "Self-Attn + Conv1d ($k{=}3$)\n($+\\,\\mathbf{c}_i$ Res-9 / POI / $t$)", fc=SURFACE, ec=BLUE, title_fs=6.4, body_fs=5.4, title_y_frac=0.69, body_y_frac=0.30)
    draw_card(42.0, 10.6, 14.8, 9.1, "Route Conformer $H_a$", "Self-Attn + Conv1d ($k{=}3$)\n(visit overlap $\\psi_{\\mathrm{ov}}$)", fc=SURFACE, ec=ORANGE, title_fs=6.4, body_fs=5.4, title_y_frac=0.69, body_y_frac=0.30)
    draw_card(58.3, 10.6, 15.6, 19.8, "Gated Cross-Attn &\nMulti-Query Pool", "$\\tilde{H}_v = H_v + \\tanh(\\eta_{\\mathrm{ca}})\\,\\mathrm{CA}(H_v,H_a)$\n$+$ Multi-Query Attentive\n& Mean Pool $\\rightarrow \\mathbf{z}_{\\mathrm{seq}}$\n$\\longrightarrow\\; s_{\\mathrm{seq}}(x)$", fc=SURFACE, ec=EMERALD, title_color=EMERALD, title_fs=6.3, body_fs=5.15, title_y_frac=0.81, body_y_frac=0.34, linespacing=1.26)

    draw_card(77.6, 36.4, 21.6, 21.2, "Trajectory-Adaptive\nLogit Gate", "$(g_{\\mathrm{rel}}, g_{\\mathrm{seq}}) = \\mathrm{softplus}(\\mathrm{MLP}_{\\mathrm{gate}}(\\mathbf{s}_q(x)))$\n$f_\\theta(x) = s_{\\mathrm{disc}} + g_{\\mathrm{rel}}\\,s_{\\mathrm{rel}} + 0.35\\,g_{\\mathrm{seq}}\\,s_{\\mathrm{seq}}$\nAdapts to $|v|, |a|$, unseen fraction,\n& visit–route overlap", fc="#fcf8ee", ec="#cfa03c", title_color="#8a6200", title_fs=6.7, body_fs=5.4, title_y_frac=0.80, body_y_frac=0.35, linespacing=1.30)
    draw_card(77.6, 9.6, 21.6, 23.0, "Margin + Contrastive\nSupervision & EMA", "Margin CB-CE $+$ Squared Hinge\n$+$ DeepSup ($s_{\\mathrm{disc}}, s_{\\mathrm{rel}}, s_{\\mathrm{seq}}$)\n$+\\;\\lambda_{\\mathrm{con}}\\,\\mathcal{L}_{\\mathrm{SupCon}}(\\mathbf{z}_{\\mathrm{supcon}}) + \\mathrm{EMA}$\n$\\longrightarrow$ Top-$k$ User & Open-Set Score", fc="#fdf3ef", ec="#d17a58", title_color="#9e3b14", title_fs=6.65, body_fs=5.45, title_y_frac=0.81, body_y_frac=0.35, linespacing=1.32)

    ax.add_patch(FancyBboxPatch((0.8, 1.0), 98.4, 6.2, boxstyle="round,pad=0.2,rounding_size=0.9", facecolor="#f5f5f3", edgecolor="#d0cfcb", linewidth=0.8, linestyle="--", zorder=1))
    ax.text(
        50.0, 4.1,
        "Advances over Prior Work:  (1) TULHOR ST-NOVA (2023) used static routed skip-grams on visits + POI/time without spatial graph propagation;\n"
        "(2) 2025 Preprint bypassed GCN during supervised linking & omitted positional encodings (Prop. A.1).  "
        "GCN-TULHOR grounds diffusion per query & folds $\\widetilde{W}_{\\mathrm{cache}}$ offline.",
        ha="center", va="center", fontsize=5.75, color=INK2, linespacing=1.30, zorder=4
    )

    draw_poly_arrow([(21.4, 56.2), (60.7, 56.2), (60.7, 54.8)], color=BLUE)
    draw_poly_arrow([(11.0, 37.6), (11.0, 36.1), (22.4, 36.1), (22.4, 20.5), (25.6, 20.5)], color=BLUE)
    draw_poly_arrow([(21.4, 32.8), (23.4, 32.8), (23.4, 46.6), (25.6, 46.6)], color=INK2)
    draw_poly_arrow([(21.4, 30.1), (41.8, 30.1)], color=BLUE)
    draw_poly_arrow([(21.4, 10.9), (41.8, 10.9)], color=ORANGE)
    draw_poly_arrow([(45.6, 49.8), (47.4, 49.8)], color=BLUE)
    draw_poly_arrow([(45.6, 42.5), (47.4, 42.5)], color="#4c84cc")
    draw_poly_arrow([(40.2, 24.2), (41.8, 24.2)], color=EMERALD)
    draw_poly_arrow([(40.2, 16.2), (41.8, 16.2)], color=EMERALD)
    draw_poly_arrow([(57.0, 25.5), (58.1, 24.0)], color=BLUE)
    draw_poly_arrow([(57.0, 15.2), (58.1, 16.8)], color=ORANGE)
    draw_poly_arrow([(74.0, 50.8), (77.4, 50.8)], color=BLUE)
    draw_poly_arrow([(74.0, 42.1), (77.4, 44.5)], color="#4c84cc")
    draw_poly_arrow([(74.0, 20.5), (76.1, 20.5), (76.1, 39.8), (77.4, 39.8)], color=EMERALD)
    draw_poly_arrow([(88.4, 36.2), (88.4, 32.8)], color="#9e3b14")

    save_pub_figure(fig, "fig2_gcn_tulhor_architecture", write_pdf=True)


# ===========================================================================
# FIGURE 3: Multi-Cohort Benchmarks (Matched Visits + Dual) & Ablation Forest
# ===========================================================================

def _load_empirical_conditions_and_contrasts() -> Tuple[Dict[Tuple[str, str], Dict[str, object]], List[Dict[str, object]]]:
    cond_map: Dict[Tuple[str, str], Dict[str, object]] = dict(load_supplemental_csv_summaries())
    cond_csv = ANALYSIS_OUT_DIR / "unified_by_condition.csv"
    if cond_csv.exists():
        for r in read_delimited(cond_csv):
            cond_map[(r["cohort"], r["model_id"])] = {
                "cohort": r["cohort"],
                "model_id": r["model_id"],
                "macro_f1_mean": float(r["macro_f1_mean"]),
                "macro_f1_sd": float(r["macro_f1_sd"]) if r.get("macro_f1_sd") not in (None, "") else None,
                "acc1_mean": float(r["acc1_mean"]) if r.get("acc1_mean") not in (None, "") else None,
            }
    boot_rows: List[Dict[str, object]] = []
    boot_csv = ANALYSIS_OUT_DIR / "unified_paired_bootstrap.csv"
    if boot_csv.exists():
        boot_rows = read_delimited(boot_csv)
    return cond_map, boot_rows


def build_figure3_benchmarks_and_ablations() -> bool:
    """Renders Figure 3 with matched Visits-Only GCN-TULHOR, TULMGAT-H3, AttnTUL-H3, Sparse, and Full GCN-TULHOR."""
    cond_map, boot_rows = _load_empirical_conditions_and_contrasts()

    def lookup(cohort: str, aliases: Sequence[str]) -> Optional[Dict[str, object]]:
        for a in aliases:
            if (cohort, a) in cond_map:
                return cond_map[(cohort, a)]
        return None

    if lookup("nyc108_later", ["gcn_vr_full"]) is None:
        print("  [SKIP Fig 3 PDF] Awaiting unified_by_condition.csv")
        return False

    setup_tsas_style()
    cohorts = [
        ("nyc108_later", "NYC-108"),
        ("nyc126_later", "NYC-126\n(Disjoint)"),
        ("tky108_later", "Tokyo-108"),
        ("tky335_later", "Tokyo-335\n(Disjoint)"),
        ("geolife_gps", "GeoLife\nGPS-42"),
        ("rome_taxi", "Rome\nTaxi-308"),
    ]
    series_specs = [
        ("GCN-TULHOR (Full)", ["gcn_vr_full", "gcn_v_full"], BLUE, ""),
        ("GCN-TULHOR (Visits $v$)", ["gcn_v_full"], EMERALD, "//"),
        ("Sparse Dual / TF–IDF", ["sparse_dual_vr", "tfidf_12_visits"], VIOLET, ".."),
        ("TULMGAT-H3", ["tulmgat_h3"], AMBER, "\\\\"),
        ("AttnTUL-H3 (300 st.)", ["attntul_h3_spatial_300", "attntul_h3_spatial_160"], SLATE, "xx"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.15, 3.35), gridspec_kw={"width_ratios": [1.26, 1.00]})
    fig.subplots_adjust(left=0.058, right=0.988, top=0.86, bottom=0.23, wspace=0.48)

    x_base = np.arange(len(cohorts), dtype=float) * 1.24
    n_s = len(series_specs)
    width = 0.185

    for s_idx, (label, aliases, color, hatch) in enumerate(series_specs):
        offsets = x_base + (s_idx - (n_s - 1) / 2.0) * width
        vals, sds, valid_x = [], [], []
        for c_idx, (c_key, _) in enumerate(cohorts):
            # On GPS-only cohorts, skip redundant second bar for Visits-only GCN since Full == Visits-only
            if label == "GCN-TULHOR (Visits $v$)" and c_key in ("geolife_gps", "rome_taxi"):
                continue
            ent = lookup(c_key, aliases)
            if ent is not None:
                valid_x.append(offsets[c_idx])
                vals.append(float(ent["macro_f1_mean"]))
                sds.append(float(ent["macro_f1_sd"]) if ent.get("macro_f1_sd") else 0.0)
        if valid_x:
            ax_a.bar(
                valid_x, vals, width=width * 0.92, facecolor=color, edgecolor=INK,
                linewidth=0.45, alpha=0.89, hatch=hatch, label=label, zorder=3
            )
            ax_a.errorbar(valid_x, vals, yerr=sds, fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.5, zorder=4)

    ax_a.set_xticks(x_base, [lbl for _, lbl in cohorts], fontsize=6.15)
    ax_a.set_xlim(x_base[0] - 0.62, x_base[-1] + 0.62)
    ax_a.set_ylabel("Macro-F1 (%)")
    ax_a.set_ylim(5, 96)
    ax_a.grid(True, axis="y", zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.set_title("(a) Spatial Linking Across Cohorts [Chron. & Rome]", loc="left", fontweight="bold", pad=5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=False, fontsize=6.2, columnspacing=0.8)

    ablation_targets = [
        ("vs. w/o GCN ($\\gamma=0$)", ["gcn_vr_identity"]),
        ("vs. Degree-Rewired", ["gcn_vr_rewired"]),
        ("vs. w/o $s_{\\mathrm{disc}}$ Stream", ["gcn_vr_no_disc"]),
        ("vs. w/o $s_{\\mathrm{seq}}$ Stream", ["gcn_vr_no_seq"]),
        ("vs. Visits Only ($v$)", ["gcn_v_full"]),
        ("vs. Start/End + Route", ["gcn_endpoints_full"]),
        ("vs. Routes Only ($a$)", ["gcn_r_full"]),
        ("vs. Length Control", ["gcn_vv_full"]),
        ("vs. Shuffled Interior", ["gcn_shuffle_full"]),
    ]
    boot_lookup = {
        (r["cohort"], r["comparator_model"]): r
        for r in boot_rows
        if r.get("reference_model") in ("gcn_vr_full", "gcn_tulhor_full")
    }
    active_rows = [
        (lbl, al) for lbl, al in ablation_targets
        if any((c, a) in boot_lookup for c in ("nyc108_later", "tky108_later") for a in al)
    ]
    y_pos = np.arange(len(active_rows), dtype=float)[::-1]
    ax_b.axvline(0.0, color=INK3, linestyle="--", linewidth=0.95, zorder=1)

    for c_key, c_lbl, col, mk, dy in [
        ("nyc108_later", "NYC-108", BLUE, "o", 0.14),
        ("tky108_later", "Tokyo-108", ORANGE, "s", -0.14),
    ]:
        xs, xerr_lo, xerr_hi, ys = [], [], [], []
        for r_idx, (_, aliases) in enumerate(active_rows):
            rec = next((boot_lookup[(c_key, a)] for a in aliases if (c_key, a) in boot_lookup), None)
            if rec is not None:
                d = float(rec["delta_macro_f1_pp"])
                lo = float(rec["boot_lo95_pp"])
                hi = float(rec["boot_hi95_pp"])
                ys.append(y_pos[r_idx] + dy)
                xs.append(d)
                xerr_lo.append(max(0.0, d - lo))
                xerr_hi.append(max(0.0, hi - d))
        if xs:
            ax_b.errorbar(xs, ys, xerr=[xerr_lo, xerr_hi], fmt=mk, color=col, markersize=4.1, elinewidth=1.15, capsize=2.1, label=c_lbl, zorder=4)

    ax_b.set_yticks(y_pos, [lbl for lbl, _ in active_rows], fontsize=6.5)
    ax_b.set_xlabel("$\\Delta$ Macro-F1 (pp, Full $-$ Variant)")
    ax_b.grid(True, axis="x", zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.set_title("(b) Paired Ablation Gains (95% Day CI)", loc="left", fontweight="bold", pad=5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=6.6)

    save_pub_figure(fig, "fig3_main_benchmarks_and_ablations", write_pdf=True)
    return True


# ===========================================================================
# FIGURE 4: Topological Regime Laws ("When the Graph Helps") & Retention
# ===========================================================================

def _compute_retention_and_unseen_diagnostics() -> Dict[str, object]:
    diag_path = ANALYSIS_OUT_DIR / "spatial_diagnostics.json"
    bins = ["<50%", "50–<75%", "75–<100%", "100%"]
    ret_out: Dict[str, object] = {"bins": bins, "cities": {}}
    gcn_root = ROOT / "results" / "gcn_tulhor"

    for city_key, short_city in [("nyc108_later", "NYC-108"), ("tky108_later", "Tokyo-108")]:
        reg = load_cohort_register(city_key)
        test_obs = [r["sequence"].split() for r in reg["test_rows"]]
        test_route = [r["sequence"].split() for r in reg["route_rows"] if r["split"] == "test"]
        fracs = np.array([_lcs_len(v, a) / len(v) for v, a in zip(test_obs, test_route)], dtype=float)
        b_idx = np.searchsorted([0.5, 0.75, 1.0], fracs, side="right")
        counts = [int((b_idx == k).sum()) for k in range(4)]

        train_cells = {c for r in reg["obs_rows"] if r["split"] == "train" for c in r["sequence"].split()}
        has_unseen = np.array([any(c not in train_cells for c in seq) for seq in test_obs], dtype=bool)

        sub_loss, sub_lo, sub_hi = [0.0] * 4, [0.0] * 4, [0.0] * 4
        if gcn_root.is_dir():
            fits_sub = gcn_root / "fits"
            v_preds = sorted(fits_sub.glob(f"{city_key}/v/full/*/predictions.csv"))
            r_preds = sorted(fits_sub.glob(f"{city_key}/r/full/*/predictions.csv"))
            if v_preds and r_preds and reg["ordinal_days"] is not None:
                hv = np.mean([[int(x["pred1"] == x["user"]) for x in read_delimited(p)] for p in v_preds], axis=0)
                hr = np.mean([[int(x["pred1"] == x["user"]) for x in read_delimited(p)] for p in r_preds], axis=0)
                diff_rmv = 100.0 * (hr - hv)
                est_r, lo_r, hi_r, _ = stratified_twoway_accuracy_bands(
                    diff_rmv, b_idx, 4, reg["y_test"], reg["ordinal_days"] // 7, replicates=4000, seed=DEFAULT_SEED
                )
                sub_loss, sub_lo, sub_hi = est_r.tolist(), lo_r.tolist(), hi_r.tolist()

        ret_out["cities"][city_key] = {
            "label": short_city,
            "bin_days": counts,
            "unseen_days": int(has_unseen.sum()),
            "seen_days": int((~has_unseen).sum()),
            "substitution_route_minus_visit_pp": sub_loss,
            "substitution_lo95_pp": sub_lo,
            "substitution_hi95_pp": sub_hi,
        }

    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_d = diag_path.with_suffix(".json.tmp")
    tmp_d.write_text(json.dumps(ret_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_d.replace(diag_path)
    return ret_out


def _compute_length_quartile_diagnostics() -> List[Dict[str, object]]:
    """Computes verified Q1..Q4 trajectory-length Acc@1 (%) on continuous GPS cohorts from predictions.csv."""
    from stats_lib import write_csv_atomic

    fit_csv = ANALYSIS_OUT_DIR / "unified_by_fit.csv"
    if not fit_csv.is_file():
        return []
    fit_rows = read_delimited(fit_csv)
    reg_geo = load_cohort_register("geolife_gps")
    geo_lens = np.array([len(r["sequence"].split()) for r in reg_geo["test_rows"]], dtype=float)
    qs_geo = np.quantile(geo_lens, [0.25, 0.5, 0.75])
    b_geo = np.digitize(geo_lens, qs_geo, right=True)

    rome_bins_cache: Dict[int, np.ndarray] = {}
    for sp_i in range(5):
        npz_p = ARCHIVE_ROOT / f"campaign/benchmarks/private/data/rome_s{sp_i}_r0/test.npz"
        if npz_p.is_file():
            with np.load(npz_p, allow_pickle=False) as z:
                if "lengths" in z:
                    rlens = z["lengths"]
                elif "offsets" in z:
                    rlens = np.diff(z["offsets"])
                else:
                    rlens = np.array([len(x) for x in z["tokens"]])
            qs_r = np.quantile(rlens, [0.25, 0.5, 0.75])
            rome_bins_cache[sp_i] = np.digitize(rlens, qs_r, right=True)

    out_rows: List[Dict[str, object]] = []
    for coh_target in ("rome_taxi", "geolife_gps"):
        for mid in ("gcn_v_full", "tfidf_12_visits", "tulmgat_h3", "attntul_h3_spatial_300", "tuler_bilstm"):
            sub = [r for r in fit_rows if r["cohort"] == coh_target and r["model_id"] == mid]
            if not sub:
                continue
            q_accs: List[List[float]] = [[] for _ in range(4)]
            for fr in sub:
                pp = ROOT / fr["predictions_relpath"]
                if not pp.is_file():
                    continue
                prows = read_delimited(pp)
                hits = np.array([100.0 * (pr["pred1"] == pr["user"]) for pr in prows], dtype=float)
                if coh_target == "geolife_gps":
                    b_idx = b_geo
                else:
                    sp_i = int(str(fr["split_partition"]).removeprefix("rome_taxi_s"))
                    if sp_i not in rome_bins_cache:
                        continue
                    b_idx = rome_bins_cache[sp_i]
                for qk in range(4):
                    q_accs[qk].append(float(hits[b_idx == qk].mean()))
            if all(len(x) > 0 for x in q_accs):
                for qk in range(4):
                    arr = np.array(q_accs[qk], dtype=float)
                    out_rows.append({
                        "cohort": coh_target,
                        "model_id": mid,
                        "quartile": f"Q{qk + 1}",
                        "quartile_idx": qk + 1,
                        "seeds": len(arr),
                        "acc1_pct_mean": round(float(arr.mean()), 2),
                        "acc1_pct_sd": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
                    })
    if out_rows:
        write_csv_atomic(ANALYSIS_OUT_DIR / "length_quartile_diagnostics.csv", out_rows)
    return out_rows


def build_figure4_spatial_diagnostics() -> bool:
    """Renders 2x2 Figure 4: (a) k=1 & Streaming Cold-Start Gains, (b) 1-Ring Shift Law, (c) GPS Length Quartiles, (d) Retention Strata."""
    diag = _compute_retention_and_unseen_diagnostics()
    lq_rows = _compute_length_quartile_diagnostics()
    sc_csv = ANALYSIS_OUT_DIR / "tsas_enrollment_scarcity.csv"
    pt_csv = ANALYSIS_OUT_DIR / "tsas_spatial_perturbation.csv"
    boot_csv = ANALYSIS_OUT_DIR / "unified_paired_bootstrap.csv"
    if not sc_csv.is_file() or not pt_csv.is_file():
        print("  [SKIP Fig 4 PDF] Awaiting tsas_enrollment_scarcity.csv and tsas_spatial_perturbation.csv")
        return False

    sc_rows = read_delimited(sc_csv)
    pt_rows = read_delimited(pt_csv)
    boot_rows = read_delimited(boot_csv) if boot_csv.is_file() else []

    setup_tsas_style()
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(7.15, 4.75))
    fig.subplots_adjust(left=0.18, right=0.988, top=0.93, bottom=0.14, wspace=0.30, hspace=0.50)

    # Panel (a): Cold-Start Scarcity (k=1 day/user) & 800-User Causal Streaming Topology Gains (horizontal bars)
    sc_lookup = {(r["cohort"], r["input_mode"], r["k_days_label"], r["model"]): r for r in sc_rows}
    boot_map = {(r["cohort"], r["reference_model"], r["comparator_model"]): r for r in boot_rows}

    cold_bars: List[Tuple[str, float, float, float, str]] = []
    r_nv = sc_lookup.get(("nyc108_later", "v", "1", "full"))
    if r_nv:
        cold_bars.append(("NYC $k{=}1$ ($v$ vs. Rew.)", float(r_nv["delta_vs_rewired_pp"]), float(r_nv["lo95_vs_rewired_pp"]), float(r_nv["hi95_vs_rewired_pp"]), EMERALD))
    r_nvr = sc_lookup.get(("nyc108_later", "vr", "1", "full"))
    if r_nvr:
        cold_bars.append(("NYC $k{=}1$ ($v{+}a$ vs. $\\gamma{=}0$)", float(r_nvr["delta_vs_identity_pp"]), float(r_nvr["lo95_vs_identity_pp"]), float(r_nvr["hi95_vs_identity_pp"]), BLUE))
    r_tv = sc_lookup.get(("tky108_later", "v", "1", "full"))
    if r_tv:
        cold_bars.append(("TKY $k{=}1$ ($v$ vs. $\\gamma{=}0$)", float(r_tv["delta_vs_identity_pp"]), float(r_tv["lo95_vs_identity_pp"]), float(r_tv["hi95_vs_identity_pp"]), ORANGE))
    r_tvr = sc_lookup.get(("tky108_later", "vr", "1", "full"))
    if r_tvr:
        cold_bars.append(("TKY $k{=}1$ ($v{+}a$ vs. $\\gamma{=}0$)", float(r_tvr["delta_vs_identity_pp"]), float(r_tvr["lo95_vs_identity_pp"]), float(r_tvr["hi95_vs_identity_pp"]), AMBER))
    b_mnyc = boot_map.get(("miles_foursquare_NYC", "gcn_stream_full", "gcn_stream_identity"))
    if b_mnyc:
        cold_bars.append(("NYC-800 Stream vs. $\\gamma{=}0$", float(b_mnyc["delta_macro_f1_pp"]), float(b_mnyc["boot_lo95_pp"]), float(b_mnyc["boot_hi95_pp"]), VIOLET))
    b_mtky = boot_map.get(("miles_foursquare_TKY", "gcn_stream_full", "gcn_stream_identity"))
    if b_mtky:
        cold_bars.append(("TKY-800 Stream vs. $\\gamma{=}0$", float(b_mtky["delta_macro_f1_pp"]), float(b_mtky["boot_lo95_pp"]), float(b_mtky["boot_hi95_pp"]), SLATE))

    ax_a.axvline(0.0, color=INK3, lw=0.85, ls="--", zorder=1)
    yc = np.arange(len(cold_bars), dtype=float)[::-1]
    for idx_c, (clbl, dval, lo, hi, col) in enumerate(cold_bars):
        ax_a.barh(yc[idx_c], dval, height=0.60, facecolor=col, edgecolor=INK, lw=0.45, alpha=0.88, zorder=3)
        ax_a.errorbar(dval, yc[idx_c], xerr=[[max(0.0, dval - lo)], [max(0.0, hi - dval)]], fmt="none", ecolor=INK, elinewidth=0.95, capsize=2.1, zorder=4)
    ax_a.set_yticks(yc, [b[0] for b in cold_bars], fontsize=6.15)
    ax_a.set_xlim(-0.15, 3.30)
    ax_a.set_xlabel("$\\Delta$ Macro-F1 (pp, 95% CI)", fontsize=6.9)
    ax_a.set_title("(a) Cold-Start ($k{=}1$) & Streaming Gains", loc="left", fontweight="bold", pad=4)
    ax_a.grid(True, axis="x", zorder=0)
    ax_a.set_axisbelow(True)

    # Panel (b): 1-Ring Spatial Boundary Shift Sweep p in {0, 0.25, 0.50, 0.75, 1.00}
    p_vals = [0, 25, 50, 75, 100]
    xp = np.array([0.0, 0.25, 0.50, 0.75, 1.00])
    pt_lookup = {(r["cohort"], int(r["shift_pct"]), r["model"]): r for r in pt_rows}

    for m_key, m_lbl, col, ls, mk in [
        ("full", "GCN-TULHOR (Full)", BLUE, "-", "o"),
        ("identity", "w/o GCN ($\\gamma=0$)", AMBER, "--", "s"),
        ("rewired", "Degree-Rewired", CRIMSON, "-.", "^"),
        ("sparse", "Sparse TF–IDF", VIOLET, ":", "D"),
    ]:
        ys_p = []
        valid_xp = []
        for pv, x_val in zip(p_vals, xp):
            rn = pt_lookup.get(("nyc108_later", pv, m_key))
            rt = pt_lookup.get(("tky108_later", pv, m_key))
            if rn and rt:
                valid_xp.append(x_val)
                ys_p.append(0.5 * (float(rn["macro_f1_pct_mean"]) + float(rt["macro_f1_pct_mean"])))
            elif rn:
                valid_xp.append(x_val)
                ys_p.append(float(rn["macro_f1_pct_mean"]))
        if valid_xp:
            ax_b.plot(valid_xp, ys_p, linestyle=ls, marker=mk, markersize=4.0, lw=1.35, color=col, label=m_lbl, zorder=4 if m_key == "full" else 3)

    ax_b.set_xticks(xp, ["0", "0.25", "0.50", "0.75", "1.0"])
    ax_b.set_xlabel("1-ring H3 shift probability $p$", fontsize=6.9)
    ax_b.set_ylabel("Mean Macro-F1 (%, NYC & TKY)")
    ax_b.set_title("(b) 1-Ring H3 Boundary-Shift Tolerance", loc="left", fontweight="bold", pad=4)
    ax_b.grid(True, axis="y", zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=5.85)

    # Panel (c): Trajectory-Length Quartile Scaling on Rome Taxi-308 Continuous GPS
    lq_map = {(r["cohort"], r["model_id"], int(r["quartile_idx"])): r for r in lq_rows}
    xq = np.arange(4, dtype=float)
    for m_id, m_lbl, col, ls, mk in [
        ("gcn_v_full", "GCN-TULHOR (Ours)", BLUE, "-", "o"),
        ("tfidf_12_visits", "TF–IDF (1,2)", VIOLET, ":", "D"),
        ("tulmgat_h3", "TULMGAT-H3", AMBER, "-.", "^"),
        ("tuler_bilstm", "TULER-BiLSTM", CRIMSON, "--", "s"),
        ("attntul_h3_spatial_300", "AttnTUL-H3 (300 st.)", SLATE, (0, (3, 1, 1, 1)), "v"),
    ]:
        ys_q = [float(lq_map[("rome_taxi", m_id, q_i)]["acc1_pct_mean"]) for q_i in (1, 2, 3, 4) if ("rome_taxi", m_id, q_i) in lq_map]
        if len(ys_q) == 4:
            ax_c.plot(xq, ys_q, linestyle=ls, marker=mk, markersize=3.9, lw=1.3, color=col, label=m_lbl, zorder=4 if m_id == "gcn_v_full" else 3)
    ax_c.set_xticks(xq, ["Q1 (Short)", "Q2", "Q3", "Q4 (Long)"], fontsize=6.2)
    ax_c.set_ylim(0, 72)
    ax_c.set_xlabel("Trajectory-length quartile (Rome-308 GPS)", fontsize=6.9)
    ax_c.set_ylabel("Test Acc@1 (%)")
    ax_c.set_title("(c) GPS Length Quartiles [Rome 5-Split]", loc="left", fontweight="bold", pad=4)
    ax_c.grid(True, axis="y", zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False, fontsize=5.75, columnspacing=0.6)

    # Panel (d): Ordered Visit Retention Strata rho(v,a) (<50%, 50-<75%, 75-<100%, 100%)
    bins_short = ["<50%", "50–<75%", "75–<100%", "100%"]
    xb = np.arange(4, dtype=float)
    ax_d.axhline(0.0, color=INK3, lw=0.85, ls="--", zorder=1)
    nyc_c = diag["cities"]["nyc108_later"]
    tky_c = diag["cities"]["tky108_later"]

    for cdata, col, mk, dx, lbl in [
        (nyc_c, BLUE, "o-", -0.09, "NYC-108 ($N{=}1{,}334$)"),
        (tky_c, ORANGE, "s--", 0.09, "Tokyo-108 ($N{=}1{,}839$)"),
    ]:
        adv_y = -np.array(cdata["substitution_route_minus_visit_pp"])
        adv_lo = -np.array(cdata["substitution_hi95_pp"])
        adv_hi = -np.array(cdata["substitution_lo95_pp"])
        ax_d.errorbar(
            xb + dx, adv_y,
            yerr=[np.maximum(0, adv_y - adv_lo), np.maximum(0, adv_hi - adv_y)],
            fmt=mk, color=col, markersize=4.1, lw=1.25, capsize=2.1, label=lbl, zorder=4
        )

    tick_labels = [f"{b}\n({n1}/{n2})" for b, n1, n2 in zip(bins_short, nyc_c["bin_days"], tky_c["bin_days"])]
    ax_d.set_xticks(xb, tick_labels, fontsize=5.9)
    ax_d.set_xlim(-0.45, 3.45)
    ax_d.set_ylabel("Visit $-$ Route Acc@1 (pp)")
    ax_d.set_xlabel("Ordered retention $\\rho(v,a)$ (NYC/TKY)", fontsize=6.8)
    ax_d.set_title("(d) Retention $\\rho(v,a)$ Strata [Chron.]", loc="left", fontweight="bold", pad=4)
    ax_d.grid(True, axis="y", zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False, fontsize=6.0)

    save_pub_figure(fig, "fig4_spatial_generalization_diagnostics", write_pdf=True)
    return True


# ===========================================================================
# FIGURE 5: Mobility Privacy Audit & 9,489-Entity Roster Scaling
# ===========================================================================

def build_figure5_privacy_and_scaling() -> bool:
    """Renders 3-panel Figure 5: (a) Laplace Coordinate Noise, (b) Coarsening & Pseudonym Rotation, (c) Roster Scaling."""
    pv_csv = ANALYSIS_OUT_DIR / "tsas_privacy_audit.csv"
    sc_csv = ANALYSIS_OUT_DIR / "tsas_roster_scaling.csv"
    if not pv_csv.is_file() or not sc_csv.is_file():
        print("  [SKIP Fig 5 PDF] Awaiting tsas_privacy_audit.csv and tsas_roster_scaling.csv")
        return False

    pv_rows = read_delimited(pv_csv)
    sc_rows = read_delimited(sc_csv)
    pv_map = {(r["defense"], r["cohort"], r["param"], r["model"]): r for r in pv_rows}
    sc_map = {(r["cohort"], r["model"]): r for r in sc_rows}

    setup_tsas_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.02, 1.02, 1.15]})
    fig.subplots_adjust(left=0.062, right=0.945, top=0.85, bottom=0.26, wspace=0.38)

    # Panel (a): Planar Geo-Indistinguishability Laplace Noise on Raw NYC Coordinates
    b_params = ["0m", "50m", "100m", "250m", "500m", "1000m"]
    xb = np.arange(len(b_params), dtype=float)
    for m_key, m_lbl, col, ls, mk in [
        ("full", "GCN-TULHOR (Full)", BLUE, "-", "o"),
        ("identity", "w/o GCN ($\\gamma=0$)", AMBER, "--", "s"),
        ("sparse", "Sparse TF–IDF", VIOLET, ":", "D"),
    ]:
        ys, xs_ok = [], []
        for idx_b, bp in enumerate(b_params):
            rec = pv_map.get(("laplace_noise", "nyc108_raw", bp, m_key))
            if rec:
                xs_ok.append(xb[idx_b])
                ys.append(float(rec["macro_f1_pct_mean"]))
        if xs_ok:
            ax_a.plot(xs_ok, ys, linestyle=ls, marker=mk, markersize=4.0, lw=1.35, color=col, label=m_lbl, zorder=4 if m_key == "full" else 3)

    ax_a.set_xticks(xb, ["0", "50", "100", "250", "500", "1k"], fontsize=6.4)
    ax_a.set_xlabel("Laplace scale $b$ (m, NYC raw coords)", fontsize=6.9)
    ax_a.set_ylabel("Residual Linkability Macro-F1 (%)")
    ax_a.set_title("(a) Laplace Coord. Noise", loc="left", fontweight="bold", pad=5)
    ax_a.grid(True, axis="y", zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, fontsize=6.1)

    # Panel (b): H3 Spatial Coarsening (Res 9 -> 6): Full GCN-TULHOR vs. Sparse TF-IDF
    res_params = ["res9", "res8", "res7", "res6"]
    xr = np.arange(4, dtype=float)
    for c_tag, c_lbl, col, mk in [("nyc108", "NYC", BLUE, "o"), ("tky108", "TKY", ORANGE, "s")]:
        y_full = [float(pv_map[("coarsening", c_tag, rp, "full")]["macro_f1_pct_mean"]) for rp in res_params if ("coarsening", c_tag, rp, "full") in pv_map]
        if len(y_full) == 4:
            ax_b.plot(xr, y_full, linestyle="-", marker=mk, markersize=4.0, lw=1.35, color=col, label=c_lbl + " GCN-TULHOR", zorder=4)
        y_sp = [float(pv_map[("coarsening", c_tag, rp, "sparse")]["macro_f1_pct_mean"]) for rp in res_params if ("coarsening", c_tag, rp, "sparse") in pv_map]
        if len(y_sp) == 4:
            ax_b.plot(xr, y_sp, linestyle=":", marker=mk, markersize=3.5, lw=1.1, color=col, alpha=0.72, label=c_lbl + " Sparse TF–IDF", zorder=3)

    ax_b.set_xticks(xr, ["Res 9\n(0.11)", "Res 8\n(0.74)", "Res 7\n(5.16)", "Res 6\n(36.1)"], fontsize=6.0)
    ax_b.set_xlabel("H3 resolution (area $\\mathrm{km}^2$)", fontsize=6.9)
    ax_b.set_ylabel("Residual Linkability Macro-F1 (%)")
    ax_b.set_title("(b) H3 Spatial Coarsening", loc="left", fontweight="bold", pad=5)
    ax_b.grid(True, axis="y", zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=5.75, columnspacing=0.6)

    # Panel (c): Roster Scaling (108 -> 335 -> 800 -> 1,082 NYC & 9,489 T-Drive) + Cached Latency
    sc_order = [
        ("nyc_roster_108", "108\nNYC"),
        ("nyc_roster_335", "335\nNYC"),
        ("nyc_roster_800", "800\nNYC"),
        ("nyc_roster_1082", "1,082\nNYC"),
        ("tdrive_9489", "9,489\nT-Drive"),
    ]
    xs_sc = np.arange(len(sc_order), dtype=float)
    f1_full, f1_sp, lat_cached, lat_unfold, x_valid, lbl_valid = [], [], [], [], [], []
    for idx_s, (ck, slbl) in enumerate(sc_order):
        rf = sc_map.get((ck, "full"))
        rs = sc_map.get((ck, "sparse"))
        if rf and rs:
            x_valid.append(xs_sc[idx_s])
            lbl_valid.append(slbl)
            f1_full.append(float(rf["macro_f1_pct_mean"]))
            f1_sp.append(float(rs["macro_f1_pct_mean"]))
            lat_cached.append(float(rf["cached_infer_ms_per_query"]))
            lat_unfold.append(float(rf["unfolded_infer_ms_per_query"]))

    if x_valid:
        xv_arr = np.array(x_valid)
        ax_c.bar(xv_arr - 0.16, f1_full, width=0.30, facecolor=BLUE, edgecolor=INK, lw=0.5, label="GCN-TULHOR F1")
        ax_c.bar(xv_arr + 0.16, f1_sp, width=0.30, facecolor=VIOLET, edgecolor=INK, lw=0.5, hatch="..", label="Sparse F1")
        ax_c.set_xticks(xv_arr, lbl_valid, fontsize=6.0)
        ax_c.set_ylabel("Macro-F1 (%)")
        ax_c.set_ylim(0, 96)
        ax_c.grid(True, axis="y", zorder=0)
        ax_c.set_axisbelow(True)

        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.spines["right"].set_edgecolor(EMERALD)
        ax_c2.tick_params(axis="y", colors=EMERALD, labelsize=6.3)
        ax_c2.plot(xv_arr, lat_cached, "D-", color=EMERALD, markersize=3.8, lw=1.25, label="Cached ms/q")
        ax_c2.set_ylabel("Cached Latency (ms/q)", color=EMERALD, fontsize=7.1)
        ax_c2.set_ylim(0, max(0.25, max(lat_cached) * 1.65))

        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=5.85, columnspacing=0.6)

    ax_c.set_title("(c) Roster Scaling ($U{\\leq}9{,}489$)", loc="left", fontweight="bold", pad=5)

    save_pub_figure(fig, "fig5_privacy_and_scaling", write_pdf=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schematics-only", action="store_true", help="Render Figs 1 & 2 immediately")
    args = parser.parse_args()

    print("Rendering Figure 1 (H3 Geometry, Dual-Channel & Offline W_cache Folding)...")
    build_figure1_h3_mobility_graph()
    print("Rendering Figure 2 (GCN-TULHOR Architecture)...")
    build_figure2_architecture()
    if not args.schematics_only:
        print("Rendering Figure 3 (Benchmarks & Ablations)...")
        build_figure3_benchmarks_and_ablations()
        print("Rendering Figure 4 (Topological Regime Laws & Retention)...")
        build_figure4_spatial_diagnostics()
        print("Rendering Figure 5 (Mobility Privacy Audit & Roster Scaling)...")
        build_figure5_privacy_and_scaling()


if __name__ == "__main__":
    main()
