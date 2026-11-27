# GCN-TULHOR: Multi-Relational Graph Convolution and Higher-Order H3 Flows for Trajectory-User Linking



**Authors:** Pranav Gupta, Khoa Tran, Arian Haghparast and Manos Papagelis (*Lassonde School of Engineering, York University*)

---

## Overview

**GCN-TULHOR** resolves two fundamental structural pitfalls in spatial trajectory-user linking (TUL) across sparse check-in sequences and continuous GPS traces:

1. **Typed Dual-Channel Supplementation vs. Route Substitution:** Road-network routing (OSRM) bridges multi-kilometer gaps between discrete check-ins across H3 hexagonal grids, but substituting routes directly for check-ins collapses consecutive repeat dwells and shifts boundary cells (`ρ(v, a) = 1` on only `33.1%` of NYC-108 and `9.0%` of Tokyo-108 chronological test days). **GCN-TULHOR** preserves observed visits `v` in a dedicated anchor channel while attending selectively to higher-order corridors `a` in a second typed channel.
2. **Grounded Multi-Relational Diffusion & Offline Checkpoint Caching:** Applying a linear graph filter `T = (1 - γ)I + γS` to an unconstrained token table collapses algebraically (`E = T⁻¹E'`) on seen cells while leaving unseen ring cells ungrounded. **GCN-TULHOR** constructs strictly training-derived operators over spherical **1-ring and 2-ring H3 adjacency** (`S_H3^(1)`, `S_H3^(2)`), **multi-resolution H3 hierarchy** (`S_hier`, Res 6–9), **IDF-weighted visit transitions** (`S_visit`), and **higher-order corridor flows** (`S_route`), coupling:
   - **Stream 1 (Grounded Multi-Hop Diffusion & Cross-Fitted Neighbor Kernel):** Propagates query-specific visitation, daily-anchor, and route activations through specificity-gated multi-hop filters, folding all five operators offline into `W_cache ∈ ℝ^(N × U)` for `O(nnz(x) · U)` scoring with zero query-time graph traversal.
   - **Stream 2 (Dual-Channel Relational-GCN Conformer Cross-Attention):** Precomputes seen-masked, metadata-grounded 2-layer Relational-GCN states `Z_node ∈ ℝ^(N × d)` offline to feed separate visit and route Conformers coupled via gated visit-to-route cross-attention and multi-query attentive pooling (`4.65×–23.44×` faster dual-stream inference, `0.023–0.279 ms/query` across `108–9,489` entities).

---

## Key Results Summary

### 1. Spatial-Only & Multi-Scale Linking (Macro-F1 %)

| Benchmark Split | Users / Entities | Best Neural Baseline | Sparse Baseline | **GCN-TULHOR (Ours)** | Gain vs. Best Neural |
|---|---:|---:|---:|---:|---:|
| **NYC-108** *(Visits `v`)* | 108 | 77.78 (`TULMGAT-H3`) | 85.81 | **84.79 ± 0.57** | **+7.01 pp** *(+9.02 vs. `AttnTUL-H3`)* |
| **NYC-108** *(Dual `v+a`)* | 108 | 77.78 (`TULMGAT-H3`) | 86.93 | **86.73 ± 0.64** *(96.43% Acc@5)* | **+8.95 pp** |
| **NYC-108** *(Multi-Scale `Res 8+9 + a`)* | 108 | 77.78 (`TULMGAT-H3`) | 86.93 *(Res 8)* | **88.23 ± 0.66** | **+10.45 pp** *(+1.31 vs. Res 8 Sparse)* |
| **NYC-126 Disjoint** *(Multi-Scale `Res 8+9 + a`)* | 126 | 62.66 (`TULMGAT-H3`) | 77.55 *(Res 8+9)* | **78.43 ± 0.82** | **+15.77 pp** *(+4.76 vs. Res 8 Sparse)* |
| **Tokyo-108** *(Dual `v+a`)* | 108 | 78.33 (`TULMGAT-H3`) | 82.53 | **84.25 ± 0.35** | **+5.92 pp** *(**+1.72 pp** vs. Sparse)* |
| **Tokyo-335 Disjoint** *(Dual `v+a`)* | 335 | 50.07 (`TULMGAT-H3`) | 57.07 | **58.89 ± 0.44** | **+8.82 pp** *(**+1.82 pp** vs. Sparse)* |
| **Public Tokyo R7** *(Dual `v+a`)* | 108 | — | 76.19 | **78.25 ± 0.21** | **+2.06 pp** vs. Sparse |
| **Rome Taxi-308** *(5-Split Continuous GPS)* | 308 | 15.77 (`MainTUL`) | 45.41 | **52.61 ± 1.18** | **+36.84 pp** *(**+7.20 pp** vs. Sparse)* |
| **Beijing T-Drive-9,489** *(Fleet GPS)* | 9,489 | — | 17.98 *(2.010 ms/q)* | **21.68 ± 0.23** *(**0.279 ms/q**)* | **+3.70 pp** *(**7.19×** faster)* |

### 2. Causal 800-User Cold-Start Streaming, Context-Enriched POI+Time, & Open-Set Rejection

- **Causal 800-User Online Streaming (`MiLES` Protocol):** **55.40%** Macro-F1 on `NYC-800` and **59.71%** on `Tokyo-800`, outperforming *Online Sparse TF–IDF* by **+4.18 pp** / **+3.88 pp** and upstream *MiLES (Multi-Scale Hex + T3S)* by **+43.04 pp** / **+39.65 pp**.
- **Context-Enriched Linking (`v + POI + Time`):** **91.64%** Macro-F1 (`92.70%` Acc@1) on `NYC-108` and **88.99%** (`90.48%` Acc@1) on `Tokyo-108`, outperforming all dedicated neural, contrastive, mutual-distillation, and LoRA-tuned 1B–12B LLM comparators by **+4.62 pp** and **+3.35 pp**.
- **Open-Set Unknown-User Rejection (`15%` Unseen Intruders):** Improves open-set AUROC across all three cohorts (`91.19%` NYC-108, `88.91%` Tokyo-108, `74.98%` Tokyo-335) and cuts `FPR@95%TPR` by **12.03 pp** in Tokyo-108 (`65.22% → 53.20%`).
- **Spatial Mobility Privacy Robustness:** Under `1,000 m` planar Geo-Indistinguishability Laplace coordinate perturbation, multi-relational H3 diffusion retains **33.66%** Macro-F1 (`62.02%` Acc@5) vs. `26.42%` for exact-cell sparse baselines (**+7.24 pp**) and `25.30%` for graph-free controls (**+8.36 pp**).

Full summary tables are provided in [`results/`](results/).

---

## Repository Structure

```text
GCN-TULHOR/
├── code/
│   ├── tulbench_paths.py               # Environment-configurable dataset path resolver
│   └── gcn_tulhor/
│       ├── data_loader.py              # Leak-free dataset & split loader (SHA-256 verified)
│       ├── graph_builder.py            # Training-only H3 1-/2-ring, hierarchy, visit, & corridor operators
│       ├── model.py                    # Dual-Stream Grounded GCN-TULHOR & offline W_cache / Z_node caching
│       ├── train_and_eval.py           # Validation-locked training, EMA checkpointing, & evaluation CLI
│       ├── miles_streaming.py          # Causal 800-user prequential online streaming GCN-TULHOR
│       └── run_tsas_studies.py         # Cold-start scarcity, 1-ring shift, open-set, scaling, & privacy studies
├── examples/
│   └── quickstart_demo.py              # 5-second self-contained synthetic H3 demo (zero downloads needed)
├── results/                            # Clean aggregate CSVs matching the manuscript tables & figures
├── requirements.txt
└── LICENSE
```

---

## Installation & 5-Second Quickstart

```bash
git clone https://github.com/pranavgupta0001/GCN-TULHOR.git
cd GCN-TULHOR
pip install -r requirements.txt

# Run a 5-second end-to-end demo over real Manhattan H3 hexagons (no external dataset required):
# builds multi-relational H3 operators, trains GCN-TULHOR, and verifies offline W_cache + Z_node caching
python examples/quickstart_demo.py
```

---

## Training & Reproducing Benchmarks

Point `TSAS_DATA_ROOT` (or place public mobility archives under `./data/`) using the public upstream sources:
- **Point2Hex Higher-Order Mobility Flow Archives (Zenodo):** <https://doi.org/10.5281/zenodo.8076553> and <https://doi.org/10.5281/zenodo.7879595>
- **Foursquare Check-in Archive (Yang et al.):** <https://sites.google.com/site/yangdingqi/home/foursquare-dataset>
- **Gowalla SNAP / GeoLife GPS 1.3 / CRAWDAD Rome Taxi / T-Drive / MiLES:** standard public releases

```bash
export TSAS_DATA_ROOT=/path/to/datasets

# 1. Spatial-Only Dual-Channel (v + a) & Visits-Only (v) Linking (Chronological Later-Day Split)
python code/gcn_tulhor/train_and_eval.py --condition nyc108_later --input_mode vr --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky108_later --input_mode vr --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky335_later --input_mode vr --graph_mode full --seed 42

# 2. Multi-Scale H3 Res 8+9 Relational-GCN Fusion
python code/gcn_tulhor/train_and_eval.py --condition nyc126_prec --precision_arm fine_route --input_mode vr --graph_mode full --enable_fine_gcn --seed 42

# 3. Context-Enriched Linking (Observed Visits + POI + Timestamps)
python code/gcn_tulhor/train_and_eval.py --condition nyc108_rich --input_mode v --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky108_rich --input_mode v --graph_mode full --seed 42

# 4. Causal 800-User Online Prequential Streaming (MiLES Protocol)
python code/gcn_tulhor/miles_streaming.py --dataset foursquare_NYC --arm full --seed 42
python code/gcn_tulhor/miles_streaming.py --dataset foursquare_TKY --arm full --seed 42

# 5. Regime Laws, Open-Set Rejection, 9,489-Entity Fleet Scaling, & Spatial Privacy Audit
python code/gcn_tulhor/run_tsas_studies.py --study all
```

---

## Citation

If you find **GCN-TULHOR** useful in your research, please cite:

```bibtex
@article{tran2026gcntulhor,
  author  = {Gupta, Pranav, Tran, Khoa, Haghparast, Arian and Papagelis, Manos},
  title   = {{GCN-TULHOR}: Multi-Relational Graph Convolution and Higher-Order Mobility Representations for Trajectory--User Linking},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
