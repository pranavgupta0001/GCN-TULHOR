# GCN-TULHOR: Trajectory-User Linking Leveraging GCNs and Higher-Order Spatial Representations



**Authors:** Pranav Gupta, Khoa Tran, Arian Haghparast and Manos Papagelis (*Lassonde School of Engineering, York University*)

---
<p align="center">
  <img src="assets/fig2_gcn_tulhor_architecture.png" alt="GCN-TULHOR Dual-Stream Architecture" width="98%"/>
  <br/>
  <em><b>Figure 2:</b> End-to-end Dual-Stream Multi-Relational Grounded <b>GCN-TULHOR</b> architecture.</em>
</p>

## Overview

**GCN-TULHOR** resolves two fundamental structural pitfalls in spatial trajectory-user linking (TUL) across sparse check-in sequences and continuous GPS traces.

*Abstract*:
Trajectory–user linking (TUL) aims to identify the user associated with an anonymous mobility trajectory based on historical movement patterns. Existing methods perform well when users repeatedly visit familiar locations but struggle when historical data is limited, locations are noisy, or users visit previously unseen areas. We introduce GCN-TULHOR (Graph Convolutional Networks for Trajectory–User Linking with Higher-Order Mobility Representations), a graph-based framework that captures geographic proximity, spatial hierarchy, and movement patterns using multi-resolution H3 hexagonal representations. Unlike conventional approaches that rely primarily on learned location embeddings, our framework combines grounded graph diffusion and multi-relational graph convolution to enable generalization across neighboring locations. It also preserves observed visits while incorporating reconstructed travel routes as complementary information, capturing both individual mobility habits and broader travel patterns. Under a reproducible evaluation protocol with time-ordered splits, GCN-TULHOR beats the strongest neural baseline by 9-44 percentage points in Macro-F1 under matched visit inputs and surpasses all evaluated neural and large language model baselines in context-enriched linking, while matching or beating the strongest traditional classifiers. Controlled experiments confirm the benefits of graph propagation under scarce or noisy data, including one-day training histories, visits shifted to neighboring cells (+12-13 percentage points over the graph-free variant), online streaming, and 1 km privacy noise. The framework also supports the detection and rejection of trajectories from unknown users, scales to 9,489 entities, and achieves up to a 23.44× inference speedup through graph precomputation. Our findings demonstrate the importance of geographic relationships in robust mobility modeling and highlight the remaining re-identification risks in anonymized mobility datasets.

<p align="center">
  <img src="assets/fig0_multires_checkin_flow.png" alt="Multi-Resolution Higher-Order H3 Check-in Flow" width="98%"/>
  <br/>
  <em><b>Figure 1:</b> Real Foursquare NYC-108 user-day across discrete check-ins and road-routed higher-order H3 sequences (<code>Res 9</code>: 49 tokens, <code>Res 8</code>: 18 tokens, <code>Res 7</code>: 6 tokens).</em>
</p>



---

## Repository Structure

```text
GCN-TULHOR/
├── code/
│   ├── prepare_benchmarks.py           # Materializes SHA-256-verified benchmark splits from public archives
│   ├── dataset_paths.py               # Environment-configurable dataset path resolver
│   └── gcn_tulhor/
│       ├── data_loader.py              # Dataset and split loading with source hashes
│       ├── graph_builder.py            # Training-only H3 1-/2-ring, hierarchy, visit, & corridor operators
│       ├── model.py                    # Dual-Stream Grounded GCN-TULHOR & offline W_cache / Z_node caching
│       ├── train_and_eval.py           # Validation-locked training, EMA checkpointing, & evaluation CLI
│       ├── miles_streaming.py          # Causal 800-user prequential online streaming GCN-TULHOR
│       └── run_studies.py              # Cold-start scarcity, 1-ring shift, open-set, scaling, & privacy studies
├── splits/
│   └── benchmark_splits.json.gz        # Zero-coordinate benchmark row-index & SHA-256 split manifests
├── examples/
│   └── quickstart_demo.py              # 5-second self-contained synthetic H3 demo (zero downloads needed)
├── results/                            # Archived benchmark results, including sparse controls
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
Set `DATA_ROOT` to your dataset directory. It defaults to `./data/` in the checkout.
- **Point2Hex Higher-Order Mobility Flow Archives (Zenodo):** <https://doi.org/10.5281/zenodo.8076553> and <https://doi.org/10.5281/zenodo.7879595>
- **Foursquare Check-in Archive (Yang et al.):** <https://sites.google.com/site/yangdingqi/home/foursquare-dataset>
- **Gowalla SNAP / GeoLife GPS 1.3 / CRAWDAD Rome Taxi / T-Drive / MiLES:** standard public releases

```bash
# 0. Materialize SHA-256-verified benchmark splits under $DATA_ROOT from public archives
python code/prepare_benchmarks.py

# 1. Spatial-only dual-channel linking (use --input_mode v for visits only)
python code/gcn_tulhor/train_and_eval.py --condition nyc108_later --input_mode vr --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky108_later --input_mode vr --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky335_later --input_mode vr --graph_mode full --seed 42

# 2. Multi-Scale H3 Res 8+9 Relational-GCN Fusion
python code/gcn_tulhor/train_and_eval.py --condition nyc126_prec --precision_arm fine_route --input_mode vr --graph_mode full --enable_fine_gcn --seed 42

# 3. Context-Enriched Linking (Observed Visits + POI + Timestamps)
python code/gcn_tulhor/train_and_eval.py --condition nyc108_rich --input_mode v --graph_mode full --seed 42
python code/gcn_tulhor/train_and_eval.py --condition tky108_rich --input_mode v --graph_mode full --seed 42

# 4. Causal 800-User Online Prequential Streaming (MiLES Protocol)
python code/gcn_tulhor/miles_streaming.py --dataset foursquare_NYC --graph_mode full --seed 42
python code/gcn_tulhor/miles_streaming.py --dataset foursquare_TKY --graph_mode full --seed 42

# 5. Regime Laws, Open-Set Rejection, 9,489-Entity Fleet Scaling, & Spatial Privacy Audit
python code/gcn_tulhor/run_studies.py --study all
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
