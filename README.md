# Superposition Has Memory: The Geometry of Representational Collapse is Provably Irreversible
## Supplementary Code Package

This package contains the complete code to reproduce all experiments and figures from the paper.

---

## Requirements

- Python 3.9+
- PyTorch 2.0+  (CPU or CUDA or Apple MPS)
- See `requirements.txt` for the full dependency list.

```bash
pip install -r requirements.txt
```

---

## Package Structure

```
scar_law_supplementary/
│
├── README.md
├── requirements.txt
├── run_all.sh                        End-to-end pipeline script
│
├── src/
│   ├── config.py                     All hyperparameters (single source of truth)
│   ├── model.py                      TiedAutoencoder + get_device()
│   ├── data.py                       Four batch generators
│   ├── metrics.py                    Geometric metrics and scar utilities
│   ├── train.py                      All protocol runners
│   └── style.py                      NeurIPS rcParams + helpers
│
├── experiments/
│   ├── 01_train_universes.py         Section 1  — train Universe A
│   ├── 02_run_shock.py               Section 2  — shock → Universe B
│   ├── 03_run_antishock.py           Section 5  — anti-shock → Universe C
│   ├── 04_run_irreversibility.py     Section 7  — neutral irrev. → Universe D
│   ├── 05_phase_boundary.py          Section 9  — sparsity × correlation grid
│   ├── 06_aggregate_stats.py         Section 8  — robustness & collateral CSVs
│   └── 07_final_summary.py           Section 11 — final_summary.json
│
├── figures/
│   ├── render_fig1_interference_heatmaps.py
│   ├── render_fig2_unpacking_trajectory.py
│   ├── render_fig3_collateral_damage.py
│   ├── render_fig4_phase_boundary.py
│   ├── render_fig5_robustness_trajectories.py
│   ├── render_fig6_universe_comparison.py
│   ├── render_fig7_irreversibility_test.py
│   ├── render_fig8_multiseed_baseline.py
│   ├── render_appendix_wtw_evolution.py
│   ├── render_appendix_transition_diag.py
│   ├── render_appendix_scar_timeline.py
│   └── render_appendix_four_universe.py
│
├── checkpoints/                      (populated by experiments)
├── figures_output/                   (populated by figure scripts)
└── runs/                             (populated by experiments)
```

---

## Quick Start — Full Reproduction

```bash
cd scar_law_supplementary
bash run_all.sh            # primary config: N=20, M=5, seeds 42/16/36/64/123
```

All 8 paper figures and 4 appendix figures will be written to `figures_output/`
as both `.png` (300 dpi) and `.pdf` (vector).

---

## Running Individual Steps

Every script is independently runnable with `--config` and `--run_root` flags:

```bash
# Step 1: Train Universe A for all seeds
python experiments/01_train_universes.py --config N20_M5 --run_root runs

# Step 2: Shock protocol → Universe B
python experiments/02_run_shock.py --config N20_M5 --run_root runs

# Step 3: Anti-shock → Universe C
python experiments/03_run_antishock.py --config N20_M5 --run_root runs

# Step 4: Irreversibility test → Universe D
python experiments/04_run_irreversibility.py --config N20_M5 --run_root runs

# Step 5: Phase boundary grid sweep (sparsity × correlation)
python experiments/05_phase_boundary.py --config N20_M5 --run_root runs

# Step 6: Aggregate stats
python experiments/06_aggregate_stats.py --config N20_M5 --run_root runs

# Step 7: Final summary JSON
python experiments/07_final_summary.py --config N20_M5 --run_root runs

# Render a specific figure
python figures/render_fig1_interference_heatmaps.py \
    --config N20_M5 --run_root runs --out_dir figures_output
```

Available configs: `N20_M5`, `N20_M10`, `N40_M5`, `N40_M10`, `N40_M20`, `N100_M10`

---

## Reproducibility Notes

- **Deterministic execution**: `set_global_seed()` in `src/train.py` locks all
  random sources (Python, NumPy, PyTorch) before every training run.
- **Device-agnostic**: All generators build tensors on CPU first, then move to
  device.  Results are bit-exact across CPU and MPS; CUDA may differ in the
  last ULP due to cuBLAS non-determinism (mitigated by `CUBLAS_WORKSPACE_CONFIG`).
- **No magic numbers**: Every numerical constant is read from `src/config.py`.

---

## Figure → Source Data Mapping

| Paper Figure | Script | Source Data |
|---|---|---|
| Fig 1 — Interference Heatmaps | `render_fig1_interference_heatmaps.py` | `shocktrajectory_seed*.pkl` |
| Fig 2 — Unpacking Trajectory | `render_fig2_unpacking_trajectory.py` | `shocktrajectory_seed*.pkl` |
| Fig 3 — Collateral Damage | `render_fig3_collateral_damage.py` | `shocktrajectory_seed*.pkl`, `section1_summary.json` |
| Fig 4 — Phase Boundary | `render_fig4_phase_boundary.py` | `phase_boundary.pkl` |
| Fig 5 — Robustness Trajectories | `render_fig5_robustness_trajectories.py` | All 3 trajectory `*.pkl` files |
| Fig 6 — Universe Comparison | `render_fig6_universe_comparison.py` | `universeA/B/C_seed*.pt` |
| Fig 7 — Irreversibility Test | `render_fig7_irreversibility_test.py` | `irreversibilitytrajectory_seed*.pkl` |
| Fig 8 — Multi-Seed Baseline | `render_fig8_multiseed_baseline.py` | `robustness_summary.csv` |


