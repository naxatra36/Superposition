"""
render_fig4_phase_boundary.py — Paper Figure 4.

3 side-by-side heatmaps:
  (left)   Δcos map — mean change in cosine per (sparsity, correlation) cell
  (center) Steps-to-plateau — speed of shattering
  (right)  Seed variance — std of Δcos

Source data: runs/N{n}_M{m}/aggregate/sec9/phase_boundary.pkl
Output stem:  fig4_phase_boundary

Usage
-----
python figures/render_fig4_phase_boundary.py \
    [--config N20_M5] [--run_root runs] [--out_dir figures_output]
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.style  import NEURIPS_RCPARAMS, _style_heatmap_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 4 — phase boundary heatmaps.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def main():
    args     = parse_args()
    parts    = args.config.split("_")
    n        = int(parts[0][1:])
    m        = int(parts[1][1:])
    run_root = Path(args.run_root)
    out_dir  = Path(args.out_dir)

    pb_path = run_root / f"N{n}_M{m}" / "aggregate" / "sec9" / "phase_boundary.pkl"
    with open(pb_path, "rb") as f:
        pb = pickle.load(f)

    delta_grid  = pb["deltagrid"]    # (n_s, n_c)
    steps_grid  = pb["stepsgrid"]    # (n_s, n_c)
    std_grid    = pb["stdgrid"]      # (n_s, n_c)
    S_vals      = pb["sparsityvalues"]
    C_vals      = pb["correlationvalues"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor("white")

    # ── Panel 1: Δcos ─────────────────────────────────────────────────────────
    ax = axes[0]
    _style_heatmap_ax(ax)
    vmax = max(0.30, float(np.abs(delta_grid).max()) + 0.02)
    im = ax.imshow(delta_grid, cmap="RdYlGn",
                   vmin=min(0.0, float(delta_grid.min())), vmax=vmax,
                   aspect="auto", origin="lower")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Δcos (post − pre)")
    ax.set_xticks(range(len(C_vals)))
    ax.set_xticklabels([f"{c:.1f}" for c in C_vals])
    ax.set_yticks(range(len(S_vals)))
    ax.set_yticklabels([f"{s:.2f}" for s in S_vals])
    ax.set_xlabel("Forced Correlation (shock strength)")
    ax.set_ylabel("Feature Sparsity S")
    ax.set_title("Phase Boundary Map — Δcos")
    for si in range(len(S_vals)):
        for ci in range(len(C_vals)):
            val = delta_grid[si, ci]
            std = std_grid[si, ci]
            txt_color = "black" if val > 0.1 else "white"
            ax.text(ci, si, f"+{val:.3f}\n±{std:.3f}",
                    ha="center", va="center", fontsize=5.5,
                    color=txt_color, fontweight="bold")

    # ── Panel 2: Steps to plateau ─────────────────────────────────────────────
    ax = axes[1]
    _style_heatmap_ax(ax)
    im2 = ax.imshow(steps_grid, cmap="plasma_r",
                    vmin=0, vmax=CONFIG["BOUNDARY_SHOCKSTEPS"],
                    aspect="auto", origin="lower")
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04).set_label("Steps to Plateau")
    ax.set_xticks(range(len(C_vals)))
    ax.set_xticklabels([f"{c:.1f}" for c in C_vals])
    ax.set_yticks(range(len(S_vals)))
    ax.set_yticklabels([f"{s:.2f}" for s in S_vals])
    ax.set_xlabel("Forced Correlation (shock strength)")
    ax.set_ylabel("Feature Sparsity S")
    ax.set_title("Speed of Shattering")
    for si in range(len(S_vals)):
        for ci in range(len(C_vals)):
            ax.text(ci, si, f"{steps_grid[si, ci]:.0f}",
                    ha="center", va="center", fontsize=6,
                    color="white", fontweight="bold")

    # ── Panel 3: Seed variance ────────────────────────────────────────────────
    ax = axes[2]
    _style_heatmap_ax(ax)
    im3 = ax.imshow(std_grid, cmap="hot",
                    vmin=0, vmax=max(0.05, float(std_grid.max())),
                    aspect="auto", origin="lower")
    plt.colorbar(im3, ax=ax, fraction=0.046, pad=0.04).set_label("Std Dev of Δcos")
    ax.set_xticks(range(len(C_vals)))
    ax.set_xticklabels([f"{c:.1f}" for c in C_vals])
    ax.set_yticks(range(len(S_vals)))
    ax.set_yticklabels([f"{s:.2f}" for s in S_vals])
    ax.set_xlabel("Forced Correlation (shock strength)")
    ax.set_ylabel("Feature Sparsity S")
    ax.set_title("Seed Variance Map")
    for si in range(len(S_vals)):
        for ci in range(len(C_vals)):
            ax.text(ci, si, f"{std_grid[si, ci]:.4f}",
                    ha="center", va="center", fontsize=6,
                    color="white", fontweight="bold")

    fig.suptitle(f"Phase Boundary — N={n}, M={m}", fontsize=10)
    plt.tight_layout()
    save_fig(fig, "fig4_phase_boundary", out_dir)
    plt.close(fig)
    print("[Fig 4] Done.")


if __name__ == "__main__":
    main()
