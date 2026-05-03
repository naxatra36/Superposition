"""
render_fig8_multiseed_baseline.py — Paper Figure 8.

Multi-seed baseline comparison: shows the distribution of cospre (Universe A
interference) across seeds and model configurations, and plots the predicted
vs. actual scar (linear relationship claimed in paper).

Source data: runs/N{n}_M{m}/aggregate/sec8/robustness_summary.csv (all configs)
Output stem:  fig8_multiseed_baseline

Usage
-----
python figures/render_fig8_multiseed_baseline.py \
    [--config N20_M5] [--run_root runs] [--out_dir figures_output]

Note: This figure aggregates across ALL configs in CONFIG["NM_CONFIGS"],
      not just the selected --config.  The --config flag is used only to
      determine the primary N, M for highlighting.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.style  import NEURIPS_RCPARAMS, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 8 — multi-seed baseline comparison.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def _load_csv_rows(csv_path: Path):
    rows = []
    if not csv_path.exists():
        return rows
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["seed"] in ("MEAN", "STD"):
                continue
            try:
                rows.append({
                    "seed":      row["seed"],
                    "cospre":    float(row["cospre"]),
                    "cospost_B": float(row["cospost_B"]),
                    "scar":      float(row["scar"]),
                })
            except (ValueError, KeyError):
                pass
    return rows


def main():
    args     = parse_args()
    parts    = args.config.split("_")
    n_prim   = int(parts[0][1:])
    m_prim   = int(parts[1][1:])
    run_root = Path(args.run_root)
    out_dir  = Path(args.out_dir)

    # Collect data from all configs
    all_data   = {}   # config_label → list of row dicts
    colors_cfg = plt.cm.tab10(np.linspace(0, 1, len(CONFIG["NM_CONFIGS"])))

    for (n, m) in CONFIG["NM_CONFIGS"]:
        label    = f"N={n}, M={m}"
        csv_path = run_root / f"N{n}_M{m}" / "aggregate" / "sec8" / "robustness_summary.csv"
        rows     = _load_csv_rows(csv_path)
        if rows:
            all_data[label] = rows

    if not all_data:
        print("[Fig 8] No robustness CSV files found — nothing to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.patch.set_facecolor("white")

    # ── Panel a: cospre distribution across seeds / configs ───────────────────
    ax = axes[0]
    _style_ax(ax)

    for ci, (label, rows) in enumerate(all_data.items()):
        cosprés = [r["cospre"] for r in rows]
        is_primary = (f"N={n_prim}, M={m_prim}" == label)
        ax.scatter([label] * len(cosprés), cosprés,
                   color=colors_cfg[ci],
                   s=50 if is_primary else 30,
                   alpha=0.85,
                   zorder=5 if is_primary else 3,
                   edgecolors="black" if is_primary else "none",
                   lw=0.8,
                   label=label)
        ax.scatter([label], [np.mean(cosprés)],
                   color=colors_cfg[ci], s=120, marker="D",
                   edgecolors="black", lw=1.0, zorder=7)

    ax.set_ylabel("Baseline Cosine (Universe A)")
    ax.set_xlabel("Model Configuration")
    ax.set_title("Pre-shock Cosine Distribution\nacross Seeds & Configs")
    ax.tick_params(axis="x", rotation=25, labelsize=6)
    ax.legend(fontsize=5.5, loc="upper right")

    # ── Panel b: predicted scar (cospre) vs actual scar ───────────────────────
    ax = axes[1]
    _style_ax(ax)

    all_cosprés = []
    all_scars   = []
    for ci, (label, rows) in enumerate(all_data.items()):
        cosprés = [r["cospre"] for r in rows]
        scars   = [r["scar"]   for r in rows]
        ax.scatter(cosprés, scars,
                   color=colors_cfg[ci], s=40, alpha=0.8,
                   label=label, edgecolors="none")
        all_cosprés.extend(cosprés)
        all_scars.extend(scars)

    # Fit and plot linear trend
    if len(all_cosprés) >= 2:
        coef = np.polyfit(all_cosprés, all_scars, 1)
        x_range = np.linspace(min(all_cosprés), max(all_cosprés), 100)
        ax.plot(x_range, np.polyval(coef, x_range),
                color="black", lw=1.2, ls="--", alpha=0.7, label="Linear fit")
        corr  = np.corrcoef(all_cosprés, all_scars)
        r2    = float(corr[0, 1] ** 2)
        ax.text(0.05, 0.92, f"$R^2 = {r2:.3f}$",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#AAAAAA", alpha=0.9))

    ax.set_xlabel("Pre-shock Cosine (Universe A)")
    ax.set_ylabel("Geometric Scar (cos$_D$ − cos$_A$)")
    ax.set_title("Predicted Scar vs Actual Scar\n(cospre as predictor)")
    ax.legend(fontsize=5.5, loc="upper left")

    fig.suptitle("Multi-Seed Baseline Analysis", fontsize=10)
    plt.tight_layout()
    save_fig(fig, "fig8_multiseed_baseline", out_dir)
    plt.close(fig)
    print("[Fig 8] Done.")


if __name__ == "__main__":
    main()
