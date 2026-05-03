"""
render_fig1_interference_heatmaps.py — Paper Figure 1.

Two side-by-side imshow panels of W^T W before and after shock,
with the shocked pair highlighted by a rectangle (gold = pre, red = post).

Source data: checkpoints/shocktrajectory_seed{seed}.pkl
Output stem:  fig1_interference_heatmaps_seed{seed}

Usage
-----
python figures/render_fig1_interference_heatmaps.py \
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
from src.metrics import gram
from src.style   import NEURIPS_RCPARAMS, BG_COLOR, _style_heatmap_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 1 — interference heatmaps.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def render_one_seed(seed: int, n: int, m: int, ckpt_dir: Path, out_dir: Path):
    traj_path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
    with open(traj_path, "rb") as f:
        data = pickle.load(f)

    trajectory = data["trajectory"]
    feata      = int(data["FEATA"])
    featb      = int(data["FEATB"])

    wpre  = trajectory[0]["W"]    # (M, N) at start (Universe A geometry)
    wpost = trajectory[-1]["W"]   # (M, N) at end   (post-shock)

    WtWpre  = gram(wpre)
    WtWpost = gram(wpost)
    vmax    = max(float(np.abs(WtWpre).max()), float(np.abs(WtWpost).max()))

    GOLD = "#B8860B"
    RED  = "#CC2222"

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.patch.set_facecolor("white")

    configs = [
        (WtWpre,  "Before Shock (Universe A)", GOLD),
        (WtWpost, "After Shock (Universe B)",  RED),
    ]
    for ax, (WtW, title, rect_color) in zip(axes, configs):
        _style_heatmap_ax(ax)
        im = ax.imshow(WtW, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title)
        ax.set_xlabel("Feature Index")
        ax.set_ylabel("Feature Index")

        # Highlight shocked pair with a rectangle
        for (r, c) in [(feata, featb), (featb, feata)]:
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                fill=False, edgecolor=rect_color, lw=2.0,
            ))

    fig.suptitle(
        rf"$W^\top W$ Interference — Before vs After Shock  (seed {seed})",
        fontsize=10,
    )
    plt.tight_layout()
    save_fig(fig, f"fig1_interference_heatmaps_seed{seed}", out_dir)
    plt.close(fig)


def main():
    args     = parse_args()
    parts    = args.config.split("_")
    n        = int(parts[0][1:])
    m        = int(parts[1][1:])
    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]
    out_dir  = Path(args.out_dir)

    seeds = CONFIG["SEEDS"]
    for idx, seed in enumerate(seeds, 1):
        print(f"[Fig 1] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, n, m, ckpt_dir, out_dir)

    print("[Fig 1] Done.")


if __name__ == "__main__":
    main()
