"""
render_fig6_universe_comparison.py — Paper Figure 6.

3-panel horizontal imshow of W^T W for Universes A, B, C,
with the shocked pair highlighted by a gold rectangle in all three panels.

Source data: checkpoints/universeA_seed{seed}.pt
             checkpoints/universeB_seed{seed}.pt
             checkpoints/universeC_seed{seed}.pt
Output stem:  fig6_universe_comparison_seed{seed}

Usage
-----
python figures/render_fig6_universe_comparison.py \
    [--config N20_M5] [--run_root runs] [--out_dir figures_output]
"""
import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config  import CONFIG
from src.metrics import gram
from src.model   import TiedAutoencoder
from src.style   import NEURIPS_RCPARAMS, _style_heatmap_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

GOLD = "#B8860B"


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 6 — W^TW for Universes A/B/C.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def _load_W(path: Path, n: int, m: int, device: torch.device) -> np.ndarray:
    """Load weight matrix W (M, N) from a universe checkpoint."""
    ckpt  = torch.load(path, map_location=device, weights_only=False)
    model = TiedAutoencoder(n, m)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.get_W()


def render_one_seed(seed: int, n: int, m: int, ckpt_dir: Path, out_dir: Path):
    device = torch.device("cpu")

    path_a = ckpt_dir / f"universeA_seed{seed}.pt"
    path_b = ckpt_dir / f"universeB_seed{seed}.pt"
    path_c = ckpt_dir / f"universeC_seed{seed}.pt"

    W_a = _load_W(path_a, n, m, device)
    W_b = _load_W(path_b, n, m, device)
    W_c = _load_W(path_c, n, m, device)

    ckpt_a = torch.load(path_a, map_location=device, weights_only=False)
    feata  = int(ckpt_a["FEATA"])
    featb  = int(ckpt_a["FEATB"])

    GtW_a = gram(W_a)
    GtW_b = gram(W_b)
    GtW_c = gram(W_c)
    vmax  = max(float(np.abs(G).max()) for G in [GtW_a, GtW_b, GtW_c])

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    fig.patch.set_facecolor("white")

    for ax, (G, title) in zip(axes, [
        (GtW_a, "Universe A (Superposition)"),
        (GtW_b, "Universe B (Merged)"),
        (GtW_c, "Universe C (Anti-Aligned)"),
    ]):
        _style_heatmap_ax(ax)
        im = ax.imshow(G, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Feature Index")
        ax.set_ylabel("Feature Index")
        # Highlight shocked pair
        for (r, c) in [(feata, featb), (featb, feata)]:
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                fill=False, edgecolor=GOLD, lw=2.0,
            ))

    fig.suptitle(
        rf"$W^\top W$ Comparison — Universes A / B / C  (seed {seed})",
        fontsize=10,
    )
    plt.tight_layout()
    save_fig(fig, f"fig6_universe_comparison_seed{seed}", out_dir)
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
        print(f"[Fig 6] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, n, m, ckpt_dir, out_dir)
    print("[Fig 6] Done.")


if __name__ == "__main__":
    main()
