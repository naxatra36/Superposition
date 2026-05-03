"""
render_appendix_four_universe.py — Appendix: Four-Universe state machine (Fig 10 internal).

Shows the four geometric attractors (Universes A, B, C, D) as a dot plot on
a cosine number line and as a horizontal bar chart, with transition arrows
annotating what protocol drove each transition.

Source data: checkpoints/universeA/B/C/D_seed{seed}.pt
Output stem:  appendix_four_universe_seed{seed}

Usage
-----
python figures/render_appendix_four_universe.py \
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
from src.metrics import cosine_np
from src.model   import TiedAutoencoder
from src.style   import NEURIPS_RCPARAMS, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

C_A = "#009E73"   # green   — Universe A
C_B = "#B8860B"   # gold    — Universe B
C_C = "#DC267F"   # magenta — Universe C
C_D = "#FE6100"   # orange  — Universe D


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render appendix four-universe state machine.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def _cos_from_ckpt(path: Path, n: int, m: int, feata: int, featb: int) -> float:
    device = torch.device("cpu")
    ckpt   = torch.load(path, map_location=device, weights_only=False)
    model  = TiedAutoencoder(n, m)
    model.load_state_dict(ckpt["model_state_dict"])
    return cosine_np(model.get_W(), feata, featb)


def render_one_seed(seed: int, n: int, m: int, ckpt_dir: Path, out_dir: Path):
    device = torch.device("cpu")

    ckpt_a = torch.load(ckpt_dir / f"universeA_seed{seed}.pt",
                        map_location=device, weights_only=False)
    feata  = int(ckpt_a["FEATA"])
    featb  = int(ckpt_a["FEATB"])

    cos_a = float(ckpt_a["cospre"])
    cos_b = _cos_from_ckpt(ckpt_dir / f"universeB_seed{seed}.pt", n, m, feata, featb)
    cos_c = _cos_from_ckpt(ckpt_dir / f"universeC_seed{seed}.pt", n, m, feata, featb)
    cos_d = _cos_from_ckpt(ckpt_dir / f"universeD_seed{seed}.pt", n, m, feata, featb)

    labels = [
        "Universe A\n(superposition)",
        "Universe B\n(merged)",
        "Universe C\n(anti-aligned)",
        "Universe D\n(neutral → B)",
    ]
    values = [cos_a, cos_b, cos_c, cos_d]
    colors = [C_A, C_B, C_C, C_D]

    fig, (ax_dot, ax_bar) = plt.subplots(1, 2, figsize=(11, 4),
                                          gridspec_kw={"width_ratios": [2, 1]})
    fig.patch.set_facecolor("white")

    # ── Left: number line dot plot ─────────────────────────────────────────────
    _style_ax(ax_dot)
    ax_dot.axhline(0, color="gray", lw=0.8, alpha=0.4)
    for guide in [-1.0, 0.0, 1.0]:
        ax_dot.axvline(guide, color="gray", lw=0.6, ls="--", alpha=0.35)

    y_offsets = [0.08, -0.12, 0.08, -0.12]
    for i, (label, val, col, yo) in enumerate(zip(labels, values, colors, y_offsets)):
        ax_dot.scatter(val, 0, s=200, color=col, zorder=10,
                       edgecolors="black", lw=0.8)
        ax_dot.annotate(
            f"{label}\ncos={val:.4f}",
            xy=(val, 0), xytext=(val, yo),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            color=col, fontsize=7, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor=col, alpha=0.85),
        )

    # Region labels
    for x, txt in [(-0.75, "Anti-aligned"), (0.0, "Orthogonal"), (0.85, "Aligned")]:
        ax_dot.text(x, -0.25, txt, color="gray", fontsize=6.5,
                    ha="center", style="italic")

    ax_dot.set_xlim(-1.2, 1.2)
    ax_dot.set_ylim(-0.40, 0.28)
    ax_dot.set_xlabel(r"Cosine Similarity $\cos(\theta)$")
    ax_dot.set_yticks([])
    ax_dot.set_title(
        f"Four-Universe Geometric State Machine\n"
        f"Feature {feata} ↔ Feature {featb}  (seed {seed})",
        fontsize=9,
    )

    # ── Right: horizontal bar chart ────────────────────────────────────────────
    _style_ax(ax_bar)
    y_pos = np.arange(len(labels))
    bars  = ax_bar.barh(y_pos, values, color=colors, edgecolor="black",
                         linewidth=0.5, height=0.5)
    for i, (bar, val) in enumerate(zip(bars, values)):
        x_lbl  = val + 0.04 if val >= 0 else val - 0.04
        ha      = "left" if val >= 0 else "right"
        ax_bar.text(x_lbl, bar.get_y() + bar.get_height() / 2,
                    f"{val:+.4f}", color=colors[i], fontsize=8,
                    va="center", ha=ha, fontweight="bold")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=7)
    ax_bar.set_xlim(-1.3, 1.3)
    ax_bar.axvline(0, color="gray", lw=0.8, alpha=0.6)
    ax_bar.set_xlabel("Cosine Similarity")
    ax_bar.set_title("Cosine by Universe", fontsize=9)

    plt.tight_layout()
    save_fig(fig, f"appendix_four_universe_seed{seed}", out_dir)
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
        print(f"[Appendix 4-Universe] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, n, m, ckpt_dir, out_dir)
    print("[Appendix 4-Universe] Done.")


if __name__ == "__main__":
    main()
