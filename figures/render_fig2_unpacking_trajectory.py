"""
render_fig2_unpacking_trajectory.py — Paper Figure 2.

3-panel vertical figure (shared x-axis):
  (top)    cosine similarity over gradient steps with t* marker
  (middle) norms of both feature vectors
  (bottom) loss curve (log scale)

Source data: checkpoints/shocktrajectory_seed{seed}.pkl
Output stem:  fig2_unpacking_trajectory_seed{seed}

Usage
-----
python figures/render_fig2_unpacking_trajectory.py \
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

from src.config  import CONFIG
from src.metrics import cosine_np, norm_np
from src.style   import NEURIPS_RCPARAMS, BG_COLOR, DOT_PARALLEL, DOT_ORTHO, DOT_EVENT, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

# Paper colour palette
C_COS   = "#648FFF"   # blue   — cosine curve
C_NORMA = "#DC267F"   # magenta — ||W_A||
C_NORMB = "#FE6100"   # orange  — ||W_B||
C_LOSS  = "#009E73"   # green   — loss curve


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 2 — shock trajectory 3-panel.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def render_one_seed(seed: int, ckpt_dir: Path, out_dir: Path):
    traj_path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
    with open(traj_path, "rb") as f:
        data = pickle.load(f)

    trajectory = data["trajectory"]
    feata      = int(data["FEATA"])
    featb      = int(data["FEATB"])

    steps  = np.array([t["step"] for t in trajectory])
    losses = np.array([t["loss"] for t in trajectory])
    Ws     = [t["W"] for t in trajectory]

    cos_ab = np.array([cosine_np(Ws[t], feata, featb) for t in range(len(trajectory))])
    norm_a = np.array([norm_np(Ws[t], feata)           for t in range(len(trajectory))])
    norm_b = np.array([norm_np(Ws[t], featb)           for t in range(len(trajectory))])

    # Detect phase transition: step with largest single-step |Δcos|
    delta      = np.abs(np.diff(cos_ab))
    tstar_idx  = int(np.argmax(delta)) if len(delta) > 0 else 0
    tstar      = int(steps[tstar_idx])

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 8), sharex=True)
    fig.patch.set_facecolor("white")

    # ── Panel a: cosine similarity ─────────────────────────────────────────────
    ax = axes[0]
    _style_ax(ax)
    ax.plot(steps, cos_ab, color=C_COS, lw=1.8,
            label=rf"$\cos(W_{{{feata}}},\,W_{{{featb}}})$")
    ax.axhline(1.0, color=DOT_PARALLEL, lw=0.9, ls="--", alpha=0.7,
               label="Perfect parallel (1.0)")
    ax.axhline(0.0, color=DOT_ORTHO,    lw=0.9, ls=":",  alpha=0.6,
               label="Orthogonal (0.0)")
    ax.axvline(tstar, color=DOT_EVENT,  lw=1.4, ls="--", alpha=0.85,
               label=f"Shattering event (step {tstar:,})")
    ax.annotate("Shattering\nevent",
                xy=(tstar, cos_ab[tstar_idx]),
                xytext=(tstar + (steps[-1] - steps[0]) * 0.07,
                        cos_ab[tstar_idx] + 0.10),
                arrowprops=dict(arrowstyle="-|>", color=DOT_EVENT, lw=1.2),
                color=DOT_EVENT, fontsize=7)
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(-1.15, 1.15)
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title(f"Shock Trajectory — seed {seed}", fontsize=10)

    # ── Panel b: vector norms ──────────────────────────────────────────────────
    ax = axes[1]
    _style_ax(ax)
    ax.plot(steps, norm_a, color=C_NORMA, lw=1.8,
            label=rf"$\|W_{{{feata}}}\|$")
    ax.plot(steps, norm_b, color=C_NORMB, lw=1.8, ls="--",
            label=rf"$\|W_{{{featb}}}\|$")
    ax.axvline(tstar, color=DOT_EVENT, lw=1.2, ls="--", alpha=0.75)
    ax.set_ylabel("Vector Norm")
    ax.legend(fontsize=6)

    # ── Panel c: loss (log scale) ──────────────────────────────────────────────
    ax = axes[2]
    _style_ax(ax)
    ax.plot(steps, losses, color=C_LOSS, lw=1.4, label="MSE Loss")
    ax.axvline(tstar, color=DOT_EVENT, lw=1.2, ls="--", alpha=0.75,
               label=f"t* = {tstar:,}")
    ax.set_yscale("log")
    ax.set_xlabel("Gradient Step (post-shock)")
    ax.set_ylabel("MSE Loss")
    ax.legend(fontsize=6)

    plt.tight_layout()
    save_fig(fig, f"fig2_unpacking_trajectory_seed{seed}", out_dir)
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
        print(f"[Fig 2] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, ckpt_dir, out_dir)
    print("[Fig 2] Done.")


if __name__ == "__main__":
    main()
