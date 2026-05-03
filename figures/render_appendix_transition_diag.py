"""
render_appendix_transition_diag.py — Appendix: Transition diagnostics (Sec 4).

Zoomed view ±SNAP_WINDOW steps around t* showing the sharpness of the phase
transition.  Two panels: (left) cosine zoom with peak |Δcos| annotated,
(right) histogram of |Δcos| values in the window vs global baseline.

Source data: checkpoints/shocktrajectory_seed{seed}.pkl
Output stem:  appendix_transition_diag_seed{seed}

Usage
-----
python figures/render_appendix_transition_diag.py \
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
from src.metrics import cosine_np
from src.style   import NEURIPS_RCPARAMS, DOT_EVENT, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

C_COS = "#648FFF"


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render appendix transition diagnostics.")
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
    Ws     = [t["W"] for t in trajectory]
    cos_ab = np.array([cosine_np(Ws[t], feata, featb) for t in range(len(trajectory))])

    delta     = np.abs(np.diff(cos_ab))
    tstar_idx = int(np.argmax(delta)) if len(delta) > 0 else 0
    tstar     = int(steps[tstar_idx])
    peak_dcos = float(delta[tstar_idx]) if len(delta) > 0 else 0.0

    WINDOW = CONFIG["SNAP_WINDOW"]
    w_lo   = max(0, tstar_idx - WINDOW)
    w_hi   = min(len(steps) - 1, tstar_idx + WINDOW)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    fig.patch.set_facecolor("white")

    # ── Panel a: zoomed cosine around t* ──────────────────────────────────────
    ax = axes[0]
    _style_ax(ax)
    ax.plot(steps[w_lo:w_hi + 1], cos_ab[w_lo:w_hi + 1],
            color=C_COS, lw=1.8, marker="o", ms=3.0, label="cos(θ)")
    ax.axvline(tstar, color=DOT_EVENT, lw=1.4, ls="--", alpha=0.85,
               label=f"t* = {tstar:,}")
    ax.set_xlabel("Gradient Step")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(f"Phase Transition Zoom — seed {seed}")
    ax.legend(fontsize=7)

    sharpness = "SHARP" if peak_dcos > CONFIG["TRANSITION_SHARP_THRESH"] else "GRADUAL"
    ax.text(0.05, 0.08,
            f"Peak |Δcos| = {peak_dcos:.4f}\n({sharpness})",
            transform=ax.transAxes, fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#AAAAAA", alpha=0.9))

    # ── Panel b: |Δcos| histogram — window vs global ──────────────────────────
    ax2 = axes[1]
    _style_ax(ax2)
    delta_global = delta
    delta_window = delta[w_lo:w_hi] if w_hi > w_lo else delta

    bins = np.linspace(0, max(float(delta.max()), 0.01), 30)
    ax2.hist(delta_global, bins=bins, color="#648FFF", alpha=0.5,
             label="All steps", density=True)
    ax2.hist(delta_window, bins=bins, color=DOT_EVENT, alpha=0.7,
             label=f"±{WINDOW} steps of t*", density=True)
    ax2.axvline(CONFIG["TRANSITION_SHARP_THRESH"], color="black",
                lw=0.9, ls="--", alpha=0.7, label="Sharp threshold")
    ax2.set_xlabel("|Δcos| per step")
    ax2.set_ylabel("Density")
    ax2.set_title("Transition Rate Distribution")
    ax2.legend(fontsize=7)

    plt.tight_layout()
    save_fig(fig, f"appendix_transition_diag_seed{seed}", out_dir)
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
        print(f"[Appendix TransDiag] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, ckpt_dir, out_dir)
    print("[Appendix TransDiag] Done.")


if __name__ == "__main__":
    main()
