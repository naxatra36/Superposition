"""
render_fig5_robustness_trajectories.py — Paper Figure 5.

3-panel horizontal figure: (left) shock trajectories (Sec 2),
(center) anti-shock trajectories (Sec 5), (right) neutral irreversibility
trajectories (Sec 7).  Each panel overlays all 5 seeds + a thick white
mean curve interpolated onto a common step grid.

Source data: checkpoints/shocktrajectory_seed*.pkl
             checkpoints/antishocktrajectory_seed*.pkl
             checkpoints/irreversibilitytrajectory_seed*.pkl
Output stem:  fig5_robustness_trajectories

Usage
-----
python figures/render_fig5_robustness_trajectories.py \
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


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 5 — multi-seed robustness trajectories.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def _load_cos_trajectory(pkl_path: Path, cos_key: str = "cos"):
    """Load steps and cosine array from a trajectory pickle.

    For shock/antishock trajectories, 'cos' is computed from W if not stored
    directly; for irreversibility trajectories it is stored as 'cos'.
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    traj  = data["trajectory"]
    feata = int(data["FEATA"])
    featb = int(data["FEATB"])

    steps = np.array([t["step"] for t in traj])

    # Try reading pre-computed cosine first (irreversibility stores it)
    if cos_key in traj[0]:
        cos = np.array([t[cos_key] for t in traj])
    else:
        # Compute from W
        cos = np.array([cosine_np(t["W"], feata, featb) for t in traj])

    return steps, cos


def _mean_curve(all_steps, all_cos):
    """Interpolate all seeds onto a common step grid and return mean."""
    # Common grid: min to max steps, dense enough
    s_min = max(s[0]  for s in all_steps)
    s_max = min(s[-1] for s in all_steps)
    if s_min >= s_max:
        s_min = min(s[0]  for s in all_steps)
        s_max = max(s[-1] for s in all_steps)
    grid = np.linspace(s_min, s_max, 500)
    interped = [np.interp(grid, s, c) for s, c in zip(all_steps, all_cos)]
    return grid, np.mean(interped, axis=0)


def main():
    args     = parse_args()
    parts    = args.config.split("_")
    n        = int(parts[0][1:])
    m        = int(parts[1][1:])
    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]
    out_dir  = Path(args.out_dir)

    seeds   = CONFIG["SEEDS"]
    colors  = plt.cm.Set1(np.linspace(0, 1, len(seeds)))
    switch  = CONFIG["LR2_SWITCH"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.patch.set_facecolor("white")

    panel_configs = [
        ("shocktrajectory",       "Shock Trajectories (Sec 2)",           "cos",   True),
        ("antishocktrajectory",   "Anti-Shock Trajectories (Sec 5)",      "cos",   True),
        ("irreversibilitytrajectory", "Neutral Irreversibility (Sec 7)", "cos",   False),
    ]

    for ax, (stem, title, cos_key, show_switch) in zip(axes, panel_configs):
        _style_ax(ax)
        all_steps = []
        all_cos   = []

        for si, seed in enumerate(seeds):
            pkl = ckpt_dir / f"{stem}_seed{seed}.pkl"
            if not pkl.exists():
                print(f"  [WARN] {pkl} not found — skipping.")
                continue
            steps, cos = _load_cos_trajectory(pkl, cos_key)
            ax.plot(steps, cos, color=colors[si], lw=0.9, alpha=0.65,
                    label=f"seed {seed}")
            all_steps.append(steps)
            all_cos.append(cos)

        # Mean curve
        if len(all_steps) >= 2:
            grid, mean_cos = _mean_curve(all_steps, all_cos)
            ax.plot(grid, mean_cos, color="white", lw=2.2, zorder=10, label="Mean")

        if show_switch:
            ax.axvline(switch, color=DOT_EVENT, lw=1.0, ls="--", alpha=0.7,
                       label=f"LR switch ({switch:,})")

        # Reference lines depend on panel
        ax.axhline(1.0, color="#333333", lw=0.8, ls="--", alpha=0.5)
        if stem == "antishocktrajectory":
            ax.axhline(0.0,  color="#333333", lw=0.8, ls=":", alpha=0.4)
            ax.axhline(-1.0, color="#333333", lw=0.8, ls="--", alpha=0.5)
            ax.set_ylim(-1.15, 1.15)
        else:
            ax.axhline(CONFIG["SNAP_THRESHOLD"], color="#888888",
                       lw=0.8, ls=":", alpha=0.5)
            ax.set_ylim(-0.1, 1.1)

        ax.set_xlabel("Gradient Step")
        ax.set_ylabel("Cosine Similarity")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=5.5, ncol=2)

    fig.suptitle(
        f"Seed Robustness — {len(seeds)} seeds — N={n}, M={m}",
        fontsize=10,
    )
    plt.tight_layout()
    save_fig(fig, "fig5_robustness_trajectories", out_dir)
    plt.close(fig)
    print("[Fig 5] Done.")


if __name__ == "__main__":
    main()
