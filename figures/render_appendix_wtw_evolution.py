"""
render_appendix_wtw_evolution.py — Appendix: W^TW keyframe grid.

Shows the evolution of W^T W at 6 keyframe timesteps through the shock
trajectory, capturing: initial superposition → resistance → shattering event
→ merged state.

Source data: checkpoints/shocktrajectory_seed{seed}.pkl
Output stem:  appendix_wtw_evolution_seed{seed}

Usage
-----
python figures/render_appendix_wtw_evolution.py \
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
from src.metrics import cosine_np, gram
from src.style   import NEURIPS_RCPARAMS, _style_heatmap_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

GOLD = "#B8860B"


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render appendix W^TW keyframe grid.")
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

    steps = np.array([t["step"] for t in trajectory])
    Ws    = [t["W"] for t in trajectory]
    T     = len(trajectory)

    # Detect t* for keyframe placement
    cos_ab    = np.array([cosine_np(Ws[t], feata, featb) for t in range(T)])
    delta     = np.abs(np.diff(cos_ab))
    tstar_idx = int(np.argmax(delta)) if len(delta) > 0 else T // 2

    keyframes_idx = sorted(set(np.clip([
        0, T // 5, T * 2 // 5, tstar_idx, T * 4 // 5, T - 1
    ], 0, T - 1).tolist()))

    vmax_global = max(float(np.abs(gram(Ws[t])).max()) for t in keyframes_idx)

    fig, axes = plt.subplots(1, len(keyframes_idx),
                              figsize=(3.5 * len(keyframes_idx), 3.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        rf"$W^\top W$ Evolution — Superposition → Merged  (seed {seed})",
        fontsize=9,
    )

    for ax, t_idx in zip(axes, keyframes_idx):
        _style_heatmap_ax(ax)
        G  = gram(Ws[t_idx])
        im = ax.imshow(G, cmap="RdBu_r", vmin=-vmax_global, vmax=vmax_global,
                       aspect="auto")

        label = f"Step {steps[t_idx]:,}"
        if t_idx == 0:
            label += "\n(Universe A)"
        elif t_idx == tstar_idx:
            label += "\n(t* — shattering)"
        elif t_idx == T - 1:
            label += "\n(Universe B)"
        ax.set_title(label, fontsize=7)
        ax.tick_params(labelsize=6)

        for (r, c) in [(feata, featb), (featb, feata)]:
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1, 1,
                fill=False, edgecolor=GOLD, lw=1.5,
            ))

    plt.tight_layout()
    save_fig(fig, f"appendix_wtw_evolution_seed{seed}", out_dir)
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
        print(f"[Appendix W^TW] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, ckpt_dir, out_dir)
    print("[Appendix W^TW] Done.")


if __name__ == "__main__":
    main()
