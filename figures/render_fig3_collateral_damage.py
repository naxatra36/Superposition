"""
render_fig3_collateral_damage.py — Paper Figure 3.

Single panel: 9 bystander pair cosines over time (tab10 colors, alpha=0.7),
with the shocked pair's cosine overlaid in white at lw=2.5.
Bystander pairs come from ranks 2–10 in section1_summary.json.

Source data: checkpoints/shocktrajectory_seed{seed}.pkl
             runs/N{n}_M{m}/seed_{seed}/sec1/section1_summary.json
Output stem:  fig3_collateral_damage_seed{seed}

Usage
-----
python figures/render_fig3_collateral_damage.py \
    [--config N20_M5] [--run_root runs] [--out_dir figures_output]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config  import CONFIG
from src.metrics import cosine_np, gram
from src.style   import NEURIPS_RCPARAMS, DOT_EVENT, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 3 — collateral geometric ripple.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def render_one_seed(seed: int, n: int, m: int, run_root: Path, ckpt_dir: Path, out_dir: Path):
    # Load shock trajectory
    traj_path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
    with open(traj_path, "rb") as f:
        data = pickle.load(f)

    trajectory = data["trajectory"]
    feata      = int(data["FEATA"])
    featb      = int(data["FEATB"])

    steps  = np.array([t["step"] for t in trajectory])
    Ws     = [t["W"] for t in trajectory]

    # Shocked pair cosine
    cos_ab = np.array([cosine_np(Ws[t], feata, featb) for t in range(len(trajectory))])

    # t* for vertical line
    delta     = np.abs(np.diff(cos_ab))
    tstar_idx = int(np.argmax(delta)) if len(delta) > 0 else 0
    tstar     = int(steps[tstar_idx])

    # Load bystander pairs from section1 summary (ranks 2–10)
    sec1_path = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec1" / "section1_summary.json"
    bystander_pairs = []
    if sec1_path.exists():
        with open(sec1_path) as f:
            sec1 = json.load(f)
        top_pairs = sec1.get("top_pairs", [])
        for pair_info in top_pairs[1:10]:   # ranks 2–10 (0-indexed: 1..9)
            pi, pj = int(pair_info["i"]), int(pair_info["j"])
            if {pi, pj} != {feata, featb}:
                bystander_pairs.append((pi, pj))

    # Fallback: sort all pairs by |WtW| at step 0, take top 9 excl. shocked
    if not bystander_pairs:
        W0  = Ws[0]
        G   = gram(W0)
        all_pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                if {i, j} != {feata, featb}:
                    all_pairs.append((abs(G[i, j]), i, j))
        all_pairs.sort(reverse=True)
        bystander_pairs = [(i, j) for (_, i, j) in all_pairs[:9]]

    # ── Render ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor("white")
    _style_ax(ax)

    cmap = plt.colormaps["tab10"]
    for k, (i, j) in enumerate(bystander_pairs[:9]):
        vals = np.array([cosine_np(Ws[t], i, j) for t in range(len(trajectory))])
        ax.plot(steps, vals, color=cmap(k), lw=1.0, alpha=0.7,
                label=f"Feat {i}↔{j}")

    # Shocked pair overlay
    ax.plot(steps, cos_ab, color="white", lw=2.5, zorder=10,
            label=f"Shocked: {feata}↔{featb}")
    ax.axvline(tstar, color=DOT_EVENT, lw=1.4, ls="--", alpha=0.85,
               label=f"t* = {tstar:,}")

    ax.set_xlabel("Gradient Step (post-shock)")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"Collateral Geometric Ripple — seed {seed}", fontsize=10)
    ax.legend(fontsize=5.5, ncol=3, loc="upper right")

    plt.tight_layout()
    save_fig(fig, f"fig3_collateral_damage_seed{seed}", out_dir)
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
        print(f"[Fig 3] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, n, m, run_root, ckpt_dir, out_dir)
    print("[Fig 3] Done.")


if __name__ == "__main__":
    main()
