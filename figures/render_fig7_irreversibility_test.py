"""
render_fig7_irreversibility_test.py — Paper Figure 7.

2-panel vertical figure (gridspec height_ratios=[3, 1]):
  (top)    Cosine trajectory of Universe D (neutral data on Universe B)
           with Universe A baseline and Universe B start as reference lines,
           plus a zoom inset on the last 5000 steps.
  (bottom) Geometric scar timeline (cos_D − cos_A) as a filled area.

Source data: checkpoints/irreversibilitytrajectory_seed{seed}.pkl
             checkpoints/universeC_seed{seed}.pt (for Universe C cos reference)
Output stem:  fig7_irreversibility_test_seed{seed}

Usage
-----
python figures/render_fig7_irreversibility_test.py \
    [--config N20_M5] [--run_root runs] [--out_dir figures_output]
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.style  import NEURIPS_RCPARAMS, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

C_TRAJ   = "#FE6100"   # orange  — Universe D trajectory
C_BASE_A = "#009E73"   # green   — Universe A baseline
C_GOLD   = "#B8860B"   # gold    — Universe B start
C_SCAR   = "#CC2222"   # red     — scar fill
C_SWITCH = "#648FFF"   # blue    — LR switch marker


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render Fig 7 — irreversibility test.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def render_one_seed(seed: int, n: int, m: int, ckpt_dir: Path, out_dir: Path):
    # Load irreversibility trajectory
    traj_path = ckpt_dir / f"irreversibilitytrajectory_seed{seed}.pkl"
    with open(traj_path, "rb") as f:
        data = pickle.load(f)

    traj        = data["trajectory"]
    cos_pre     = float(data["cospre"])           # Universe B start (~1.0)
    cos_post    = float(data["cospost_D"])         # Universe D final
    cos_univ_a  = float(data["cosuniverseA"])      # Universe A baseline
    scar_final  = float(data["scarfinal"])
    verdict     = data["verdict"]

    steps  = np.array([t["step"] for t in traj])
    cos_d  = np.array([t["cos"]  for t in traj])
    scars  = np.array([t["scar"] for t in traj])

    fig = plt.figure(figsize=(6, 6))
    fig.patch.set_facecolor("white")
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.12, figure=fig)

    # ── Main trajectory ────────────────────────────────────────────────────────
    ax_main = fig.add_subplot(gs[0])
    _style_ax(ax_main)

    ax_main.plot(steps, cos_d, color=C_TRAJ, lw=1.8,
                 label=r"$\cos(\theta)$ — Universe D")
    ax_main.axhline(cos_univ_a, color=C_BASE_A, lw=1.2, ls="--", alpha=0.85,
                    label=f"Universe A baseline  ({cos_univ_a:.4f})")
    ax_main.axhline(cos_pre,    color=C_GOLD,   lw=1.2, ls="--", alpha=0.85,
                    label=f"Universe B start  ({cos_pre:.4f})")
    ax_main.axhline(cos_post,   color="#888888", lw=0.8, ls=":",  alpha=0.6,
                    label=f"Universe D final  ({cos_post:.4f})")
    ax_main.axvline(CONFIG["LR2_SWITCH"], color=C_SWITCH, lw=1.0, ls=":", alpha=0.7,
                    label=f"LR switch (step {CONFIG['LR2_SWITCH']:,})")

    # Scar annotation (double-headed arrow)
    x_ann = steps[-1] * 0.90
    ax_main.annotate("",
        xy=(x_ann, cos_univ_a), xytext=(x_ann, cos_post),
        arrowprops=dict(arrowstyle="<->", color=C_SCAR, lw=1.8))
    ax_main.text(x_ann * 1.01, (cos_univ_a + cos_post) / 2,
                 f"Scar\n={scar_final:.4f}",
                 color=C_SCAR, fontsize=7, va="center")

    ax_main.set_xlim(0, steps[-1])
    ax_main.set_ylim(min(0.55, cos_univ_a - 0.05), 1.05)
    ax_main.set_ylabel("Cosine Similarity")
    ax_main.set_title(f"Irreversibility Test — seed {seed}\n{verdict}", fontsize=9)
    ax_main.legend(fontsize=6, loc="lower left")

    # Zoom inset — last 5000 steps
    ax_inset = ax_main.inset_axes([0.55, 0.10, 0.42, 0.38])
    ax_inset.set_facecolor("#E8EEF4")
    mask = steps >= max(0, steps[-1] - 5000)
    ax_inset.plot(steps[mask], cos_d[mask], color=C_TRAJ, lw=1.5)
    ax_inset.axhline(cos_univ_a, color=C_BASE_A, lw=1.0, ls="--", alpha=0.85)
    ax_inset.axhline(1.0,        color=C_GOLD,   lw=0.8, ls="--", alpha=0.7)
    ax_inset.set_xlim(steps[mask][0], steps[-1])
    ax_inset.set_ylim(cos_univ_a - 0.05, cos_pre + 0.02)
    ax_inset.tick_params(labelsize=6)
    ax_inset.set_title("Last 5k steps (zoom)", fontsize=6, pad=2)
    ax_inset.grid(True, color="white", alpha=0.5, lw=0.4)
    ax_main.indicate_inset_zoom(ax_inset, edgecolor="gray", alpha=0.5)

    # ── Scar subplot ───────────────────────────────────────────────────────────
    ax_scar = fig.add_subplot(gs[1], sharex=ax_main)
    _style_ax(ax_scar)
    ax_scar.plot(steps, scars, color=C_SCAR, lw=1.4)
    ax_scar.fill_between(steps, 0, scars, color=C_SCAR, alpha=0.18)
    ax_scar.axhline(0.0, color=C_BASE_A, lw=0.9, ls="--", alpha=0.7,
                    label="Scar = 0 (full recovery)")
    ax_scar.set_ylabel("Scar Magnitude")
    ax_scar.set_xlabel("Gradient Step (Neutral Data on Universe B)")
    ax_scar.set_ylim(-0.05, max(0.35, float(scars.max()) + 0.05))
    ax_scar.axvline(CONFIG["LR2_SWITCH"], color=C_SWITCH, lw=1.0, ls=":", alpha=0.7)
    ax_scar.legend(fontsize=6)

    save_fig(fig, f"fig7_irreversibility_test_seed{seed}", out_dir)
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
        print(f"[Fig 7] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, n, m, ckpt_dir, out_dir)
    print("[Fig 7] Done.")


if __name__ == "__main__":
    main()
