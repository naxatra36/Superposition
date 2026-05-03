"""
render_appendix_scar_timeline.py — Appendix: Scar timeline (Fig 9 internal).

Full scar trajectory over all SHOCKSTEPS of the irreversibility protocol,
showing the scar metric evolving from the start of Universe D training
to its final value, with the Universe A recovery target clearly marked.

Source data: checkpoints/irreversibilitytrajectory_seed{seed}.pkl
Output stem:  appendix_scar_timeline_seed{seed}

Usage
-----
python figures/render_appendix_scar_timeline.py \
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
from src.style  import NEURIPS_RCPARAMS, _style_ax, save_fig

mpl.rcParams.update(NEURIPS_RCPARAMS)

C_SCAR   = "#CC2222"
C_SWITCH = "#648FFF"
C_ZERO   = "#009E73"


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Render appendix scar timeline.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    p.add_argument("--out_dir",  default="figures_output")
    return p.parse_args()


def render_one_seed(seed: int, ckpt_dir: Path, out_dir: Path):
    traj_path = ckpt_dir / f"irreversibilitytrajectory_seed{seed}.pkl"
    with open(traj_path, "rb") as f:
        data = pickle.load(f)

    traj       = data["trajectory"]
    cos_univ_a = float(data["cosuniverseA"])
    scar_final = float(data["scarfinal"])
    verdict    = data["verdict"]

    steps = np.array([t["step"] for t in traj])
    scars = np.array([t["scar"] for t in traj])
    cos_d = np.array([t["cos"]  for t in traj])

    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    fig.patch.set_facecolor("white")

    # ── Panel a: cosine trajectory ─────────────────────────────────────────────
    ax = axes[0]
    _style_ax(ax)
    ax.plot(steps, cos_d, color="#FE6100", lw=1.6,
            label="cos(θ) — Universe D")
    ax.axhline(cos_univ_a, color=C_ZERO, lw=1.0, ls="--", alpha=0.85,
               label=f"Universe A baseline ({cos_univ_a:.4f})")
    ax.axhline(cos_d[0],   color="#B8860B", lw=0.9, ls="--", alpha=0.7,
               label=f"Universe B start ({cos_d[0]:.4f})")
    ax.axvline(CONFIG["LR2_SWITCH"], color=C_SWITCH, lw=0.9, ls=":", alpha=0.7)
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(
        f"Scar Timeline — seed {seed}\n{verdict}",
        fontsize=9,
    )
    ax.legend(fontsize=6.5)

    # ── Panel b: scar magnitude ────────────────────────────────────────────────
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.plot(steps, scars, color=C_SCAR, lw=1.4, label="Geometric scar")
    ax2.fill_between(steps, 0, scars, color=C_SCAR, alpha=0.15)
    ax2.axhline(0.0, color=C_ZERO, lw=0.9, ls="--", alpha=0.7,
                label="Scar = 0 (full recovery)")
    ax2.axhline(CONFIG["SCAR_THRESHOLD"], color="black", lw=0.8, ls=":",
                alpha=0.6, label=f"IRREVERSIBLE threshold ({CONFIG['SCAR_THRESHOLD']})")
    ax2.axvline(CONFIG["LR2_SWITCH"], color=C_SWITCH, lw=0.9, ls=":", alpha=0.7)
    ax2.set_xlabel("Gradient Step (Neutral Data on Universe B)")
    ax2.set_ylabel("Scar Magnitude")
    ax2.set_ylim(-0.05, max(0.35, float(scars.max()) + 0.05))
    ax2.text(0.98, 0.92, f"Final scar = {scar_final:.4f}",
             transform=ax2.transAxes, fontsize=7, ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor="#AAAAAA", alpha=0.9))
    ax2.legend(fontsize=6.5)

    plt.tight_layout()
    save_fig(fig, f"appendix_scar_timeline_seed{seed}", out_dir)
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
        print(f"[Appendix Scar] seed {idx}/{len(seeds)} = {seed}")
        render_one_seed(seed, ckpt_dir, out_dir)
    print("[Appendix Scar] Done.")


if __name__ == "__main__":
    main()
