"""
05_phase_boundary.py — Section 9: Sparsity × correlation grid sweep.

For each (sparsity, correlation) cell in the CONFIG grid, runs NUM_SEEDS_BOUNDARY
independent trials (each starting from Universe A) and records the mean/std of
Δcos (cospost − cospre), steps to plateau, and final cospost.

Usage
-----
python experiments/05_phase_boundary.py [--config N20_M5] [--run_root runs]
"""
import argparse
import copy
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.model  import TiedAutoencoder, get_device
from src.train  import shock_until_plateau


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Phase boundary grid sweep (Sec 9).")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def main():
    args   = parse_args()
    device = get_device()
    print(f"[05_phase_boundary] device={device}  config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]

    S_vals   = CONFIG["SPARSITY_VALUES"]
    C_vals   = CONFIG["CORRELATION_VALUES"]
    seeds    = CONFIG["SEEDS"]
    n_seeds  = CONFIG["NUM_SEEDS_BOUNDARY"]   # = len(seeds)

    n_s = len(S_vals)
    n_c = len(C_vals)
    delta_grid = np.zeros((n_s, n_c))
    cos_grid   = np.zeros((n_s, n_c))
    std_grid   = np.zeros((n_s, n_c))
    steps_grid = np.zeros((n_s, n_c))

    total_cells = n_s * n_c
    cell_run    = 0

    # Load all Universe A states once (one per seed)
    print("Loading Universe A checkpoints…")
    univ_a_states = {}
    univ_a_feats  = {}
    for seed in seeds[:n_seeds]:
        ckpt_path = ckpt_dir / f"universeA_seed{seed}.pt"
        ckpt      = torch.load(ckpt_path, map_location=device, weights_only=False)
        univ_a_states[seed] = ckpt["model_state_dict"]
        univ_a_feats[seed]  = (int(ckpt["FEATA"]), int(ckpt["FEATB"]))
    print(f"  Loaded {len(univ_a_states)} Universe A checkpoints.")

    for si, s in enumerate(S_vals):
        for ci, corr in enumerate(C_vals):
            cell_run += 1
            seed_deltas = []
            seed_steps  = []
            seed_posts  = []

            for seed in seeds[:n_seeds]:
                feata, featb = univ_a_feats[seed]
                trial_seed   = seed + si * 1000 + ci * 100

                cospre, cospost, final_step = shock_until_plateau(
                    n, m,
                    univ_a_states[seed],
                    feata, featb,
                    s, corr,
                    trial_seed,
                    device,
                    CONFIG,
                )
                seed_deltas.append(cospost - cospre)
                seed_steps.append(final_step)
                seed_posts.append(cospost)

            mean_delta = float(np.mean(seed_deltas))
            std_delta  = float(np.std(seed_deltas))
            mean_steps = float(np.mean(seed_steps))
            mean_post  = float(np.mean(seed_posts))

            delta_grid[si, ci] = mean_delta
            cos_grid[si, ci]   = mean_post
            std_grid[si, ci]   = std_delta
            steps_grid[si, ci] = mean_steps

            print(f"  [{cell_run:3d}/{total_cells}] S={s:.2f}  corr={corr:.1f} | "
                  f"Δcos={mean_delta:+.3f}±{std_delta:.3f}  "
                  f"steps={mean_steps:.0f}")

    # ── Save pickle ────────────────────────────────────────────────────────────
    agg_dir = run_root / f"N{n}_M{m}" / "aggregate" / "sec9"
    agg_dir.mkdir(parents=True, exist_ok=True)

    pkl_path = agg_dir / "phase_boundary.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({
            "deltagrid":         delta_grid,
            "cosgrid":           cos_grid,
            "stdgrid":           std_grid,
            "stepsgrid":         steps_grid,
            "sparsityvalues":    S_vals,
            "correlationvalues": C_vals,
            "N":                 n,
            "M":                 m,
        }, f)
    print(f"\n  Saved: {pkl_path}")

    # ── Save CSV ───────────────────────────────────────────────────────────────
    csv_path = agg_dir / "phase_boundary_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "N", "M", "S", "corr",
            "delta_mean", "delta_std", "post_mean", "steps_mean",
        ])
        writer.writeheader()
        for si, s in enumerate(S_vals):
            for ci, corr in enumerate(C_vals):
                writer.writerow({
                    "N":          n,
                    "M":          m,
                    "S":          s,
                    "corr":       corr,
                    "delta_mean": round(delta_grid[si, ci], 6),
                    "delta_std":  round(std_grid[si, ci], 6),
                    "post_mean":  round(cos_grid[si, ci], 6),
                    "steps_mean": round(steps_grid[si, ci], 1),
                })
    print(f"  Saved: {csv_path}")
    print("\n[05_phase_boundary] Done.")


if __name__ == "__main__":
    main()
