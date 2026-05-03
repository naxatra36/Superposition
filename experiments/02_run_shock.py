"""
02_run_shock.py — Section 2: Run shock protocol, save Universe B + trajectories.

Loads Universe A checkpoints and runs the distributional shock protocol for
each seed.  Saves Universe B checkpoints and shock trajectory pickle files.

Usage
-----
python experiments/02_run_shock.py [--config N20_M5] [--run_root runs]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.model  import TiedAutoencoder, get_device
from src.train  import run_shock_protocol


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Run shock protocol → Universe B.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def main():
    args   = parse_args()
    device = get_device()
    print(f"[02_run_shock] device={device}  config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]

    seeds = CONFIG["SEEDS"]
    total = len(seeds)

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[step {idx}/{total}] seed={seed}")

        # Load Universe A
        ckpt_a_path = ckpt_dir / f"universeA_seed{seed}.pt"
        ckpt_a      = torch.load(ckpt_a_path, map_location=device, weights_only=False)
        feata       = int(ckpt_a["FEATA"])
        featb       = int(ckpt_a["FEATB"])
        base_state  = ckpt_a["model_state_dict"]
        print(f"  Loaded Universe A  FEATA={feata}  FEATB={featb}")

        # Run shock protocol
        final_state, results = run_shock_protocol(
            n, m, base_state, feata, featb, seed, device, CONFIG
        )

        # ── Save Universe B checkpoint ─────────────────────────────────────────
        ckpt_b_path = ckpt_dir / f"universeB_seed{seed}.pt"
        torch.save({
            "model_state_dict": final_state,
            "FEATA":            feata,
            "FEATB":            featb,
            "cospre":           results["cospre"],
            "cospost_B":        results["cospost_B"],
            "snap_step":        results["snap_step"],
            "N":                n,
            "M":                m,
            "seed":             seed,
        }, ckpt_b_path)
        print(f"  Saved: {ckpt_b_path}")

        # ── Save shock trajectory pickle ───────────────────────────────────────
        traj_path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
        with open(traj_path, "wb") as f:
            pickle.dump({
                "trajectory": results["trajectory"],
                "FEATA":      feata,
                "FEATB":      featb,
                "cospre":     results["cospre"],
                "cospost_B":  results["cospost_B"],
                "snap_step":  results["snap_step"],
                "N":          n,
                "M":          m,
                "seed":       seed,
            }, f)
        print(f"  Saved: {traj_path}")

        # ── Save section2_summary.json ─────────────────────────────────────────
        seed_dir = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec2"
        seed_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "seed":      seed,
            "N":         n,
            "M":         m,
            "FEATA":     feata,
            "FEATB":     featb,
            "cospre":    results["cospre"],
            "cospost_B": results["cospost_B"],
            "snap_step": results["snap_step"],
        }
        with open(seed_dir / "section2_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"  cospre={results['cospre']:.4f}  "
              f"cospost_B={results['cospost_B']:.4f}  "
              f"snap_step={results['snap_step']}")

    print(f"\n[02_run_shock] Done — {total} seeds processed.")


if __name__ == "__main__":
    main()
