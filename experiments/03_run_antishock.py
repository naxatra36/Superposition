"""
03_run_antishock.py — Section 5: Run anti-shock protocol, save Universe C + trajectories.

Loads Universe B checkpoints and runs the mutual-exclusion anti-shock protocol
for each seed.  Saves Universe C checkpoints and anti-shock trajectory pickles.

Usage
-----
python experiments/03_run_antishock.py [--config N20_M5] [--run_root runs]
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
from src.train  import run_antishock_protocol


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Run anti-shock protocol → Universe C.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def main():
    args   = parse_args()
    device = get_device()
    print(f"[03_run_antishock] device={device}  config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]

    seeds = CONFIG["SEEDS"]
    total = len(seeds)

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[step {idx}/{total}] seed={seed}")

        # Load Universe B
        ckpt_b_path = ckpt_dir / f"universeB_seed{seed}.pt"
        ckpt_b      = torch.load(ckpt_b_path, map_location=device, weights_only=False)
        feata       = int(ckpt_b["FEATA"])
        featb       = int(ckpt_b["FEATB"])
        base_state  = ckpt_b["model_state_dict"]
        print(f"  Loaded Universe B  FEATA={feata}  FEATB={featb}  "
              f"cospost_B={ckpt_b['cospost_B']:.4f}")

        # Run anti-shock protocol
        final_state, results = run_antishock_protocol(
            n, m, base_state, feata, featb, seed, device, CONFIG
        )

        # ── Save Universe C checkpoint ─────────────────────────────────────────
        ckpt_c_path = ckpt_dir / f"universeC_seed{seed}.pt"
        torch.save({
            "model_state_dict": final_state,
            "FEATA":            feata,
            "FEATB":            featb,
            "cospre":           results["cospre"],
            "cospost_C":        results["cospost_C"],
            "N":                n,
            "M":                m,
            "seed":             seed,
        }, ckpt_c_path)
        print(f"  Saved: {ckpt_c_path}")

        # ── Save anti-shock trajectory pickle ─────────────────────────────────
        traj_path = ckpt_dir / f"antishocktrajectory_seed{seed}.pkl"
        with open(traj_path, "wb") as f:
            pickle.dump({
                "trajectory": results["trajectory"],
                "FEATA":      feata,
                "FEATB":      featb,
                "cospre":     results["cospre"],
                "cospost_C":  results["cospost_C"],
                "N":          n,
                "M":          m,
                "seed":       seed,
            }, f)
        print(f"  Saved: {traj_path}")

        # ── Save section5_summary.json ─────────────────────────────────────────
        seed_dir = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec5"
        seed_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "seed":      seed,
            "N":         n,
            "M":         m,
            "FEATA":     feata,
            "FEATB":     featb,
            "cospre":    results["cospre"],
            "cospost_C": results["cospost_C"],
        }
        with open(seed_dir / "section5_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"  cospre={results['cospre']:.4f}  cospost_C={results['cospost_C']:.4f}")

    print(f"\n[03_run_antishock] Done — {total} seeds processed.")


if __name__ == "__main__":
    main()
