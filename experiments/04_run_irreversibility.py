"""
04_run_irreversibility.py — Section 7: Neutral irreversibility test → Universe D.

Loads both Universe A (for baseline cosine reference) and Universe B
(starting state), then trains on neutral independent data.  The geometric scar
measures how much the merge persisted without active pressure.

Usage
-----
python experiments/04_run_irreversibility.py [--config N20_M5] [--run_root runs]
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
from src.train  import run_irreversibility_protocol


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Irreversibility test → Universe D.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def main():
    args   = parse_args()
    device = get_device()
    print(f"[04_run_irreversibility] device={device}  config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]

    seeds = CONFIG["SEEDS"]
    total = len(seeds)

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[step {idx}/{total}] seed={seed}")

        # Load Universe A (for baseline cosine)
        ckpt_a_path = ckpt_dir / f"universeA_seed{seed}.pt"
        ckpt_a      = torch.load(ckpt_a_path, map_location=device, weights_only=False)
        base_state_a = ckpt_a["model_state_dict"]
        feata        = int(ckpt_a["FEATA"])
        featb        = int(ckpt_a["FEATB"])

        # Load Universe B (starting point)
        ckpt_b_path  = ckpt_dir / f"universeB_seed{seed}.pt"
        ckpt_b       = torch.load(ckpt_b_path, map_location=device, weights_only=False)
        base_state_b = ckpt_b["model_state_dict"]
        print(f"  Loaded A & B  FEATA={feata}  FEATB={featb}")

        # Run irreversibility protocol
        final_state, results = run_irreversibility_protocol(
            n, m, base_state_b, base_state_a, feata, featb, seed, device, CONFIG
        )

        # ── Save Universe D checkpoint ─────────────────────────────────────────
        ckpt_d_path = ckpt_dir / f"universeD_seed{seed}.pt"
        torch.save({
            "model_state_dict": final_state,
            "FEATA":            feata,
            "FEATB":            featb,
            "cospre":           results["cospre"],
            "cospost_D":        results["cospost_D"],
            "cosuniverseA":     results["cosuniverseA"],
            "scarfinal":        results["scarfinal"],
            "recovery_pct":     results["recovery_pct"],
            "verdict":          results["verdict"],
            "N":                n,
            "M":                m,
            "seed":             seed,
        }, ckpt_d_path)
        print(f"  Saved: {ckpt_d_path}")

        # ── Save irreversibility trajectory pickle ─────────────────────────────
        traj_path = ckpt_dir / f"irreversibilitytrajectory_seed{seed}.pkl"
        with open(traj_path, "wb") as f:
            pickle.dump({
                "trajectory":   results["trajectory"],
                "FEATA":        feata,
                "FEATB":        featb,
                "cospre":       results["cospre"],
                "cospost_D":    results["cospost_D"],
                "cosuniverseA": results["cosuniverseA"],
                "scarfinal":    results["scarfinal"],
                "recovery_pct": results["recovery_pct"],
                "verdict":      results["verdict"],
                "seed":         seed,
                "N":            n,
                "M":            m,
            }, f)
        print(f"  Saved: {traj_path}")

        # ── Save section7_summary.json ─────────────────────────────────────────
        seed_dir = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec7"
        seed_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "seed":         seed,
            "N":            n,
            "M":            m,
            "FEATA":        feata,
            "FEATB":        featb,
            "cospre":       results["cospre"],
            "cospost_D":    results["cospost_D"],
            "cosuniverseA": results["cosuniverseA"],
            "scarfinal":    results["scarfinal"],
            "recovery_pct": results["recovery_pct"],
            "verdict":      results["verdict"],
        }
        with open(seed_dir / "section7_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"  cosunivA={results['cosuniverseA']:.4f}  "
              f"cospre={results['cospre']:.4f}  "
              f"cospost_D={results['cospost_D']:.4f}  "
              f"scar={results['scarfinal']:.4f}  "
              f"verdict={results['verdict']}")

    print(f"\n[04_run_irreversibility] Done — {total} seeds processed.")


if __name__ == "__main__":
    main()
