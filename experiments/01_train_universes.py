"""
01_train_universes.py — Section 1: Train Universe A for all seeds.

Saves per-seed checkpoints and section1_summary.json files.

Usage
-----
python experiments/01_train_universes.py [--config N20_M5] [--run_root runs]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import torch

# ── allow imports from package root ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.model  import TiedAutoencoder, get_device
from src.train  import train_universe_a


# ── CLI ───────────────────────────────────────────────────────────────────────

def _config_choices() -> list:
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Train Universe A for all seeds.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices(),
                   help="Model size config, e.g. N20_M5")
    p.add_argument("--run_root", default="runs",
                   help="Root directory for run outputs")
    return p.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = get_device()
    print(f"[01_train_universes] device={device}  config={args.config}")

    # Parse N, M from config string
    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root   = Path(args.run_root)
    ckpt_dir   = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seeds     = CONFIG["SEEDS"]
    total     = len(seeds)

    for idx, seed in enumerate(seeds, 1):
        print(f"\n[step {idx}/{total}] seed={seed}  N={n}  M={m}")

        best_state, info = train_universe_a(n, m, seed, device, CONFIG)

        # ── Save checkpoint ────────────────────────────────────────────────────
        ckpt_path = ckpt_dir / f"universeA_seed{seed}.pt"
        torch.save({
            "model_state_dict": best_state,
            "best_loss":        info["best_loss"],
            "FEATA":            info["FEATA"],
            "FEATB":            info["FEATB"],
            "cospre":           info["cospre"],
            "loss_history":     info["loss_history"],
            "seed":             seed,
            "N":                n,
            "M":                m,
            "S":                CONFIG["S_BASE"],
        }, ckpt_path)
        print(f"  Saved: {ckpt_path}")

        # ── Save section1_summary.json ─────────────────────────────────────────
        seed_dir = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec1"
        seed_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "seed":      seed,
            "N":         n,
            "M":         m,
            "best_loss": info["best_loss"],
            "FEATA":     info["FEATA"],
            "FEATB":     info["FEATB"],
            "cospre":    info["cospre"],
            "top_pairs": info["top_pairs"],
        }
        json_path = seed_dir / "section1_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved: {json_path}")
        print(f"  best_loss={info['best_loss']:.6f}  "
              f"FEATA={info['FEATA']}  FEATB={info['FEATB']}  "
              f"cospre={info['cospre']:.4f}")

    print(f"\n[01_train_universes] Done — {total} seeds trained.")


if __name__ == "__main__":
    main()
