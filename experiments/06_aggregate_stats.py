"""
06_aggregate_stats.py — Section 8: Aggregate robustness and collateral stats.

Loads all universe checkpoints and per-seed JSON summaries, computes the
robustness table (one row per seed + MEAN/STD rows), and the collateral
collapse summary.

Usage
-----
python experiments/06_aggregate_stats.py [--config N20_M5] [--run_root runs]
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config  import CONFIG
from src.metrics import cosine_np
from src.model   import TiedAutoencoder, get_device


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate robustness & collateral stats.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cpu")   # analysis only — no GPU needed
    print(f"[06_aggregate_stats] config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    ckpt_dir = run_root / f"N{n}_M{m}" / CONFIG["CHECKPOINT_SUBDIR"]
    agg_dir  = run_root / f"N{n}_M{m}" / "aggregate" / "sec8"
    agg_dir.mkdir(parents=True, exist_ok=True)

    seeds = CONFIG["SEEDS"]

    # ── Robustness table ───────────────────────────────────────────────────────
    rows = []
    for seed in seeds:
        row: dict = {"seed": seed}

        # Universe A
        ckpt_a = torch.load(ckpt_dir / f"universeA_seed{seed}.pt",
                            map_location=device, weights_only=False)
        row["best_loss_A"] = float(ckpt_a["best_loss"])
        row["FEATA"]       = int(ckpt_a["FEATA"])
        row["FEATB"]       = int(ckpt_a["FEATB"])
        row["cospre"]      = float(ckpt_a["cospre"])

        feata = row["FEATA"]
        featb = row["FEATB"]

        # Universe B
        ckpt_b = torch.load(ckpt_dir / f"universeB_seed{seed}.pt",
                            map_location=device, weights_only=False)
        row["snap_step"]  = int(ckpt_b["snap_step"])
        row["cospost_B"]  = float(ckpt_b["cospost_B"])

        # cos at LR switch from shock trajectory
        traj_path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
        if traj_path.exists():
            with open(traj_path, "rb") as f:
                traj_data = pickle.load(f)
            # Find entry closest to LR2_SWITCH step
            traj     = traj_data["trajectory"]
            switch   = CONFIG["LR2_SWITCH"]
            steps    = [t["step"] for t in traj]
            idx_sw   = min(range(len(steps)), key=lambda i: abs(steps[i] - switch))
            W_sw     = traj[idx_sw]["W"]
            row["cos_at_switch"] = cosine_np(W_sw, feata, featb)
        else:
            row["cos_at_switch"] = float("nan")

        # Universe C
        ckpt_c_path = ckpt_dir / f"universeC_seed{seed}.pt"
        if ckpt_c_path.exists():
            ckpt_c         = torch.load(ckpt_c_path, map_location=device, weights_only=False)
            row["cospost_C"] = float(ckpt_c["cospost_C"])
            row["delta_C"]   = float(ckpt_c["cospost_C"]) - float(ckpt_b["cospost_B"])
        else:
            row["cospost_C"] = float("nan")
            row["delta_C"]   = float("nan")

        # Universe D (irreversibility)
        ckpt_d_path = ckpt_dir / f"universeD_seed{seed}.pt"
        if ckpt_d_path.exists():
            ckpt_d           = torch.load(ckpt_d_path, map_location=device, weights_only=False)
            row["cospost_D"] = float(ckpt_d["cospost_D"])
            row["scar"]      = float(ckpt_d["scarfinal"])
            row["recovery_pct"] = float(ckpt_d["recovery_pct"])
        else:
            row["cospost_D"] = float("nan")
            row["scar"]      = float("nan")
            row["recovery_pct"] = float("nan")

        rows.append(row)
        print(f"  seed={seed}  cospost_B={row['cospost_B']:.4f}  "
              f"scar={row['scar']:.4f}  verdict={'IRREV' if abs(row['scar'])>CONFIG['SCAR_THRESHOLD'] else 'OK'}")

    # Compute MEAN and STD rows
    numeric_keys = [k for k in rows[0] if k != "seed" and k not in ("FEATA", "FEATB")]
    mean_row = {"seed": "MEAN"}
    std_row  = {"seed": "STD"}
    for k in numeric_keys:
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        mean_row[k] = round(float(np.mean(vals)), 6) if vals else float("nan")
        std_row[k]  = round(float(np.std(vals)),  6) if vals else float("nan")
    for k in ("FEATA", "FEATB"):
        mean_row[k] = ""
        std_row[k]  = ""

    all_rows = rows + [mean_row, std_row]

    fieldnames = ["seed", "best_loss_A", "FEATA", "FEATB", "cospre",
                  "cos_at_switch", "snap_step", "cospost_B", "cospost_C",
                  "delta_C", "cospost_D", "scar", "recovery_pct"]

    csv_path = agg_dir / "robustness_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n  Saved: {csv_path}")

    # ── Collateral collapse summary ────────────────────────────────────────────
    collateral_rows = []
    for seed in seeds:
        sec3_path = run_root / f"N{n}_M{m}" / f"seed_{seed}" / "sec3" / "section3_collateral_summary.json"
        if not sec3_path.exists():
            print(f"  [WARN] {sec3_path} not found — skipping seed {seed} collateral stats.")
            continue
        with open(sec3_path) as f:
            sec3 = json.load(f)

        feata = sec3.get("FEATA", "?")
        featb = sec3.get("FEATB", "?")
        for pair_info in sec3.get("bystander_pairs", []):
            delta_cos = pair_info.get("delta_cos", 0.0)
            collateral_rows.append({
                "seed":        seed,
                "N":           n,
                "M":           m,
                "shocked_i":   feata,
                "shocked_j":   featb,
                "collateral_i": pair_info.get("i", "?"),
                "collateral_j": pair_info.get("j", "?"),
                "cos_pre":      pair_info.get("cos_pre", float("nan")),
                "cos_post":     pair_info.get("cos_post", float("nan")),
                "delta_cos":    delta_cos,
                "is_cascade":   int(abs(delta_cos) > CONFIG["CASCADE_THRESHOLD"]),
            })

    if collateral_rows:
        coll_csv = agg_dir / "collateral_collapse_summary.csv"
        coll_fields = ["seed", "N", "M", "shocked_i", "shocked_j",
                       "collateral_i", "collateral_j", "cos_pre", "cos_post",
                       "delta_cos", "is_cascade"]
        with open(coll_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=coll_fields)
            writer.writeheader()
            writer.writerows(collateral_rows)

        n_cascade = sum(r["is_cascade"] for r in collateral_rows)
        pct       = 100.0 * n_cascade / len(collateral_rows) if collateral_rows else 0.0
        print(f"  Saved: {coll_csv}")
        print(f"  Cascade events: {n_cascade}/{len(collateral_rows)}  ({pct:.1f}%)")
    else:
        print("  No collateral summary files found — skipping collateral CSV.")

    print("\n[06_aggregate_stats] Done.")


if __name__ == "__main__":
    main()
