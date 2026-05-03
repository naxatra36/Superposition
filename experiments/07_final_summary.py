"""
07_final_summary.py — Section 11: Write final_summary.json per config.

Loads robustness_summary.csv and phase_boundary.pkl and extracts the key
per-config statistics reported in the paper.

Usage
-----
python experiments/07_final_summary.py [--config N20_M5] [--run_root runs]
"""
import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG


def _config_choices():
    return [f"N{n}_M{m}" for (n, m) in CONFIG["NM_CONFIGS"]]


def parse_args():
    p = argparse.ArgumentParser(description="Write final_summary.json.")
    p.add_argument("--config",   default="N20_M5", choices=_config_choices())
    p.add_argument("--run_root", default="runs")
    return p.parse_args()


def _safe_float(val):
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def main():
    args = parse_args()
    print(f"[07_final_summary] config={args.config}")

    parts = args.config.split("_")
    n     = int(parts[0][1:])
    m     = int(parts[1][1:])

    run_root = Path(args.run_root)
    agg_sec8 = run_root / f"N{n}_M{m}" / "aggregate" / "sec8"
    agg_sec9 = run_root / f"N{n}_M{m}" / "aggregate" / "sec9"
    agg_sec11 = run_root / f"N{n}_M{m}" / "aggregate" / "sec11"
    agg_sec11.mkdir(parents=True, exist_ok=True)

    # ── Load robustness CSV ────────────────────────────────────────────────────
    csv_path = agg_sec8 / "robustness_summary.csv"
    mean_row = {}
    std_row  = {}
    if csv_path.exists():
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["seed"] == "MEAN":
                    mean_row = row
                elif row["seed"] == "STD":
                    std_row  = row
    else:
        print(f"  [WARN] {csv_path} not found — will use NaN for CSV-derived stats.")

    # ── Load phase boundary ────────────────────────────────────────────────────
    pb_path = agg_sec9 / "phase_boundary.pkl"
    if pb_path.exists():
        with open(pb_path, "rb") as f:
            pb = pickle.load(f)
        delta_grid = pb["deltagrid"]
        pb_max     = float(np.nanmax(delta_grid))
        pb_min     = float(np.nanmin(delta_grid))
    else:
        print(f"  [WARN] {pb_path} not found — using NaN for phase boundary stats.")
        pb_max = None
        pb_min = None

    # ── Build summary ──────────────────────────────────────────────────────────
    summary = {
        "N": n,
        "M": m,
        "mean_cospre":       _safe_float(mean_row.get("cospre")),
        "std_cospre":        _safe_float(std_row.get("cospre")),
        "mean_cospost_B":    _safe_float(mean_row.get("cospost_B")),
        "mean_cospost_C":    _safe_float(mean_row.get("cospost_C")),
        "mean_cospost_D":    _safe_float(mean_row.get("cospost_D")),
        "mean_scar":         _safe_float(mean_row.get("scar")),
        "std_scar":          _safe_float(std_row.get("scar")),
        "mean_recovery_pct": _safe_float(mean_row.get("recovery_pct")),
        "phase_boundary_max_delta": pb_max,
        "phase_boundary_min_delta": pb_min,
    }

    out_path = agg_sec11 / "final_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {out_path}")

    # ── Print summary ──────────────────────────────────────────────────────────
    print("\n  ── Final Summary ──────────────────────────────────")
    for k, v in summary.items():
        print(f"  {k:30s}: {v}")

    # ── Scar R² note (predicted vs actual scar) ────────────────────────────────
    # The paper's Figure 8 note: predicted scar = cospre (higher initial
    # interference → higher scar).  We approximate R² from the CSV if available.
    if (agg_sec8 / "robustness_summary.csv").exists():
        cosprés, scars = [], []
        with open(agg_sec8 / "robustness_summary.csv") as f:
            for row in csv.DictReader(f):
                if row["seed"] not in ("MEAN", "STD"):
                    try:
                        cosprés.append(float(row["cospre"]))
                        scars.append(float(row["scar"]))
                    except (ValueError, KeyError):
                        pass
        if len(cosprés) >= 2:
            corr = np.corrcoef(cosprés, scars)
            r2   = float(corr[0, 1] ** 2)
            print(f"\n  R²(scar ~ cospre) = {r2:.4f}  (across {len(cosprés)} seeds)")
        else:
            print("\n  Insufficient data to compute R².")

    print("\n[07_final_summary] Done.")


if __name__ == "__main__":
    main()
