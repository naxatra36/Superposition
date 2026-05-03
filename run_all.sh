#!/usr/bin/env bash
# run_all.sh — End-to-end pipeline for the primary config (N=20, M=5).
#
# Usage:
#   bash run_all.sh                  # runs primary config N20_M5
#   bash run_all.sh N40_M10          # runs a different config
#
# All checkpoints are written to runs/N{n}_M{m}/checkpoints/.
# All figures are written to figures_output/.
#
# Estimated wall time (CPU):
#   Experiments 01–04 : ~30–60 min  (depends on hardware)
#   Experiment  05    : ~60–120 min (grid sweep, 5 seeds × 30 cells)
#   Experiments 06–07 : <1 min
#   Figures  1–8      : <2 min
#   Appendix figures  : <1 min

set -euo pipefail

CONFIG="${1:-N20_M5}"
RUN_ROOT="runs"
OUT_DIR="figures_output"

echo "============================================================"
echo "  Scar Law Supplementary — Full Pipeline"
echo "  Config : $CONFIG"
echo "  Run root : $RUN_ROOT"
echo "  Figures  : $OUT_DIR"
echo "============================================================"
echo ""

# ── Experiments ──────────────────────────────────────────────────────────────

echo "[1/7] Training Universe A (all seeds)..."
python experiments/01_train_universes.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[2/7] Running shock protocol → Universe B..."
python experiments/02_run_shock.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[3/7] Running anti-shock protocol → Universe C..."
python experiments/03_run_antishock.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[4/7] Running irreversibility test → Universe D..."
python experiments/04_run_irreversibility.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[5/7] Phase boundary grid sweep..."
python experiments/05_phase_boundary.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[6/7] Aggregating robustness & collateral stats..."
python experiments/06_aggregate_stats.py --config "$CONFIG" --run_root "$RUN_ROOT"

echo "[7/7] Writing final summary..."
python experiments/07_final_summary.py --config "$CONFIG" --run_root "$RUN_ROOT"

# ── Main paper figures ────────────────────────────────────────────────────────

echo ""
echo "Rendering paper figures..."

python figures/render_fig1_interference_heatmaps.py  --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig2_unpacking_trajectory.py   --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig3_collateral_damage.py      --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig4_phase_boundary.py         --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig5_robustness_trajectories.py --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig6_universe_comparison.py    --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig7_irreversibility_test.py   --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_fig8_multiseed_baseline.py     --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"

# ── Appendix figures ──────────────────────────────────────────────────────────

echo ""
echo "Rendering appendix figures..."

python figures/render_appendix_wtw_evolution.py      --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_appendix_transition_diag.py    --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_appendix_scar_timeline.py      --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"
python figures/render_appendix_four_universe.py      --config "$CONFIG" --run_root "$RUN_ROOT" --out_dir "$OUT_DIR"

echo ""
echo "============================================================"
echo "  Pipeline complete."
echo "  Figures → $OUT_DIR/"
echo "  Checkpoints → $RUN_ROOT/$CONFIG/checkpoints/"
echo "============================================================"
