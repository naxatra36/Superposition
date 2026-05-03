"""
config.py — Single source of truth for all hyperparameters.

All numerical constants used anywhere in the package are defined here.
No magic numbers should appear in any other file.
"""
from pathlib import Path

CONFIG = {
    # ── Seeds ─────────────────────────────────────────────────────────────────
    "SEEDS": [42, 16, 36, 64, 123],
    "MASTER_SEED": 42,

    # ── Model configs — (N, M) pairs tested in paper ─────────────────────────
    "NM_CONFIGS": [
        (20, 5),    # primary ratio reported in paper
        (20, 10),
        (40, 5),
        (40, 10),
        (40, 20),
        (100, 10),
    ],

    # ── Phase 1 training (Universe A) ─────────────────────────────────────────
    "S_BASE":            0.05,    # feature sparsity
    "BATCHSIZE":         512,
    "NUMEPOCHS":         3000,
    "LR1":               3e-3,
    "WEIGHT_DECAY":      1e-4,
    "PLATEAU_PATIENCE":  200,     # epochs without improvement before early stop

    # ── Shock / anti-shock / irreversibility protocols (Phases 2–7) ───────────
    "LR2_SLOW":          1e-5,    # initial LR for all phase-2 protocols
    "LR2_FAST":          1e-4,    # LR after switch
    "LR2_SWITCH":        2000,    # step at which LR switches
    "SHOCKSTEPS":        15000,   # total gradient steps for shock + irrev. protocols
    "LONG_ANTISHOCK_STEPS": 15000,  # total steps for anti-shock (may terminate early)
    "LOGEVERY":          5,       # log every N gradient steps (controls trajectory density)

    # ── Snap-step detection ────────────────────────────────────────────────────
    "SNAP_THRESHOLD":    0.95,    # cosine value above which snap is recorded

    # ── Phase boundary sweep (Sec 9) ──────────────────────────────────────────
    "SPARSITY_VALUES":     [0.02, 0.05, 0.10, 0.15, 0.20],
    "CORRELATION_VALUES":  [0.0,  0.2,  0.4,  0.6,  0.8,  1.0],
    "BOUNDARY_SHOCKSTEPS":       5000,
    "BOUNDARY_PLATEAU_PATIENCE": 300,
    "BOUNDARY_PLATEAU_TOL":      0.002,
    "NUM_SEEDS_BOUNDARY":        5,   # = len(SEEDS), use all seeds

    # ── Scar / irreversibility thresholds ─────────────────────────────────────
    "SCAR_THRESHOLD":           0.05,   # |scar| > this → IRREVERSIBLE verdict
    "ANTISHOCK_STOP_THRESHOLD": -0.95,  # stop anti-shock if cosine drops below this

    # ── Transition diagnostics (Sec 4) ────────────────────────────────────────
    "SNAP_WINDOW":               20,     # ±steps around t* for zoom panel
    "TRANSITION_SHARP_THRESH":   0.002,  # peak |Δcos| above which = "sharp"

    # ── Collateral cascade threshold ──────────────────────────────────────────
    "CASCADE_THRESHOLD": 0.05,   # |Δcos| for bystander pair to count as cascade

    # ── Output paths (relative to package root) ───────────────────────────────
    "RUN_ROOT":         Path("runs"),
    "CHECKPOINT_SUBDIR": "checkpoints",
    "FIGURES_OUTPUT":   Path("figures_output"),
}
