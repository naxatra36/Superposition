"""
train.py — All training protocol runners.

Every public function returns a results dict; no side-effects such as file I/O.
Callers (experiment scripts) are responsible for saving checkpoints.

Naming conventions
------------------
Universe A : baseline superposition (train_universe_a)
Universe B : post-shock merged state (run_shock_protocol)
Universe C : post-anti-shock state  (run_antishock_protocol)
Universe D : post-neutral irreversibility (run_irreversibility_protocol)
"""
import copy
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import (
    generate_phase1_batch,
    generate_shock_batch,
    generate_antishock_batch,
    generate_neutral_batch,
)
from src.metrics import cosine_np, top_interference_pairs, compute_scar, scar_verdict, recovery_pct
from src.model import TiedAutoencoder


# ─────────────────────────────────────────────────────────────────────────────
# Seed utility
# ─────────────────────────────────────────────────────────────────────────────

def set_global_seed(seed: int) -> None:
    """Lock all random sources to `seed` for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — train Universe A
# ─────────────────────────────────────────────────────────────────────────────

def train_universe_a(
    n: int,
    m: int,
    seed: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[Dict, Dict]:
    """Train the baseline autoencoder on sparse independent features.

    Uses AdamW with plateau-based early stopping.  Returns the best state dict
    (lowest MSE loss seen during training) together with metadata.

    Parameters
    ----------
    n, m    : model dimensions
    seed    : random seed (set globally before training)
    device  : compute device
    cfg     : CONFIG dict from src/config.py

    Returns
    -------
    best_state_dict : dict — model state dict at best loss
    info            : dict with keys:
        best_loss, FEATA, FEATB, cospre, loss_history, top_pairs
    """
    set_global_seed(seed)

    model     = TiedAutoencoder(n, m).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["LR1"],
        weight_decay=cfg["WEIGHT_DECAY"],
    )
    mse = nn.MSELoss()

    loss_history:     List[float] = []
    best_loss        = float("inf")
    best_state:       Optional[Dict] = None
    patience_counter = 0

    for epoch in range(cfg["NUMEPOCHS"]):
        x     = generate_phase1_batch(n, cfg["S_BASE"], cfg["BATCHSIZE"], device)
        optimizer.zero_grad()
        x_hat = model(x)
        loss  = mse(x_hat, x)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)

        if loss_val < best_loss - 1e-7:
            best_loss        = loss_val
            patience_counter = 0
            best_state       = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= cfg["PLATEAU_PATIENCE"]:
            break

    # Restore best weights before analysis
    assert best_state is not None
    model.load_state_dict(best_state)

    W       = model.get_W()                             # (M, N) numpy
    top10   = top_interference_pairs(W, topk=10)        # list of (abs_dot, i, j, signed, cos)
    feata, featb = top10[0][1], top10[0][2]             # rank-1 pair
    cospre  = top10[0][4]                               # cosine of rank-1 pair

    top_pairs_list = [
        {
            "rank":       rank + 1,
            "abs_dot":    float(ab),
            "i":          int(i),
            "j":          int(j),
            "signed_dot": float(signed),
            "cosine":     float(cos),
        }
        for rank, (ab, i, j, signed, cos) in enumerate(top10)
    ]

    info = {
        "best_loss":    best_loss,
        "FEATA":        feata,
        "FEATB":        featb,
        "cospre":       cospre,
        "loss_history": loss_history,
        "top_pairs":    top_pairs_list,
    }
    return best_state, info


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — shock protocol → Universe B
# ─────────────────────────────────────────────────────────────────────────────

def run_shock_protocol(
    n: int,
    m: int,
    base_state: Dict,
    feata: int,
    featb: int,
    seed: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[Dict, Dict]:
    """Run the distributional shock protocol starting from Universe A.

    Trains with full forced correlation (corr=1.0) between feata and featb.
    Uses a two-phase LR schedule: LR2_SLOW → LR2_FAST at step LR2_SWITCH.
    Logs W, loss, and cosine every LOGEVERY steps.

    Parameters
    ----------
    n, m        : model dimensions
    base_state  : state dict from train_universe_a (Universe A weights)
    feata, featb: shocked feature pair
    seed        : random seed
    device      : compute device
    cfg         : CONFIG dict

    Returns
    -------
    final_state : dict — model state dict at end of shock training (Universe B)
    results     : dict with keys:
        trajectory  — list of {"step", "loss", "cos", "W"} dicts
        FEATA, FEATB, cospre, cospost_B, snap_step
    """
    set_global_seed(seed)

    model = TiedAutoencoder(n, m).to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    W0     = model.get_W()
    cospre = cosine_np(W0, feata, featb)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["LR2_SLOW"],
        weight_decay=cfg["WEIGHT_DECAY"],
    )
    mse = nn.MSELoss()

    trajectory: List[Dict] = []
    snap_step:  Optional[int] = None

    for step in range(cfg["SHOCKSTEPS"]):
        # Two-phase LR switch
        if step == cfg["LR2_SWITCH"]:
            for pg in optimizer.param_groups:
                pg["lr"] = cfg["LR2_FAST"]

        x     = generate_shock_batch(n, cfg["S_BASE"], cfg["BATCHSIZE"],
                                     feata, featb, 1.0, device)
        optimizer.zero_grad()
        loss  = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % cfg["LOGEVERY"] == 0:
            W_snap = model.get_W()
            cos    = cosine_np(W_snap, feata, featb)
            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos":  cos,
                "W":    W_snap,        # (M, N) numpy — kept for downstream renderers
            })
            # Snap detection
            if snap_step is None and cos > cfg["SNAP_THRESHOLD"]:
                snap_step = step

    W_final  = model.get_W()
    cospost  = cosine_np(W_final, feata, featb)

    results = {
        "trajectory":  trajectory,
        "FEATA":       feata,
        "FEATB":       featb,
        "cospre":      cospre,
        "cospost_B":   cospost,
        "snap_step":   snap_step if snap_step is not None else -1,
    }
    return {k: v.clone() for k, v in model.state_dict().items()}, results


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — anti-shock protocol → Universe C
# ─────────────────────────────────────────────────────────────────────────────

def run_antishock_protocol(
    n: int,
    m: int,
    base_state: Dict,
    feata: int,
    featb: int,
    seed: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[Dict, Dict]:
    """Run the anti-shock (mutual-exclusion) protocol starting from Universe B.

    Trains with strict mutual exclusion between feata and featb.  Same two-phase
    LR schedule as the shock protocol.  Terminates early if cosine drops below
    ANTISHOCK_STOP_THRESHOLD (geometry has overshot into anti-alignment).

    Parameters
    ----------
    n, m        : model dimensions
    base_state  : state dict from run_shock_protocol (Universe B weights)
    feata, featb: feature pair
    seed        : random seed
    device      : compute device
    cfg         : CONFIG dict

    Returns
    -------
    final_state : dict — Universe C model state dict
    results     : dict with keys:
        trajectory, FEATA, FEATB, cospre, cospost_C
    """
    set_global_seed(seed)

    model = TiedAutoencoder(n, m).to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    W0     = model.get_W()
    cospre = cosine_np(W0, feata, featb)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["LR2_SLOW"],
        weight_decay=cfg["WEIGHT_DECAY"],
    )
    mse = nn.MSELoss()

    trajectory: List[Dict] = []

    for step in range(cfg["LONG_ANTISHOCK_STEPS"]):
        if step == cfg["LR2_SWITCH"]:
            for pg in optimizer.param_groups:
                pg["lr"] = cfg["LR2_FAST"]

        x    = generate_antishock_batch(n, cfg["S_BASE"], cfg["BATCHSIZE"],
                                        feata, featb, device)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % cfg["LOGEVERY"] == 0:
            W_snap = model.get_W()
            cos    = cosine_np(W_snap, feata, featb)
            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos":  cos,
                "W":    W_snap,
            })
            # Early termination — geometry has reached anti-alignment attractor
            if cos < cfg["ANTISHOCK_STOP_THRESHOLD"]:
                break

    W_final = model.get_W()
    cospost = cosine_np(W_final, feata, featb)

    results = {
        "trajectory": trajectory,
        "FEATA":      feata,
        "FEATB":      featb,
        "cospre":     cospre,
        "cospost_C":  cospost,
    }
    return {k: v.clone() for k, v in model.state_dict().items()}, results


# ─────────────────────────────────────────────────────────────────────────────
# Section 7 — neutral irreversibility test → Universe D
# ─────────────────────────────────────────────────────────────────────────────

def run_irreversibility_protocol(
    n: int,
    m: int,
    base_state_b: Dict,
    base_state_a: Dict,
    feata: int,
    featb: int,
    seed: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[Dict, Dict]:
    """Train Universe B on neutral data; measure whether the merge persists.

    The "scar" at each step is defined as: cos_current - cos_universe_A.
    A persistent positive scar means the geometry did not return to baseline.

    Parameters
    ----------
    n, m          : model dimensions
    base_state_b  : Universe B state dict (merged, cos~1.0)
    base_state_a  : Universe A state dict — used to compute cos_universe_a
    feata, featb  : feature pair
    seed          : random seed
    device        : compute device
    cfg           : CONFIG dict

    Returns
    -------
    final_state : dict — Universe D model state dict
    results     : dict with keys:
        trajectory, FEATA, FEATB, cospre, cospost_D,
        cosuniverseA, scarfinal, recovery_pct, verdict
    """
    set_global_seed(seed)

    # Compute Universe A baseline cosine from the saved state
    model_a = TiedAutoencoder(n, m).to(device)
    model_a.load_state_dict(copy.deepcopy(base_state_a))
    W_a         = model_a.get_W()
    cos_univ_a  = cosine_np(W_a, feata, featb)
    del model_a

    # Load Universe B as starting point
    model = TiedAutoencoder(n, m).to(device)
    model.load_state_dict(copy.deepcopy(base_state_b))

    W0     = model.get_W()
    cospre = cosine_np(W0, feata, featb)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["LR2_SLOW"],
        weight_decay=cfg["WEIGHT_DECAY"],
    )
    mse = nn.MSELoss()

    trajectory: List[Dict] = []

    for step in range(cfg["SHOCKSTEPS"]):
        if step == cfg["LR2_SWITCH"]:
            for pg in optimizer.param_groups:
                pg["lr"] = cfg["LR2_FAST"]

        x    = generate_neutral_batch(n, cfg["S_BASE"], cfg["BATCHSIZE"], device)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % cfg["LOGEVERY"] == 0:
            W_snap = model.get_W()
            cos    = cosine_np(W_snap, feata, featb)
            scar   = compute_scar(cos, cos_univ_a)
            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos":  cos,
                "scar": scar,
                "W":    W_snap,
            })

    W_final  = model.get_W()
    cospost  = cosine_np(W_final, feata, featb)
    scar_fin = compute_scar(cospost, cos_univ_a)
    verdict  = scar_verdict(scar_fin, cfg["SCAR_THRESHOLD"])
    rec_pct  = recovery_pct(cos_univ_a, cospost)

    results = {
        "trajectory":   trajectory,
        "FEATA":        feata,
        "FEATB":        featb,
        "cospre":       cospre,
        "cospost_D":    cospost,
        "cosuniverseA": cos_univ_a,
        "scarfinal":    scar_fin,
        "recovery_pct": rec_pct,
        "verdict":      verdict,
    }
    return {k: v.clone() for k, v in model.state_dict().items()}, results


# ─────────────────────────────────────────────────────────────────────────────
# Section 9 — phase boundary cell (single (sparsity, correlation) trial)
# ─────────────────────────────────────────────────────────────────────────────

def shock_until_plateau(
    n: int,
    m: int,
    base_state: Dict,
    feata: int,
    featb: int,
    s: float,
    corr: float,
    seed: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[float, float, int]:
    """Run a single phase-boundary trial and return scalar summary.

    Trains a fresh copy of Universe A under shock with given sparsity s and
    correlation corr.  Applies plateau-based early stopping (tracks cosine
    improvement every 50 steps).

    Parameters
    ----------
    n, m        : model dimensions
    base_state  : Universe A state dict
    feata, featb: feature pair to shock
    s           : sparsity for this trial
    corr        : forced correlation strength [0, 1]
    seed        : trial seed
    device      : compute device
    cfg         : CONFIG dict

    Returns
    -------
    (cospre, cospost, final_step) — three scalars
    """
    set_global_seed(seed)

    model = TiedAutoencoder(n, m).to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    W0     = model.get_W()
    cospre = cosine_np(W0, feata, featb)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["LR2_SLOW"],
        weight_decay=cfg["WEIGHT_DECAY"],
    )
    mse = nn.MSELoss()

    best_cos       = cospre
    patience_count = 0
    final_step     = cfg["BOUNDARY_SHOCKSTEPS"]

    for step in range(cfg["BOUNDARY_SHOCKSTEPS"]):
        if step == cfg["LR2_SWITCH"]:
            for pg in optimizer.param_groups:
                pg["lr"] = cfg["LR2_FAST"]

        x = generate_shock_batch(n, s, cfg["BATCHSIZE"], feata, featb, corr, device)
        optimizer.zero_grad()
        mse(model(x), x).backward()
        optimizer.step()

        # Plateau check every 50 steps (avoid per-step overhead)
        if step % 50 == 0:
            cur_cos = cosine_np(model.get_W(), feata, featb)
            if cur_cos > best_cos + cfg["BOUNDARY_PLATEAU_TOL"]:
                best_cos       = cur_cos
                patience_count = 0
            else:
                patience_count += 50

            if patience_count >= cfg["BOUNDARY_PLATEAU_PATIENCE"]:
                final_step = step
                break

    cospost = cosine_np(model.get_W(), feata, featb)
    return float(cospre), float(cospost), int(final_step)
