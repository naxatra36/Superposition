# ============================================================
# COMPLETE END-TO-END MULTI-SEED + MULTI-(N,M) PIPELINE
# Sections 1 to 11
# - each seed finds its own pair
# - all graphs/heatmaps generated for all seeds
# - folder structure per (N,M) config
# - includes current ratio (20,5)
# - fixed feature indexing: feature vectors are columns W[:, i]
# ============================================================

import os
import copy
import csv
import json
import math
import pickle
import random
import warnings
import shutil
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.optim as optim

from mpl_toolkits.axes_grid1.inset_locator import inset_axes

warnings.filterwarnings("ignore")

# ============================================================
# DEVICE + DETERMINISM
# ============================================================

MASTER_SEED = 42

def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
        deterministic_msg = "Deterministic algorithms : ON"
    except Exception as e:
        deterministic_msg = f"Deterministic algorithms : partially unavailable ({e})"

    return deterministic_msg

set_global_seed(MASTER_SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVNAME = f"CUDA — {torch.cuda.get_device_name(0)}"
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    DEVICE = torch.device("mps")
    DEVNAME = "MPS — Apple Silicon GPU"
else:
    DEVICE = torch.device("cpu")
    DEVNAME = "CPU"

print(f"Device : {DEVNAME}")
print(set_global_seed(MASTER_SEED))

# ============================================================
# STYLE
# ============================================================

BG = "#0d0d0d"
WHITE = "#ffffff"
GRAY = "#888888"
CYAN = "#00d4ff"
GOLD = "#ffd700"
RED = "#ff4444"
GREEN = "#44ff88"
MAGENTA = "#ff00ff"
ORANGE = "#ff8c00"
YELLOW = "#f5e642"

plt.rcParams["figure.facecolor"] = BG
plt.rcParams["axes.facecolor"] = BG
plt.rcParams["savefig.facecolor"] = BG

def set_dark_ax(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=WHITE)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRAY)

def save_dark_fig(path, dpi=160):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close()

# ============================================================
# GLOBAL EXPERIMENT HYPERPARAMETERS
# ============================================================

SEEDS = [42, 16, 36, 64, 123]

NM_CONFIGS = [
    (20, 5),   # current ratio
    (20, 10),
    (40, 5),
    (40, 10),
    (40, 20),
    (100, 10),
]

S_BASE = 0.05

BATCHSIZE = 512
NUMEPOCHS = 3000
LR1 = 3e-3
WEIGHTDECAY = 1e-4
PLATEAU_PATIENCE = 200

LR2_SLOW = 1e-5
LR2_FAST = 1e-4
LR2_SWITCH = 2000
SHOCKSTEPS = 15000
LOGEVERY = 5
LONG_ANTISHOCK_STEPS = 15000

NUMSEEDS_BOUNDARY = 5
BOUNDARY_SHOCKSTEPS = 5000
BOUNDARY_PLATEAU_PATIENCE = 300
BOUNDARY_PLATEAU_TOL = 0.002

SPARSITY_VALUES = [0.02, 0.05, 0.10, 0.15, 0.20]
CORRELATION_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

RUN_ROOT = Path("runs")

# ============================================================
# MODEL
# ============================================================

class TiedAutoencoder(nn.Module):
    def __init__(self, n, m):
        super().__init__()
        self.W = nn.Parameter(torch.nn.init.orthogonal_(torch.empty(m, n)) * 0.3)
        self.b = nn.Parameter(torch.zeros(m))
        self.c = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        h = torch.relu(x @ self.W.T + self.b)
        xhat = h @ self.W + self.c
        return xhat

    def get_W(self):
        return self.W.detach().cpu().numpy().copy()

# ============================================================
# UTILS
# ============================================================

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def gram(W):
    return W.T @ W

def cosine_np(W, i, j):
    vi = W[:, i]
    vj = W[:, j]
    return float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-12))

def norm_np(W, i):
    return float(np.linalg.norm(W[:, i]))

def mse_loss(model, x):
    return nn.MSELoss()(model(x), x)

def top_interference_pairs(W, topk=10):
    WtW = gram(W)
    pairs = []
    for i in range(W.shape[1]):
        for j in range(i + 1, W.shape[1]):
            pairs.append((abs(WtW[i, j]), i, j, WtW[i, j], cosine_np(W, i, j)))
    pairs.sort(reverse=True, key=lambda z: z[0])
    return pairs[:topk]

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def load_ckpt(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)

def W_from_state_dict(state_dict, n, m):
    model = TiedAutoencoder(n, m)
    model.load_state_dict(state_dict)
    return model.get_W()

# ============================================================
# DATA GENERATORS
# ============================================================

def generate_phase1_batch(n, s, batchsize, device):
    mask = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x = mask * magnitudes
    return x.to(device)

def generate_shock_batch(n, s, batchsize, feata, featb, corr, device):
    mask = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x = mask * magnitudes
    active_a = x[:, feata] > 0
    force = torch.rand(batchsize, device=x.device) < corr
    idx = active_a & force
    x[idx, featb] = x[idx, feata]
    return x.to(device)

def generate_antishock_batch(n, s, batchsize, feata, featb, device):
    mask = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x = mask * magnitudes
    active_a = x[:, feata] > 0
    active_b = x[:, featb] > 0
    x[active_a, featb] = 0.0
    x[active_b, feata] = 0.0
    return x.to(device)

def generate_neutral_batch(n, s, batchsize, device):
    return generate_phase1_batch(n, s, batchsize, device)

# ============================================================
# SECTION 1
# ============================================================

def run_section1(n, m, seed, seed_dir, ckpt_dir, verbose=True):
    secdir = seed_dir / "sec1"
    ensure_dir(secdir)
    set_global_seed(seed)

    model = TiedAutoencoder(n, m).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR1, weight_decay=WEIGHTDECAY)
    mse = nn.MSELoss()

    loss_history = []
    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    if verbose:
        print("\n" + "=" * 60)
        print(f"  SEED {seed} | [Sec 1] Training Universe A | N={n}, M={m}")
        print("=" * 60)

    for epoch in range(NUMEPOCHS):
        x = generate_phase1_batch(n, S_BASE, BATCHSIZE, DEVICE)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        lv = float(loss.item())
        loss_history.append(lv)

        if lv < best_loss - 1e-7:
            best_loss = lv
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PLATEAU_PATIENCE:
            if verbose:
                print(f"    Plateau at epoch {epoch}, best_loss={best_loss:.6f}")
            break

    model.load_state_dict(best_state)
    W = model.get_W()
    pairs = top_interference_pairs(W, topk=10)
    fa, fb = pairs[0][1], pairs[0][2]
    cospre = cosine_np(W, fa, fb)

    if verbose:
        print(f"    best_loss={best_loss:.6f}  pair=({fa},{fb})  cospre={cospre:.4f}")
        print("\nTop Off-Diagonal Interference Pairs")
        print("Rank  FeatA  FeatB   |dot|      signed_dot   cosine")
        print("-" * 60)
        for rank, (val, i, j, signed, cosv) in enumerate(pairs, 1):
            flag = "  USE THIS" if rank == 1 else ""
            print(f"{rank:>4d}  {i:>5d}  {j:>5d}   {val:>7.4f}    {signed:>9.4f}   {cosv:>7.4f}{flag}")

    ckpt = {
        "model_state_dict": model.state_dict(),
        "best_loss": best_loss,
        "FEATA": fa,
        "FEATB": fb,
        "cospre": cospre,
        "loss_history": loss_history,
        "seed": seed,
        "N": n,
        "M": m,
        "S": S_BASE,
    }
    torch.save(ckpt, ckpt_dir / f"universeA_seed{seed}.pt")

    WtW = gram(W)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    set_dark_ax(ax)
    im = ax.imshow(WtW, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=WHITE)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=WHITE)
    ax.set_title(rf"Interference Matrix $W^T W$ — Universe A — seed={seed}", color=WHITE)
    ax.set_xlabel("Feature Index", color=WHITE)
    ax.set_ylabel("Feature Index", color=WHITE)

    for r, c in [(fa, fb), (fb, fa)]:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=GOLD, lw=2.5))

    ax2 = axes[1]
    set_dark_ax(ax2)
    ax2.plot(loss_history, color=CYAN, lw=1.5)
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.15, color=GRAY)
    ax2.set_title("Training Loss", color=WHITE)
    ax2.set_xlabel("Epoch", color=WHITE)
    ax2.set_ylabel("MSE", color=WHITE)

    save_dark_fig(secdir / "experimentA_baseline.png")

    save_json(secdir / "section1_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "best_loss": best_loss,
        "FEATA": fa,
        "FEATB": fb,
        "cospre": cospre,
        "top_pairs": [
            {"rank": k+1, "abs_dot": float(v[0]), "i": int(v[1]), "j": int(v[2]), "signed_dot": float(v[3]), "cosine": float(v[4])}
            for k, v in enumerate(pairs)
        ]
    })

    return {
        "best_state": best_state,
        "best_loss": best_loss,
        "FEATA": fa,
        "FEATB": fb,
        "cospre": cospre,
        "loss_history": loss_history,
        "WtW": WtW,
    }

# ============================================================
# SECTION 2
# ============================================================

def run_section2(n, m, seed, seed_dir, ckpt_dir, verbose=True):
    secdir = seed_dir / "sec2"
    ensure_dir(secdir)

    a_path = ckpt_dir / f"universeA_seed{seed}.pt"
    A = load_ckpt(a_path, map_location=DEVICE)

    FEATA = int(A["FEATA"])
    FEATB = int(A["FEATB"])

    model = TiedAutoencoder(n, m).to(DEVICE)
    model.load_state_dict(A["model_state_dict"])

    optimizer = optim.AdamW(model.parameters(), lr=LR2_SLOW, weight_decay=WEIGHTDECAY)
    mse = nn.MSELoss()

    W0 = model.get_W()
    cospre = cosine_np(W0, FEATA, FEATB)

    trajectory = []
    snap_step = None

    if verbose:
        print(f"\n  [Sec 2] Shock training | seed={seed} pair=({FEATA},{FEATB}) cospre={cospre:.4f}")

    for step in range(SHOCKSTEPS):
        if step == LR2_SWITCH:
            for pg in optimizer.param_groups:
                pg["lr"] = LR2_FAST

        x = generate_shock_batch(n, S_BASE, BATCHSIZE, FEATA, FEATB, corr=1.0, device=DEVICE)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % LOGEVERY == 0:
            W = model.get_W()
            curcos = cosine_np(W, FEATA, FEATB)

            if snap_step is None and curcos > 0.95:
                snap_step = step

            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos": curcos,
                "W": W.copy(),
            })

            if verbose and step % 500 == 0:
                print(f"    step={step:5d} loss={loss.item():.6f} cos={curcos:.4f}")

    Wf = model.get_W()
    cospost_B = cosine_np(Wf, FEATA, FEATB)

    out_ckpt = {
        "model_state_dict": model.state_dict(),
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_B": cospost_B,
        "snap_step": snap_step if snap_step is not None else 0,
        "N": n,
        "M": m,
        "seed": seed,
    }
    torch.save(out_ckpt, ckpt_dir / f"universeB_seed{seed}.pt")

    with open(ckpt_dir / f"shocktrajectory_seed{seed}.pkl", "wb") as f:
        pickle.dump({
            "trajectory": trajectory,
            "FEATA": FEATA,
            "FEATB": FEATB,
            "cospre": cospre,
            "cospost_B": cospost_B,
            "snap_step": snap_step if snap_step is not None else 0,
            "N": n,
            "M": m,
            "seed": seed,
        }, f)

    steps = np.array([t["step"] for t in trajectory])
    cosvals = np.array([t["cos"] for t in trajectory])
    losses = np.array([t["loss"] for t in trajectory])

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    set_dark_ax(ax)
    ax.plot(steps, cosvals, color=GOLD, lw=2)
    ax.axhline(1.0, color=GREEN, ls="--", lw=1, label="aligned 1.0")
    ax.axhline(0.95, color=GRAY, ls=":", lw=1, label="snap 0.95")
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.3, label="LR bump")
    if snap_step is not None:
        ax.axvline(snap_step, color=RED, ls=":", lw=1.3, label=f"snap {snap_step}")
    ax.set_ylabel("Cosine", color=WHITE)
    ax.set_ylim(min(0.65, cosvals.min()-0.05), 1.02)
    ax.set_title(f"Section 2 Shock Trajectory — seed={seed}", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=8)

    ax = axes[1]
    set_dark_ax(ax)
    ax.plot(steps, losses, color=ORANGE, lw=1.5)
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.3)
    ax.set_yscale("log")
    ax.set_xlabel("Gradient Step", color=WHITE)
    ax.set_ylabel("Loss", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)

    save_dark_fig(secdir / "shock_trajectory.png")

    save_json(secdir / "section2_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_B": cospost_B,
        "snap_step": snap_step if snap_step is not None else 0
    })

    return {
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_B": cospost_B,
        "snap_step": snap_step if snap_step is not None else 0,
        "trajectory": trajectory,
    }

# ============================================================
# SECTION 3
# ============================================================

def run_section3(n, m, seed, seed_dir, ckpt_dir, verbose=True):
    secdir = seed_dir / "sec3"
    ensure_dir(secdir)

    path = ckpt_dir / f"shocktrajectory_seed{seed}.pkl"
    if not path.exists():
        return None

    with open(path, "rb") as f:
        data = pickle.load(f)

    trajectory = data["trajectory"]
    FEATA = data["FEATA"]
    FEATB = data["FEATB"]

    steps = np.array([t["step"] for t in trajectory])
    losses = np.array([t["loss"] for t in trajectory])
    Ws = np.array([t["W"] for t in trajectory])

    cosAB = np.array([cosine_np(Ws[t], FEATA, FEATB) for t in range(len(Ws))])
    normA = np.array([norm_np(Ws[t], FEATA) for t in range(len(Ws))])
    normB = np.array([norm_np(Ws[t], FEATB) for t in range(len(Ws))])

    delta = np.abs(np.diff(cosAB))
    tstar_idx = int(np.argmax(delta)) if len(delta) > 0 else 0
    tstar = steps[tstar_idx] if len(steps) > 0 else 0

    Wpre = Ws[0]
    Wpost = Ws[-1]
    WtWpre = gram(Wpre)
    WtWpost = gram(Wpost)
    vmax = max(abs(WtWpre).max(), abs(WtWpost).max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)

    for ax, WtW, title, color_h in zip(
        axes,
        [WtWpre, WtWpost],
        [f"BEFORE Shock — seed={seed}", f"AFTER Shock — seed={seed}"],
        [GOLD, RED]
    ):
        set_dark_ax(ax)
        im = ax.imshow(WtW, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color=WHITE)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=WHITE)
        ax.set_title(title, color=WHITE)
        ax.set_xlabel("Feature Index", color=WHITE)
        ax.set_ylabel("Feature Index", color=WHITE)
        for r, c in [(FEATA, FEATB), (FEATB, FEATA)]:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=color_h, lw=2.5))

    save_dark_fig(secdir / "fig1_interference_heatmaps.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    set_dark_ax(ax)
    ax.plot(steps, cosAB, color=CYAN, lw=2)
    ax.axhline(1.0, color=GREEN, ls="--", lw=1)
    ax.axhline(0.0, color=RED, ls="--", lw=1)
    ax.axvline(tstar, color=GOLD, ls=":", lw=2)
    ax.set_ylabel("Cosine", color=WHITE)
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.set_title(f"Feature {FEATA} vs {FEATB} — seed={seed}", color=WHITE)

    ax = axes[1]
    set_dark_ax(ax)
    ax.plot(steps, normA, color=GOLD, lw=2, label=f"W[:,{FEATA}]")
    ax.plot(steps, normB, color=RED, lw=2, ls="--", label=f"W[:,{FEATB}]")
    ax.axvline(tstar, color=GOLD, ls=":", lw=1.5)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=8)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.set_ylabel("Norm", color=WHITE)

    ax = axes[2]
    set_dark_ax(ax)
    ax.plot(steps, losses, color=ORANGE, lw=1.5)
    ax.axvline(tstar, color=GOLD, ls=":", lw=1.5)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.set_ylabel("Loss", color=WHITE)
    ax.set_xlabel("Gradient Step", color=WHITE)

    save_dark_fig(secdir / "fig2_unpacking_trajectory.png")

    # PATCH 1: use top_pairs from sec1 JSON instead of arbitrary first-10
    sec1_json_path = seed_dir / "sec1" / "section1_summary.json"
    if sec1_json_path.exists():
        with open(sec1_json_path) as f:
            sec1_data = json.load(f)
        # ranks 2–10 from sec1 (skip rank 1 = the shocked pair)
        collateral_pairs = [
            (p["i"], p["j"]) for p in sec1_data["top_pairs"]
            if (p["i"], p["j"]) != (FEATA, FEATB) and (p["j"], p["i"]) != (FEATA, FEATB)
        ][:9]
    else:
        # fallback to original behaviour
        all_pairs = [(abs(gram(Ws[0])[i, j]), i, j)
                     for i in range(n) for j in range(i+1, n)
                     if (i, j) != (FEATA, FEATB)]
        all_pairs.sort(reverse=True)
        collateral_pairs = [(i, j) for _, i, j in all_pairs[:9]]

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(BG)
    set_dark_ax(ax)
    cmap = plt.cm.get_cmap("tab10")

    for k, (i, j) in enumerate(collateral_pairs):
        vals = [cosine_np(W, i, j) for W in Ws]
        ax.plot(steps, vals, color=cmap(k), alpha=0.7, lw=1.2, label=f"{i},{j}")

    ax.plot(steps, cosAB, color=WHITE, lw=2.5, label=f"SHOCKED {FEATA},{FEATB}")
    ax.axvline(tstar, color=GOLD, ls=":", lw=2)
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.set_title(f"Collateral Geometric Ripple — seed={seed}", color=WHITE)
    ax.set_xlabel("Gradient Step", color=WHITE)
    ax.set_ylabel("Cosine", color=WHITE)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=7, ncol=3)

    save_dark_fig(secdir / "fig3_collateral_damage.png")

    # NEW: save collateral cosines at pre and post shock for JSON analysis
    collateral_records = []
    for (ci, cj) in collateral_pairs:
        cos_pre  = float(cosine_np(Ws[0],  ci, cj))
        cos_post = float(cosine_np(Ws[-1], ci, cj))
        collateral_records.append({
            "i": ci, "j": cj,
            "cos_pre_shock":  cos_pre,
            "cos_post_shock": cos_post,
            "delta_cos":      cos_post - cos_pre,
        })

    save_json(secdir / "section3_collateral_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "shocked_pair_cos_pre":  float(cosAB[0]),
        "shocked_pair_cos_post": float(cosAB[-1]),
        "collateral_pairs": collateral_records,
    })

    T = len(Ws)
    keyframes_idx = sorted(set(np.clip([0, T // 5, (2 * T) // 5, (3 * T) // 5, (4 * T) // 5, T - 1], 0, T - 1).tolist()))
    fig, axes = plt.subplots(1, len(keyframes_idx), figsize=(4 * len(keyframes_idx), 4))
    if len(keyframes_idx) == 1:
        axes = [axes]
    fig.patch.set_facecolor(BG)

    vmaxglobal = max(abs(gram(Ws[t])).max() for t in keyframes_idx)
    for ax, tidx in zip(axes, keyframes_idx):
        set_dark_ax(ax)
        WtW = gram(Ws[tidx])
        ax.imshow(WtW, cmap="RdBu_r", vmin=-vmaxglobal, vmax=vmaxglobal, aspect="auto")
        ax.set_title(f"Step {steps[tidx]}", color=WHITE, fontsize=9)
        for r, c in [(FEATA, FEATB), (FEATB, FEATA)]:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=GOLD, lw=2))
        ax.tick_params(colors=WHITE, labelsize=6)

    save_dark_fig(secdir / "fig4_WtW_evolution.png")

    save_json(secdir / "section3_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "pre_shock_cos": float(cosAB[0]),
        "post_shock_cos": float(cosAB[-1]),
        "delta_cos": float(cosAB[-1] - cosAB[0]),
        "tstar_step": int(tstar),
    })

    return {
        "steps": steps,
        "losses": losses,
        "cosAB": cosAB,
        "normA": normA,
        "normB": normB,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "trajectory": trajectory,
    }

# ============================================================
# SECTION 4
# ============================================================

def run_section4(seed, seed_dir, sec3):
    secdir = seed_dir / "sec4"
    ensure_dir(secdir)

    if sec3 is None:
        return None

    steps = sec3["steps"]
    cosAB = sec3["cosAB"]
    FEATA = sec3["FEATA"]
    FEATB = sec3["FEATB"]

    dcos = np.diff(cosAB)
    abs_dcos = np.abs(dcos)
    tstar_idx = int(np.argmax(abs_dcos)) if len(abs_dcos) else 0
    tstar_step = steps[tstar_idx] if len(steps) else 0

    window = 20
    lo = max(0, tstar_idx - window)
    hi = min(len(cosAB) - 1, tstar_idx + window)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    set_dark_ax(ax)
    ax.plot(steps[1:], dcos, color=CYAN, lw=1.5)
    ax.axvline(tstar_step, color=GOLD, ls=":", lw=2)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_title(f"Stepwise cosine change: ({FEATA},{FEATB}) — seed={seed}", color=WHITE)
    ax.set_xlabel("Gradient Step", color=WHITE)
    ax.set_ylabel("Delta cosine", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)

    ax = axes[1]
    set_dark_ax(ax)
    ax.plot(steps[lo:hi+1], cosAB[lo:hi+1], color=WHITE, lw=2)
    ax.axvline(tstar_step, color=GOLD, ls=":", lw=2)
    ax.set_title("Transition window zoom", color=WHITE)
    ax.set_xlabel("Gradient Step", color=WHITE)
    ax.set_ylabel("Cosine", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)

    save_dark_fig(secdir / "fig4b_transition_diagnostics.png")

    # PATCH 2: add transition_sharpness classification
    peak = float(abs_dcos[tstar_idx]) if len(abs_dcos) else 0.0
    save_json(secdir / "section4_summary.json", {
        "seed": seed,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "tstar_step": int(tstar_step),
        "peak_abs_dcos": peak,
        "transition_sharpness": "sharp" if peak > 0.002 else "gradual",  # NEW
    })

    return {
        "tstar_idx": tstar_idx,
        "tstar_step": tstar_step,
        "peak_abs_dcos": float(abs_dcos[tstar_idx]) if len(abs_dcos) else 0.0
    }

# ============================================================
# SECTION 5
# ============================================================

def run_section5(n, m, seed, seed_dir, ckpt_dir, verbose=True):
    secdir = seed_dir / "sec5"
    ensure_dir(secdir)

    B = load_ckpt(ckpt_dir / f"universeB_seed{seed}.pt", map_location=DEVICE)
    FEATA = int(B["FEATA"])
    FEATB = int(B["FEATB"])

    model = TiedAutoencoder(n, m).to(DEVICE)
    model.load_state_dict(B["model_state_dict"])

    W0 = model.get_W()
    cospre = cosine_np(W0, FEATA, FEATB)

    optimizer = optim.AdamW(model.parameters(), lr=LR2_SLOW, weight_decay=WEIGHTDECAY)
    mse = nn.MSELoss()

    trajectory = []

    if verbose:
        print(f"\n  [Sec 5] Anti-shock | seed={seed} pair=({FEATA},{FEATB}) cospre={cospre:.4f}")

    for step in range(LONG_ANTISHOCK_STEPS):
        if step == LR2_SWITCH:
            for pg in optimizer.param_groups:
                pg["lr"] = LR2_FAST

        x = generate_antishock_batch(n, S_BASE, BATCHSIZE, FEATA, FEATB, DEVICE)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % LOGEVERY == 0:
            W = model.get_W()
            curcos = cosine_np(W, FEATA, FEATB)
            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos": curcos,
                "W": W.copy(),
            })

            if verbose and step % 500 == 0:
                print(f"    step={step:5d} loss={loss.item():.6f} cos={curcos:.4f}")

            if curcos < -0.95:
                break

    Wf = model.get_W()
    cospost_C = cosine_np(Wf, FEATA, FEATB)

    torch.save({
        "model_state_dict": model.state_dict(),
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_C": cospost_C,
        "seed": seed,
        "N": n,
        "M": m,
    }, ckpt_dir / f"universeC_seed{seed}.pt")

    with open(ckpt_dir / f"antishocktrajectory_seed{seed}.pkl", "wb") as f:
        pickle.dump({
            "trajectory": trajectory,
            "FEATA": FEATA,
            "FEATB": FEATB,
            "cospre": cospre,
            "cospost_C": cospost_C,
            "N": n,
            "M": m,
            "seed": seed,
        }, f)

    steps = np.array([t["step"] for t in trajectory])
    cosvals = np.array([t["cos"] for t in trajectory])
    losses = np.array([t["loss"] for t in trajectory])

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    set_dark_ax(ax)
    ax.plot(steps, cosvals, color=MAGENTA, lw=2)
    ax.axhline(1.0, color=GOLD, ls="--", lw=1)
    ax.axhline(0.0, color=GRAY, ls="--", lw=1)
    ax.axhline(-1.0, color=GREEN, ls="--", lw=1)
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.3)
    ax.set_ylabel("Cosine", color=WHITE)
    ax.set_title(f"Anti-shock trajectory — seed={seed}", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)

    ax = axes[1]
    set_dark_ax(ax)
    ax.plot(steps, losses, color=ORANGE, lw=1.5)
    ax.set_yscale("log")
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.3)
    ax.set_xlabel("Gradient Step", color=WHITE)
    ax.set_ylabel("Loss", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)

    save_dark_fig(secdir / "fig5_antishock_trajectory.png")

    save_json(secdir / "section5_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_C": cospost_C
    })

    return {
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_C": cospost_C,
        "trajectory": trajectory,
    }

# ============================================================
# SECTION 6
# ============================================================

def run_section6(n, m, seed, seed_dir, ckpt_dir):
    secdir = seed_dir / "sec6"
    ensure_dir(secdir)

    A = load_ckpt(ckpt_dir / f"universeA_seed{seed}.pt", map_location="cpu")
    B = load_ckpt(ckpt_dir / f"universeB_seed{seed}.pt", map_location="cpu")
    C = load_ckpt(ckpt_dir / f"universeC_seed{seed}.pt", map_location="cpu")

    FEATA = int(A["FEATA"])
    FEATB = int(A["FEATB"])

    Ws = {
        "A": W_from_state_dict(A["model_state_dict"], n, m),
        "B": W_from_state_dict(B["model_state_dict"], n, m),
        "C": W_from_state_dict(C["model_state_dict"], n, m),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor(BG)

    vmax = max(abs(gram(W)).max() for W in Ws.values())

    for ax, name in zip(axes, ["A", "B", "C"]):
        set_dark_ax(ax)
        ax.imshow(gram(Ws[name]), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(f"Universe {name} — seed={seed}", color=WHITE)
        for r, c in [(FEATA, FEATB), (FEATB, FEATA)]:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=GOLD, lw=2))

    save_dark_fig(secdir / "fig6_universe_comparison.png")

    out = {name: cosine_np(Ws[name], FEATA, FEATB) for name in Ws}
    save_json(secdir / "section6_summary.json", {
        "seed": seed,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cosA": out["A"],
        "cosB": out["B"],
        "cosC": out["C"],
    })
    return out

# ============================================================
# SECTION 7
# ============================================================

def run_section7(n, m, seed, seed_dir, ckpt_dir, verbose=True):
    secdir = seed_dir / "sec7"
    ensure_dir(secdir)

    A = load_ckpt(ckpt_dir / f"universeA_seed{seed}.pt", map_location=DEVICE)
    B = load_ckpt(ckpt_dir / f"universeB_seed{seed}.pt", map_location=DEVICE)

    FEATA = int(A["FEATA"])
    FEATB = int(A["FEATB"])

    modelA = TiedAutoencoder(n, m).to(DEVICE)
    modelA.load_state_dict(A["model_state_dict"])
    WA = modelA.get_W()
    cos_universeA = cosine_np(WA, FEATA, FEATB)

    model = TiedAutoencoder(n, m).to(DEVICE)
    model.load_state_dict(B["model_state_dict"])
    W0 = model.get_W()
    cospre = cosine_np(W0, FEATA, FEATB)

    optimizer = optim.AdamW(model.parameters(), lr=LR2_SLOW, weight_decay=WEIGHTDECAY)
    mse = nn.MSELoss()
    trajectory = []

    if verbose:
        print(f"\n  [Sec 7] Neutral irreversibility | seed={seed} pair=({FEATA},{FEATB})")

    for step in range(SHOCKSTEPS):
        if step == LR2_SWITCH:
            for pg in optimizer.param_groups:
                pg["lr"] = LR2_FAST

        x = generate_neutral_batch(n, S_BASE, BATCHSIZE, DEVICE)
        optimizer.zero_grad()
        loss = mse(model(x), x)
        loss.backward()
        optimizer.step()

        if step % LOGEVERY == 0:
            W = model.get_W()
            curcos = cosine_np(W, FEATA, FEATB)
            scar = curcos - cos_universeA
            trajectory.append({
                "step": step,
                "loss": float(loss.item()),
                "cos": curcos,
                "scar": scar,
                "W": W.copy(),
            })
            if verbose and step % 500 == 0:
                print(f"    step={step:5d} loss={loss.item():.6f} cos={curcos:.4f}")

    Wf = model.get_W()
    cospost_D = cosine_np(Wf, FEATA, FEATB)
    scarfinal = cospost_D - cos_universeA

    gap = 1.0 - cos_universeA
    recovered = 1.0 - cospost_D
    recovery_pct = recovered / (gap + 1e-12)

    verdict = "IRREVERSIBLE" if abs(scarfinal) > 0.05 else "RECOVERED"

    torch.save({
        "model_state_dict": model.state_dict(),
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cospre": cospre,
        "cospost_D": cospost_D,
        "seed": seed,
        "N": n,
        "M": m,
    }, ckpt_dir / f"universeD_seed{seed}.pt")

    with open(ckpt_dir / f"irreversibilitytrajectory_seed{seed}.pkl", "wb") as f:
        pickle.dump({
            "trajectory": trajectory,
            "FEATA": FEATA,
            "FEATB": FEATB,
            "cospre": cospre,
            "cospost_D": cospost_D,
            "cosuniverseA": cos_universeA,
            "scarfinal": scarfinal,
            "recovery_pct": recovery_pct,
            "verdict": verdict,
            "seed": seed,
            "N": n,
            "M": m,
        }, f)

    save_json(secdir / "section7_summary.json", {
        "seed": seed,
        "N": n,
        "M": m,
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cosuniverseA": cos_universeA,
        "cospost_B_start": cospre,
        "cospost_D": cospost_D,
        "scar": scarfinal,
        "recovery_pct": recovery_pct,
        "verdict": verdict
    })

    return {
        "FEATA": FEATA,
        "FEATB": FEATB,
        "cosuniverseA": cos_universeA,
        "cospre": cospre,
        "cospost_D": cospost_D,
        "scarfinal": scarfinal,
        "recovery_pct": recovery_pct,
        "verdict": verdict,
        "trajectory": trajectory,
    }

# ============================================================
# SECTION 7b
# ============================================================

def run_section7b(seed, seed_dir, ckpt_dir):
    secdir = seed_dir / "sec7b"
    ensure_dir(secdir)

    with open(ckpt_dir / f"irreversibilitytrajectory_seed{seed}.pkl", "rb") as f:
        data = pickle.load(f)

    C = load_ckpt(ckpt_dir / f"universeC_seed{seed}.pt", map_location="cpu")

    trajectory = data["trajectory"]
    FEATA = data["FEATA"]
    FEATB = data["FEATB"]
    cospre = data["cospre"]
    cospost = data["cospost_D"]
    cosuniverseA = data["cosuniverseA"]
    scarfinal = data["scarfinal"]
    verdict = data["verdict"]
    cosuniverseC = float(C["cospost_C"])

    steps = np.array([t["step"] for t in trajectory])
    cosD = np.array([t["cos"] for t in trajectory])
    scars = np.array([t["scar"] for t in trajectory])

    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.12)

    axmain = fig.add_subplot(gs[0])
    set_dark_ax(axmain)
    axmain.plot(steps, cosD, color=ORANGE, lw=2.5, label=f"{FEATA},{FEATB} Universe D")
    axmain.axhline(cosuniverseA, color=GREEN, lw=1.5, ls="--", alpha=0.8, label=f"Universe A {cosuniverseA:.4f}")
    axmain.axhline(1.0, color=GOLD, lw=1.5, ls="--", alpha=0.8, label=f"Universe B start {cospre:.4f}")
    axmain.axhline(cospost, color=MAGENTA, lw=1.0, ls=":", alpha=0.7, label=f"Universe D final {cospost:.4f}")
    axmain.axvline(LR2_SWITCH, color=CYAN, lw=1.2, ls=":", alpha=0.6, label="LR bump at step 2000")
    axmain.set_xlim(0, steps[-1] if len(steps) else SHOCKSTEPS)
    axmain.set_ylim(min(0.60, cosD.min()-0.02), 1.05)
    axmain.set_ylabel("Cosine Similarity", color=WHITE, fontsize=11)
    axmain.set_title(f"Section 7 Irreversibility Test — seed={seed}", color=WHITE, fontsize=12, pad=10)
    axmain.grid(True, alpha=0.08, color=GRAY)
    axmain.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=8.5, loc="lower left")

    axinset = inset_axes(axmain, width="30%", height="40%", loc="upper right")
    set_dark_ax(axinset)
    mask = steps >= 10000
    if np.any(mask):
        axinset.plot(steps[mask], cosD[mask], color=ORANGE, lw=2)
        axinset.set_xlim(10000, steps[-1])
    else:
        axinset.plot(steps, cosD, color=ORANGE, lw=2)
    axinset.axhline(cosuniverseA, color=GREEN, lw=1.2, ls="--", alpha=0.8)
    axinset.axhline(1.0, color=GOLD, lw=1.2, ls="--", alpha=0.8)
    axinset.set_title("Late-stage zoom", color=WHITE, fontsize=7, pad=3)
    axinset.grid(True, alpha=0.15, color=GRAY)
    axinset.tick_params(colors=WHITE, labelsize=7)

    axbot = fig.add_subplot(gs[1], sharex=axmain)
    set_dark_ax(axbot)
    axbot.plot(steps, scars, color=RED, lw=2)
    axbot.axhline(0.0, color=GREEN, lw=1.2, ls="--")
    axbot.set_xlabel("Gradient Step", color=WHITE, fontsize=11)
    axbot.set_ylabel("Scar", color=WHITE, fontsize=11)
    axbot.grid(True, alpha=0.08, color=GRAY)

    save_dark_fig(secdir / "fig9_scar_timeline.png")

    labels = ["A", "B", "C", "D"]
    values = [cosuniverseA, cospre, cosuniverseC, cospost]
    colors = [GREEN, GOLD, MAGENTA, ORANGE]

    fig, (axdot, axbar) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2, 1]})
    fig.patch.set_facecolor(BG)

    set_dark_ax(axdot)
    axdot.axhline(0, color=GRAY, lw=1, alpha=0.3)
    axdot.axvline(-1.0, color=GRAY, lw=0.5, alpha=0.3, ls=":")
    axdot.axvline(0.0, color=GRAY, lw=0.8, alpha=0.5, ls="--")
    axdot.axvline(1.0, color=GRAY, lw=0.5, alpha=0.3, ls=":")

    for i, (lab, val, col) in enumerate(zip(labels, values, colors)):
        axdot.scatter(val, 0, s=220, color=col, zorder=10, edgecolors=WHITE, linewidths=1.5)
        yoff = 0.06 if i % 2 == 0 else -0.10
        axdot.annotate(
            f"{lab}: {val:.4f}",
            xy=(val, 0),
            xytext=(val, yoff),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.2),
            color=col,
            fontsize=9,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a1a", edgecolor=col, alpha=0.8),
        )

    axdot.text(-0.75, -0.22, "Anti-aligned", color=GRAY, fontsize=8, ha="center", style="italic")
    axdot.text(0.0, -0.22, "Orthogonal", color=GRAY, fontsize=8, ha="center", style="italic")
    axdot.text(0.85, -0.22, "Aligned", color=GRAY, fontsize=8, ha="center", style="italic")
    axdot.set_xlim(-1.15, 1.15)
    axdot.set_ylim(-0.35, 0.25)
    axdot.set_xlabel("Cosine Similarity", color=WHITE, fontsize=11)
    axdot.set_title(f"Four-Universe Geometric State Machine — seed={seed}", color=WHITE, fontsize=12)
    axdot.set_yticks([])

    set_dark_ax(axbar)
    ypos = np.arange(len(labels))
    bars = axbar.barh(ypos, values, color=colors, edgecolor=WHITE, linewidth=0.8, height=0.55)
    for i, (bar, val) in enumerate(zip(bars, values)):
        xtext = val + 0.03 if val >= 0 else val - 0.03
        ha = "left" if val >= 0 else "right"
        axbar.text(xtext, bar.get_y() + bar.get_height()/2, f"{val:.4f}",
                   color=colors[i], fontsize=10, va="center", ha=ha, fontweight="bold")
    axbar.set_yticks(ypos)
    axbar.set_yticklabels(labels, color=WHITE, fontsize=9)
    axbar.set_xlim(-1.2, 1.3)
    axbar.axvline(0, color=GRAY, lw=1, alpha=0.5)
    axbar.set_xlabel("Cosine Similarity", color=WHITE, fontsize=11)
    axbar.set_title("Cosine Values by Universe", color=WHITE, fontsize=12)
    axbar.grid(True, axis="x", alpha=0.08, color=GRAY)

    save_dark_fig(secdir / "fig10_four_universe_summary.png")

    save_json(secdir / "section7b_summary.json", {
        "seed": seed,
        "A": cosuniverseA,
        "B": cospre,
        "C": cosuniverseC,
        "D": cospost,
        "scarfinal": scarfinal,
        "verdict": verdict
    })

    return {
        "A": cosuniverseA,
        "B": cospre,
        "C": cosuniverseC,
        "D": cospost,
        "scarfinal": scarfinal,
        "verdict": verdict,
    }

# ============================================================
# SECTION 8
# aggregate over seeds
# ============================================================

def run_section8(n, m, config_dir, ckpt_dir):
    secdir = config_dir / "aggregate" / "sec8"
    ensure_dir(secdir)

    rows = []
    for seed in SEEDS:
        A = load_ckpt(ckpt_dir / f"universeA_seed{seed}.pt", map_location="cpu")
        B = load_ckpt(ckpt_dir / f"universeB_seed{seed}.pt", map_location="cpu")
        C = load_ckpt(ckpt_dir / f"universeC_seed{seed}.pt", map_location="cpu")
        D = load_ckpt(ckpt_dir / f"universeD_seed{seed}.pt", map_location="cpu")

        sec2 = load_json(ckpt_dir.parent / f"seed_{seed}" / "sec2" / "section2_summary.json")
        sec7 = load_json(ckpt_dir.parent / f"seed_{seed}" / "sec7" / "section7_summary.json")

        rows.append({
            "seed": seed,
            "best_loss_A": float(A["best_loss"]),
            "FEATA": int(A["FEATA"]),
            "FEATB": int(A["FEATB"]),
            "cospre": float(A["cospre"]),
            "cos_at_switch": float(sec2["cospre"]) if "cospre" in sec2 else float(A["cospre"]),
            "snap_step": int(B["snap_step"]),
            "cospost_B": float(B["cospost_B"]),
            "cospost_C": float(C["cospost_C"]),
            "delta_C": float(C["cospost_C"] - B["cospost_B"]),
            "cospost_D": float(D["cospost_D"]),
            "scar": float(sec7["scar"]),
            "recovery_pct": float(sec7["recovery_pct"]),
        })

    mean_row = {"seed": "MEAN"}
    std_row = {"seed": "STD"}

    numeric_keys = [k for k in rows[0].keys() if k != "seed"]
    for k in numeric_keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        mean_row[k] = float(np.mean(vals))
        std_row[k] = float(np.std(vals))

    full_rows = rows + [mean_row, std_row]

    # PATCH 3: aggregate collateral collapse across seeds
    collateral_agg = []
    for seed in SEEDS:
        coll_path = config_dir / f"seed_{seed}" / "sec3" / "section3_collateral_summary.json"
        if coll_path.exists():
            with open(coll_path) as f:
                coll = json.load(f)
            for p in coll["collateral_pairs"]:
                collateral_agg.append({
                    "seed": seed,
                    "N": n, "M": m,
                    "shocked_i": coll["FEATA"],
                    "shocked_j": coll["FEATB"],
                    "collateral_i": p["i"],
                    "collateral_j": p["j"],
                    "cos_pre":  p["cos_pre_shock"],
                    "cos_post": p["cos_post_shock"],
                    "delta_cos": p["delta_cos"],
                    "is_cascade": abs(p["delta_cos"]) > 0.05,  # threshold for "cascade"
                })

    if collateral_agg:
        write_csv(
            secdir / "collateral_collapse_summary.csv",
            collateral_agg,
            ["seed","N","M","shocked_i","shocked_j",
             "collateral_i","collateral_j","cos_pre","cos_post","delta_cos","is_cascade"]
        )
        n_cascade = sum(1 for r in collateral_agg if r["is_cascade"])
        print(f"  Collateral cascade events: {n_cascade}/{len(collateral_agg)} pairs "
              f"({100*n_cascade/len(collateral_agg):.1f}%)")

    write_csv(
        secdir / "robustness_summary.csv",
        full_rows,
        ["seed", "best_loss_A", "FEATA", "FEATB", "cospre", "cos_at_switch", "snap_step",
         "cospost_B", "cospost_C", "delta_C", "cospost_D", "scar", "recovery_pct"]
    )

    all_cos = np.array([r["cospre"] for r in rows])
    mean_cos = float(np.mean(all_cos))
    std_cos = float(np.std(all_cos))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(BG)
    set_dark_ax(ax)
    ax.bar(range(len(rows)), all_cos, color=CYAN, alpha=0.85)
    ax.axhline(mean_cos, color=GOLD, ls="--", lw=1.5, label=f"mean={mean_cos:.4f}")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([str(r["seed"]) for r in rows], color=WHITE)
    ax.set_xlabel("Seed", color=WHITE)
    ax.set_ylabel("Baseline cosine", color=WHITE)
    ax.set_title(f"Section 1 multi-seed baseline pair cosine — N={n}, M={m}", color=WHITE)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)
    save_dark_fig(secdir / "fig8_multiseed_baseline.png")

    return rows, mean_row, std_row

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

# ============================================================
# SECTION 9
# phase boundary per config, using each seed's own pair and averaging over seeds
# ============================================================

def shock_until_plateau_from_A(n, m, base_state, feata, featb, s, corr, seed):
    set_global_seed(seed)

    model = TiedAutoencoder(n, m).to(DEVICE)
    model.load_state_dict(copy.deepcopy(base_state))
    opt = optim.AdamW(model.parameters(), lr=LR2_SLOW, weight_decay=1e-4)

    cospre = cosine_np(model.get_W(), feata, featb)
    bestcos = cospre
    patience = 0
    finalstep = BOUNDARY_SHOCKSTEPS

    for step in range(BOUNDARY_SHOCKSTEPS):
        if step == LR2_SWITCH:
            for pg in opt.param_groups:
                pg["lr"] = LR2_FAST

        x = generate_shock_batch(n, s, BATCHSIZE, feata, featb, corr, DEVICE)
        opt.zero_grad()
        loss = mse_loss(model, x)
        loss.backward()
        opt.step()

        if step % 50 == 0:
            curcos = cosine_np(model.get_W(), feata, featb)
            if curcos > bestcos + BOUNDARY_PLATEAU_TOL:
                bestcos = curcos
                patience = 0
            else:
                patience += 50
            if patience >= BOUNDARY_PLATEAU_PATIENCE:
                finalstep = step
                break

    cospost = cosine_np(model.get_W(), feata, featb)
    return cospre, cospost, finalstep

def run_section9(n, m, config_dir, ckpt_dir):
    secdir = config_dir / "aggregate" / "sec9"
    ensure_dir(secdir)

    deltagrid = np.zeros((len(SPARSITY_VALUES), len(CORRELATION_VALUES)))
    cosgrid = np.zeros_like(deltagrid)
    stdgrid = np.zeros_like(deltagrid)
    stepsgrid = np.zeros_like(deltagrid)

    total = len(SPARSITY_VALUES) * len(CORRELATION_VALUES)
    run_id = 0
    log_rows = []

    # use each seed's own universe A and own pair
    base_ckpts = {seed: load_ckpt(ckpt_dir / f"universeA_seed{seed}.pt", map_location=DEVICE) for seed in SEEDS}

    for si, s in enumerate(SPARSITY_VALUES):
        for ci, corr in enumerate(CORRELATION_VALUES):
            run_id += 1
            seed_delta = []
            seed_steps = []
            seed_post = []

            for seed in SEEDS:
                base = base_ckpts[seed]
                base_state = base["model_state_dict"]
                FEATA = int(base["FEATA"])
                FEATB = int(base["FEATB"])

                trialseed = seed + si * 1000 + ci * 100
                cospre, cospost, finalstep = shock_until_plateau_from_A(n, m, base_state, FEATA, FEATB, s, corr, trialseed)

                seed_delta.append(cospost - cospre)
                seed_steps.append(finalstep)
                seed_post.append(cospost)

            meandelta = float(np.mean(seed_delta))
            meanpost = float(np.mean(seed_post))
            stddelta = float(np.std(seed_delta))
            meansteps = float(np.mean(seed_steps))

            deltagrid[si, ci] = meandelta
            cosgrid[si, ci] = meanpost
            stdgrid[si, ci] = stddelta
            stepsgrid[si, ci] = meansteps

            print(
                f"run {run_id:2d}/{total}  N={n},M={m}  S={s:.2f}, corr={corr:.1f}  "
                f"Δcos={meandelta:.3f}±{stddelta:.3f}  steps={meansteps:.0f}"
            )

            log_rows.append({
                "N": n, "M": m, "S": s, "corr": corr,
                "delta_mean": meandelta,
                "delta_std": stddelta,
                "post_mean": meanpost,
                "steps_mean": meansteps,
            })

    with open(secdir / "phase_boundary.pkl", "wb") as f:
        pickle.dump({
            "deltagrid": deltagrid,
            "cosgrid": cosgrid,
            "stdgrid": stdgrid,
            "stepsgrid": stepsgrid,
            "sparsityvalues": SPARSITY_VALUES,
            "correlationvalues": CORRELATION_VALUES,
            "N": n,
            "M": m,
        }, f)

    write_csv(secdir / "phase_boundary_summary.csv", log_rows,
              ["N", "M", "S", "corr", "delta_mean", "delta_std", "post_mean", "steps_mean"])

    return {
        "deltagrid": deltagrid,
        "cosgrid": cosgrid,
        "stdgrid": stdgrid,
        "stepsgrid": stepsgrid,
        "N": n,
        "M": m,
    }

# ============================================================
# SECTION 10
# ============================================================

def run_section10(config_dir, sec9):
    secdir = config_dir / "aggregate" / "sec10"
    ensure_dir(secdir)

    deltagrid = sec9["deltagrid"]
    cosgrid = sec9["cosgrid"]
    stdgrid = sec9["stdgrid"]
    stepsgrid = sec9["stepsgrid"]
    n = sec9["N"]
    m = sec9["M"]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    fig.patch.set_facecolor(BG)

    ax1 = axes[0]
    set_dark_ax(ax1)
    vmax = max(0.30, float(np.abs(deltagrid).max()) + 0.02)
    im1 = ax1.imshow(deltagrid, cmap="RdYlGn", vmin=min(0, deltagrid.min()), vmax=vmax, aspect="auto", origin="lower")
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Δcos = post - pre", color=WHITE, fontsize=9)
    cbar1.ax.yaxis.set_tick_params(color=WHITE)
    plt.setp(plt.getp(cbar1.ax.axes, "yticklabels"), color=WHITE)
    ax1.set_xticks(range(len(CORRELATION_VALUES)))
    ax1.set_xticklabels([f"{c:.1f}" for c in CORRELATION_VALUES], color=WHITE)
    ax1.set_yticks(range(len(SPARSITY_VALUES)))
    ax1.set_yticklabels([f"{s:.2f}" for s in SPARSITY_VALUES], color=WHITE)
    ax1.set_xlabel("Forced Correlation Shock Strength", color=WHITE, fontsize=11)
    ax1.set_ylabel("Feature Sparsity S", color=WHITE, fontsize=11)
    ax1.set_title(f"Phase Boundary Map — N={n}, M={m}", color=WHITE, fontsize=10)

    for si in range(len(SPARSITY_VALUES)):
        for ci in range(len(CORRELATION_VALUES)):
            val = deltagrid[si, ci]
            std = stdgrid[si, ci]
            txtcolor = "black" if val > 0.1 else "white"
            ax1.text(ci, si, f"{val:.3f}\n±{std:.3f}", ha="center", va="center",
                     fontsize=6.5, color=txtcolor, fontweight="bold")

    ax2 = axes[1]
    set_dark_ax(ax2)
    im2 = ax2.imshow(stepsgrid, cmap="plasma_r", vmin=0, vmax=BOUNDARY_SHOCKSTEPS, aspect="auto", origin="lower")
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Steps to Plateau", color=WHITE, fontsize=9)
    cbar2.ax.yaxis.set_tick_params(color=WHITE)
    plt.setp(plt.getp(cbar2.ax.axes, "yticklabels"), color=WHITE)
    ax2.set_xticks(range(len(CORRELATION_VALUES)))
    ax2.set_xticklabels([f"{c:.1f}" for c in CORRELATION_VALUES], color=WHITE)
    ax2.set_yticks(range(len(SPARSITY_VALUES)))
    ax2.set_yticklabels([f"{s:.2f}" for s in SPARSITY_VALUES], color=WHITE)
    ax2.set_xlabel("Forced Correlation Shock Strength", color=WHITE, fontsize=11)
    ax2.set_ylabel("Feature Sparsity S", color=WHITE, fontsize=11)
    ax2.set_title("Speed of Shattering", color=WHITE, fontsize=10)

    for si in range(len(SPARSITY_VALUES)):
        for ci in range(len(CORRELATION_VALUES)):
            ax2.text(ci, si, f"{stepsgrid[si, ci]:.0f}", ha="center", va="center",
                     fontsize=7, color=WHITE, fontweight="bold")

    ax3 = axes[2]
    set_dark_ax(ax3)
    im3 = ax3.imshow(stdgrid, cmap="hot", vmin=0, vmax=max(0.05, stdgrid.max() + 1e-6), aspect="auto", origin="lower")
    cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    cbar3.set_label("Std Dev of Δcos", color=WHITE, fontsize=9)
    cbar3.ax.yaxis.set_tick_params(color=WHITE)
    plt.setp(plt.getp(cbar3.ax.axes, "yticklabels"), color=WHITE)
    ax3.set_xticks(range(len(CORRELATION_VALUES)))
    ax3.set_xticklabels([f"{c:.1f}" for c in CORRELATION_VALUES], color=WHITE)
    ax3.set_yticks(range(len(SPARSITY_VALUES)))
    ax3.set_yticklabels([f"{s:.2f}" for s in SPARSITY_VALUES], color=WHITE)
    ax3.set_xlabel("Forced Correlation Shock Strength", color=WHITE, fontsize=11)
    ax3.set_ylabel("Feature Sparsity S", color=WHITE, fontsize=11)
    ax3.set_title("Seed Variance Map", color=WHITE, fontsize=10)

    for si in range(len(SPARSITY_VALUES)):
        for ci in range(len(CORRELATION_VALUES)):
            ax3.text(ci, si, f"{stdgrid[si, ci]:.4f}", ha="center", va="center",
                     fontsize=7, color=WHITE, fontweight="bold")

    save_dark_fig(secdir / "fig5_phase_boundary.png")
    return sec9

# ============================================================
# SECTION 11
# final aggregate summary
# ============================================================

def run_section11(n, m, config_dir):
    secdir = config_dir / "aggregate" / "sec11"
    ensure_dir(secdir)

    robustness_csv = config_dir / "aggregate" / "sec8" / "robustness_summary.csv"
    phase_pkl = config_dir / "aggregate" / "sec9" / "phase_boundary.pkl"

    summary = {"N": n, "M": m}

    if robustness_csv.exists():
        with open(robustness_csv, "r") as f:
            rows = list(csv.DictReader(f))
        mean_row = next(r for r in rows if r["seed"] == "MEAN")
        std_row = next(r for r in rows if r["seed"] == "STD")
        summary["mean_cospre"] = float(mean_row["cospre"])
        summary["std_cospre"] = float(std_row["cospre"])
        summary["mean_cospost_B"] = float(mean_row["cospost_B"])
        summary["mean_cospost_C"] = float(mean_row["cospost_C"])
        summary["mean_cospost_D"] = float(mean_row["cospost_D"])
        summary["mean_scar"] = float(mean_row["scar"])
        summary["std_scar"] = float(std_row["scar"])
        summary["mean_recovery_pct"] = float(mean_row["recovery_pct"])

    if phase_pkl.exists():
        with open(phase_pkl, "rb") as f:
            pb = pickle.load(f)
        summary["phase_boundary_max_delta"] = float(np.max(pb["deltagrid"]))
        summary["phase_boundary_min_delta"] = float(np.min(pb["deltagrid"]))

    save_json(secdir / "final_summary.json", summary)
    return summary

# ============================================================
# AGGREGATE ROBUSTNESS FIGURES
# ============================================================

def run_aggregate_robustness_plots(n, m, config_dir):
    secdir = config_dir / "aggregate" / "sec8"
    ensure_dir(secdir)

    csv_path = secdir / "robustness_summary.csv"
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    data_rows = [r for r in rows if r["seed"] not in ("MEAN", "STD")]
    mean_row = next(r for r in rows if r["seed"] == "MEAN")
    std_row = next(r for r in rows if r["seed"] == "STD")

    seeds = [r["seed"] for r in data_rows]

    # Scatter
    metrics = [
        ("snap_step", "Snap Step\n(cos > 0.95)"),
        ("cospost_B", "cospost_B\n(Universe B)"),
        ("cospost_C", "cospost_C\n(Anti-shock)"),
        ("scar", "Scar\n(cosD − cosA)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor(BG)
    colors = plt.cm.Set1(np.linspace(0, 1, len(data_rows)))

    for ax, (key, title) in zip(axes, metrics):
        set_dark_ax(ax)
        vals = np.array([float(r[key]) for r in data_rows])
        mu = float(mean_row[key])
        sd = float(std_row[key])
        x = np.arange(len(vals))
        ax.scatter(x, vals, s=70, c=colors)
        ax.axhline(mu, color=WHITE, lw=1.5, label=f"μ={mu:.4f}")
        ax.axhline(mu + sd, color=GRAY, lw=1.0, ls="--", label=f"σ={sd:.4f}")
        ax.axhline(mu - sd, color=GRAY, lw=1.0, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"s={s}" for s in seeds], rotation=35, ha="right", color=WHITE, fontsize=8)
        ax.set_title(title, color=WHITE, fontsize=10)
        ax.grid(True, alpha=0.1, color=GRAY)
        ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=7, loc="best")

    fig.suptitle(f"Per-Metric Scatter — N={n}, M={m}", color=WHITE, fontsize=13)
    save_dark_fig(secdir / "robustness_scatter.png")

    # Table heatmap
    table_metrics = [
        ("cospre", "Pre-shock cos(A,B)\n[Universe A]"),
        ("cos_at_switch", "cos @ step-2000\n[resistance end]"),
        ("snap_step", "Snap step\n[cos > 0.95]"),
        ("cospost_B", "cospost_B\n[Universe B final]"),
        ("cospost_C", "cospost_C\n[anti-shock final]"),
        ("delta_C", "delta_C = cosC - cosB"),
        ("scar", "Scar = cosD - cosA"),
        ("recovery_pct", "Recovery %\n[neutral data]"),
    ]

    columns = [f"seed={r['seed']}" for r in data_rows] + ["MEAN", "±STD"]
    matrix = []
    row_labels = []
    for key, label in table_metrics:
        vals = [float(r[key]) for r in data_rows]
        vals += [float(mean_row[key]), float(std_row[key])]
        matrix.append(vals)
        row_labels.append(label)
    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor(BG)
    set_dark_ax(ax)
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(columns, color=WHITE, fontsize=10)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, color=WHITE, fontsize=10)
    ax.set_title(f"Robustness Summary Table — N={n}, M={m}", color=WHITE, fontsize=15)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.4f}" if abs(matrix[i, j]) < 1000 else f"{matrix[i, j]:.0f}",
                    ha="center", va="center",
                    color="black" if 0.25 < (matrix[i, j]-matrix.min())/(matrix.max()-matrix.min()+1e-12) < 0.75 else "white",
                    fontsize=9, fontweight="bold")
    save_dark_fig(secdir / "robustness_table.png")

    # 3-panel trajectory summary
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.patch.set_facecolor(BG)

    # sec2
    ax = axes[0]
    set_dark_ax(ax)
    all_sec2 = []
    for row, col in zip(data_rows, colors):
        seed = row["seed"]
        with open(config_dir / f"seed_{seed}" / "sec2" / "section2_summary.json", "r") as f:
            sec2j = json.load(f)
        with open(config_dir / "checkpoints" / f"shocktrajectory_seed{seed}.pkl", "rb") as f:
            tr = pickle.load(f)
        steps = np.array([t["step"] for t in tr["trajectory"]])
        vals = np.array([t["cos"] for t in tr["trajectory"]])
        all_sec2.append(np.interp(np.arange(0, SHOCKSTEPS, LOGEVERY), steps, vals))
        ax.plot(steps, vals, lw=1.3, color=col, label=f"seed={seed}")
    mean_curve = np.mean(np.array(all_sec2), axis=0)
    xmean = np.arange(0, SHOCKSTEPS, LOGEVERY)
    ax.plot(xmean, mean_curve, color=WHITE, lw=2.5, label="mean")
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.2, label="LR bump")
    ax.axhline(0.95, color=GRAY, ls=":", lw=1.0)
    ax.axhline(1.0, color=GOLD, ls="--", lw=1.0)
    ax.set_title("Sec 2 — Shock", color=WHITE)
    ax.set_xlabel("Step", color=WHITE)
    ax.set_ylabel("cos(feat_A, feat_B)", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=7)

    # sec5
    ax = axes[1]
    set_dark_ax(ax)
    all_sec5 = []
    for row, col in zip(data_rows, colors):
        seed = row["seed"]
        with open(config_dir / "checkpoints" / f"antishocktrajectory_seed{seed}.pkl", "rb") as f:
            tr = pickle.load(f)
        steps = np.array([t["step"] for t in tr["trajectory"]])
        vals = np.array([t["cos"] for t in tr["trajectory"]])
        all_sec5.append(np.interp(np.arange(0, LONG_ANTISHOCK_STEPS, LOGEVERY), steps, vals))
        ax.plot(steps, vals, lw=1.3, color=col, label=f"seed={seed}")
    mean_curve = np.mean(np.array(all_sec5), axis=0)
    xmean = np.arange(0, LONG_ANTISHOCK_STEPS, LOGEVERY)
    ax.plot(xmean, mean_curve, color=WHITE, lw=2.5, label="mean")
    ax.axvline(LR2_SWITCH, color=YELLOW, ls="--", lw=1.2, label="LR bump")
    ax.axhline(1.0, color=GOLD, ls="--", lw=1.0)
    ax.axhline(0.0, color=GRAY, ls=":", lw=1.0)
    ax.axhline(-1.0, color=RED, ls=":", lw=1.0)
    ax.set_title("Sec 5 — Anti-Shock", color=WHITE)
    ax.set_xlabel("Step", color=WHITE)
    ax.set_ylabel("cos(feat_A, feat_B)", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=7)

    # sec7
    ax = axes[2]
    set_dark_ax(ax)
    all_sec7 = []
    for row, col in zip(data_rows, colors):
        seed = row["seed"]
        with open(config_dir / "checkpoints" / f"irreversibilitytrajectory_seed{seed}.pkl", "rb") as f:
            tr = pickle.load(f)
        steps = np.array([t["step"] for t in tr["trajectory"]])
        vals = np.array([t["cos"] for t in tr["trajectory"]])
        all_sec7.append(np.interp(np.arange(0, SHOCKSTEPS, LOGEVERY), steps, vals))
        ax.plot(steps, vals, lw=1.3, color=col, label=f"seed={seed}")
    mean_curve = np.mean(np.array(all_sec7), axis=0)
    xmean = np.arange(0, SHOCKSTEPS, LOGEVERY)
    ax.plot(xmean, mean_curve, color=WHITE, lw=2.5, label="mean")
    ax.axhline(1.0, color=GOLD, ls="--", lw=1.0)
    ax.set_title("Sec 7 — Neutral Irreversibility", color=WHITE)
    ax.set_xlabel("Step", color=WHITE)
    ax.set_ylabel("cos(feat_A, feat_B)", color=WHITE)
    ax.grid(True, alpha=0.1, color=GRAY)
    ax.legend(facecolor="#1a1a1a", edgecolor=GRAY, labelcolor=WHITE, fontsize=7)

    fig.suptitle(f"Seed Robustness — {len(SEEDS)} seeds — N={n}, M={m}", color=WHITE, fontsize=14)
    save_dark_fig(secdir / "robustness_trajectories.png")

# ============================================================
# PER-CONFIG DRIVER
# ============================================================

def run_one_config(n, m):
    config_dir = RUN_ROOT / f"N{n}_M{m}"
    ckpt_dir = config_dir / "checkpoints"
    ensure_dir(config_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(config_dir / "aggregate")

    print("\n" + "#" * 80)
    print(f"RUNNING CONFIG N={n}, M={m}")
    print("#" * 80)

    section1_rows = []

    for seed in SEEDS:
        seed_dir = config_dir / f"seed_{seed}"
        ensure_dir(seed_dir)

        sec1 = run_section1(n, m, seed, seed_dir, ckpt_dir, verbose=True)
        sec2 = run_section2(n, m, seed, seed_dir, ckpt_dir, verbose=True)
        sec3 = run_section3(n, m, seed, seed_dir, ckpt_dir, verbose=True)
        sec4 = run_section4(seed, seed_dir, sec3)
        sec5 = run_section5(n, m, seed, seed_dir, ckpt_dir, verbose=True)
        sec6 = run_section6(n, m, seed, seed_dir, ckpt_dir)
        sec7 = run_section7(n, m, seed, seed_dir, ckpt_dir, verbose=True)
        sec7b = run_section7b(seed, seed_dir, ckpt_dir)

        section1_rows.append({
            "seed": seed,
            "best_loss": sec1["best_loss"],
            "FEATA": sec1["FEATA"],
            "FEATB": sec1["FEATB"],
            "cospre": sec1["cospre"],
        })

    # save multi-seed sec1 summary
    agg_sec1_dir = config_dir / "aggregate" / "sec1"
    ensure_dir(agg_sec1_dir)
    write_csv(agg_sec1_dir / "section1_multiseed_summary.csv", section1_rows,
              ["seed", "best_loss", "FEATA", "FEATB", "cospre"])

    # sections 8-11 aggregate
    rows, mean_row, std_row = run_section8(n, m, config_dir, ckpt_dir)
    run_aggregate_robustness_plots(n, m, config_dir)
    sec9 = run_section9(n, m, config_dir, ckpt_dir)
    run_section10(config_dir, sec9)
    summary = run_section11(n, m, config_dir)

    print("\nFINAL SUMMARY")
    print("-" * 60)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k:30s} : {v:.4f}")
        else:
            print(f"{k:30s} : {v}")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    ensure_dir(RUN_ROOT)

    for n, m in NM_CONFIGS:
        run_one_config(n, m)

    # ---- zip outputs for download ----
    import shutil

    if (RUN_ROOT).exists():
        shutil.make_archive(
            '/kaggle/working/output_runs',
            'zip',
            '/kaggle/working',
            'runs'
        )
        print("output_runs.zip created ✓")

    if Path('checkpoints').exists():
        shutil.make_archive(
            '/kaggle/working/output_checkpoints',
            'zip',
            '/kaggle/working',
            'checkpoints'
        )
        print("output_checkpoints.zip created ✓")

    