"""
metrics.py — Geometric metrics and scar utilities.

Convention
----------
W : numpy.ndarray, shape (M, N)
    Weight matrix.  Feature vectors are *columns*: W[:, i] has shape (M,).
"""
import numpy as np
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Low-level vector metrics
# ─────────────────────────────────────────────────────────────────────────────

def cosine_np(W: np.ndarray, i: int, j: int) -> float:
    """Cosine similarity between feature vectors i and j.

    Parameters
    ----------
    W : ndarray, shape (M, N)
    i, j : int  — column indices

    Returns
    -------
    float in [-1, 1]
    """
    vi = W[:, i]
    vj = W[:, j]
    denom = float(np.linalg.norm(vi)) * float(np.linalg.norm(vj)) + 1e-12
    return float(np.dot(vi, vj) / denom)


def norm_np(W: np.ndarray, i: int) -> float:
    """L2 norm of feature vector i.

    Parameters
    ----------
    W : ndarray, shape (M, N)
    i : int

    Returns
    -------
    float >= 0
    """
    return float(np.linalg.norm(W[:, i]))


# ─────────────────────────────────────────────────────────────────────────────
# Gram matrix
# ─────────────────────────────────────────────────────────────────────────────

def gram(W: np.ndarray) -> np.ndarray:
    """Compute the Gram matrix W^T W.

    Parameters
    ----------
    W : ndarray, shape (M, N)

    Returns
    -------
    G : ndarray, shape (N, N)
        G[i, j] = dot(W[:, i], W[:, j])
    """
    return W.T @ W


# ─────────────────────────────────────────────────────────────────────────────
# Interference pair analysis
# ─────────────────────────────────────────────────────────────────────────────

def top_interference_pairs(
    W: np.ndarray,
    topk: int = 10,
) -> List[Tuple[float, int, int, float, float]]:
    """Return the top-k feature pairs ranked by |dot product|.

    Uses the Gram matrix G = W^T W for dot products.

    Parameters
    ----------
    W    : ndarray, shape (M, N)
    topk : int — number of pairs to return

    Returns
    -------
    List of (abs_dot, i, j, signed_dot, cosine) tuples, sorted descending
    by abs_dot.  Only unique pairs with i < j are considered.
    """
    G = gram(W)              # (N, N)
    n = W.shape[1]

    pairs: List[Tuple[float, int, int, float, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            signed = float(G[i, j])
            ab     = abs(signed)
            cos    = cosine_np(W, i, j)
            pairs.append((ab, i, j, signed, cos))

    pairs.sort(key=lambda t: t[0], reverse=True)
    return pairs[:topk]


# ─────────────────────────────────────────────────────────────────────────────
# Scar / irreversibility utilities
# ─────────────────────────────────────────────────────────────────────────────

def compute_scar(cos_post: float, cos_universe_a: float) -> float:
    """Geometric scar = residual deviation from Universe A after intervention.

    A positive scar means the geometry is still above the Universe A baseline
    (still partially merged).  A negative scar means it overshot below.

    Parameters
    ----------
    cos_post       : cosine of the feature pair after the protocol
    cos_universe_a : cosine of the same pair in Universe A (baseline)

    Returns
    -------
    float  (cos_post - cos_universe_a)
    """
    return cos_post - cos_universe_a


def scar_verdict(scar: float, threshold: float) -> str:
    """Classify the scar magnitude.

    Parameters
    ----------
    scar      : float returned by compute_scar()
    threshold : float — from CONFIG["SCAR_THRESHOLD"]

    Returns
    -------
    "IRREVERSIBLE" if |scar| > threshold, else "RECOVERED"
    """
    return "IRREVERSIBLE" if abs(scar) > threshold else "RECOVERED"


def recovery_pct(cos_universe_a: float, cos_post: float) -> float:
    """Fraction of the merge gap that was *not* closed (= persistence ratio).

    Formula: (1 - cos_post) / (1 - cos_universe_a + ε)

    A value near 1.0 means the geometry barely moved (fully persistent).
    A value near 0.0 means the geometry fully recovered.

    Parameters
    ----------
    cos_universe_a : baseline cosine (Universe A)
    cos_post       : final cosine after neutral-data training (Universe D)

    Returns
    -------
    float
    """
    return (1.0 - cos_post) / (1.0 - cos_universe_a + 1e-12)
