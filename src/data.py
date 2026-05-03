"""
data.py — Data generators for all four training phases.

All generators build tensors on CPU first for cross-device reproducibility,
then move them to the target device.

Conventions
-----------
- n         : number of ground-truth features (input dimension)
- s         : feature sparsity — P(feature active)
- batchsize : number of samples per batch
- feata / featb : 0-indexed feature indices
- device    : torch.device
- Active values are drawn Uniform(0.5, 1.0); inactive = 0.
"""
import torch


def generate_phase1_batch(
    n: int,
    s: float,
    batchsize: int,
    device: torch.device,
) -> torch.Tensor:
    """Sparse independent feature vectors (Phase 1 / baseline).

    Each of the n features is independently active with probability s,
    and when active takes a value drawn from Uniform(0.5, 1.0).

    Returns
    -------
    x : torch.Tensor, shape (batchsize, n)
    """
    mask       = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x          = mask * magnitudes
    return x.to(device)


def generate_shock_batch(
    n: int,
    s: float,
    batchsize: int,
    feata: int,
    featb: int,
    corr: float,
    device: torch.device,
) -> torch.Tensor:
    """Phase 2 shock batch — correlated co-occurrence of feata and featb.

    Same as Phase 1, but when feata is active AND a Bernoulli(corr) trial
    succeeds, featb is set to the same magnitude as feata (forced correlation).

    For the main shock protocol, call with corr=1.0 (perfect correlation).

    Returns
    -------
    x : torch.Tensor, shape (batchsize, n)
    """
    mask       = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x          = mask * magnitudes

    active_a = x[:, feata] > 0                          # (batchsize,) bool
    if corr < 1.0:
        force    = torch.rand(batchsize) < corr          # stochastic forcing
        active_a = active_a & force

    x[active_a, featb] = x[active_a, feata]             # copy magnitude
    return x.to(device)


def generate_antishock_batch(
    n: int,
    s: float,
    batchsize: int,
    feata: int,
    featb: int,
    device: torch.device,
) -> torch.Tensor:
    """Anti-shock batch — strict mutual exclusion between feata and featb.

    When feata is active, featb is zeroed; when featb is active, feata is
    zeroed.  This enforces maximum anti-correlation between the two features.

    Returns
    -------
    x : torch.Tensor, shape (batchsize, n)
    """
    mask       = (torch.rand(batchsize, n) < s).float()
    magnitudes = torch.empty(batchsize, n).uniform_(0.5, 1.0)
    x          = mask * magnitudes

    active_a = x[:, feata] > 0
    active_b = x[:, featb] > 0
    x[active_a, featb] = 0.0   # feat_A present → kill feat_B
    x[active_b, feata] = 0.0   # feat_B present → kill feat_A
    return x.to(device)


def generate_neutral_batch(
    n: int,
    s: float,
    batchsize: int,
    device: torch.device,
) -> torch.Tensor:
    """Neutral batch — identical to Phase 1 (independent sparse features).

    Named alias used in the irreversibility protocol (Section 7) to make the
    intent explicit: no intervention, fully independent features.

    Returns
    -------
    x : torch.Tensor, shape (batchsize, n)
    """
    return generate_phase1_batch(n, s, batchsize, device)
