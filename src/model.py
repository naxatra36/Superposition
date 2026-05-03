"""
model.py — TiedAutoencoder and device helper.

The weight matrix W has shape (M, N):
  - M = number of hidden units (bottleneck)
  - N = number of input features
  - Columns W[:, i] are the feature vectors (length M each).

The encoder and decoder share the same W (tied weights):
  encode: h = relu(x @ W.T + b)
  decode: x̂ = h @ W + c
"""
import os
import torch
import torch.nn as nn


class TiedAutoencoder(nn.Module):
    """Tied-weight autoencoder as used throughout the paper.

    Parameters
    ----------
    n : int
        Number of ground-truth input features (= input / output dimension).
    m : int
        Number of hidden units (bottleneck dimension).
    """

    def __init__(self, n: int, m: int):
        super().__init__()
        # W shape: (M, N)  — initialized orthogonally, scaled to 0.3
        self.W = nn.Parameter(
            torch.nn.init.orthogonal_(torch.empty(m, n)) * 0.3
        )
        self.b = nn.Parameter(torch.zeros(m))   # encoder bias, shape (M,)
        self.c = nn.Parameter(torch.zeros(n))   # decoder bias, shape (N,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, N)

        Returns
        -------
        x_hat : torch.Tensor, shape (batch, N)
        """
        h     = torch.relu(x @ self.W.T + self.b)  # (batch, M)
        x_hat = h @ self.W + self.c                 # (batch, N)
        return x_hat

    def get_W(self) -> "np.ndarray":  # type: ignore[name-defined]
        """Return W as a (M, N) numpy array.  Feature vectors are columns W[:, i]."""
        return self.W.detach().cpu().numpy().copy()


def get_device() -> torch.device:
    """Return the best available compute device: CUDA > MPS > CPU.

    Also sets CUBLAS_WORKSPACE_CONFIG for deterministic CUDA behaviour.
    """
    if torch.cuda.is_available():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        return torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")
