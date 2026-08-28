"""Reproducibility utilities: seeding and device selection.

All randomness in the project flows through :func:`set_seed` (Python, NumPy, PyTorch;
CUDA only when both present *and* requested). Device selection is CPU by default;
a GPU is used only when the user explicitly configures it AND one is available.
The code never crashes merely because CUDA is absent.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random source the project uses.

    Seeds Python ``random``, NumPy, and PyTorch CPU generators. CUDA generators are
    seeded only if CUDA is available, so CPU-only machines are unaffected.
    Also requests deterministic torch algorithms where practical.
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic kernels: cheap on CPU; guards reproducibility on GPU too.
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str = "cpu") -> torch.device:
    """Resolve the torch device to use.

    Rules:
      - "cpu": always CPU (default).
      - "cuda" or "gpu": use CUDA **if available**, otherwise fall back to CPU
        with a printed warning instead of crashing.
      - "auto": CPU unless CUDA is available.
    """
    requested = str(requested).lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested in ("cuda", "gpu", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if requested in ("cuda", "gpu"):
            print("[qgraph] device='cuda' requested but CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    raise ValueError(f"Unknown device request {requested!r}; expected 'cpu', 'cuda', or 'auto'")


def count_trainable_parameters(module: torch.nn.Module) -> int:
    """Number of scalar trainable parameters of a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
