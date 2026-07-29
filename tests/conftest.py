"""Shared fixtures: synthetic feature streams with a known answer.

Everything here is Gaussian blobs on the unit sphere. That is enough to test
structure -- routing, sealing, persistence, the metric arithmetic -- and it is
deliberately not used to make any accuracy claim.
"""
from __future__ import annotations

import pytest
import torch


@pytest.fixture
def dim() -> int:
    return 32


def make_blob(centre: torch.Tensor, n: int, spread: float,
              g: torch.Generator) -> torch.Tensor:
    pts = centre + spread * torch.randn(n, centre.shape[0], generator=g)
    return pts / pts.norm(dim=1, keepdim=True)


@pytest.fixture
def blobs(dim):
    """`blobs(n_groups, n=..., spread=..., seed=..., prefix=...)` -> (x, targets)."""

    def _make(n_groups: int, *, n: int = 30, spread: float = 0.10,
              seed: int = 0, prefix: str = "g"):
        g = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for k in range(n_groups):
            centre = torch.randn(dim, generator=g)
            centre = centre / centre.norm()
            xs.append(make_blob(centre, n, spread, g))
            ys.extend([f"{prefix}{k}"] * n)
        return torch.cat(xs), ys

    return _make


@pytest.fixture
def stream(dim):
    """`stream(n_tasks, groups_per_task=...)` -> list of (xtr, ytr, xte, yte)."""

    def _make(n_tasks: int, *, groups_per_task: int = 2, n: int = 30,
              spread: float = 0.10, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        out = []
        for t in range(n_tasks):
            xs, ys, xe, ye = [], [], [], []
            for k in range(groups_per_task):
                centre = torch.randn(dim, generator=g)
                centre = centre / centre.norm()
                name = f"t{t}_g{k}"
                xs.append(make_blob(centre, n, spread, g))
                ys.extend([name] * n)
                xe.append(make_blob(centre, n // 2, spread, g))
                ye.extend([name] * (n // 2))
            out.append((torch.cat(xs), ys, torch.cat(xe), ye))
        return out

    return _make
