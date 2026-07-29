"""Fitting prototypes for one group, and the feature contract they assume.

Everything downstream -- routing, novelty, the posterior -- is cosine similarity
against unit-norm vectors. So normalisation is enforced here, once, at the
boundary, rather than being an assumption every other module quietly depends on.

The fitting itself is k-means with k-means++ seeding, which is the textbook
choice for "summarise this cloud with k points". At ``protos=1`` it degenerates
to the group mean and the iteration is skipped entirely.
"""
from __future__ import annotations

import torch

from .errors import FeatureError

__all__ = ["as_features", "fit_prototypes", "kmeans"]


def as_features(x: object, in_dim: int, *, device: str = "cpu",
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Validate a feature batch and return it unit-norm on `device`.

    Accepts a torch tensor or anything `torch.as_tensor` understands (a numpy
    array, a list of lists). Rejects the three mistakes that otherwise surface
    as nonsense predictions much later: the wrong width, a non-finite value, and
    a zero vector.
    """
    try:
        t = torch.as_tensor(x)
    except Exception as e:
        raise FeatureError(f"could not read features as a tensor: {e}") from e

    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2:
        raise FeatureError(
            f"features must be (n, {in_dim}) or ({in_dim},), "
            f"got shape {tuple(t.shape)}")
    if t.shape[1] != in_dim:
        raise FeatureError(
            f"features are {t.shape[1]}-d but this learner was configured for "
            f"in_dim={in_dim}. A learner cannot be moved between feature spaces.")
    if t.shape[0] == 0:
        raise FeatureError("empty feature batch")

    t = t.to(device=device, dtype=dtype)
    if not torch.isfinite(t).all():
        bad = int((~torch.isfinite(t)).any(dim=1).nonzero()[0].item())
        raise FeatureError(
            f"features contain NaN or inf; first bad row is {bad}. "
            "This usually means the upstream encoder produced garbage for an "
            "input rather than a problem here.")

    norms = t.norm(dim=1, keepdim=True)
    if bool((norms == 0).any()):
        bad = int((norms.squeeze(1) == 0).nonzero()[0].item())
        raise FeatureError(
            f"row {bad} is the zero vector, which has no direction and so no "
            "cosine similarity to anything.")
    return t / norms


def kmeans(x: torch.Tensor, k: int, *, iters: int = 25,
           seed: int = 0) -> torch.Tensor:
    """k-means with k-means++ seeding. Returns (k, d) centroids.

    Fewer than `k` points, or fewer than `k` distinct directions, gives back
    what there is -- padding a cloud of three points out to eight centroids
    would invent structure that is not in the data.
    """
    n, d = x.shape
    k = min(int(k), n)
    if k <= 1:
        return x.mean(dim=0, keepdim=True)

    g = torch.Generator(device="cpu").manual_seed(int(seed))

    # k-means++ seeding: first centre uniform, each subsequent centre sampled
    # proportional to its squared distance from the nearest chosen centre.
    idx = [int(torch.randint(n, (1,), generator=g).item())]
    d2 = ((x - x[idx[0]]) ** 2).sum(dim=1)
    for _ in range(1, k):
        total = float(d2.sum())
        if total <= 0:  # every point coincides with a chosen centre
            break
        probs = (d2 / total).cpu()
        idx.append(int(torch.multinomial(probs, 1, generator=g).item()))
        d2 = torch.minimum(d2, ((x - x[idx[-1]]) ** 2).sum(dim=1))

    c = x[idx].clone()
    for _ in range(int(iters)):
        assign = torch.cdist(x, c).argmin(dim=1)
        moved = False
        for j in range(c.shape[0]):
            members = x[assign == j]
            if members.numel() == 0:
                continue  # keep the stale centre rather than dropping the slot
            new = members.mean(dim=0)
            if not torch.allclose(new, c[j]):
                moved = True
            c[j] = new
        if not moved:
            break  # converged; further iterations cannot change the assignment
    return c


def fit_prototypes(x: torch.Tensor, protos: int, *, iters: int = 25,
                   seed: int = 0) -> torch.Tensor:
    """Summarise one group's samples as (p, d) unit-norm prototypes."""
    c = kmeans(x, protos, iters=iters, seed=seed)
    norms = c.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return c / norms
