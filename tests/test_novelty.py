"""Novelty: the question `predict` structurally cannot answer."""
from __future__ import annotations

import torch

from argo_community import ContinualLearner, LearnerConfig


def test_known_data_scores_lower_than_unseen_data(blobs, dim):
    known_x, known_y = blobs(4, seed=0, prefix="known")
    unseen_x, _ = blobs(4, seed=99, prefix="unseen")

    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(known_x, known_y)

    assert float(cl.novelty(known_x).mean()) < float(cl.novelty(unseen_x).mean())


def test_novelty_is_bounded(blobs, dim):
    x, y = blobs(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    n = cl.novelty(torch.randn(50, dim))
    assert float(n.min()) >= 0.0 and float(n.max()) <= 1.0


def test_a_learned_sample_is_barely_novel(dim):
    """A prototype is the answer to itself: novelty at the centre is ~0."""
    g = torch.Generator().manual_seed(5)
    centre = torch.randn(dim, generator=g)
    centre = centre / centre.norm()
    pts = centre.expand(30, dim)

    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(pts, ["one"] * 30)
    assert float(cl.novelty(centre.unsqueeze(0))[0]) < 1e-5


def test_task_novelty_falls_once_a_task_is_learned(blobs, dim):
    a_x, a_y = blobs(2, seed=1, prefix="a")
    b_x, b_y = blobs(2, seed=2, prefix="b")

    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(a_x, a_y)
    res = cl.learn(b_x, b_y)

    assert res.task_novelty is not None
    assert res.task_novelty > float(cl.novelty(b_x).mean())


def test_novelty_report_finds_the_separation(blobs, dim):
    known_x, known_y = blobs(4, seed=0, prefix="k")
    unseen_x, _ = blobs(4, seed=77, prefix="u")

    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(known_x, known_y)
    rep = cl.novelty_report(known_x, unseen_x)

    assert rep["known_mean"] < rep["unknown_mean"]
    assert rep["separated"] in (0.0, 1.0)
    assert rep["known_mean"] <= rep["suggested_thresh"] <= rep["unknown_mean"]


def test_is_novel_follows_the_configured_threshold(blobs, dim):
    x, y = blobs(3)
    lax = ContinualLearner(LearnerConfig(in_dim=dim, novelty_thresh=1.0))
    strict = ContinualLearner(LearnerConfig(in_dim=dim, novelty_thresh=0.0))
    lax.learn(x, y)
    strict.learn(x, y)

    assert not bool(lax.is_novel(x).any())
    assert bool(strict.is_novel(x).all())


def test_posterior_is_optimistic_out_of_scope(blobs, dim):
    """Documented behaviour, pinned: `predict` is confident about nonsense.

    This is exactly why the README says to gate on novelty instead.
    """
    x, y = blobs(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)

    nonsense = torch.randn(20, dim)
    top = torch.tensor([p[0].score for p in cl.predict(nonsense)])
    assert float(top.mean()) > 0.5          # confident
    assert float(cl.novelty(nonsense).mean()) > float(cl.novelty(x).mean())
