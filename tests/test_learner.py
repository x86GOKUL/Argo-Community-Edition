"""The learner: learning tasks, answering, and the guarantee it exists for."""
from __future__ import annotations

import pytest
import torch

from argo_community import (
    CapacityError,
    ContinualLearner,
    FeatureError,
    LearnerConfig,
    NotFittedError,
    TargetError,
    preset,
)


def test_learns_a_single_task(blobs, dim):
    x, y = blobs(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    res = cl.learn(x, y)

    assert cl.n_groups == 3
    assert sorted(res.new_groups) == ["g0", "g1", "g2"]
    assert res.n_samples == x.shape[0]
    assert res.task_novelty is None          # nothing to be novel against yet
    assert cl.evaluate(x, y)["accuracy"] == 1.0


def test_tasks_accumulate_without_replay(stream, dim):
    tasks = stream(4)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    for xtr, ytr, _, _ in tasks:
        cl.learn(xtr, ytr)          # only this task's data, ever

    assert cl.n_groups == 8
    assert cl.n_tasks == 4


def test_earlier_tasks_are_bit_identical_after_later_ones(stream, dim):
    """The guarantee, at the level of the stored weights themselves.

    Not "accuracy stayed high" -- the actual prototype rows for task 0 are the
    same object-for-object after three further tasks, because no code path
    writes to a sealed group.
    """
    tasks = stream(4)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(tasks[0][0], tasks[0][1])
    sealed = {g: p.clone() for g, p in cl._protos.items()}

    for xtr, ytr, _, _ in tasks[1:]:
        cl.learn(xtr, ytr)

    for gid, before in sealed.items():
        assert torch.equal(cl._protos[gid], before)


def test_prediction_needs_no_task_id(stream, dim):
    tasks = stream(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    for xtr, ytr, _, _ in tasks:
        cl.learn(xtr, ytr)

    for _, _, xte, yte in tasks:                 # queried in any order
        assert cl.evaluate(xte, yte)["accuracy"] >= 0.95


def test_predict_shapes_and_ordering(blobs, dim):
    x, y = blobs(4)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)

    preds = cl.predict(x[:5], top_k=3)
    assert len(preds) == 5 and all(len(p) == 3 for p in preds)
    for row in preds:
        scores = [p.score for p in row]
        assert scores == sorted(scores, reverse=True)

    one = cl.predict_one(x[0])
    assert len(one) == 1 and one[0].group == y[0]


def test_revisiting_a_group_is_refused_by_default(blobs, dim):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    with pytest.raises(TargetError, match="already learned"):
        cl.learn(x, y)


def test_revisit_update_refines_without_creating_a_group(blobs, dim):
    x, y = blobs(2)
    cl = ContinualLearner(preset("streaming", in_dim=dim))
    cl.learn(x, y)
    before = cl._protos[0].clone()

    res = cl.learn(x, y)
    assert cl.n_groups == 2                      # no new group
    assert sorted(res.refined_groups) == ["g0", "g1"]
    assert not torch.equal(cl._protos[0], before)   # it did move
    assert torch.allclose(cl._protos[0].norm(dim=1), torch.ones(cl.cfg.protos))


def test_revisit_ignore_keeps_what_is_stored(blobs, dim):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, on_revisit="ignore"))
    cl.learn(x, y)
    before = cl._protos[0].clone()
    res = cl.learn(x, y)

    assert res.skipped_groups == ["g0", "g1"]
    assert torch.equal(cl._protos[0], before)


def test_capacity_is_enforced(blobs, dim):
    x, y = blobs(5)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, group_capacity=3))
    with pytest.raises(CapacityError, match="group_capacity"):
        cl.learn(x, y)


def test_predicting_before_learning_is_an_error(dim):
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    with pytest.raises(NotFittedError):
        cl.predict(torch.randn(2, dim))


def test_feature_contract_is_enforced(blobs, dim):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))

    with pytest.raises(FeatureError, match="in_dim"):
        cl.learn(torch.randn(10, dim + 1), ["a"] * 10)
    with pytest.raises(FeatureError, match="NaN or inf"):
        bad = torch.randn(4, dim)
        bad[2, 0] = float("nan")
        cl.learn(bad, ["a"] * 4)
    with pytest.raises(FeatureError, match="zero vector"):
        cl.learn(torch.zeros(3, dim), ["a"] * 3)
    with pytest.raises(TargetError, match="targets"):
        cl.learn(x, y[:-1])


def test_features_need_not_arrive_normalised(dim):
    """Scaling an input must not change the answer; normalisation is enforced."""
    g = torch.Generator().manual_seed(3)
    x = torch.randn(40, dim, generator=g)
    y = ["a"] * 20 + ["b"] * 20
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)

    a = cl.predict(x[:4])
    b = cl.predict(x[:4] * 17.0)
    assert [p[0].group for p in a] == [p[0].group for p in b]


def test_stats_report_real_sizes(blobs, dim):
    x, y = blobs(4)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, protos=2))
    cl.learn(x, y)
    s = cl.stats()

    assert s["n_groups"] == 4
    assert s["n_prototypes"] == 8
    assert s["resident_bytes"] == 8 * dim * 4          # float32
    assert s["bytes_per_group"] == 2 * dim * 4


def test_memory_grows_only_with_groups_not_with_samples(dim):
    """The footprint is a property of how many groups exist, nothing else."""
    g = torch.Generator().manual_seed(1)
    small = ContinualLearner(LearnerConfig(in_dim=dim))
    large = ContinualLearner(LearnerConfig(in_dim=dim))
    centre = torch.randn(dim, generator=g)

    for cl, n in ((small, 20), (large, 2000)):
        pts = centre + 0.1 * torch.randn(n, dim, generator=g)
        cl.learn(pts, ["only"] * n)

    assert small.stats()["resident_bytes"] == large.stats()["resident_bytes"]


def test_single_prototype_is_the_group_mean(dim):
    g = torch.Generator().manual_seed(7)
    pts = torch.randn(50, dim, generator=g)
    pts = pts / pts.norm(dim=1, keepdim=True)

    cl = ContinualLearner(preset("compact", in_dim=dim))
    cl.learn(pts, ["a"] * 50)

    expected = pts.mean(dim=0)
    expected = expected / expected.norm()
    assert torch.allclose(cl._protos[0][0], expected, atol=1e-6)


def test_more_prototypes_fit_a_two_moded_group(dim):
    """One prototype lands between two modes; several land on them."""
    g = torch.Generator().manual_seed(11)
    a = torch.randn(dim, generator=g)
    b = torch.randn(dim, generator=g)
    a, b = a / a.norm(), b / b.norm()
    pts = torch.cat([a + 0.05 * torch.randn(60, dim, generator=g),
                     b + 0.05 * torch.randn(60, dim, generator=g)])
    pts = pts / pts.norm(dim=1, keepdim=True)

    one = ContinualLearner(LearnerConfig(in_dim=dim, protos=1))
    two = ContinualLearner(LearnerConfig(in_dim=dim, protos=2))
    one.learn(pts, ["m"] * 120)
    two.learn(pts, ["m"] * 120)

    assert float(two.novelty(pts).mean()) < float(one.novelty(pts).mean())
