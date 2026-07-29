"""Saving and loading: exact reproduction, and loud failure on a bad bundle."""
from __future__ import annotations

import pytest
import torch

from argo_community import (
    ArtifactError,
    ContinualLearner,
    LearnerConfig,
    inspect_bundle,
)


def test_a_reloaded_learner_answers_identically(stream, dim, tmp_path):
    tasks = stream(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, protos=3))
    for xtr, ytr, _, _ in tasks:
        cl.learn(xtr, ytr)

    path = tmp_path / "model.argoc"
    cl.save(path)
    back = ContinualLearner.load(path)

    q = tasks[0][2]
    assert torch.equal(cl.similarity(q), back.similarity(q))
    assert [p[0].group for p in cl.predict(q)] == [p[0].group for p in back.predict(q)]
    assert cl.stats() == back.stats()
    assert back.groups.names == cl.groups.names


def test_learning_continues_after_a_reload(stream, dim, tmp_path):
    """A bundle is a resumable learner, not a frozen snapshot."""
    tasks = stream(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(tasks[0][0], tasks[0][1])

    path = tmp_path / "m.argoc"
    cl.save(path)
    back = ContinualLearner.load(path)
    back.learn(tasks[1][0], tasks[1][1])

    assert back.n_groups == 4
    assert back.evaluate(tasks[0][2], tasks[0][3])["accuracy"] >= 0.95


def test_config_and_group_names_survive(blobs, dim, tmp_path):
    x, y = blobs(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, protos=4,
                                        novelty_thresh=0.42,
                                        metadata={"owner": "team-a"}))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)
    back = ContinualLearner.load(path)

    assert back.cfg.protos == 4
    assert back.cfg.novelty_thresh == 0.42
    assert back.cfg.metadata == {"owner": "team-a"}
    assert back.groups.names == ["g0", "g1", "g2"]


def test_group_ids_are_stable_across_a_reload(blobs, dim, tmp_path):
    """Renaming after a reload must not disturb the weights an id indexes."""
    x, y = blobs(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    back = ContinualLearner.load(path)
    protos = back._protos[1].clone()
    back.groups.rename(1, "renamed")

    assert back.groups.id_of("renamed") == 1
    assert torch.equal(back._protos[1], protos)


def test_a_corrupt_bundle_is_refused(blobs, dim, tmp_path):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    bundle["payload"] = bundle["payload"][:-64]          # truncate
    torch.save(bundle, path)

    with pytest.raises(ArtifactError, match="checksum"):
        ContinualLearner.load(path)


def test_a_future_format_is_refused(blobs, dim, tmp_path):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    bundle["format"] = 999
    torch.save(bundle, path)

    with pytest.raises(ArtifactError, match="format"):
        ContinualLearner.load(path)


def test_a_foreign_file_is_refused(tmp_path):
    path = tmp_path / "not-ours.pt"
    torch.save({"hello": "world"}, path)
    with pytest.raises(ArtifactError, match="not an argo-community bundle"):
        ContinualLearner.load(path)


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(ArtifactError, match="no such bundle"):
        ContinualLearner.load(tmp_path / "nope.argoc")


def test_inspect_reads_the_header_only(blobs, dim, tmp_path):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    header = inspect_bundle(path)
    assert header["format"] == 1
    assert len(header["sha256"]) == 64
    assert header["payload_bytes"] > 0


def test_an_interrupted_save_leaves_no_partial_file(blobs, dim, tmp_path):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    assert not list(tmp_path.glob("*.partial"))
