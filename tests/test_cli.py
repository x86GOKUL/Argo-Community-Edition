"""The CLI, which is how most people will first meet this package."""
from __future__ import annotations

import json

import pytest

from argo_community import ContinualLearner, LearnerConfig
from argo_community.cli import main


def test_demo_runs_and_reports_no_forgetting(capsys):
    assert main(["demo", "--tasks", "3", "--groups", "2", "--dim", "32"]) == 0
    out = capsys.readouterr().out
    assert "forgetting" in out
    assert "0.0000   (0 = none)" in out


def test_info_is_json(capsys):
    assert main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert "argo_community" in info and "torch" in info


def test_inspect_reads_a_bundle(blobs, dim, tmp_path, capsys):
    x, y = blobs(2)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    cl.learn(x, y)
    path = tmp_path / "m.argoc"
    cl.save(path)

    assert main(["inspect", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == 1


def test_inspect_reports_a_missing_file_cleanly(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().err


def test_no_subcommand_exits_nonzero():
    with pytest.raises(SystemExit):
        main([])
