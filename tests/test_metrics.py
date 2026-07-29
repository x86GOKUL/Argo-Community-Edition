"""Stream metrics.

A metrics module whose numbers are all plausible and all wrong would pass most
tests, because `forgetting = 0.0000` looks like success whether the formula
works or the learner simply never forgets. So the load-bearing tests here use
hand-built score matrices with the arithmetic done on paper.
"""
from __future__ import annotations

import pytest

from argo_community import (
    ContinualLearner,
    LearnerConfig,
    StreamEvaluator,
    evaluate_stream,
)
from argo_community.errors import ArgoError
from argo_community.metrics import StreamResults, TaskScores


def _results(names, matrix):
    """Build a StreamResults from a hand-written matrix, as `results()` would."""
    final = matrix[-1]
    per_task = []
    for j, name in enumerate(names):
        seen = [row[j] for row in matrix if row[j] is not None]
        if seen and final[j] is not None:
            per_task.append(TaskScores(name, seen[0], float(final[j]), max(seen)))
    return StreamResults(list(names), [list(r) for r in matrix], per_task)


def test_forgetting_is_detected_when_it_really_happens():
    """task0 decays 0.90 -> 0.40. The metric must report exactly 0.50."""
    r = _results(["t0", "t1"], [[0.90, None],
                               [0.40, 0.80]])
    t0 = r.per_task[0]
    assert t0.forgetting == pytest.approx(0.50)
    assert t0.backward_transfer == pytest.approx(-0.50)
    assert r.average_score == pytest.approx((0.40 + 0.80) / 2)
    assert r.learning_score == pytest.approx((0.90 + 0.80) / 2)


def test_forgetting_is_measured_against_best_not_against_when_learned():
    """A task that improves before it decays: both numbers are true, and differ."""
    r = _results(["t0", "t1", "t2"], [[0.60, None, None],
                                      [0.90, 0.70, None],
                                      [0.75, 0.72, 0.80]])
    t0 = r.per_task[0]
    assert t0.best == pytest.approx(0.90)
    assert t0.forgetting == pytest.approx(0.15)      # against best
    assert t0.backward_transfer == pytest.approx(+0.15)  # against when-learned


def test_a_task_never_learned_is_not_scored_as_zero():
    """An unmeasurable cell is None, not a zero that looks like total failure."""
    r = _results(["t0", "t1"], [[0.90, None],
                               [0.90, None]])
    assert [t.name for t in r.per_task] == ["t0"]
    assert r.average_score == pytest.approx(0.90)


def test_table_renders(stream, dim):
    tasks = stream(3)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    text = evaluate_stream(cl, tasks).table()

    assert "forgetting" in text
    assert "backward transfer" in text
    assert "task0" in text


def test_a_real_stream_forgets_nothing(stream, dim):
    """The claim in the README, measured rather than asserted."""
    tasks = stream(5)
    cl = ContinualLearner(LearnerConfig(in_dim=dim))
    r = evaluate_stream(cl, tasks)

    assert r.forgetting == pytest.approx(0.0, abs=1e-9)
    assert r.backward_transfer == pytest.approx(0.0, abs=1e-9)
    assert r.average_score >= 0.95


def test_evaluator_rejects_a_duplicate_task_name(blobs, dim):
    x, y = blobs(2)
    ev = StreamEvaluator()
    ev.add_task("a", x, y)
    with pytest.raises(ArgoError, match="already registered"):
        ev.add_task("a", x, y)


def test_results_before_recording_is_an_error():
    with pytest.raises(ArgoError, match="nothing recorded"):
        StreamEvaluator().results()
