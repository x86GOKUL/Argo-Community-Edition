"""Measuring a continual learner over a stream.

`ContinualLearner.evaluate` answers "how good is this on this batch, right
now?". That is not what a continual learner is judged on. Forgetting is a
property of a *stream* -- it exists only across time, and no single evaluation
can see it.

Everything here derives from one object, the score matrix ``R[i][j]``: the score
on task `j` after learning tasks `0..i`. Its columns track what happened to a
task as the stream went on; its diagonal shows how well each task was learned to
begin with.

This module is here so that the no-forgetting claim in the README is something
you can check on your own data rather than take on trust.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import ArgoError
from .learner import ContinualLearner

__all__ = ["StreamEvaluator", "StreamResults", "TaskScores", "evaluate_stream"]


@dataclass(frozen=True)
class TaskScores:
    """Per-task view of the score matrix."""

    name: str
    when_learned: float
    """Score on this task at the step it was learned -- its own ceiling."""
    final: float
    """Score on this task after the whole stream."""
    best: float
    """Best score this task ever reached."""

    @property
    def forgetting(self) -> float:
        """Best-ever minus final. Positive is degradation."""
        return self.best - self.final

    @property
    def backward_transfer(self) -> float:
        """Final minus when-learned. *Negative* is degradation."""
        return self.final - self.when_learned


@dataclass
class StreamResults:
    """The finished measurement."""

    task_names: list[str]
    matrix: list[list[float | None]]
    per_task: list[TaskScores] = field(default_factory=list)

    @property
    def average_score(self) -> float:
        """Mean of the final row -- what you ship."""
        return _mean([t.final for t in self.per_task])

    @property
    def learning_score(self) -> float:
        """Mean of the diagonal -- the ceiling with no interference."""
        return _mean([t.when_learned for t in self.per_task])

    @property
    def forgetting(self) -> float:
        """Mean forgetting. Zero means nothing decayed."""
        return _mean([t.forgetting for t in self.per_task])

    @property
    def backward_transfer(self) -> float:
        """Mean BWT. Negative means later tasks hurt earlier ones."""
        return _mean([t.backward_transfer for t in self.per_task])

    def table(self) -> str:
        """The score matrix and the summary, as text you can paste into an issue."""
        head = "".join(f"{n:>9.9}" for n in self.task_names)
        lines = [f"{'':>10}{head}"]
        for i, row in enumerate(self.matrix):
            cells = "".join("       --" if v is None else f"{v:9.4f}" for v in row)
            lines.append(f"{'after ' + str(i):>10}{cells}")
        lines += [
            "",
            f"{'average score':<20}{self.average_score:8.4f}",
            f"{'learning score':<20}{self.learning_score:8.4f}",
            f"{'forgetting':<20}{self.forgetting:8.4f}   (0 = none)",
            f"{'backward transfer':<20}{self.backward_transfer:+8.4f}   "
            f"(negative = degradation)",
        ]
        worst = max(self.per_task, key=lambda t: t.forgetting, default=None)
        if worst is not None and worst.forgetting > 0:
            lines.append(f"{'worst task':<20}{worst.name:>8} "
                         f"({worst.forgetting:+.4f})")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"StreamResults(tasks={len(self.task_names)}, "
                f"avg={self.average_score:.4f}, forgetting={self.forgetting:.4f})")


class StreamEvaluator:
    """Score every registered task after every step of a stream.

    ::

        ev = StreamEvaluator()
        for xtr, ytr, xte, yte in stream:
            ev.add_task("task%d" % i, xte, yte)
            learner.learn(xtr, ytr)
            ev.record(learner)

        print(ev.results().table())

    Cost is O(T^2) inference over your held-out sets, since every task is
    re-scored at every step. That is the only way to notice a model has silently
    lost task 0, so keep the held-out sets small rather than skipping this.
    """

    def __init__(self) -> None:
        self._names: list[str] = []
        self._sets: list[tuple[Any, Sequence[Hashable]]] = []
        self._rows: list[list[float | None]] = []

    def add_task(self, name: str, features: Any,
                 targets: Sequence[Hashable]) -> None:
        """Register a held-out set. Register it *before* learning that task."""
        if name in self._names:
            raise ArgoError(f"task {name!r} is already registered")
        self._names.append(str(name))
        self._sets.append((features, list(targets)))

    def record(self, learner: ContinualLearner) -> list[float | None]:
        """Score every registered task against the learner as it stands now."""
        row: list[float | None] = []
        for features, targets in self._sets:
            known = [t for t in targets if t in learner.groups]
            if not known:
                # Nothing in this set has been learned yet, so there is no
                # column for it to be scored in. Genuinely not measurable --
                # recording a zero here would look like catastrophic failure.
                row.append(None)
                continue
            row.append(learner.evaluate(features, targets)["accuracy"])
        self._rows.append(row)
        return row

    def results(self) -> StreamResults:
        """Reduce the recorded matrix to per-task and aggregate metrics."""
        if not self._rows:
            raise ArgoError("nothing recorded; call record() after each learn()")
        width = len(self._names)
        matrix = [list(r) + [None] * (width - len(r)) for r in self._rows]
        final = matrix[-1]

        per_task: list[TaskScores] = []
        for j, name in enumerate(self._names):
            seen = [row[j] for row in matrix if row[j] is not None]
            if not seen or final[j] is None:
                continue  # never learned during this stream
            per_task.append(TaskScores(name=name, when_learned=seen[0],
                                       final=float(final[j]), best=max(seen)))
        return StreamResults(task_names=self._names, matrix=matrix,
                             per_task=per_task)


def evaluate_stream(learner: ContinualLearner,
                    stream: Iterable[tuple]) -> StreamResults:
    """Run the whole loop in one call.

    `stream` yields ``(train_features, train_targets, test_features, test_targets)``
    per task. Every held-out set is registered up front, which fills the matrix
    above the diagonal too.
    """
    ev = StreamEvaluator()
    tasks = list(stream)
    for i, (_, _, xte, yte) in enumerate(tasks):
        ev.add_task(f"task{i}", xte, yte)
    for xtr, ytr, _, _ in tasks:
        learner.learn(xtr, ytr)
        ev.record(learner)
    return ev.results()


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
