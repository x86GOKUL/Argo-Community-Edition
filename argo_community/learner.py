"""The continual learner.

One class, `ContinualLearner`. You call `learn` once per task with that task's
features and targets, as many times as you like, weeks apart if you like. Old
tasks are not replayed, no raw sample is retained, and nothing already learned
is rewritten.

The last clause is the whole point. Each group is summarised once as a small set
of prototypes and those rows are never touched again, so learning a later task
cannot corrupt what an earlier one wrote -- not because the optimiser is
careful, but because there is no code path that writes to them.

Be precise about what that does and does not buy. It means stored knowledge
never degrades. It does *not* mean per-task accuracy is constant: as groups
accumulate, every query is decided against more competitors, so a task scored
against ten groups early will score lower against a hundred later. That decline
is the problem getting harder, not the stream doing damage -- on CIFAR-100 a
learner shown every class at once scores 0.8241 against 0.8239 for the streamed
one. `argo_community.StreamEvaluator` measures the first number on your own data, and
`examples/cifar100.py --joint` measures the second.

What you give up for that guarantee is stated plainly in the README: this is a
prototype learner, so it never trains a discriminative readout, and a group that
is not a compact cloud in your feature space is a group it will model poorly.
"""
from __future__ import annotations

import time
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .config import LearnerConfig
from .errors import NotFittedError, TargetError
from .groups import GroupRegistry
from .prototypes import as_features, fit_prototypes
from .version import __version__

__all__ = ["ContinualLearner", "Prediction", "LearnResult"]

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


@dataclass(frozen=True)
class Prediction:
    """One answer: which group, and how strongly.

    `score` is a posterior over *known* groups, so it sums to one across the
    returned set and is systematically optimistic on inputs that belong to no
    known group. Read it as a ranking, not a probability -- for "none of the
    above" use `novelty()`, which measures something else entirely.
    """

    group: Hashable
    score: float
    group_id: int

    def __repr__(self) -> str:
        return f"Prediction({self.group!r}, {self.score:.4f})"


@dataclass(frozen=True)
class LearnResult:
    """What one `learn` call did."""

    task: int
    n_samples: int
    new_groups: list[Hashable] = field(default_factory=list)
    refined_groups: list[Hashable] = field(default_factory=list)
    skipped_groups: list[Hashable] = field(default_factory=list)
    task_novelty: float | None = None
    """Mean novelty of this batch measured *before* it was learned.

    `None` for the first task, when there was nothing to be novel against. High
    values mean the batch brought something genuinely new; low values mean the
    learner already covered this region of feature space.
    """
    elapsed_s: float = 0.0

    def __repr__(self) -> str:
        nov = "n/a" if self.task_novelty is None else f"{self.task_novelty:.3f}"
        return (f"LearnResult(task={self.task}, n={self.n_samples}, "
                f"new={len(self.new_groups)}, refined={len(self.refined_groups)}, "
                f"novelty={nov})")


class ContinualLearner:
    """Exemplar-free continual learning over feature vectors.

    ::

        from argo_community import ContinualLearner, LearnerConfig

        cl = ContinualLearner(LearnerConfig(in_dim=768))
        cl.learn(task1_features, task1_targets)      # one call per task
        cl.learn(task2_features, task2_targets)      # weeks later
        cl.predict(query_features)                   # no task id needed
        cl.save("model.argoc")

    The learner holds no backbone and never sees your raw inputs. Produce
    features however you like -- that separation is deliberate, and it is why
    this package depends on nothing but torch.
    """

    def __init__(self, config: LearnerConfig) -> None:
        self.cfg = config
        self.groups = GroupRegistry(config.group_capacity)
        self._protos: dict[int, torch.Tensor] = {}
        self._counts: dict[int, int] = {}
        self._task = 0
        self._bank: torch.Tensor | None = None
        self._bank_gid: torch.Tensor | None = None

    # -- introspection -------------------------------------------------------
    @property
    def dim(self) -> int:
        return self.cfg.in_dim

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_tasks(self) -> int:
        """How many `learn` calls have committed something."""
        return self._task

    @property
    def is_fitted(self) -> bool:
        return bool(self._protos)

    @property
    def _dtype(self) -> torch.dtype:
        return _DTYPES[self.cfg.dtype]

    def __repr__(self) -> str:
        return (f"ContinualLearner(in_dim={self.cfg.in_dim}, "
                f"groups={self.n_groups}, tasks={self._task})")

    # -- learning ------------------------------------------------------------
    def learn(self, features: Any, targets: Sequence[Hashable]) -> LearnResult:
        """Learn one task. Call once per task, with all of that task's samples.

        `features` is (n, in_dim); `targets` is a sequence of n hashable group
        names -- strings, ints, tuples, whatever identifies a group to you.

        Groups new to this learner are fitted and sealed. Groups already known
        are handled by `config.on_revisit`, which refuses by default.
        """
        t0 = time.perf_counter()
        x = as_features(features, self.cfg.in_dim,
                        device=self.cfg.device, dtype=self._dtype)
        targets = list(targets)
        if len(targets) != x.shape[0]:
            raise TargetError(
                f"got {x.shape[0]} features but {len(targets)} targets")

        before = float(self.novelty(x).mean()) if self.is_fitted else None

        # Preserve first-appearance order so ids are assigned deterministically.
        order: list[Hashable] = []
        seen: set[Hashable] = set()
        for t in targets:
            if t not in seen:
                seen.add(t)
                order.append(t)

        known = [t for t in order if t in self.groups]
        if known and self.cfg.on_revisit == "error":
            raise TargetError(
                f"already learned: {known[:5]}. A prototype written once is "
                "never rewritten, which is what makes forgetting impossible "
                "here. To fuse new evidence into an existing group instead, "
                "set on_revisit='update'.")

        idx_of = {t: i for i, t in enumerate(order)}
        codes = torch.tensor([idx_of[t] for t in targets], device=x.device)

        new: list[Hashable] = []
        refined: list[Hashable] = []
        skipped: list[Hashable] = []

        for name in order:
            members = x[codes == idx_of[name]]
            if name in self.groups:
                if self.cfg.on_revisit == "ignore":
                    skipped.append(name)
                    continue
                self._refine(self.groups.id_of(name), members)
                refined.append(name)
                continue
            gid = self.groups.add(name)  # raises CapacityError when full
            self._protos[gid] = fit_prototypes(
                members, self.cfg.protos, iters=self.cfg.kmeans_iters,
                seed=self.cfg.seed + gid)
            self._counts[gid] = int(members.shape[0])
            new.append(name)

        if new or refined:
            self._task += 1
            self._bank = None  # invalidate the cached stack

        return LearnResult(
            task=self._task, n_samples=int(x.shape[0]), new_groups=new,
            refined_groups=refined, skipped_groups=skipped,
            task_novelty=before, elapsed_s=time.perf_counter() - t0)

    def _refine(self, gid: int, members: torch.Tensor) -> None:
        """Blend a new batch into a known group, weighted by sample count.

        Each fresh prototype is matched to its nearest stored one before
        blending, so a mode this batch happened not to contain keeps whatever it
        already had. One batch failing to show a mode is not a reason to erase
        it.
        """
        fresh = fit_prototypes(members, self.cfg.protos,
                               iters=self.cfg.kmeans_iters, seed=self.cfg.seed + gid)
        stored = self._protos[gid]
        n_old, n_new = self._counts[gid], int(members.shape[0])
        w = n_new / (n_old + n_new)

        nearest = torch.cdist(fresh, stored).argmin(dim=1)
        merged = stored.clone()
        for r, j in enumerate(nearest.tolist()):
            merged[j] = (1 - w) * merged[j] + w * fresh[r]
        self._protos[gid] = merged / merged.norm(dim=1, keepdim=True).clamp(min=1e-12)
        self._counts[gid] = n_old + n_new

    # -- the prototype bank --------------------------------------------------
    def _ensure_bank(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_fitted:
            raise NotFittedError(
                "nothing learned yet; call learn(features, targets) first")
        if self._bank is None:
            gids = sorted(self._protos)
            self._bank = torch.cat([self._protos[g] for g in gids], dim=0)
            self._bank_gid = torch.cat([
                torch.full((self._protos[g].shape[0],), g, dtype=torch.long,
                           device=self._bank.device) for g in gids])
        assert self._bank_gid is not None
        return self._bank, self._bank_gid

    def similarity(self, features: Any) -> torch.Tensor:
        """(n, n_groups) cosine similarity of each input to each known group.

        A group's similarity is its *best* prototype's, not its mean -- a group
        with one matching mode out of eight should score on that mode.
        """
        x = as_features(features, self.cfg.in_dim,
                        device=self.cfg.device, dtype=self._dtype)
        bank, gid = self._ensure_bank()
        sims = x @ bank.T                                    # (n, n_prototypes)
        out = torch.full((x.shape[0], self.n_groups), -1.0,
                         device=sims.device, dtype=sims.dtype)
        out.scatter_reduce_(1, gid.unsqueeze(0).expand(x.shape[0], -1), sims,
                            reduce="amax", include_self=True)
        return out

    # -- answering -----------------------------------------------------------
    def predict(self, features: Any, top_k: int = 1) -> list[list[Prediction]]:
        """Rank known groups for each input. No task id required."""
        if top_k < 1:
            raise TargetError(f"top_k must be >= 1, got {top_k}")
        sims = self.similarity(features)
        post = torch.softmax(sims / self.cfg.temperature, dim=1)
        k = min(int(top_k), self.n_groups)
        scores, idx = post.topk(k, dim=1)
        return [
            [Prediction(self.groups.name_of(int(g)), float(s), int(g))
             for s, g in zip(row_s, row_i, strict=True)]
            for row_s, row_i in zip(scores, idx, strict=True)
        ]

    def predict_one(self, feature: Any, top_k: int = 1) -> list[Prediction]:
        """`predict` for a single input, unwrapped."""
        return self.predict(feature, top_k=top_k)[0]

    def novelty(self, features: Any) -> torch.Tensor:
        """(n,) score in [0, 1]: how unlike anything learned each input is.

        One minus the cosine to the nearest prototype of any group, floored at
        zero. This is the measurement to gate on when you need "none of the
        above" -- it is about distance to known structure, where the posterior
        from `predict` is only about which known group is relatively closest.
        """
        return (1.0 - self.similarity(features).max(dim=1).values).clamp(0.0, 1.0)

    def is_novel(self, features: Any) -> torch.Tensor:
        """(n,) bool: novelty above `config.novelty_thresh`.

        The threshold is configured, not calibrated. Measure it on your own
        features before trusting it -- `novelty_report` shows the separation.
        """
        return self.novelty(features) > self.cfg.novelty_thresh

    # -- measurement ---------------------------------------------------------
    def evaluate(self, features: Any, targets: Sequence[Hashable]) -> dict[str, float]:
        """Accuracy and mean novelty on a labelled batch, right now."""
        targets = list(targets)
        preds = self.predict(features, top_k=1)
        if len(preds) != len(targets):
            raise TargetError(f"got {len(preds)} features but {len(targets)} targets")
        hits = sum(1 for p, t in zip(preds, targets, strict=True) if p[0].group == t)
        return {
            "accuracy": hits / len(targets),
            "n": float(len(targets)),
            "mean_novelty": float(self.novelty(features).mean()),
        }

    def novelty_report(self, known: Any, unknown: Any) -> dict[str, float]:
        """How well novelty separates data you know from data you do not.

        Hand it a batch of features from learned groups and a batch from groups
        the learner has never seen. The gap between them is what any threshold
        you pick has to sit inside -- if it is small or negative, no threshold
        will rescue you, and that is worth finding out before deployment rather
        than after.
        """
        k = self.novelty(known)
        u = self.novelty(unknown)
        k_max, u_min = float(k.max()), float(u.min())
        return {
            "known_mean": float(k.mean()),
            "known_max": k_max,
            "unknown_mean": float(u.mean()),
            "unknown_min": u_min,
            "margin": u_min - k_max,
            "suggested_thresh": (k_max + u_min) / 2.0,
            "separated": float(u_min > k_max),
        }

    def stats(self) -> dict[str, Any]:
        """Size and shape of what is currently held."""
        n_proto = sum(int(p.shape[0]) for p in self._protos.values())
        itemsize = torch.empty(0, dtype=self._dtype).element_size()
        resident = n_proto * self.cfg.in_dim * itemsize
        return {
            "version": __version__,
            "in_dim": self.cfg.in_dim,
            "n_groups": self.n_groups,
            "n_tasks": self._task,
            "n_prototypes": n_proto,
            "protos_per_group": self.cfg.protos,
            "group_capacity": self.cfg.group_capacity,
            "resident_bytes": resident,
            "bytes_per_group": (resident // self.n_groups) if self.n_groups else 0,
            "device": self.cfg.device,
            "dtype": self.cfg.dtype,
        }

    # -- persistence ---------------------------------------------------------
    def save(self, path: Any) -> None:
        """Write the learner to one checksummed file. See `argo_community.store`."""
        from .store import save_learner
        save_learner(self, path)

    @classmethod
    def load(cls, path: Any) -> ContinualLearner:
        """Read a learner back. Refuses a corrupt or future-format bundle."""
        from .store import load_learner
        return load_learner(path)

    # -- used by store.py ----------------------------------------------------
    def _state(self) -> dict[str, Any]:
        return {
            "config": self.cfg.to_dict(),
            "groups": self.groups.to_dict(),
            "task": self._task,
            "protos": {int(g): p.cpu() for g, p in self._protos.items()},
            "counts": dict(self._counts),
        }

    @classmethod
    def _from_state(cls, s: dict[str, Any]) -> ContinualLearner:
        cl = cls(LearnerConfig.from_dict(s["config"]))
        cl.groups = GroupRegistry.from_dict(s["groups"])
        cl._task = int(s["task"])
        cl._protos = {int(g): p.to(device=cl.cfg.device, dtype=cl._dtype)
                      for g, p in s["protos"].items()}
        cl._counts = {int(g): int(n) for g, n in s["counts"].items()}
        return cl
