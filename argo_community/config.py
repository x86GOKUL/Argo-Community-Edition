"""Configuration for a continual learner.

Every field has a default that works, so `LearnerConfig(in_dim=768)` is a
complete configuration. `in_dim` has no sensible default and must be supplied:
it is the width of the feature vectors you will hand to `learn`, and getting it
wrong is a mistake worth catching at construction rather than at the first
batch.

Validation happens in `__post_init__`, so an impossible configuration fails
where it was written instead of a hundred lines later inside a fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

from .errors import ConfigError

__all__ = ["LearnerConfig", "PRESETS", "preset"]

#: What to do when `learn` is handed a group that has already been learned.
RevisitPolicy = Literal["error", "update", "ignore"]


@dataclass
class LearnerConfig:
    """How the learner behaves. Construct once and hand it to `ContinualLearner`.

    ::

        cfg = LearnerConfig(in_dim=768)
        cfg = LearnerConfig(in_dim=768, protos=4, on_revisit="update")
    """

    in_dim: int
    """Width of the feature vectors handed to `learn`. Required.

    Whatever produced your features decides this. A ViT-B/16 gives 768, a
    ResNet-50 pool gives 2048, a small sentence encoder gives 384. The learner
    never sees your raw inputs, so this is the only contract between you and it.
    """

    protos: int = 2
    """Prototypes fitted per group.

    One prototype is the group mean, which is the right model for a group that
    is a single blob in feature space and the wrong one for a group with
    several distinct modes -- "cat" photographed indoors and outdoors is two
    clouds, and their mean can land between them where no real sample lives.
    More prototypes track multimodality at a linear cost in memory. Two is a
    reasonable default; raise it if your groups are visibly multimodal, and
    measure rather than guess.
    """

    on_revisit: RevisitPolicy = "error"
    """What happens when `learn` sees a group it already knows.

    * ``"error"`` -- refuse. The default, because silently doing *something*
      with a repeated group is how a stream corrupts a model nobody is
      watching.
    * ``"update"`` -- blend the batch into the stored prototypes, weighted by
      how many samples each side represents. A group refined with 200 samples
      after learning from 50 ends up mostly reflecting the new batch; one
      refined with a single sample hardly moves.
    * ``"ignore"`` -- keep what is stored and drop the new samples.

    Note that ``"update"`` is the one setting in this package that writes to
    something already learned. If you want the sealing guarantee to hold
    unconditionally, leave this at ``"error"``.
    """

    temperature: float = 0.07
    """Softmax temperature over cosine similarities when forming a posterior.

    Cosine lives in [-1, 1], so a softmax straight over it is nearly uniform.
    Dividing by a small temperature sharpens it into something usable. This
    affects the *scores* `predict` reports and never the ranking, so it cannot
    change which group wins.
    """

    novelty_thresh: float = 0.35
    """Above this novelty score, an input is called novel by `is_novel`.

    This is a configured constant, not a measured one. The default is a
    reasonable starting point on unit-norm features and **is not calibrated for
    your feature space** -- measure it on held-out data from your own stream
    before you gate anything important on it. `novelty_report()` will show you
    the separation you are actually getting.
    """

    group_capacity: int = 1000
    """Maximum number of groups this learner will hold.

    A bound exists so that a runaway stream fails loudly instead of consuming
    the host. Raise it freely -- the cost of a group is small and stated in
    `stats()`.
    """

    kmeans_iters: int = 25
    """Lloyd iterations when fitting a group's prototypes. Ignored at ``protos=1``."""

    seed: int = 0
    """Seed for prototype initialisation, so a fit is reproducible."""

    device: str = "cpu"
    """Torch device the prototype bank lives on.

    CPU is the default and is the right answer for almost everyone: the whole
    bank is a few megabytes and a query is one matmul against it.
    """

    dtype: Literal["float32", "float64"] = "float32"
    """Storage precision for prototypes. float32 unless you have a reason."""

    metadata: dict[str, Any] = field(default_factory=dict)
    """Free-form dict carried into the saved bundle. Yours; the learner ignores it."""

    # -- validation ----------------------------------------------------------
    def __post_init__(self) -> None:
        self._positive("in_dim", self.in_dim)
        self._positive("protos", self.protos)
        self._positive("group_capacity", self.group_capacity)
        self._positive("kmeans_iters", self.kmeans_iters)

        if self.temperature <= 0:
            raise ConfigError(f"temperature must be > 0, got {self.temperature}")
        if not 0.0 <= self.novelty_thresh <= 1.0:
            raise ConfigError(
                f"novelty_thresh is a score in [0, 1], got {self.novelty_thresh}")
        if self.on_revisit not in ("error", "update", "ignore"):
            raise ConfigError(
                f"on_revisit must be error|update|ignore, got {self.on_revisit!r}")
        if self.dtype not in ("float32", "float64"):
            raise ConfigError(f"dtype must be float32|float64, got {self.dtype!r}")

    @staticmethod
    def _positive(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ConfigError(f"{name} must be a positive int, got {value!r}")

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Plain dict, for persisting alongside a learner."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LearnerConfig:
        """Rebuild from `to_dict`, ignoring keys this version does not know.

        Forward compatibility is deliberate: a bundle written by a later version
        that added a field should still open here rather than crash on an
        unexpected key.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


#: Named starting points. Each is a dict of overrides, not a full config.
PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    "multimodal": {
        # Groups with several distinct modes -- more prototypes, fitted harder.
        "protos": 8,
        "kmeans_iters": 50,
    },
    "compact": {
        # Smallest possible footprint: one prototype per group, no k-means at all.
        "protos": 1,
    },
    "streaming": {
        # A stream re-encounters its own groups constantly, so refusing a repeat
        # would deadlock it. Refinement is the only workable policy there.
        "on_revisit": "update",
    },
}


def preset(name: str, **overrides: Any) -> LearnerConfig:
    """Build a config from a named preset.

    ::

        cfg = preset("multimodal", in_dim=768)
        cfg = preset("compact", in_dim=384, group_capacity=50)

    `in_dim` has no default and must be passed here too.
    """
    if name not in PRESETS:
        raise ConfigError(
            f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    return LearnerConfig(**{**PRESETS[name], **overrides})
