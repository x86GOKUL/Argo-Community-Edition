"""Every exception this package raises.

One base class, so a caller can wrap the whole SDK in a single `except`, and
specific subclasses so a caller who wants to distinguish "you passed the wrong
shape" from "this file is corrupt" can do that too.
"""
from __future__ import annotations

__all__ = [
    "ArgoError",
    "ConfigError",
    "FeatureError",
    "TargetError",
    "CapacityError",
    "NotFittedError",
    "ArtifactError",
]


class ArgoError(Exception):
    """Base class for everything raised by argo-community."""


class ConfigError(ArgoError):
    """A `LearnerConfig` field is out of range or contradicts another."""


class FeatureError(ArgoError):
    """A feature batch has the wrong shape or dtype, or is not finite."""


class TargetError(ArgoError):
    """Targets do not line up with their features, or a group is unknown."""


class CapacityError(ArgoError):
    """The learner is full: `group_capacity` groups have already been learned."""


class NotFittedError(ArgoError):
    """The learner was asked a question before it had learned anything."""


class ArtifactError(ArgoError):
    """A saved bundle is missing, truncated, corrupt, or from a future format."""
