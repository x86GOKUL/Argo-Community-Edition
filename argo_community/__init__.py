"""argo-community -- exemplar-free continual learning over feature vectors.

Learn new groups over time without retraining, without replaying old data, and
without rewriting anything already learned::

    from argo_community import ContinualLearner, LearnerConfig

    cl = ContinualLearner(LearnerConfig(in_dim=768))
    cl.learn(task1_features, task1_targets)     # one call per task
    cl.learn(task2_features, task2_targets)     # weeks later, no replay
    cl.predict(query_features)                  # no task id needed
    cl.save("model.argoc")

The learner holds no backbone and never sees your raw inputs -- you produce
feature vectors however you like and hand them over. That separation is why this
package depends on nothing but torch.

What it gives you:

* **Learning incrementally costs almost nothing.** Each group is summarised once
  as prototypes and those rows are never written to again, so a later task
  cannot corrupt an earlier one. Measured on CIFAR-100: 0.8239 learned ten
  classes at a time against 0.8241 learned all at once. `StreamEvaluator`
  measures this on your data instead of asserting it here.
* **No stored samples.** Prototypes are summaries. Nothing reconstructable back
  to an input is kept, which matters where retaining data is not allowed.
* **A small, flat-per-group footprint.** A few kilobytes per group, reported
  exactly by `stats()`.
* **An honest reject option.** `novelty()` scores how unlike anything learned an
  input is -- the question `predict` structurally cannot answer.

What it does not do, stated plainly because these are structural rather than
roadmap:

* **It is a prototype learner.** No discriminative readout is ever trained, so a
  group that is not a reasonably compact cloud in your feature space will be
  modelled poorly. This is the main accuracy cost of the design.
* **Task boundaries are required.** One `learn` call per task, with all of that
  task's samples. Inference is boundary-free.
* **Supervised.** Every sample needs a target.
* **The novelty threshold is configured, not calibrated.** The default is a
  starting point, not a measurement of your feature space. Use
  `novelty_report()` to find yours.
* **The posterior is not calibrated.** `predict` assigns every query to some
  known group. For "none of the above" use `novelty()`, never a score threshold.

See the README for the full picture, including how to reproduce every number in
it.
"""
from __future__ import annotations

from .config import PRESETS, LearnerConfig, preset
from .errors import (
    ArgoError,
    ArtifactError,
    CapacityError,
    ConfigError,
    FeatureError,
    NotFittedError,
    TargetError,
)
from .groups import GroupRegistry
from .learner import ContinualLearner, LearnResult, Prediction
from .metrics import StreamEvaluator, StreamResults, TaskScores, evaluate_stream
from .prototypes import fit_prototypes, kmeans
from .store import inspect_bundle, load_learner, save_learner
from .version import ARTIFACT_FORMAT, __version__

__all__ = [
    "__version__",
    "ARTIFACT_FORMAT",
    # the learner
    "ContinualLearner",
    "Prediction",
    "LearnResult",
    # configuration
    "LearnerConfig",
    "preset",
    "PRESETS",
    # measurement -- forgetting and transfer over a stream
    "StreamEvaluator",
    "StreamResults",
    "TaskScores",
    "evaluate_stream",
    # supporting pieces
    "GroupRegistry",
    "kmeans",
    "fit_prototypes",
    "save_learner",
    "load_learner",
    "inspect_bundle",
    # errors
    "ArgoError",
    "ConfigError",
    "FeatureError",
    "TargetError",
    "CapacityError",
    "NotFittedError",
    "ArtifactError",
]
