# Argo — Community Edition

Exemplar-free continual learning over feature vectors.

Add new concepts to a deployed model over time — without retraining, without
replaying old data, and without rewriting anything already learned. The learner
holds no backbone and never sees your raw inputs: you produce feature vectors
however you like, and hand them over.

```python
from argo_community import ContinualLearner, LearnerConfig

cl = ContinualLearner(LearnerConfig(in_dim=768))

cl.learn(forklift_features, ["forklift"] * n)     # one call per task
cl.learn(pallet_features,   ["pallet"]   * m)     # a month later, no replay

cl.predict_one(query_feature)                     # no task id needed
# [Prediction('forklift', 0.9913)]

cl.save("warehouse.argoc")
```

The reason to reach for this rather than fine-tuning: **learning task 2 does not
damage task 1.** Not because the optimiser is careful — because a group's
prototypes are written once and no code path writes to them again. On real
CIFAR-100 features, a hundred classes arriving ten at a time score **0.8239**,
against **0.8241** for the same learner shown everything at once. The stream
costs 0.0002.

You should not take that on trust, so the package ships the instrument to check
it on your own data:

```python
from argo_community import evaluate_stream

print(evaluate_stream(cl, my_stream).table())
```

```
              task0    task1    task2    task3
   after 0   1.0000       --       --       --
   after 1   1.0000   1.0000       --       --
   after 2   1.0000   1.0000   1.0000       --
   after 3   1.0000   1.0000   1.0000   1.0000

average score         1.0000
learning score        1.0000
forgetting            0.0000   (0 = none)
backward transfer    +0.0000   (negative = degradation)
```

## Install

```bash
pip install argo-community
```

`torch` is the only dependency. The wheel is `py3-none-any` — pure Python, one
file for every platform and interpreter, no toolchain, no CUDA requirement.
Installing it puts an `argo-community` command on your `PATH`.

See it work before writing any code:

```bash
argo-community demo
```

## What it is good at

- **Adding concepts to a live model.** One `learn` call per task. No retraining,
  no stored examples from earlier tasks, no task id at inference.
- **Paying almost nothing for learning incrementally.** Measured on CIFAR-100:
  0.8239 learned ten classes at a time versus 0.8241 learned all at once.
  `StreamEvaluator` reports forgetting and transfer over your own stream, so the
  claim is checkable rather than rhetorical.
- **Privacy-constrained deployments.** Training samples are not stored. A group
  becomes a handful of summary vectors and the inputs are discarded, so there is
  nothing on disk that can be turned back into someone's data.
- **A small, predictable footprint.** ~6 KB per group at 768-d with the default
  two prototypes, and `stats()` reports the real number rather than an estimate.
- **CPU inference.** 0.28 ms per query at 100 groups, 0.64 ms at 1,000 — batch
  1, measured and reproducible below.
- **Knowing what it does not know.** `novelty()` scores how unlike anything
  learned an input is — the question `predict` structurally cannot answer.
- **Working with any encoder, or none.** It reads `(n, in_dim)` float vectors. A
  ViT, a sentence encoder, an LLM's pooled hidden states, hand-built features
  from sensor readings — the learner never knew the difference.

## What it does not do

These are properties of the method, not gaps in the implementation. Design
around them, or pick a different tool.

- **It is a prototype learner.** It never trains a discriminative readout — a
  group is summarised by k-means centroids and queries are routed by cosine
  similarity. That is what makes sealing cheap and interference-free, and it is
  also the main accuracy cost: a group that is not a reasonably compact cloud in
  your feature space will be modelled poorly, and no configuration fixes that.
  Feature quality matters here more than anything in this package.
- **Task boundaries are required.** One `learn` call per task, with all of that
  task's samples. Inference is boundary-free, but learning is not.
- **Supervised.** Every training sample needs a target. There is no clustering
  path that invents them for you.
- **The novelty threshold is configured, not calibrated.** The 0.35 default is a
  starting point on unit-norm features and is **not** a measurement of your
  feature space. `novelty_report()` shows the separation you are actually
  getting; use it before gating anything important.
- **The posterior is not calibrated.** `predict` assigns every query to some
  known group, and its score is systematically optimistic on out-of-scope
  inputs. Do not read it as a probability. `tests/test_novelty.py` pins this
  behaviour deliberately rather than papering over it.
- **A group's identity is fixed once created.** Names can be corrected at any
  time (`groups.rename`), but the id the prototypes are indexed by never moves.

## The API, in full

It is one class. That is deliberate.

```python
cl = ContinualLearner(LearnerConfig(in_dim=768))

cl.learn(features, targets)        -> LearnResult
cl.predict(features, top_k=1)      -> list[list[Prediction]]
cl.predict_one(feature, top_k=1)   -> list[Prediction]
cl.similarity(features)            -> (n, n_groups) tensor
cl.novelty(features)               -> (n,) tensor in [0, 1]
cl.is_novel(features)              -> (n,) bool tensor
cl.evaluate(features, targets)     -> {"accuracy": ..., "mean_novelty": ...}
cl.novelty_report(known, unknown)  -> separation between seen and unseen
cl.stats()                         -> sizes, counts, bytes
cl.save(path) / ContinualLearner.load(path)
```

`targets` are any hashable — strings, ints, tuples. A **group** is whatever unit
you learn: a class, a device, a fault mode, a speaker. The learner never
inspects what one means.

### Configuration

```python
LearnerConfig(
    in_dim=768,              # required; width of your feature vectors
    protos=2,                # prototypes per group; raise for multimodal groups
    on_revisit="error",      # error | update | ignore
    novelty_thresh=0.35,     # measure this on your own data
    group_capacity=1000,
)
```

Four presets: `default`, `compact` (one prototype), `multimodal` (eight, fitted
harder), `streaming` (refinement enabled).

```python
from argo_community import preset
cfg = preset("multimodal", in_dim=768)
```

### Refining a group you already learned

`on_revisit="error"` is the default because silently doing *something* with a
repeated group is how a stream corrupts a model nobody is watching. When you do
want refinement:

```python
cl = ContinualLearner(preset("streaming", in_dim=768))
cl.learn(better_forklift_features, ["forklift"] * n)   # sharpens, not replaces
```

New prototypes are matched to their nearest stored one and blended in proportion
to how many samples each side represents. Refine a group with 200 samples after
learning it from 50 and the result mostly reflects the new batch; refine it with
one sample and it hardly moves. A mode the new batch did not contain keeps
whatever it already had.

This is the one setting that writes to something already learned. Leave it at
`"error"` if you want the sealing guarantee unconditionally.

### Rejection

`predict` always names a group. When "none of the above" is a real answer:

```python
scores = cl.novelty(batch)          # 0 = exactly something I know
mask   = cl.is_novel(batch)         # against config.novelty_thresh
```

Pick your threshold by measurement, not by the default:

```python
cl.novelty_report(known_features, unseen_features)
# {'known_mean': 0.0439, 'known_max': 0.0510,
#  'unknown_mean': 0.9530, 'unknown_min': 0.9095,
#  'margin': 0.8585, 'suggested_thresh': 0.4803, 'separated': 1.0}
```

`margin` is the gap between the *worst* known input and the *best* unknown one,
so a positive margin means one fixed threshold separates them with no overlap.
If it is negative, novelty is not separating on your feature space and no
threshold will rescue it. Better to find that out here than in production.

Those numbers are from ten well-separated groups on synthetic 768-d features,
which is the easy case — treat them as the shape of the output, not as a result.
Yours are the ones that matter.

## On real data

CIFAR-100 over frozen ViT-B/16-in21k features, 100 classes arriving ten at a
time, evaluated **class-incrementally** — no task id at test time, one flat
100-way decision. Nothing tuned.

Build the feature cache and reproduce it yourself:

```bash
pip install "argo-community[features]"
python examples/prepare_features.py --out cifar100.npz
python examples/cifar100.py --features cifar100.npz --joint
```

| `protos` | class-IL accuracy | resident | per class |
|---|---|---|---|
| 1 | 0.8256 | 0.31 MB | 3.0 KB |
| 2 *(default)* | 0.8239 | 0.61 MB | 6.0 KB |
| 8 | **0.8385** | 2.46 MB | 24.0 KB |

Total learning time for the ten-task stream: **4.7 seconds** on CPU.

Two findings worth your attention, one of which is unflattering.

**One and two prototypes are indistinguishable.** 0.8256 against 0.8239 is
inside the noise on a 10,000-sample test set. The default of 2 buys nothing here
over 1 at twice the memory, and 8 buys a real +1.3 points at eight times the
memory. If your groups are compact, use 1; if you can afford the memory, use 8.
The default is a compromise, not a recommendation derived from this benchmark.

**The measured forgetting is 0.0481, not zero — and it is not forgetting.**
Per-task accuracy really does fall as the stream runs: task 0 starts at 0.9600
and ends at 0.8480. But the stored prototypes are bit-identical throughout
(`test_earlier_tasks_are_bit_identical_after_later_ones` asserts exactly this),
so nothing was overwritten. What changed is the question. Task 0 was scored
against 10 classes at step 0 and against 100 classes at step 9, and a 100-way
decision is harder than a 10-way one.

The joint ceiling settles it. A learner shown all hundred classes simultaneously
— no stream, no incremental anything — scores **0.8241**. The streamed learner
scores **0.8239**. If the stream were damaging knowledge, that gap would be
large; it is 0.0002.

So read the two numbers as answering different questions. `forgetting` tells you
how much a task's *measured score* decayed, which is the right operational
number and includes the label space getting harder. The joint comparison tells
you how much of that decay the *stream* caused, which here is essentially none.
Both are reported because they disagree, and the disagreement is the informative
part.

## Cost

Measured on CPU at batch 1 — the serving case — with 768-d features and the
default two prototypes per group. Reproduce with `python examples/benchmark.py`:

| groups | query | resident | per group |
|---|---|---|---|
| 100 | 0.28 ms | 0.61 MB | 6.0 KB |
| 1,000 | 0.64 ms | 6.14 MB | 6.0 KB |
| 10,000 | 5.31 ms | 61.4 MB | 6.0 KB |

One machine, one run — expect jitter of a few tenths of a millisecond on the
small rows. Memory is exactly `n_groups × protos × in_dim × 4` bytes and nothing
else: it does not depend on how many samples you learned from, which
`test_memory_grows_only_with_groups_not_with_samples` asserts by learning the
same group from 20 samples and from 2,000 and comparing footprints.

Two honest notes on scaling, both visible in that table.

**Query time grows with group count.** Routing is an exact sweep over every
prototype, so 10,000 groups costs 5.3 ms rather than the sub-millisecond of the
smaller banks. That is fine for most serving and it is not sub-linear — if you
need tens of thousands of groups at low latency, put an approximate index in
front of the bank.

**`learn` gets slower as the bank grows.** Each call scores its incoming batch
for novelty before committing, which sweeps the whole bank. The prototype fit
itself does not care how many groups exist; the pre-check does. Building the
10,000-group bank above takes minutes for this reason, not seconds.

## Reproducing everything here

```bash
git clone https://github.com/x86GOKUL/Argo-Community-Edition
cd argo-community
pip install -e ".[dev]"

pytest -q                          # the full suite, seconds, CPU, no downloads
python examples/quickstart.py      # the shortest useful program
python examples/benchmark.py       # the cost table above
argo-community demo                # a synthetic stream, end to end
```

No datasets, no downloads, no GPU for any of that. The CIFAR-100 table needs the
feature cache from `examples/prepare_features.py`, which is the only thing here
that downloads anything.

If a clean clone does not pass, that is a bug worth an issue on its own.

The test suite is where the claims live. A few worth reading before you trust
anything else:

- `test_earlier_tasks_are_bit_identical_after_later_ones` — the sealing
  guarantee at the level of the stored weights, not at the level of an accuracy
  number that happened to stay high. This is the test that makes the reading of
  the 0.048 above legitimate.
- `test_forgetting_is_detected_when_it_really_happens` — drives a hand-built
  stream that decays 0.90 → 0.40 and checks the metric reports exactly 0.50.
  Metrics code is unusually easy to get wrong and hard to notice: an
  implementation that always returns zero is indistinguishable from a correct
  one on a learner that never forgets. So the formulas are checked against
  arithmetic done on paper, not against the learner's own output.
- `test_posterior_is_optimistic_out_of_scope` — pins the documented weakness
  rather than hiding it.
- `test_a_corrupt_bundle_is_refused` — truncated saves fail at `load`, not at
  the first wrong prediction three weeks later.

## Scope

This package does one thing: prototype-based continual learning over feature
vectors, with the novelty, stream metrics and persistence needed to run it
seriously. Everything documented here works, is tested, and has no usage
restriction beyond the Apache-2.0 licence.

What it is not is a general continual-learning framework. There is a large
literature of heavier methods — regularisation-based approaches, replay buffers,
dynamically expanding architectures, gradient-projection schemes — and none of
them are here. They carry considerably more machinery than a small library
should, and for the case this covers well they are not needed. If a prototype
learner is the wrong shape for your problem, the "What it does not do" section
above should tell you that before you have invested a day in it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports with a failing test are the
most useful thing you can send, and a repro almost never needs your real data —
`torch.randn` is fine, please do not attach anything sensitive.

## License

Apache-2.0. See [LICENSE](LICENSE).
