# Contributing

Thanks for looking. This is a small package on purpose, so the bar for a change
is mostly "does it keep the guarantees, and is it measured?"

## Getting set up

```bash
git clone https://github.com/x86GOKUL/Argo-Community-Edition
cd argo-community
pip install -e ".[dev]"
pytest -q
```

The whole suite runs in a few seconds on CPU and needs no downloads, no
datasets, and no GPU. If it does not pass on a clean clone, that is a bug worth
an issue on its own.

## What a good change looks like

**A bug report beats a patch.** If something is wrong, a failing test that
demonstrates it is the most useful thing you can send — even without a fix.

**Every behavioural change needs a test.** Not a smoke test that calls the
function, a test that would fail if the behaviour were wrong. `tests/test_metrics.py`
is the model here: the load-bearing tests use hand-built score matrices with
arithmetic done on paper, because a looser test would pass just as happily on
metrics code that returns a plausible number for the wrong reason.

**Performance claims need a script.** If you say something got faster, put the
measurement in `examples/benchmark.py` so the next person can re-run it.

**Accuracy claims need `examples/cifar100.py`.** Synthetic blobs prove structure,
not quality. If a change is supposed to help accuracy, show it on real features.

**Guard the guarantees.** Two properties are the reason this package exists:

- a group's prototypes, once written, are never written to again (except under
  the explicit `on_revisit="update"` policy), and
- training samples are discarded once a group is fitted.

`test_learner.py::test_earlier_tasks_are_bit_identical_after_later_ones` pins
the first. A change that breaks either needs a very good argument, and probably
belongs behind a config flag that is off by default.

## Style

- `ruff check argo_community tests examples` must pass; CI runs it.
- Comments explain *why*, not *what*. If a line needs a comment to say what it
  does, rename something instead.
- Docstrings state the honest limits alongside the capability. Look at
  `LearnerConfig.novelty_thresh` for the tone — it tells you the default is not
  calibrated for your data, because that is the thing a reader most needs to
  know.

## Scope

Deliberately out of scope, so nobody spends a weekend on a PR that gets
declined:

- **Backbones and encoders.** This package takes feature vectors. Adding image
  or text loading would drag in heavy dependencies and blur what it is.
  `examples/prepare_features.py` is where backbone code is allowed to live, and
  it is an example rather than library code for exactly that reason.
- **Anything beyond torch as a hard dependency.** The wheel is `py3-none-any`
  and installs everywhere without a toolchain. That is worth protecting.
- **Trained readouts, shared-space methods, backbone adaptation.** These are
  real techniques and they are not what this edition is. It is a prototype
  learner, and its honesty about that is the point.

If you want to discuss something larger, open an issue before writing code.

## Reporting a bug

Include the output of:

```bash
argo-community info
```

plus the smallest snippet that reproduces the problem. Feature vectors can be
`torch.randn` — a repro almost never needs your real data, and please do not
attach any.
