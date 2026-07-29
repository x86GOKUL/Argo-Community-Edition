"""The shortest useful thing you can do with argo-community.

Run it::

    python examples/quickstart.py

Everything here is synthetic so it runs anywhere in a couple of seconds. Swap
`fake_features` for whatever your encoder produces and the rest is unchanged --
the learner never knew the difference.
"""
from __future__ import annotations

import torch

from argo_community import ContinualLearner, LearnerConfig, StreamEvaluator

DIM = 768


def fake_features(n: int, centre: torch.Tensor, spread: float = 0.3) -> torch.Tensor:
    """Stand-in for a real encoder. Yours produces (n, DIM); so does this.

    `spread` is scaled by 1/sqrt(DIM) so it means the same thing at any width:
    the perturbation's *norm* stays comparable to the centre's. Adding
    independent noise of fixed per-dimension size to a unit vector drowns it at
    768 dimensions, which is a good thing to know about high-dimensional
    features generally.
    """
    pts = centre + (spread / DIM ** 0.5) * torch.randn(n, DIM)
    return pts / pts.norm(dim=1, keepdim=True)


def main() -> None:
    torch.manual_seed(0)
    centres = {name: torch.nn.functional.normalize(torch.randn(DIM), dim=0)
               for name in ("forklift", "pallet", "crate", "drum")}

    cl = ContinualLearner(LearnerConfig(in_dim=DIM))
    ev = StreamEvaluator()

    # A stream of two tasks, learned weeks apart. Task 2 never sees task 1's data.
    tasks = [("monday", ["forklift", "pallet"]), ("a month later", ["crate", "drum"])]

    for step, (when, names) in enumerate(tasks):
        train_x = torch.cat([fake_features(60, centres[n]) for n in names])
        train_y = [n for n in names for _ in range(60)]
        test_x = torch.cat([fake_features(20, centres[n]) for n in names])
        test_y = [n for n in names for _ in range(20)]

        ev.add_task(f"task{step}", test_x, test_y)
        result = cl.learn(train_x, train_y)
        ev.record(cl)

        print(f"{when:>14}: learned {result.new_groups} "
              f"in {result.elapsed_s * 1000:.1f} ms")

    # Answering needs no task id -- just a feature vector.
    query = fake_features(1, centres["forklift"])
    print("\npredict     ", cl.predict_one(query, top_k=2))

    # And the question `predict` cannot answer: is this anything I know at all?
    unknown = torch.nn.functional.normalize(torch.randn(1, DIM), dim=1)
    print(f"novelty      known={float(cl.novelty(query)[0]):.3f}  "
          f"unknown={float(cl.novelty(unknown)[0]):.3f}")

    print("\n" + ev.results().table())

    stats = cl.stats()
    print(f"\n{stats['n_groups']} groups in "
          f"{stats['resident_bytes'] / 1024:.1f} KB "
          f"({stats['bytes_per_group'] / 1024:.1f} KB each)")


if __name__ == "__main__":
    main()
