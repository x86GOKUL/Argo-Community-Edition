"""Reproduce the numbers in the README.

Every figure in the README's "Cost" table comes out of this script. Run it and
check them::

    python examples/benchmark.py                # 100 and 1,000 groups
    python examples/benchmark.py --full         # adds 10,000 groups, slower

Query latency is measured at batch 1 on CPU, which is the serving case. Learning
time is dominated by the k-means fit and scales with samples, not with how many
groups already exist -- that is the property worth checking.
"""
from __future__ import annotations

import argparse
import time

import torch

from argo_community import ContinualLearner, LearnerConfig

DIM = 768
SAMPLES_PER_GROUP = 24


def run(n_groups: int, *, dim: int = DIM, repeats: int = 200) -> dict:
    torch.manual_seed(0)
    cl = ContinualLearner(LearnerConfig(in_dim=dim, group_capacity=n_groups + 1))

    centres = torch.randn(n_groups, dim)
    centres = centres / centres.norm(dim=1, keepdim=True)

    t0 = time.perf_counter()
    for i in range(n_groups):
        pts = centres[i] + 0.1 * torch.randn(SAMPLES_PER_GROUP, dim)
        cl.learn(pts, [f"g{i}"] * SAMPLES_PER_GROUP)
    learn_s = time.perf_counter() - t0

    query = torch.randn(1, dim)
    for _ in range(5):
        cl.predict(query)                      # warm the bank cache
    t0 = time.perf_counter()
    for _ in range(repeats):
        cl.predict(query)
    query_ms = (time.perf_counter() - t0) / repeats * 1000

    stats = cl.stats()
    return {
        "groups": n_groups,
        "query_ms": query_ms,
        "resident_mb": stats["resident_bytes"] / 1e6,
        "bytes_per_group": stats["bytes_per_group"],
        "learn_ms_per_group": learn_s / n_groups * 1000,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="include 10,000 groups")
    p.add_argument("--dim", type=int, default=DIM)
    args = p.parse_args()

    sizes = [100, 1_000] + ([10_000] if args.full else [])
    print(f"argo-community benchmark -- {args.dim}-d features, "
          f"protos=2, CPU, batch 1\n")
    print(f"{'groups':>8}{'query':>12}{'resident':>12}{'per group':>12}"
          f"{'learn/group':>14}")
    for n in sizes:
        r = run(n, dim=args.dim)
        print(f"{r['groups']:>8}{r['query_ms']:>10.2f} ms"
              f"{r['resident_mb']:>9.2f} MB"
              f"{r['bytes_per_group'] / 1024:>9.1f} KB"
              f"{r['learn_ms_per_group']:>11.1f} ms")


if __name__ == "__main__":
    main()
