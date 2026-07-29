"""argo-community on real CIFAR-100 features, class-incrementally.

This is the honest benchmark: 100 real classes arriving ten at a time, over
frozen ViT-B/16-in21k features, evaluated **class-incrementally** -- at test
time the learner is given no task id and must choose among every class it has
ever seen.

You need a feature cache with `Ftr, ytr, Fte, yte`. Produce one however you
like; any frozen backbone will do. Then::

    python examples/cifar100.py --features path/to/cifar100_vitb16in21k.npz

Nothing here is tuned. The point is to show what a prototype learner actually
gets on real data, next to the joint ceiling, so the gap is visible rather than
implied.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from argo_community import ContinualLearner, LearnerConfig, StreamEvaluator


def load(path: str):
    d = np.load(path)
    return (torch.from_numpy(d["Ftr"]).float(), torch.from_numpy(d["ytr"]).long(),
            torch.from_numpy(d["Fte"]).float(), torch.from_numpy(d["yte"]).long())


def run(path: str, *, tasks: int, protos: int, seed: int) -> dict:
    ftr, ytr, fte, yte = load(path)
    n_classes = int(ytr.max()) + 1
    per_task = n_classes // tasks

    # A fixed class order, shuffled so the split is not alphabetical.
    order = torch.randperm(n_classes, generator=torch.Generator().manual_seed(seed))

    cfg = LearnerConfig(in_dim=ftr.shape[1], protos=protos,
                        group_capacity=n_classes + 1)
    cl = ContinualLearner(cfg)
    ev = StreamEvaluator()

    splits = []
    for t in range(tasks):
        classes = order[t * per_task:(t + 1) * per_task]
        mask_tr = torch.isin(ytr, classes)
        mask_te = torch.isin(yte, classes)
        splits.append((ftr[mask_tr], ytr[mask_tr].tolist(),
                       fte[mask_te], yte[mask_te].tolist()))
        ev.add_task(f"t{t}", splits[-1][2], splits[-1][3])

    t0 = time.perf_counter()
    for xtr, ttr, _, _ in splits:
        cl.learn(xtr, ttr)
        ev.record(cl)
    train_s = time.perf_counter() - t0

    results = ev.results()
    # Class-incremental accuracy over the whole test set at the end: every
    # class, no task id, one flat 100-way decision.
    class_il = cl.evaluate(fte, yte.tolist())["accuracy"]

    return {"results": results, "class_il": class_il, "train_s": train_s,
            "stats": cl.stats(), "learner": cl}


def joint_ceiling(path: str, protos: int) -> float:
    """The same learner shown every class at once -- the no-stream upper bound."""
    ftr, ytr, fte, yte = load(path)
    cl = ContinualLearner(LearnerConfig(in_dim=ftr.shape[1], protos=protos,
                                        group_capacity=int(ytr.max()) + 2))
    cl.learn(ftr, ytr.tolist())
    return cl.evaluate(fte, yte.tolist())["accuracy"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, help="npz with Ftr/ytr/Fte/yte")
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--protos", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--joint", action="store_true", help="also compute the ceiling")
    args = p.parse_args()

    r = run(args.features, tasks=args.tasks, protos=args.protos, seed=args.seed)
    print(f"argo-community -- {args.tasks} tasks, "
          f"protos={args.protos}, seed={args.seed}\n")
    print(r["results"].table())
    print(f"\n{'class-IL accuracy':<24}{r['class_il']:.4f}   "
          f"(all classes, no task id)")
    print(f"{'total learning time':<24}{r['train_s']:.2f} s")
    print(f"{'resident':<24}{r['stats']['resident_bytes'] / 1e6:.2f} MB "
          f"({r['stats']['bytes_per_group']} B/class)")

    if args.joint:
        c = joint_ceiling(args.features, args.protos)
        print(f"{'joint ceiling':<24}{c:.4f}   "
              f"(same learner, all classes at once)")
        print(f"{'cost of the stream':<24}{c - r['class_il']:+.4f}")


if __name__ == "__main__":
    main()
