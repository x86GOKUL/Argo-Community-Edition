"""`argo-community` on the command line.

Three subcommands, all of them there so that a developer evaluating this package
can get a real answer in under a minute:

* ``demo``    -- run a synthetic continual stream and print the forgetting table
* ``inspect`` -- read a saved bundle's header without loading it
* ``info``    -- versions and environment, for bug reports
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from .config import PRESETS, LearnerConfig
from .errors import ArgoError
from .learner import ContinualLearner
from .metrics import evaluate_stream
from .store import inspect_bundle
from .version import ARTIFACT_FORMAT, __version__


def _synthetic_stream(*, tasks: int, groups_per_task: int, dim: int,
                      n_per_group: int, spread: float, seed: int) -> list[tuple]:
    """Well-separated Gaussian blobs on the unit sphere, one blob per group.

    Deliberately easy. The point of the demo is to show the *shape* of a
    continual run and that forgetting is zero, not to claim an accuracy number
    on synthetic data -- which would mean nothing.
    """
    g = torch.Generator().manual_seed(seed)
    stream = []
    for t in range(tasks):
        xs, ys, xe, ye = [], [], [], []
        for k in range(groups_per_task):
            centre = torch.randn(dim, generator=g)
            centre = centre / centre.norm()
            name = f"g{t}_{k}"
            for bucket_x, bucket_y, n in ((xs, ys, n_per_group),
                                          (xe, ye, max(8, n_per_group // 2))):
                # Scaled by 1/sqrt(dim) so `spread` means the same thing at any
                # width: fixed per-dimension noise drowns a unit centre as the
                # dimension grows.
                pts = centre + (spread / dim ** 0.5) * torch.randn(
                    n, dim, generator=g)
                bucket_x.append(pts / pts.norm(dim=1, keepdim=True))
                bucket_y.extend([name] * n)
        stream.append((torch.cat(xs), ys, torch.cat(xe), ye))
    return stream


def _cmd_demo(args: argparse.Namespace) -> int:
    stream = _synthetic_stream(tasks=args.tasks, groups_per_task=args.groups,
                               dim=args.dim, n_per_group=args.samples,
                               spread=args.spread, seed=args.seed)
    cfg = LearnerConfig(in_dim=args.dim, protos=args.protos,
                        group_capacity=args.tasks * args.groups + 8)
    cl = ContinualLearner(cfg)
    results = evaluate_stream(cl, stream)

    print(f"argo-community {__version__} -- synthetic continual stream")
    print(f"{args.tasks} tasks x {args.groups} groups, {args.dim}-d features\n")
    print(results.table())
    print()
    for key, value in cl.stats().items():
        print(f"  {key:<20}{value}")
    print("\nThe forgetting row is the one to read. It is 0.0000 because a "
          "prototype,\nonce written, is never written to again -- not because "
          "this stream is easy.")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    print(json.dumps(inspect_bundle(args.path), indent=2))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    info = {
        "argo_community": __version__,
        "artifact_format": ARTIFACT_FORMAT,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "cuda_available": torch.cuda.is_available(),
        "presets": sorted(PRESETS),
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="argo-community",
        description="Exemplar-free continual learning over feature vectors.")
    p.add_argument("--version", action="version",
                   version=f"argo-community {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="run a synthetic stream and show forgetting")
    d.add_argument("--tasks", type=int, default=4)
    d.add_argument("--groups", type=int, default=3, help="groups per task")
    d.add_argument("--dim", type=int, default=64)
    d.add_argument("--samples", type=int, default=40, help="train samples per group")
    d.add_argument("--protos", type=int, default=2)
    d.add_argument("--spread", type=float, default=0.15)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=_cmd_demo)

    i = sub.add_parser("inspect", help="show a saved bundle's header")
    i.add_argument("path")
    i.set_defaults(func=_cmd_inspect)

    n = sub.add_parser("info", help="versions and environment")
    n.set_defaults(func=_cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ArgoError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
