"""Build the CIFAR-100 feature cache that `cifar100.py` reads.

This exists so the benchmark number in the README is reproducible by someone who
has never seen our machine. It downloads CIFAR-100 and a frozen ViT-B/16
pre-trained on ImageNet-21k, encodes every image once, and writes an `.npz` with
`Ftr, ytr, Fte, yte`.

::

    pip install "argo-community[features]"
    python examples/prepare_features.py --out cifar100_vitb16in21k.npz
    python examples/cifar100.py --features cifar100_vitb16in21k.npz --joint

Expect a download of roughly 500 MB (dataset plus weights) the first time, and
somewhere between a few minutes on a GPU and around an hour on a laptop CPU. The
cache is about 180 MB and you only build it once.

Nothing in `argo_community` imports timm or torchvision. This script is the only
thing that needs them, which is why they are an optional extra rather than a
dependency -- the learner takes feature vectors and does not care where they
came from.
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

MODEL = "vit_base_patch16_224.augreg_in21k"


def _require(module: str, extra: str = "features"):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"this script needs {module}: "
                 f'pip install "argo-community[{extra}]"')


@torch.no_grad()
def encode_split(net, loader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    feats, labels = [], []
    total = len(loader)
    t0 = time.perf_counter()
    for i, (images, targets) in enumerate(loader, 1):
        out = net(images.to(device, non_blocking=True))
        feats.append(out.float().cpu())
        labels.append(targets)
        if i % 20 == 0 or i == total:
            done = time.perf_counter() - t0
            print(f"\r  batch {i}/{total}  {done:5.1f}s", end="", flush=True)
    print()
    return torch.cat(feats), torch.cat(labels)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="cifar100_vitb16in21k.npz")
    p.add_argument("--data", default="./data", help="where to download CIFAR-100")
    p.add_argument("--model", default=MODEL, help="any timm model with num_classes=0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    _require("timm")
    _require("numpy")
    _require("torchvision")

    import numpy as np
    import timm
    from torch.utils.data import DataLoader
    from torchvision.datasets import CIFAR100

    print(f"model   {args.model}")
    print(f"device  {args.device}")

    # num_classes=0 gives the pooled feature vector rather than logits.
    net = timm.create_model(args.model, pretrained=True, num_classes=0)
    net.eval().to(args.device)
    for param in net.parameters():
        param.requires_grad_(False)

    # The transform that ships with the checkpoint -- resize, crop and
    # normalisation must match what the backbone was trained with, or the
    # features are quietly wrong.
    cfg = timm.data.resolve_model_data_config(net)
    transform = timm.data.create_transform(**cfg, is_training=False)
    print(f"dim     {net.num_features}")

    splits = {}
    for name, train in (("tr", True), ("te", False)):
        ds = CIFAR100(root=args.data, train=train, download=True,
                      transform=transform)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        print(f"encoding {'train' if train else 'test'} ({len(ds)} images)")
        splits[f"F{name}"], splits[f"y{name}"] = encode_split(
            net, loader, args.device)

    np.savez(args.out, **{k: v.numpy() for k, v in splits.items()})
    size_mb = sum(v.numel() * 4 for v in splits.values()) / 1e6
    print(f"\nwrote {args.out}  ({size_mb:.0f} MB)")
    print(f"  Ftr {tuple(splits['Ftr'].shape)}   Fte {tuple(splits['Fte'].shape)}")
    print(f"\nnow run:\n  python examples/cifar100.py --features {args.out} --joint")


if __name__ == "__main__":
    main()
