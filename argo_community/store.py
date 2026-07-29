"""Saving and loading a learner.

One file, one `torch.save` payload, one SHA-256 over the serialised state. The
checksum is not ceremony: a truncated or half-written bundle should fail at
`load` with a clear message, not at the first wrong prediction three weeks
later.

Format version is recorded and checked. A bundle from a newer format is refused
rather than opened optimistically.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any

import torch

from .errors import ArtifactError
from .version import ARTIFACT_FORMAT, __version__

__all__ = ["save_learner", "load_learner", "inspect_bundle"]

_MAGIC = "argo-community"


def save_learner(learner: Any, path: str | os.PathLike[str]) -> Path:
    """Write `learner` to `path`. Returns the path written."""
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    torch.save(learner._state(), buf)
    payload = buf.getvalue()

    bundle = {
        "magic": _MAGIC,
        "format": ARTIFACT_FORMAT,
        "written_by": __version__,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "payload": payload,
    }
    # Write to a sibling temp file and replace, so an interrupted save cannot
    # leave a valid-looking bundle where a good one used to be.
    tmp = p.with_suffix(p.suffix + ".partial")
    torch.save(bundle, tmp)
    os.replace(tmp, p)
    return p


def _read_bundle(path: str | os.PathLike[str]) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ArtifactError(f"no such bundle: {p}")
    try:
        bundle = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:
        raise ArtifactError(
            f"{p} is not readable as an argo-community bundle: {e}") from e

    if not isinstance(bundle, dict) or bundle.get("magic") != _MAGIC:
        raise ArtifactError(
            f"{p} is not an argo-community bundle (missing magic {_MAGIC!r})")
    fmt = int(bundle.get("format", -1))
    if fmt > ARTIFACT_FORMAT:
        raise ArtifactError(
            f"{p} is format {fmt}, but this argo-community ({__version__}) reads up to "
            f"format {ARTIFACT_FORMAT}. Upgrade rather than guess at the layout.")
    return bundle


def load_learner(path: str | os.PathLike[str]) -> Any:
    """Read a learner back, verifying its checksum first."""
    from .learner import ContinualLearner

    bundle = _read_bundle(path)
    payload = bundle["payload"]
    actual = hashlib.sha256(payload).hexdigest()
    if actual != bundle.get("sha256"):
        raise ArtifactError(
            f"{path} failed its checksum: expected {bundle.get('sha256')}, got "
            f"{actual}. The file is truncated or corrupt; do not serve it.")
    return ContinualLearner._from_state(
        torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False))


def inspect_bundle(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a bundle's header without loading the learner itself."""
    bundle = _read_bundle(path)
    return {
        "path": str(path),
        "format": bundle["format"],
        "written_by": bundle["written_by"],
        "sha256": bundle["sha256"],
        "payload_bytes": len(bundle["payload"]),
    }
