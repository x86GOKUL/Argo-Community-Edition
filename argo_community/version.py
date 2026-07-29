"""Version and artifact format identifiers."""
from __future__ import annotations

__all__ = ["__version__", "ARTIFACT_FORMAT"]

#: Package version.
__version__ = "0.1.0"

#: On-disk bundle format. Bumped whenever a saved file stops being readable by
#: the loader in this package; `load` refuses a bundle it does not understand
#: rather than guessing at the layout.
ARTIFACT_FORMAT = 1
