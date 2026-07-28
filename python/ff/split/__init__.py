"""Topology-free canonical GGUF split and manifest verification.

``split`` consumes one complete source model and emits one deterministic dense
head plus a complete routed-expert bank under a fixed canonical root. Deployment
configuration is deliberately not an input. ``verify_manifest`` dispatches by the
explicit manifest contract/version and retains labelled v1/v2 legacy reading.
"""

from __future__ import annotations

from .errors import FFSplitError
from .run import SplitResult, VerifyResult, split, verify_manifest

__version__ = "0.1.0"

__all__ = [
    "split",
    "verify_manifest",
    "FFSplitError",
    "SplitResult",
    "VerifyResult",
    "__version__",
]
