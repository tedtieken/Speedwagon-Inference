"""Lane Runner — one per Receiver in v0 (hld §6).

IPC-shaped: request-scoped views in, no shared mutable state besides the passed
``out`` buffer. Could move behind a real IPC boundary (reo-p Migration Stage B)
without an interface change. The Runner delegates to its ``ExpertBackend`` and
owns nothing the backend does not.
"""

from __future__ import annotations


class LaneRunner:
    def __init__(self, name: str, backend):
        self.name = name
        self.backend = backend

    def load(self) -> None:
        self.backend.load()

    def ready(self) -> bool:
        return self.backend.ready()

    def owns(self, layer_idx: int, expert_id: int) -> bool:
        """Whether this lane holds (layer_idx, expert_id) (per describe())."""
        return (layer_idx, expert_id) in set(self.backend.describe().loaded_experts)

    def compute_into(self, activation, token_idx, expert_id, weight, layer_idx: int, out) -> None:
        """Delegate to the backend, which accumulates into ``out`` in place
        (expert_backend §2 output-buffer ownership)."""
        self.backend.compute(activation, token_idx, expert_id, weight, layer_idx, out)

    def compute_into_profiled(self, activation, token_idx, expert_id, weight,
                              layer_idx: int, out):
        """Run the optional additive backend profiler, preserving legacy behavior.

        Backends without a profiled entry point execute their normal compute and return
        ``None``.  The method is used only for an explicitly selected trace request.
        """
        profiled = getattr(self.backend, "compute_profiled", None)
        if profiled is None:
            self.compute_into(activation, token_idx, expert_id, weight, layer_idx, out)
            return None
        return profiled(activation, token_idx, expert_id, weight, layer_idx, out)

    def shutdown(self) -> None:
        self.backend.shutdown()
