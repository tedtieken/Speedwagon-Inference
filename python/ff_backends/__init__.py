"""ff_backends — Expert Backend classes the Lane Runner instantiates.

Public surface: the abstract contract + dataclasses + error types (base) and the
v0 ``pytorch_cpu`` backend. ``read_shard``/``read_shard_metadata`` live in
shard_io — D-022 (read_shard shard_io). Nothing here imports ``ff_worker`` (Backend stays
Receiver-agnostic, expert_backend §1).
"""

from __future__ import annotations

from .base import (
    BackendComputeError,
    BackendConfig,
    BackendDescription,
    BackendError,
    BackendLoadError,
    BackendTimeoutError,
    ExpertBackend,
    ModelMetadata,
    TORCH_DTYPE_FROM_NAME,
    resolve_activation,
)
from .ggml_cpu import GgmlCpuBackend
from .ggml_cuda import GgmlCudaBackend
from .ggml_vulkan import GgmlVulkanBackend
from .pytorch_cpu import PytorchCpuBackend
from .pytorch_cuda import PytorchCudaBackend
from .shard_io import (
    ShardMeta,
    read_shard,
    read_shard_metadata,
    validate_cross_shard,
    validate_shard_against_model,
)

# Backend registry (T21 profile_worker precedent, now first-class for the T20 GPU
# lift — D-122 (startup BACKENDS-registry dispatch)). Importing pytorch_cuda imports torch only; it touches no CUDA API
# until load(), so this is safe to register on a CPU-only box. ggml_cpu (todo-2-15) is
# import-safe the same way: its ctypes.CDLL of libffkggml is deferred to load(), so a box
# without the facade .so built still imports ff_backends and resolves the registry. This
# entry CLOSES the D-122 (startup BACKENDS-registry dispatch) gap — the measured ~8–11 tok/s ff::kggml kernel is now reachable
# through the packaged ff-worker (retiring T23's "the Python ff-worker cannot host it").
BACKENDS = {
    "pytorch_cpu": PytorchCpuBackend,
    "pytorch_cuda": PytorchCudaBackend,
    "ggml_cpu": GgmlCpuBackend,   # D-146 (ggml_cpu registration closure)
    # todo-2-6 (D-b5): the CUDA device sibling — shares the ggml_cpu ctypes internals,
    # import-safe the same way (no CUDA touch before load(), the D-122 (startup BACKENDS-registry dispatch) pattern).
    "ggml_cuda": GgmlCudaBackend,
    # todo-2-6 leg (c): the Vulkan sibling (OQ-6 default kind) — same thin pattern.
    "ggml_vulkan": GgmlVulkanBackend,
}

__all__ = [
    "ExpertBackend",
    "GgmlCpuBackend",
    "GgmlCudaBackend",
    "GgmlVulkanBackend",
    "PytorchCpuBackend",
    "PytorchCudaBackend",
    "BackendConfig",
    "BackendDescription",
    "ModelMetadata",
    "BackendError",
    "BackendLoadError",
    "BackendComputeError",
    "BackendTimeoutError",
    "resolve_activation",
    "TORCH_DTYPE_FROM_NAME",
    "read_shard",
    "read_shard_metadata",
    "validate_shard_against_model",
    "validate_cross_shard",
    "ShardMeta",
    "BACKENDS",
]
