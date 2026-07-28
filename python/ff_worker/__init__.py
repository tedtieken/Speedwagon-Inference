"""ff_worker — the REOP Receiver / worker process (T7).

Public surface: the wire codec (usable by the mock Dispatcher client), the
validation matrix, the Receiver + config, the Lane Runner, the describe body
builder, and the swarm-startup entry point.
"""

from __future__ import annotations

from .describe import build_describe_body
from .lanes import LaneRunner
from .receiver import Receiver, ReceiverConfig
from .validation import (
    ComputeRequest,
    ReceiverContext,
    ReopReject,
    error_payload,
    validate_compute_request,
    validate_describe_request,
    validate_preload,
)
from .wire import (
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_FROM_NAME,
    DTYPE_NAME,
    ELEMENT_SIZE,
    FLAG_ERROR,
    HEADER_SIZE,
    MAGIC,
    REOP_VERSION,
    TORCH_DTYPE,
    VERB_DESCRIBE,
    VERB_EXPERT_COMPUTE,
    VERB_PRELOAD,
    Header,
    pack_header,
    response_header,
    unpack_header,
)

__all__ = [
    "Header", "pack_header", "unpack_header", "response_header",
    "MAGIC", "REOP_VERSION", "HEADER_SIZE", "FLAG_ERROR",
    "VERB_DESCRIBE", "VERB_EXPERT_COMPUTE", "VERB_PRELOAD",
    "DTYPE_BF16", "DTYPE_FP16", "DTYPE_FP32", "DTYPE_NAME", "DTYPE_FROM_NAME",
    "TORCH_DTYPE", "ELEMENT_SIZE",
    "ReopReject", "ReceiverContext", "ComputeRequest",
    "validate_compute_request", "validate_describe_request", "validate_preload",
    "error_payload",
    "LaneRunner", "Receiver", "ReceiverConfig", "build_describe_body",
]
