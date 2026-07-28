"""`ggml_vulkan` — the head-own ggml quantized Expert Backend on a Vulkan device
(todo-2-6 leg c; kind per OQ-6 default).

THIN by design (D-b5, the ggml_cuda pattern): shares the ``ggml_cpu`` ctypes module
internals verbatim — the deltas are the explicit fail-closed KIND (lesson-38) and the
ggml registry device string ``Vulkan{device_id}`` from the lane's ``device_id``
(D-121 (device_id un-reserved lift) passthrough). Everything device-side (registry
lookup, op probe D-b2, plain buffers D-b4, whole-set-or-fail D-b3) lives in libffkggml
via D-b1's ONE code path — this class is the leg-(c) proof that a new device family is
"a build flag + a device string".

DEVICE-INDEX CAVEAT (probed on the-reference-workstation, leg c): with both ICDs present the ggml Vulkan
registry enumerates the discrete 3090 as Vulkan0 and the 8060S iGPU as Vulkan1 — the
lane's device_id is the REGISTRY index, not a marketing name; operators pick it from
`ff-dev-probe registry` output. Import safety: no Vulkan touch before load() (the
D-122 (startup BACKENDS-registry dispatch) pattern).
"""

from __future__ import annotations

from ..ggml_cpu import GgmlCpuBackend


class GgmlVulkanBackend(GgmlCpuBackend):
    KIND = "ggml_vulkan"

    def _device(self) -> str:
        device_id = self.config.resource_hints.get("device_id")
        return f"Vulkan{int(device_id) if device_id is not None else 0}"
