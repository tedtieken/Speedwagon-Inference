"""`ggml_cuda` — the head-own ggml quantized Expert Backend on a CUDA device (todo-2-6 leg b).

THIN by design (D-b5): shares the ``ggml_cpu`` ctypes module internals verbatim —
the only deltas are the backend KIND (an explicit fail-closed enum entry across the five
lesson-38 consumers, never a free-form device field) and the ggml registry device string
derived from the lane's ``device_id`` (the D-121 (device_id un-reserved lift) passthrough): ``CUDA{device_id}``.

What changes underneath (all inside libffkggml, D-b1): the expert weights are assembled
into the CUDA device's buffer type (VRAM-resident, one H2D crossing at load — D-b3
whole-set-or-fail), the mirror graph runs on the CUDA backend (ggml's own MMQ/MMVQ/dequant
kernel selection on quantized data — repack is N/A-by-construction on device lanes, D-b4,
declared), and the mirror's op set is PROBED on the device at load (D-b2 — a missing
kernel is a structural load error naming the op, never a silent CPU fallback).

The wire contract is UNCHANGED: fp32 SoA in, fp32 out, host-resident buffers — the
facade's tensor_set/tensor_get do the H2D/D2H crossing (~16.5 KB/request, the same staging
story as pytorch_cuda). Import safety: constructing this class never touches CUDA; the
dlopen + device init are deferred to load() (the D-122 (startup BACKENDS-registry dispatch) pattern).
"""

from __future__ import annotations

import os

from ..ggml_cpu import GgmlCpuBackend


class GgmlCudaBackend(GgmlCpuBackend):
    KIND = "ggml_cuda"
    # todo-2-23 (D-169 (cache MODE via env)): the hot-expert VRAM cache MODE is opt-in ONLY on this device lane
    # (FF_KCACHE_LAYER_BYTES). Absent the knob, this is the exact todo-2-6 whole-set path (AC-9).
    _CACHE_ALLOWED = True

    def _device(self) -> str:
        # qwen397b-campaign (D-255 (kcache device override)): an EXPLICIT operator override
        # of the ggml registry device for this lane — FF_KCACHE_DEVICE=CPU runs the
        # kcache+tier machinery (the ONLY partial-residency surface, D-237 (the intentional tier model)) on the host
        # when no CUDA device exists/should be used (the capacity-tier cpu arms). The C
        # ABI has been device-parametrized since D-b5 (NULL/"CPU" valid; an unknown name
        # fails loudly with the registered-device list). This is NOT the D-169 (cache MODE of ggml_cuda) "secret
        # CPU cache": it is a set-by-the-operator env, witnessed on stderr by the
        # existing "cache ON ... device=..." line and validated by the C++ resolver.
        override = os.environ.get("FF_KCACHE_DEVICE")
        if override:
            import sys
            print(f"{self.KIND}: FF_KCACHE_DEVICE override -> device={override!r} "
                  f"(D-255 (FF_KCACHE_DEVICE override))", file=sys.stderr, flush=True)
            return override
        # ggml registry naming: "CUDA0", "CUDA1", ... device_id defaults to 0 when the
        # lane omits it (swarm validate accepts device_id only on GPU-kind lanes, D-121 (device_id un-reserved lift)).
        device_id = self.config.resource_hints.get("device_id")
        return f"CUDA{int(device_id) if device_id is not None else 0}"
