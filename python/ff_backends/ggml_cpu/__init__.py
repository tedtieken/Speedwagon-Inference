"""`ggml_cpu` — the productized head-own ggml-Q4 Expert Backend (todo-2-15, shape a).

Hosts ``ff::kggml`` — the head's OWN quantized routed-expert-FFN kernel, the measured
~8–11 tok/s backend — IN-PROCESS behind the packaged Python ff-worker, through the thin
``extern "C"`` facade shared library ``libffkggml`` loaded via **ctypes** (stdlib; no
build-time codegen — D-143 (ggml_cpu deployment shape via ctypes)). This closes the D-122 (startup BACKENDS-registry dispatch) gap: before todo-2-15
the measured backend lived only in the ``ff-worker-cpp`` profiling harness and
``ff_backends.BACKENDS`` had no ``ggml_cpu`` entry ("the Python ff-worker cannot host it" —
now false).

Contract fit (expert_backend_v0_v4 §1/§2 — "possibly a C extension exposed through Python
ctypes" is the sketched-for path). The as-built ``ExpertBackend.compute`` signature is SoA
(base.py:100), a near-1:1 match to ``ff::kggml::compute_request``: no dense↔SoA translation
— ``compute()`` hands the receiver's already-deserialized buffer addresses straight to the
facade, which runs ggml in the same process (no new ZMQ hop). ``out`` is Receiver-owned:
the kernel writes ``n_tokens*hidden`` fp32 in place; the Backend allocates no per-call
buffers.

Dtype: ``ff::kggml`` operates on **fp32 activations** on the wire (kggml.h:128). A
``ggml_cpu`` lane MUST therefore declare ``activation_dtype: fp32``; ``load()`` asserts it
(fail-fast, D-145 (ggml_cpu fp32-lane assertion)). The shard loading mirrors the C++ worker's deployed default (buffer
= repack, D-103 (byte-exact finding) head reality) so the kernel/assembly/ordering are identical → the T23 A1
byte-identity precedent applies (G-BYTE).

Import safety: importing ``ff_backends`` (and constructing this class) never dlopens the
facade; the ``ctypes.CDLL`` is deferred to ``load()`` (mirrors pytorch_cuda's
torch-only-at-import pattern, D-122 (startup BACKENDS-registry dispatch)), so a box without ``libffkggml`` built still imports
``ff_backends`` and resolves the registry.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path

import torch

from ..base import (
    BackendComputeError,
    BackendConfig,
    BackendDescription,
    BackendLoadError,
    ExpertBackend,
)

_ERRBUF_LEN = 512


class _NativeComputeProfile(ctypes.Structure):
    _fields_ = [
        ("setup_start_ns", ctypes.c_int64),
        ("setup_end_ns", ctypes.c_int64),
        ("compute_start_ns", ctypes.c_int64),
        ("compute_end_ns", ctypes.c_int64),
        ("output_start_ns", ctypes.c_int64),
        ("output_end_ns", ctypes.c_int64),
    ]

# todo-2-4/2-20a/2-20b: ffkggml_activation_fn enum coding (0=silu 1=gelu 2=relu
# 3=swiglu_oai 4=relu_sqr, -1 null handle). Must match ffkggml_capi.cpp's Activation->int map.
_ACT_ENUM = {"silu": 0, "gelu": 1, "relu": 2, "swiglu_oai": 3, "relu_sqr": 4}
_ACT_NAME = {v: k for k, v in _ACT_ENUM.items()}
# The structurally-ungated activations (relu² today): imply ffn_layout=ungated (no gate
# plane in the loaded shards). The loader (kggml.cpp read_shard_specs) already validated the
# layout↔activation agreement + the exact 2-tensor inventory before the set was published, so
# deriving the loaded layout from the set's activation is a shard-derived fact
# (D-214 (ungated relu² enabler)).
_UNGATED_ACTS = {"relu_sqr"}

# todo-2-3a (D-201 (kggml host-residency ABI)): FF_KGGML_RESIDENCY mode names -> the FFKGGML_RESIDENCY_* facade codes. "legacy"
# (or unset) is the current behavior; "mlock-required" fails load() before bind when the lock can't
# be taken. Own namespace, disjoint from FF_KCACHE_* (the pinned/roster axis).
_RESIDENCY_ENUM = {"legacy": 0, "prefault": 1, "mlock-best-effort": 2, "mlock-required": 3}

# Module-level cache of the configured CDLL (prototypes set once per process). Guarded so a
# concurrent lane bring-up doesn't race the one-time dlopen+prototype install.
_LIB = None
_LIB_LOCK = threading.Lock()


def _resolve_lib_path() -> str:
    """Locate ``libffkggml.so`` (delegated build/locate policy — D-144 (libffkggml shared-lib + locate policy)).

    Order: ``FF_KGGML_LIB`` (explicit) → packaged alongside this module (a wheel would
    ship the .so here) → the dev flag-on build output → bare name (loader search /
    LD_LIBRARY_PATH). The .so finds its sibling ``libggml.so`` via ``$ORIGIN`` rpath.
    """
    env = os.environ.get("FF_KGGML_LIB")
    if env:
        return env
    here = Path(__file__).resolve().parent
    packaged = here / "libffkggml.so"
    if packaged.exists():
        return str(packaged)
    repo = Path(__file__).resolve().parents[3]
    dev = repo / "cpp" / "ff_llama.cpp" / "build-ff-on" / "bin" / "libffkggml.so"
    if dev.exists():
        return str(dev)
    return "libffkggml.so"


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Install the extern "C" prototypes. Pointer buffers are ``c_void_p`` so the hot path
    passes ``tensor.data_ptr()`` (a Python int) with no per-call cast object."""
    c_void, c_char = ctypes.c_void_p, ctypes.c_char_p
    c_int, c_i64 = ctypes.c_int, ctypes.c_int64

    # todo-2-6 (D-b5): the ADDITIVE `_dev` ABI tier (device-parametrized load/ctx +
    # ffkggml_device). An OLDER libffkggml without these symbols still hosts ggml_cpu
    # unchanged — the flag records the tier so GgmlCudaBackend.load() can fail fast with
    # a named error instead of an AttributeError mid-load (ABI fail-fast, lesson-34).
    lib.ff_has_dev_abi = True
    try:
        lib.ffkggml_load_dev.restype = c_void
        lib.ffkggml_load_dev.argtypes = [c_char, c_char, c_void, c_void, c_int, c_int,
                                         c_char, c_char, c_int]
        lib.ffkggml_ctx_new_dev.restype = c_void
        lib.ffkggml_ctx_new_dev.argtypes = [c_char, c_int]
        lib.ffkggml_device.restype = ctypes.c_char_p
        lib.ffkggml_device.argtypes = [c_void]
    except AttributeError:
        lib.ff_has_dev_abi = False

    lib.ffkggml_load.restype = c_void
    lib.ffkggml_load.argtypes = [c_char, c_char, c_void, c_void, c_int, c_int, c_char, c_int]
    lib.ffkggml_hidden.restype = c_int
    lib.ffkggml_hidden.argtypes = [c_void]
    lib.ffkggml_inter.restype = c_int
    lib.ffkggml_inter.argtypes = [c_void]
    lib.ffkggml_nbytes_resident.restype = c_i64
    lib.ffkggml_nbytes_resident.argtypes = [c_void]
    lib.ffkggml_repack_available.restype = c_int
    lib.ffkggml_repack_available.argtypes = [c_void]
    lib.ffkggml_activation_fn.restype = c_int      # todo-2-4: 0=silu 1=gelu 2=relu, -1 null
    lib.ffkggml_activation_fn.argtypes = [c_void]
    lib.ffkggml_loaded_pairs.restype = c_int
    lib.ffkggml_loaded_pairs.argtypes = [c_void, c_void, c_void, c_int]
    lib.ffkggml_ctx_new.restype = c_void
    lib.ffkggml_ctx_new.argtypes = [c_int]
    lib.ffkggml_ctx_free.restype = None
    lib.ffkggml_ctx_free.argtypes = [c_void]
    lib.ffkggml_compute.restype = c_int
    lib.ffkggml_compute.argtypes = [
        c_void, c_void, c_int,            # set, ctx, layer_idx
        c_void, c_int, c_int,             # activation, n_tokens, hidden
        c_void, c_void, c_void, c_int,    # token_idx, expert_id, weight, n_assignments
        c_void, c_char, c_int,            # out, errbuf, errlen
    ]
    lib.ff_has_compute_profile_abi = True
    try:
        lib.ffkggml_compute_profile_enable.restype = None
        lib.ffkggml_compute_profile_enable.argtypes = [c_int]
        lib.ffkggml_compute_profile_last.restype = c_int
        lib.ffkggml_compute_profile_last.argtypes = [ctypes.POINTER(_NativeComputeProfile)]
    except AttributeError:
        lib.ff_has_compute_profile_abi = False
    lib.ffkggml_free.restype = None
    lib.ffkggml_free.argtypes = [c_void]

    # todo-2-23 (D-173 (additive cache C ABI)): the ADDITIVE cache ABI tier (ffkggml_cache_*). An OLDER libffkggml
    # without these symbols still hosts the legacy path unchanged; the flag lets the cache
    # branch fail fast with a named error instead of an AttributeError mid-load (lesson-34).
    lib.ff_has_cache_abi = True
    try:
        lib.ffkggml_cache_new.restype = c_void
        lib.ffkggml_cache_new.argtypes = [c_char, c_char, c_void, c_void, c_int,      # root,quant,layers,experts,n
                                          c_char, c_int, c_i64,                        # device,num_threads,budget
                                          c_void, c_void, c_int, c_char, c_int]        # pw_layers,pw_experts,n_pw,errbuf,errlen
        lib.ffkggml_cache_compute.restype = c_int
        lib.ffkggml_cache_compute.argtypes = [c_void, c_int, c_void, c_int, c_int,     # cache,layer,act,n_tokens,hidden
                                              c_void, c_void, c_void, c_int,           # tok,eid,w,n_assign
                                              c_void, c_char, c_int]                   # out,errbuf,errlen
        lib.ffkggml_cache_stats_json.restype = c_int
        lib.ffkggml_cache_stats_json.argtypes = [c_void, c_char, c_int]
        lib.ffkggml_cache_free.restype = None
        lib.ffkggml_cache_free.argtypes = [c_void]
    except AttributeError:
        lib.ff_has_cache_abi = False

    # todo-2-28 (D-237 (tier model)) gap-fix-1 (G7): the tier-aware entry (ffkggml_cache_new_ex —
    # ram_budget_bytes + o_direct) is its OWN additive symbol tier with its OWN capability flag
    # (the D-197 (pinned static-residency mode) / D-173 (additive cache C ABI) pattern, one tier down). SEPARATE probe: a valid PRE-2-28 library keeps its
    # whole cache ABI usable (additive means additive); the tier knobs against such a lib fail fast
    # with a named error; default tier config falls back to the old ffkggml_cache_new.
    lib.ff_has_cache_new_ex = True
    try:
        lib.ffkggml_cache_new_ex.restype = c_void
        lib.ffkggml_cache_new_ex.argtypes = [c_char, c_char, c_void, c_void, c_int,   # root,quant,layers,experts,n
                                             c_char, c_int, c_i64,                     # device,num_threads,layer_budget
                                             c_i64, c_int,                             # ram_budget_bytes,o_direct
                                             c_void, c_void, c_int, c_char, c_int]      # pw_layers,pw_experts,n_pw,errbuf,errlen
    except AttributeError:
        lib.ff_has_cache_new_ex = False

    # todo-2-3 (D-197 (pinned static-residency mode)): the pinned/static-residency toggle is a
    # SEPARATE additive symbol with its OWN capability flag, so a libffkggml built with the D-173 (additive cache C ABI)
    # cache ABI but BEFORE this rider still hosts the LRU cache unchanged; a pinned request against
    # such a lib fails fast with a named error (the D-173 (additive cache C ABI) ff_has_cache_abi pattern, one tier down).
    lib.ff_has_pinned_abi = True
    try:
        lib.ffkggml_cache_set_pinned.restype = None
        lib.ffkggml_cache_set_pinned.argtypes = [c_void, c_int]
    except AttributeError:
        lib.ff_has_pinned_abi = False

    # todo-2-3a (D-201 (kggml host-residency ABI)): the residency ABI tier (ffkggml_set_residency + the witness/footprint
    # queries), a SEPARATE additive symbol tier with its OWN capability flag — the D-197 (pinned static-residency mode)/D-173 (additive cache C ABI)
    # pattern, one tier down. A libffkggml built before this rider still hosts every path unchanged;
    # a non-legacy residency request against such a lib fails fast with a named error (lesson-34).
    lib.ff_has_residency_abi = True
    try:
        lib.ffkggml_set_residency.restype = c_int
        lib.ffkggml_set_residency.argtypes = [c_int, c_int, c_char, c_int]
        lib.ffkggml_residency_json.restype = c_int
        lib.ffkggml_residency_json.argtypes = [c_void, c_char, c_int]
        lib.ffkggml_cache_residency_json.restype = c_int
        lib.ffkggml_cache_residency_json.argtypes = [c_void, c_char, c_int]
        lib.ffkggml_cache_cpu_nbytes_resident.restype = c_i64
        lib.ffkggml_cache_cpu_nbytes_resident.argtypes = [c_void]
    except AttributeError:
        lib.ff_has_residency_abi = False

    # todo-2-20f gap-fix-1 (G3): the DISPATCH-WITNESS ABI tier (mirror-vs-reuse compute path,
    # never silent). Its OWN capability flag — an older libffkggml without the symbol still hosts
    # every path unchanged; describe() then simply omits the witness (declared absent, not silent).
    lib.ff_has_dispatch_witness_abi = True
    try:
        lib.ffkggml_dispatch_witness_json.restype = c_int
        lib.ffkggml_dispatch_witness_json.argtypes = [c_char, c_int]
        lib.ffkggml_reset_dispatch_witness.restype = None
        lib.ffkggml_reset_dispatch_witness.argtypes = []
    except AttributeError:
        lib.ff_has_dispatch_witness_abi = False
    return lib


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is None:
            path = _resolve_lib_path()
            try:
                _LIB = _configure(ctypes.CDLL(path))
            except OSError as e:
                raise BackendLoadError(
                    f"failed to load libffkggml from {path!r}: {e}. Build the flag-on "
                    f"target (cmake --build cpp/ff_llama.cpp/build-ff-on --target ffkggml) "
                    f"or set FF_KGGML_LIB.") from e
    return _LIB


class GgmlCpuBackend(ExpertBackend):
    # todo-2-6 (D-b5): the backend KIND is a class attribute so device siblings
    # (ggml_cuda / ggml_vulkan) share this module's internals verbatim — the kinds stay
    # an EXPLICIT fail-closed enum across the five §7 consumers (lesson-38), never a
    # free-form device field. _DEVICE None = the legacy CPU path (byte-preserved).
    KIND = "ggml_cpu"
    # todo-2-23 (D-169 (cache MODE via env)): cache MODE is opt-in via FF_KCACHE_LAYER_BYTES and is valid ONLY on a
    # device lane (ggml_cuda). The CPU + Vulkan lanes leave this False so a cache request there
    # fails fast (a CPU/Vulkan "secret cache" is exactly the failure a mode must not allow).
    _CACHE_ALLOWED = False

    @staticmethod
    def _resolve_cache_config():
        """Read the env cache knobs. Returns (layer_bytes:int|None, roster:str|None, pinned:bool).

        Knobs (D-169 (cache MODE via env) + D-197 (pinned static-residency mode)):
          FF_KCACHE_LAYER_BYTES  positive int => cache ON (absent/empty => cache OFF, the exact
                                 legacy 2-6 path, AC-9).
          FF_KCACHE_ROSTER       optional roster FILE path (pre-warm; requires a budget).
          FF_KCACHE_PINNED       "1" => pinned/static-residency mode (roster frozen, no eviction);
                                 "0"/unset => LRU. Any other value — INCLUDING a set-but-empty
                                 "" — is a fail-fast config error (strict 0/1; only UNSET is
                                 treated as off, matching FF_KCACHE_LAYER_BYTES/FF_KGGML_REPACK).
        The ff-worker CLI flags (--kcache-layer-bytes/--kcache-roster/--kcache-pinned) feed these
        SAME env vars, so this stays the single resolution + validation point."""
        raw = os.environ.get("FF_KCACHE_LAYER_BYTES")
        roster = os.environ.get("FF_KCACHE_ROSTER") or None
        praw = os.environ.get("FF_KCACHE_PINNED")
        # gap-fix-1 F3: unset => off; "0" => off; "1" => on; anything else (incl. set-but-empty
        # "") is a strict fail-fast — the header advertises a 0/1 contract, so a bare/garbage
        # value must not silently resolve to unpinned.
        if praw is None or praw == "0":
            pinned = False
        elif praw == "1":
            pinned = True
        else:
            raise BackendLoadError(
                f"FF_KCACHE_PINNED must be '0' or '1' (or unset), got {praw!r}")
        if raw is None or raw == "":
            return None, roster, pinned
        try:
            n = int(raw)
        except ValueError:
            raise BackendLoadError(
                f"FF_KCACHE_LAYER_BYTES must be a positive integer, got {raw!r}")
        if n <= 0:
            raise BackendLoadError(
                f"FF_KCACHE_LAYER_BYTES must be > 0, got {n}")
        return n, roster, pinned

    @staticmethod
    def _resolve_tier_config():
        """Read the todo-2-28 storage-tier knobs. Returns (ram_budget:int|None, o_direct:bool).

        Knobs (D-237 (tier model); same strict-parse discipline as _resolve_cache_config — only UNSET is off):
          FF_KCACHE_RAM_BUDGET_BYTES  positive int => partial-residency RAM hot-set budget
                                      (absent/empty => None => full-resident, config 1, byte-identical
                                      to pre-2-28). A cold remainder is served from NVMe on demand.
          FF_KCACHE_O_DIRECT          '1' => open the NVMe-tier reader with O_DIRECT; '0'/unset => off.
                                      Any other value — INCLUDING set-but-empty "" — is a fail-fast
                                      config error (strict 0/1, matching FF_KCACHE_PINNED).
        The ff-worker CLI flags (--kcache-ram-budget-bytes/--kcache-o-direct) feed these SAME env
        vars, so this stays the single resolution + validation point (D-198 (kcache CLI config surface) pattern)."""
        oraw = os.environ.get("FF_KCACHE_O_DIRECT")
        if oraw is None or oraw == "0":
            o_direct = False
        elif oraw == "1":
            o_direct = True
        else:
            raise BackendLoadError(
                f"FF_KCACHE_O_DIRECT must be '0' or '1' (or unset), got {oraw!r}")
        raw = os.environ.get("FF_KCACHE_RAM_BUDGET_BYTES")
        if raw is None or raw == "":
            return None, o_direct
        # todo-2-31 (W2): 'auto' => the kRamBudgetAuto sentinel (-1). The C++ init() sizes the budget
        # to the full owned working set (holds the resident floor, no LRU thrash) and fails loud if it
        # exceeds host MemAvailable. A positive int stays a literal RAM budget (< full => capacity_limited).
        if raw == "auto":
            return -1, o_direct
        try:
            n = int(raw)
        except ValueError:
            raise BackendLoadError(
                f"FF_KCACHE_RAM_BUDGET_BYTES must be a positive integer or 'auto', got {raw!r}")
        if n <= 0:
            raise BackendLoadError(
                f"FF_KCACHE_RAM_BUDGET_BYTES must be > 0 (or 'auto'), got {n}")
        return n, o_direct

    @staticmethod
    def _resolve_residency_config():
        """Read the residency knobs. Returns (mode_code:int, mode_name:str, drop_after_load:bool).

        Knobs (D-201 (kggml host-residency ABI); own namespace, disjoint from FF_KCACHE_*):
          FF_KGGML_RESIDENCY        legacy (default/unset) | prefault | mlock-best-effort |
                                    mlock-required. Any other value is a fail-fast config error
                                    (strict; ONLY unset means off). gap-fix-1 A-F5: a set-but-EMPTY
                                    "" (or whitespace) is a fail-fast too — it must NOT silently
                                    resolve to legacy (the exact empty-string hole the rider closed
                                    in FF_KCACHE_PINNED; config-without-intent is not "off").
          FF_KGGML_DROP_AFTER_LOAD  '1' => posix_fadvise(DONTNEED) each clean shard range after read
                                    (advisory; the 2-23 cache overrides it off). '0'/unset => off.
                                    Any other value — INCLUDING set-but-empty "" — is a fail-fast
                                    error (strict 0/1).
        The ff-worker CLI flags (--kggml-residency/--kggml-drop-after-load) feed these SAME env vars,
        so this stays the single resolution + validation point (D-198 (kcache CLI config surface) pattern)."""
        raw = os.environ.get("FF_KGGML_RESIDENCY")
        # gap-fix-1 A-F5: unset => legacy; set-but-empty/whitespace/garbage => strict fail-fast
        # naming the enum (never the `(raw or "legacy").strip() or "legacy"` silent coerce).
        if raw is None:
            name = "legacy"
        else:
            name = raw.strip()
        if name not in _RESIDENCY_ENUM:
            raise BackendLoadError(
                f"FF_KGGML_RESIDENCY must be one of {sorted(_RESIDENCY_ENUM)} (or unset), got {raw!r}")
        draw = os.environ.get("FF_KGGML_DROP_AFTER_LOAD")
        if draw is None or draw == "0":
            drop = False
        elif draw == "1":
            drop = True
        else:
            raise BackendLoadError(
                f"FF_KGGML_DROP_AFTER_LOAD must be '0' or '1' (or unset), got {draw!r}")
        return _RESIDENCY_ENUM[name], name, drop

    def _apply_residency(self, lib):
        """Set the process-global residency policy from env BEFORE any load (both the whole-set and
        cache paths consult it). A non-legacy request against a lib without the residency ABI tier
        fails fast with a named error (lesson-34), never a silent AttributeError mid-load. Returns
        the resolved (mode_name, drop) for the witness."""
        mode_code, mode_name, drop = self._resolve_residency_config()
        has_abi = getattr(lib, "ff_has_residency_abi", False)
        if (mode_name != "legacy" or drop) and not has_abi:
            raise BackendLoadError(
                f"{self.KIND}: FF_KGGML_RESIDENCY={mode_name!r}/drop={drop} requested but libffkggml "
                f"at this path predates the residency ABI (todo-2-3a) — rebuild the facade "
                f"(target ffkggml) or point FF_KGGML_LIB at a current build")
        if has_abi:
            rc = lib.ffkggml_set_residency(mode_code, 1 if drop else 0, self._errbuf, _ERRBUF_LEN)
            if rc != 0:
                raise BackendLoadError(
                    f"ffkggml_set_residency failed: {self._errbuf.value.decode('utf-8', 'replace')}")
        return mode_name, drop

    def _read_residency_json(self, lib, handle, is_cache):
        """Read the residency witness JSON off a loaded set/cache handle (None if the ABI is absent
        or the query returns empty). Emitted on stderr + surfaced via describe BEFORE _ready."""
        if not getattr(lib, "ff_has_residency_abi", False) or handle is None:
            return None
        fn = lib.ffkggml_cache_residency_json if is_cache else lib.ffkggml_residency_json
        need = fn(handle, None, 0)
        if need <= 0:
            return None
        buf = ctypes.create_string_buffer(need + 1)
        fn(handle, buf, need + 1)
        return buf.value.decode("utf-8", "replace")

    def _parse_roster(self, path, owned_pairs):
        """Parse the roster v1 JSON (hottest-first), keep only pairs this lane owns, preserve
        order. Strict: fail-fast (before bind) on any malformed structure (mirrors the C++
        parse_roster_json contract). Returns (prewarm_layers, prewarm_experts) int lists."""
        import json
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            raise BackendLoadError(f"cache roster {path!r} unreadable/invalid JSON: {e}")
        # Strict, mirroring the C++ parse_roster_json exactly (gap-fix-1 F3 — divergent dual
        # validators are the lesson-57 class):
        #   * object root, only the keys {version, layers} (no extras),
        #   * version EXACTLY the int 1 — reject bool (True == 1 in Python), reject anything else,
        #   * layers an object.
        if not isinstance(doc, dict):
            raise BackendLoadError(f"cache roster {path!r}: root must be a JSON object")
        extra = set(doc.keys()) - {"version", "layers"}
        if extra:
            raise BackendLoadError(
                f"cache roster {path!r}: unexpected root key(s) {sorted(extra)} (only version, layers)")
        ver = doc.get("version")
        # exactly the int 1: reject bool (True == 1), reject float 1.0 (1.0 == 1), reject all else.
        if not isinstance(ver, int) or isinstance(ver, bool) or ver != 1:
            raise BackendLoadError(f"cache roster {path!r}: version must be exactly 1 (got {ver!r})")
        if not isinstance(doc.get("layers"), dict):
            raise BackendLoadError(f"cache roster {path!r}: 'layers' must be an object")
        owned = set(owned_pairs)
        pl, pe = [], []
        for lk, ids in doc["layers"].items():
            if not (isinstance(lk, str) and lk.isdigit() and (lk == "0" or lk[0] != "0")):
                raise BackendLoadError(f"cache roster {path!r}: non-canonical layer key {lk!r}")
            L = int(lk)
            if not isinstance(ids, list):
                raise BackendLoadError(f"cache roster {path!r}: layer {lk} value must be a list")
            seen = set()
            for e in ids:
                if isinstance(e, bool) or not isinstance(e, int) or e < 0:
                    raise BackendLoadError(f"cache roster {path!r}: bad expert id {e!r} in layer {lk}")
                if e in seen:
                    raise BackendLoadError(f"cache roster {path!r}: duplicate expert {e} in layer {lk}")
                seen.add(e)
                if (L, e) not in owned:
                    raise BackendLoadError(f"cache roster {path!r}: (layer {L}, expert {e}) not owned by this lane")
                pl.append(L)
                pe.append(e)
        return pl, pe

    @staticmethod
    def _owned_fingerprint(owned_pairs) -> str:
        """The heatmap staleness fingerprint — FNV-1a 64 over the sorted (layer,expert) list,
        BYTE-FOR-BYTE identical to the C++ owned_fp_of (roster_policy.cpp), so the dual parsers agree
        (gap-fix-1 F3 discipline). Each of layer/expert is a uint32 zero-extended to 8 mixed bytes."""
        h = 1469598103934665603
        mask = (1 << 64) - 1
        for (L, e) in sorted(owned_pairs):
            for val in (L & 0xFFFFFFFF, e & 0xFFFFFFFF):
                v = val
                for _ in range(8):
                    h ^= (v & 0xFF)
                    h = (h * 1099511628211) & mask
                    v >>= 8
        return "%016x" % h

    def _derive_prewarm_from_heatmap(self, path, owned_pairs):
        """Precedence #2 (D-239 (heatmap persistence)): when no CLI roster is given, derive a hottest-first prewarm from the
        disk heatmap's cumulative counts (the C++ policy owns the runtime warm-start + save; this is
        the initial-placement head-start). DEFENSIVE: a missing/directory/stale-or-foreign-key file
        => None (soft miss -> the C++ profiling burst governs cold start, the ruled A3 fallback); a
        clearly-MALFORMED file the operator pointed at => fail-fast (mirrors the C++ Malformed arm,
        F3). A false soft-miss only forgoes the head-start (the burst is correct), so the derivation
        stays purely additive + low-risk even if the dual key-computations ever drift. Returns
        (prewarm_layers, prewarm_experts) or None."""
        import json
        owned = list(owned_pairs)
        model_id = os.path.basename(self.config.expert_shard_root.rstrip("/"))
        quant = str(self.config.model_metadata.quant_scheme)
        nexp = (max(e for _, e in owned) + 1) if owned else 0
        fp = self._owned_fingerprint(owned)
        # G4 (review-1): honor a DIRECTORY-valued heatmap path — resolve it to the §4.2 default-named
        # file inside it (.ff_heatmap.<quant>.<fp[:12]>.json), byte-identical to the C++ set_path
        # default so the default-named disk heatmap actually WINS the precedence (previously a
        # directory returned None here, so a default-named heatmap could never seed placement — only
        # the C++ runtime warm-start saw it, and the initial VRAM prewarm silently forwent the file).
        if os.path.isdir(path):
            path = os.path.join(path, ".ff_heatmap.%s.%s.json" % (quant, fp[:12]))
        if not os.path.exists(path):
            return None   # absent file (or default-name not yet written): cold start -> the burst
        try:
            with open(path) as f:
                doc = json.load(f)
        except OSError:
            return None
        except ValueError as e:
            raise BackendLoadError(f"cache heatmap {path!r}: malformed JSON: {e}")
        if not isinstance(doc, dict):
            raise BackendLoadError(f"cache heatmap {path!r}: root must be a JSON object")
        ver = doc.get("version")
        if not isinstance(ver, int) or isinstance(ver, bool) or ver != 1:
            raise BackendLoadError(f"cache heatmap {path!r}: version must be exactly 1 (got {ver!r})")
        key, counts = doc.get("key"), doc.get("counts")
        if not isinstance(key, dict) or not isinstance(doc.get("system_info"), dict) or not isinstance(counts, dict):
            raise BackendLoadError(f"cache heatmap {path!r}: missing key/system_info/counts")
        if (key.get("model_id") != model_id or key.get("quant_tag") != quant
                or key.get("n_experts_total") != nexp or key.get("owned_fingerprint") != fp):
            print(f"{self.KIND}: heatmap {path!r} stale/foreign key — ignoring for placement "
                  f"(the profiling burst governs cold start)", file=sys.stderr, flush=True)
            return None
        owned_set = set(owned)
        pl, pe = [], []
        for lk, emap in counts.items():
            if not (isinstance(lk, str) and lk.isdigit() and (lk == "0" or lk[0] != "0")):
                raise BackendLoadError(f"cache heatmap {path!r}: non-canonical layer key {lk!r}")
            if not isinstance(emap, dict):
                raise BackendLoadError(f"cache heatmap {path!r}: layer {lk} must be an object")
            L = int(lk)
            items = []
            for ek, cnt in emap.items():
                try:
                    e = int(ek)
                except (TypeError, ValueError):
                    raise BackendLoadError(f"cache heatmap {path!r}: bad expert key {ek!r}")
                if isinstance(cnt, bool) or not isinstance(cnt, (int, float)) or cnt < 0:
                    raise BackendLoadError(f"cache heatmap {path!r}: bad count {cnt!r} for expert {ek}")
                if (L, e) in owned_set:
                    items.append((e, cnt))
            items.sort(key=lambda t: (-t[1], t[0]))   # hottest first: higher count, then lower id
            for e, _cnt in items:
                pl.append(L)
                pe.append(e)
        return (pl, pe) if pl else None

    def _device(self) -> str | None:
        """The ggml registry device name for this lane, or None for the CPU path.
        Device kinds derive it from the lane's device_id (D-121 (device_id un-reserved lift) passthrough)."""
        return None

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        mm = config.model_metadata
        self._hidden = mm.hidden_size
        self._num_threads = int(config.resource_hints.get("num_threads") or (os.cpu_count() or 1))
        self._set = None          # ffkggml_set*
        self._ctx = None          # ffkggml_ctx*
        self._cache = None        # ffkggml_cache* (todo-2-23 cache MODE; None => legacy path)
        self._cache_cfg = None    # (layer_bytes, roster) echoed by describe (observability guard)
        self._repack = 1          # todo-2-21 (H-3): resolved from FF_KGGML_REPACK at load()
        self._ready = False
        self._footprint = 0
        self._residency_json = None   # todo-2-3a (D-201 (kggml host-residency ABI)): residency witness, surfaced by describe()
        self._loaded_experts: list = []
        self._layout_by_layer: dict = {}   # gap-fix-1 G1: shard-derived per-layer FFN layout
        self._errbuf = ctypes.create_string_buffer(_ERRBUF_LEN)
        # Lifecycle lock (codex-review-1 MINOR-1 / D-148 (ggml_cpu handle lifecycle)): held
        # across load()/compute()'s FFI call/shutdown() so a cross-thread shutdown() can
        # never free the opaque handles UNDER a running compute (ctypes releases the GIL,
        # so without this the use-after-free window is real). The deployed Receiver is
        # one-intercept-in-flight/single-lane-serialized, so the lock is uncontended in
        # production — it makes the object's own contract safe, not just the deployed path.
        self._lifecycle_lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------------
    def load(self) -> None:
        mm = self.config.model_metadata
        # fp32-lane assertion (D-145 (ggml_cpu fp32-lane assertion)): ff::kggml is fp32-on-the-wire; a non-fp32 lane is a
        # configuration error, caught fail-fast at load (BackendLoadError → fatal startup).
        if mm.activation_dtype != torch.float32:
            raise BackendLoadError(
                f"{self.KIND} requires activation_dtype fp32 (ff::kggml is fp32-on-the-wire, "
                f"kggml.h:128); lane declares {mm.activation_dtype}")

        lib = _lib()
        dev = self._device()
        if dev is not None and not lib.ff_has_dev_abi:
            raise BackendLoadError(
                f"{self.KIND}: libffkggml at this path predates the _dev ABI tier "
                f"(todo-2-6 D-b5) — rebuild the facade (target ffkggml) or point "
                f"FF_KGGML_LIB at a current build")

        # todo-2-23 (D-169 (cache MODE via env)) + todo-2-3 (D-197 (pinned static-residency mode)):
        # cache-mode config + fail-fast guards, BEFORE bind.
        cache_bytes, roster_path, pinned = self._resolve_cache_config()
        # todo-2-29 (D-239 (heatmap persistence)): the placement-policy heatmap. The C++ policy reads FF_KCACHE_HEATMAP via
        # getenv (load/warm-start/save); Python uses it only for the initial-placement precedence
        # (CLI roster > disk heatmap > burst). Read here so the same require-a-budget guard applies.
        heatmap_path = os.environ.get("FF_KCACHE_HEATMAP") or None
        if cache_bytes is not None:
            if not self._CACHE_ALLOWED:
                raise BackendLoadError(
                    f"{self.KIND}: FF_KCACHE_LAYER_BYTES set but the hot-expert VRAM cache is "
                    f"only available on a ggml_cuda lane (this lane is {self.KIND})")
            if not lib.ff_has_cache_abi:
                raise BackendLoadError(
                    f"{self.KIND}: libffkggml at this path predates the cache ABI (todo-2-23) — "
                    f"rebuild the facade (target ffkggml) or point FF_KGGML_LIB at a current build")
            # D-197 (pinned static-residency mode): pinned/static-residency requires a roster (pinning an empty set is a no-op
            # config error) and a lib carrying the pinned ABI tier. Both fail fast, BEFORE bind.
            if pinned and roster_path is None:
                raise BackendLoadError(
                    f"{self.KIND}: FF_KCACHE_PINNED set without FF_KCACHE_ROSTER — pinned/static-"
                    f"residency freezes a roster resident, so a roster is required")
            if pinned and not lib.ff_has_pinned_abi:
                raise BackendLoadError(
                    f"{self.KIND}: libffkggml at this path predates the pinned ABI (todo-2-3) — "
                    f"rebuild the facade (target ffkggml) or point FF_KGGML_LIB at a current build")
        elif roster_path is not None:
            raise BackendLoadError(
                f"{self.KIND}: FF_KCACHE_ROSTER set without FF_KCACHE_LAYER_BYTES "
                f"(a roster requires an enabled cache budget)")
        elif heatmap_path is not None:
            raise BackendLoadError(
                f"{self.KIND}: FF_KCACHE_HEATMAP set without FF_KCACHE_LAYER_BYTES "
                f"(the placement heatmap requires an enabled cache budget)")
        elif pinned:
            raise BackendLoadError(
                f"{self.KIND}: FF_KCACHE_PINNED set without FF_KCACHE_LAYER_BYTES "
                f"(pinned/static-residency requires an enabled cache budget)")

        # todo-2-3a (D-201 (kggml host-residency ABI)): resolve + apply the CPU residency policy BEFORE any load — both the
        # whole-set path and the cache's miss engine consult the same process-global policy. A non-
        # legacy request fails fast here if the lib predates the residency ABI. (mlock-required makes
        # the load itself fail before bind; that surfaces from ffkggml_load/cache_new below.)
        res_mode, res_drop = self._apply_residency(_lib())

        with self._lifecycle_lock:
            # Double-load is an ERROR, not a silent replace (D-148 (ggml_cpu handle lifecycle)):
            # the LaneRunner loads exactly once; a second load() would leak the live native
            # handles (the old failure mode) or mask a Receiver lifecycle bug if silently
            # freed-and-replaced. Strict fail-fast: shutdown() first, explicitly.
            if self._set is not None or self._ctx is not None or self._cache is not None:
                raise BackendLoadError(
                    f"{self.KIND} load() called on an already-loaded backend (double-load); "
                    "call shutdown() first")

            pairs = list(self.config.expert_assignment)
            n = len(pairs)
            layers = (ctypes.c_int32 * n)(*[int(l) for (l, _e) in pairs])
            experts = (ctypes.c_int32 * n)(*[int(e) for (_l, e) in pairs])

            # todo-2-23 (D-169 (cache MODE via env)): cache MODE — a hot-expert per-layer VRAM cache over the same
            # device, instead of the whole-set-resident load. Absent => the exact legacy path.
            if cache_bytes is not None:
                # todo-2-28 (D-237 (tier model)): the storage-tier knobs. ram_budget None => 0 =>
                # full-resident (config 1, byte-identical). A positive budget engages partial
                # residency (config 2). Resolved BEFORE placement so the heatmap gate below can see it.
                ram_budget, o_direct = self._resolve_tier_config()
                pw_l, pw_e = ([], [])
                # todo-2-29 (D-239 (heatmap persistence)) precedence: CLI roster > disk heatmap > profiling burst. The
                # roster fully determines placement when present (the disk heatmap is NOT read for
                # placement, strict precedence — the C++ policy still SAVES at session end); else a
                # valid disk heatmap seeds a hottest-first prewarm; else no prewarm (the C++ burst).
                #
                # G4 (review-1): the disk-heatmap derivation is gated on PARTIAL MODE (ram_budget set)
                # — the SAME partial+heatmap gate as the C++ RosterPolicy object. In config 1 (full
                # residency) the placement policy is never constructed, so a heatmap FILE must NOT
                # influence config-1 VRAM prewarm/placement either (the config-1+heatmap inertness the
                # policy-object proof did not cover: prewarm was derived before partial-mode was known,
                # so a default-named disk heatmap silently reshaped config-1 placement). The CLI roster
                # stays honored in BOTH configs — it is an explicit operator surface, not the heatmap.
                # todo-2-31 (W2): 'auto' (ram_budget == -1) resolves C++-side to the config-1
                # full-resident path (it holds the whole owned set), so it is NOT partial mode — the
                # disk-heatmap derivation stays gated on a POSITIVE budget (the same G4 config-1
                # inertness: a default-named heatmap must not silently reshape config-1 VRAM prewarm).
                if roster_path is not None:
                    pw_l, pw_e = self._parse_roster(roster_path, pairs)
                elif heatmap_path is not None and ram_budget is not None and ram_budget > 0:
                    derived = self._derive_prewarm_from_heatmap(heatmap_path, pairs)
                    if derived is not None:
                        pw_l, pw_e = derived
                npw = len(pw_l)
                # gap-fix-1 F2: pinned/static-residency freezes a roster resident — a roster that
                # yields ZERO prewarm pairs for this lane (empty "layers", or all pairs unowned)
                # would freeze nothing, silently. Fail fast BEFORE bind (mirrors the pinned-requires-
                # roster guard, one step deeper — now that the roster is parsed we know it is empty).
                if pinned and npw == 0:
                    raise BackendLoadError(
                        f"{self.KIND}: FF_KCACHE_PINNED set but the roster {roster_path!r} yields 0 "
                        f"prewarm pairs for this lane — pinned/static-residency requires a non-empty "
                        f"roster (nothing to freeze)")
                pwl = (ctypes.c_int32 * npw)(*pw_l) if npw else None
                pwe = (ctypes.c_int32 * npw)(*pw_e) if npw else None
                print(f"{self.KIND}: cache ON budget={cache_bytes} roster={roster_path or '<none>'} "
                      f"pinned={pinned} ram_budget={'auto' if ram_budget == -1 else (ram_budget or '<full>')} o_direct={o_direct} "
                      f"device={dev} prewarm_pairs={npw}", file=sys.stderr, flush=True)
                # gap-fix-1 (G7): dispatch by the SEPARATE _ex capability flag. A pre-2-28 library
                # (no ffkggml_cache_new_ex) still hosts the default tier config through the OLD
                # symbol unchanged (additive means additive); tier knobs against it fail fast NAMED.
                has_ex = getattr(lib, "ff_has_cache_new_ex", False)
                if has_ex:
                    self._cache = lib.ffkggml_cache_new_ex(
                        self.config.expert_shard_root.encode(), str(mm.quant_scheme).encode(),
                        ctypes.cast(layers, ctypes.c_void_p), ctypes.cast(experts, ctypes.c_void_p), n,
                        (dev or "CPU").encode(), self._num_threads, int(cache_bytes),
                        int(ram_budget or 0), 1 if o_direct else 0,
                        ctypes.cast(pwl, ctypes.c_void_p) if pwl else None,
                        ctypes.cast(pwe, ctypes.c_void_p) if pwe else None, npw,
                        self._errbuf, _ERRBUF_LEN)
                elif ram_budget is None and not o_direct:
                    self._cache = lib.ffkggml_cache_new(
                        self.config.expert_shard_root.encode(), str(mm.quant_scheme).encode(),
                        ctypes.cast(layers, ctypes.c_void_p), ctypes.cast(experts, ctypes.c_void_p), n,
                        (dev or "CPU").encode(), self._num_threads, int(cache_bytes),
                        ctypes.cast(pwl, ctypes.c_void_p) if pwl else None,
                        ctypes.cast(pwe, ctypes.c_void_p) if pwe else None, npw,
                        self._errbuf, _ERRBUF_LEN)
                else:
                    raise BackendLoadError(
                        f"{self.KIND}: FF_KCACHE_RAM_BUDGET_BYTES/FF_KCACHE_O_DIRECT set but this "
                        f"libffkggml lacks ffkggml_cache_new_ex (pre-todo-2-28 library) — rebuild "
                        f"the facade or unset the tier knobs")
                if not self._cache:
                    raise BackendLoadError(
                        f"ffkggml_cache_new failed: {self._errbuf.value.decode('utf-8', 'replace')}")
                # D-197 (pinned static-residency mode): freeze the prewarmed roster resident (pinned/static-residency) AFTER
                # cache_new — prewarm has populated residency; the toggle only stops future
                # promotion/eviction. The pinned-requires-roster/ABI guards ran before bind.
                if pinned:
                    lib.ffkggml_cache_set_pinned(self._cache, 1)
                self._cache_cfg = (int(cache_bytes), roster_path, pinned)
                # loaded_experts stays the lane's OWNED pairs (the cache owns every pair via its
                # CPU copy; receiver._recombine reads it as static ownership — spec §8).
                self._loaded_experts = sorted(pairs)
                # gap-fix-1 F2: the SUCCESS path derives the per-layer FFN layout like the whole-
                # set branch does (:625) — _derive_layout_by_layer REQUIRES the activation, so the
                # no-arg call here TypeError'd post-handle/pre-ready (the successful-startup path the
                # 793 cache suite never exercised — it covers the guards, not a bound cache). The
                # cache ABI exposes no activation accessor (ffkggml_cache_new validates each shard's
                # layout↔activation agreement INTERNALLY and refuses a set that disagrees), so the
                # activation the cache branch knows is the swarm-declared mm.activation_fn — the same
                # value the whole-set branch cross-checks the loaded set against at :591.
                self._layout_by_layer = self._derive_layout_by_layer(str(mm.activation_fn))
                # todo-2-3a (D-201 (kggml host-residency ABI) §3d) footprint honesty: the cache DOES own the full CPU miss-engine
                # set resident in RAM — reporting 0 under-counted it. Use the backend-owned allocator-
                # real resident bytes (Σ buffer_get_size), not 0. (The BUILDER per-lane/Box aggregation
                # is todo-2-3c's; this is the backend/describe-side honest number.)
                if getattr(lib, "ff_has_residency_abi", False):
                    self._footprint = int(lib.ffkggml_cache_cpu_nbytes_resident(self._cache))
                else:
                    self._footprint = 0
                # Residency witness BEFORE _ready (lesson-5): config is never the only evidence.
                self._residency_json = self._read_residency_json(lib, self._cache, is_cache=True)
                print(f"{self.KIND}: residency mode={res_mode} drop={res_drop} "
                      f"cpu_footprint_bytes={self._footprint} witness={self._residency_json}",
                      file=sys.stderr, flush=True)
                self._ready = True
                return

            # todo-2-21 (H-3, D-155 (worker plain-buffer knob)): experiment-only worker plain-buffer knob. Env var
            # FF_KGGML_REPACK gates the facade's repack int: unset or "1" ⇒ repack=1 (the
            # deployed default, byte-preserving, D-103 (byte-exact finding) head-fidelity); "0" ⇒
            # plain q4_K kernels (repack-parity for the todo-2-21 gate). Any other value is a
            # fail-fast config error (strict, never silently coerced). The resolved value is
            # cached + echoed into the backend description (self._repack) so evidence WITNESSES
            # engagement rather than inferring it from the env (lesson-5). Chosen over a
            # swarm.yaml lane key: the swarm schema is spec-owned (swarm_yaml v0v3 + Builder),
            # and a doc-owner round-trip for an experiment knob is disproportionate (OQ-4).
            if dev is None:
                _rp = os.environ.get("FF_KGGML_REPACK")
                if _rp is None or _rp == "1":
                    self._repack = 1
                elif _rp == "0":
                    self._repack = 0
                else:
                    raise BackendLoadError(
                        f"FF_KGGML_REPACK must be '0' or '1' (or unset), got {_rp!r}")
            else:
                # todo-2-6 (D-b4): repack is a ggml-CPU concept — N/A-by-construction on a
                # device lane (weights go PLAIN into the device buffer; the device backend's
                # own kernel selection handles quantized data). Declared here + echoed by the
                # witness line below; FF_KGGML_REPACK is a CPU-lane experiment knob, ignored.
                self._repack = 0

            # Evidence witness (lesson-5): the resolved repack path on stderr, captured into the
            # run_gate worker-<node>.log — mirrors ff-head's own `load_cfg … use_extra_bufts=%d`.
            print(f"{self.KIND}: load_cfg repack={self._repack} device={dev or 'CPU'} "
                  f"(FF_KGGML_REPACK={os.environ.get('FF_KGGML_REPACK', '<unset>')}"
                  f"{'; repack N/A-by-construction on device lanes, D-b4' if dev else ''})",
                  file=sys.stderr, flush=True)

            if dev is None:
                self._set = lib.ffkggml_load(
                    self.config.expert_shard_root.encode(), str(mm.quant_scheme).encode(),
                    ctypes.cast(layers, ctypes.c_void_p), ctypes.cast(experts, ctypes.c_void_p),
                    n, self._repack, self._errbuf, _ERRBUF_LEN)   # repack: FF_KGGML_REPACK (default 1, D-103 (byte-exact finding))
            else:
                self._set = lib.ffkggml_load_dev(
                    self.config.expert_shard_root.encode(), str(mm.quant_scheme).encode(),
                    ctypes.cast(layers, ctypes.c_void_p), ctypes.cast(experts, ctypes.c_void_p),
                    n, self._repack, dev.encode(), self._errbuf, _ERRBUF_LEN)
            if not self._set:
                raise BackendLoadError(
                    f"ffkggml_load{'_dev' if dev else ''} failed: "
                    f"{self._errbuf.value.decode('utf-8', 'replace')}")

            got_hidden = lib.ffkggml_hidden(self._set)
            if got_hidden != self._hidden:
                lib.ffkggml_free(self._set)
                self._set = None
                raise BackendLoadError(
                    f"loaded hidden {got_hidden} != swarm hidden_size {self._hidden}")

            # todo-2-4: cross-check the artifact's activation against swarm ModelMetadata
            # (same fail-fast pattern as the hidden cross-check). The mirror dispatches on the
            # SHARD's activation_fn; a swarm that declares a different one is a config error.
            got_act = lib.ffkggml_activation_fn(self._set)
            want_act = _ACT_ENUM.get(mm.activation_fn, -2)
            if got_act != want_act:
                lib.ffkggml_free(self._set)
                self._set = None
                got_name = _ACT_NAME.get(got_act, f"<{got_act}>")
                raise BackendLoadError(
                    f"activation_fn mismatch: artifact={got_name!r} "
                    f"swarm ModelMetadata.activation_fn={mm.activation_fn!r}")

            if dev is None:
                self._ctx = lib.ffkggml_ctx_new(self._num_threads)
            else:
                # num_threads is a CPU-only knob — 0 on device lanes (D-b1, declared by kggml).
                self._ctx = lib.ffkggml_ctx_new_dev(dev.encode(), 0)
            if not self._ctx:
                lib.ffkggml_free(self._set)
                self._set = None
                raise BackendLoadError(
                    f"ffkggml_ctx_new{'_dev' if dev else ''} failed "
                    f"({'device ' + dev if dev else 'CPU'} backend/allocator init)")

            if dev is not None:
                # Post-load witness: the RESIDENT device as the facade reports it (lesson-5 —
                # witnessed, not inferred from config).
                got_dev = lib.ffkggml_device(self._set).decode()
                print(f"{self.KIND}: weights resident on device={got_dev} "
                      f"nbytes_resident={int(lib.ffkggml_nbytes_resident(self._set))}",
                      file=sys.stderr, flush=True)

            self._footprint = int(lib.ffkggml_nbytes_resident(self._set))
            self._loaded_experts = self._read_loaded_pairs(lib)
            # The set's loaded activation (validated == swarm above) drives the shard-derived
            # per-layer layout: an ungated activation (relu²) means the loaded shards are the
            # 2-tensor {up,down} ungated layout (D-214 (ungated relu² enabler)); else gated_separate.
            self._layout_by_layer = self._derive_layout_by_layer(_ACT_NAME.get(got_act))
            # todo-2-3a (D-201 (kggml host-residency ABI)): residency witness BEFORE _ready (lesson-5) — the mlock/prefault the
            # facade actually applied to the whole-set weight buffers, not the requested config.
            self._residency_json = self._read_residency_json(lib, self._set, is_cache=False)
            print(f"{self.KIND}: residency mode={res_mode} drop={res_drop} witness={self._residency_json}",
                  file=sys.stderr, flush=True)
            self._ready = True

    def _derive_layout_by_layer(self, activation: str | None) -> dict:
        """gap-fix-1 G1 (describe v0v6 §258): the SHARD-DERIVED per-layer FFN-layout inventory.

        ff::kggml's loader (kggml.cpp read_shard_specs) reads each shard's
        ``speedwagon.ffn_layout`` key, validates it against the shard's exact tensor
        inventory (F2(c)) AND against the shard's activation (ungated ⟺ relu²), and ACCEPTS a
        set only when every shard agrees. So the loaded layout is a fact derived from the shards
        on disk, not echoed from swarm config. The set's activation is uniform (validated at
        load); an ungated activation (relu², 2-20b) means the loaded shards are the 2-tensor
        {up,down} ungated layout, everything else is ``gated_separate`` (fused=2-20c is still
        rejected at load, never reaches here). describe() emits this as the per-lane effective
        layout, and the emitter refuses to ship it if it contradicts the declared model map."""
        layout = "ungated" if activation in _UNGATED_ACTS else "gated_separate"
        return {int(L): layout for (L, _e) in self._loaded_experts}

    def _read_loaded_pairs(self, lib) -> list:
        count = lib.ffkggml_loaded_pairs(self._set, None, None, 0)
        if count <= 0:
            return []
        ol = (ctypes.c_int32 * count)()
        oe = (ctypes.c_int32 * count)()
        got = lib.ffkggml_loaded_pairs(
            self._set, ctypes.cast(ol, ctypes.c_void_p), ctypes.cast(oe, ctypes.c_void_p), count)
        return sorted((int(ol[i]), int(oe[i])) for i in range(min(got, count)))

    def ready(self) -> bool:
        return self._ready

    def _read_dispatch_witness(self, lib):
        """todo-2-20f G3: read the process-global dispatch witness (mirror-vs-reuse) across the C
        ABI, or None if the ABI tier is absent (declared absent, never silent-guessed).

        gap-fix-2 R2 — retry-on-outgrew (the SAME two-call protocol as cache_stats_json, :807). The
        witness is process-global and a concurrent compute() can bump the counts (widening the JSON —
        e.g. mirror_count 999->1000) BETWEEN the size query and the fill, so a single fill sized from a
        stale query silently truncates mid-structure → invalid JSON. The C ABI returns the TRUE current
        length on the fill, so honor it: if the fill reports it outgrew the buffer, resize to the
        reported length and refill, bounded (counts grow at most a few digits; 8 attempts is generous).
        Never on the hot path (describe/teardown observability only)."""
        if not getattr(lib, "ff_has_dispatch_witness_abi", False):
            return None
        need = lib.ffkggml_dispatch_witness_json(None, 0)
        if need <= 0:
            return None
        for _ in range(8):
            cap = need + 1
            buf = ctypes.create_string_buffer(cap)
            got = lib.ffkggml_dispatch_witness_json(buf, cap)
            if got <= 0:
                return None
            if got <= cap - 1:                 # the fill FIT — a complete, self-consistent snapshot
                return buf.value.decode("utf-8", "replace")
            need = got                         # grew between calls -> refill at the reported length
        # Pathological: it outgrew the buffer on every one of 8 refills. Return None rather than a
        # knowingly truncated (invalid) JSON — a partial capture must never pass for a whole one.
        return None

    def describe(self) -> BackendDescription:
        witness = None
        try:
            witness = self._read_dispatch_witness(_lib())
        except Exception:
            witness = None   # describe never fails on an observability read
        return BackendDescription(
            backend_kind=self.KIND,
            activation_dtype=str(self.config.model_metadata.activation_dtype),
            supported_quant_schemes=["none"],   # v0 wire scheme (the shards are raw-quantized)
            loaded_experts=list(self._loaded_experts),
            memory_footprint_bytes=self._footprint,
            residency=self._residency_json,   # todo-2-3a (D-201 (kggml host-residency ABI)): residency witness (additive)
            ffn_layout_by_layer=dict(self._layout_by_layer),   # gap-fix-1 G1: shard-derived
            dispatch_witness=witness,   # todo-2-20f G3: mirror-vs-reuse compute-path witness (additive)
        )

    # -- compute -------------------------------------------------------------
    @classmethod
    def _check_tensor(cls, name, t, dtype, dims):
        """ABI-boundary fail-fast (codex-review-1 MATERIAL-2): the FFI call passes RAW
        pointers, so a wrong device/dtype/layout is type-punned memory corruption, not a
        recoverable error — reject it CLEANLY here. Cost: attribute reads only (~µs-scale;
        E-MARSHAL re-checked after adding these — see the todo-2-15 evidence)."""
        if t.device.type != "cpu":
            raise BackendComputeError(
                f"{cls.KIND} compute(): {name} must be a CPU tensor, got device {t.device}")
        if t.dtype != dtype:
            raise BackendComputeError(
                f"{cls.KIND} compute(): {name} must be {dtype}, got {t.dtype}")
        if t.dim() != dims:
            raise BackendComputeError(
                f"{cls.KIND} compute(): {name} must be {dims}-D, got shape {tuple(t.shape)}")
        if not t.is_contiguous():
            raise BackendComputeError(f"{cls.KIND} compute(): {name} must be contiguous")

    def compute(self, activation, token_idx, expert_indices, expert_weights,
                layer_idx: int, out) -> None:
        """Marshal the receiver's SoA buffers → facade pointers (zero-copy) and run the
        ggml kernel in-process. ``out`` is Receiver-owned: the kernel writes the full
        ``n_tokens*hidden`` fp32 result in place (no allocation, no zero — overwrites).

        ABI-boundary contract (fail-fast, strict): all six tensors must be CPU-resident,
        contiguous, with dtypes fp32 (activation/weights/out) and int32 (ids), matching
        lengths, and ``activation``/``out`` shaped [n_tokens, hidden]. Violations raise
        ``BackendComputeError`` (→ a REOP error frame) — never a raw-pointer type-pun.
        Non-contiguous inputs are REJECTED, not copied, so steady-state per-call
        allocations are genuinely zero for any accepted call (not just the receiver's
        views). todo-2-28 partial-residency contract (pass-4 M5, caller-visible): with
        FF_KCACHE_RAM_BUDGET_BYTES set, experts outside the RAM hot set are served from
        NVMe SEQUENTIALLY within a request (one expert staged at a time — live tier
        memory stays within the budget + one expert per staging actor); a request routing
        many cold experts therefore serializes their loads. Correctness-first: the NVMe
        tier's acceptance bar is running at all, not speed (prefetch is 2-29/2-30).
        Config 1 (no RAM budget) is unaffected. Thread contract: compute() holds the lifecycle lock across the FFI call,
        so shutdown() from another thread blocks until the in-flight call returns (the
        deployed Receiver is one-intercept-in-flight, so this is uncontended in production).
        """
        # Fail-fast tensor validation BEFORE any pointer is taken (codex M-2).
        self._check_tensor("activation", activation, torch.float32, 2)
        self._check_tensor("token_idx", token_idx, torch.int32, 1)
        self._check_tensor("expert_indices", expert_indices, torch.int32, 1)
        self._check_tensor("expert_weights", expert_weights, torch.float32, 1)
        self._check_tensor("out", out, torch.float32, 2)

        n_tokens = int(out.shape[0])
        hidden = int(out.shape[1])
        n_assign = int(token_idx.shape[0])
        if hidden != self._hidden:
            raise BackendComputeError(
                f"{self.KIND} compute(): out hidden width {hidden} != configured hidden {self._hidden}")
        if tuple(activation.shape) != (n_tokens, hidden):
            raise BackendComputeError(
                f"{self.KIND} compute(): activation shape {tuple(activation.shape)} != "
                f"(n_tokens={n_tokens}, hidden={hidden})")
        if int(expert_indices.shape[0]) != n_assign or int(expert_weights.shape[0]) != n_assign:
            raise BackendComputeError(
                f"{self.KIND} compute(): SoA length mismatch — token_idx {n_assign}, "
                f"expert_indices {int(expert_indices.shape[0])}, "
                f"expert_weights {int(expert_weights.shape[0])}")

        with self._lifecycle_lock:   # no shutdown() free under this FFI call (D-148 (ggml_cpu handle lifecycle))
            if self._cache is not None:   # todo-2-23 cache MODE
                rc = _lib().ffkggml_cache_compute(
                    self._cache, int(layer_idx),
                    activation.data_ptr(), n_tokens, hidden,
                    token_idx.data_ptr(), expert_indices.data_ptr(), expert_weights.data_ptr(),
                    n_assign, out.data_ptr(), self._errbuf, _ERRBUF_LEN)
                fn = "ffkggml_cache_compute"
            else:
                if self._set is None or self._ctx is None:
                    raise BackendComputeError(f"{self.KIND} compute() before load()")
                rc = _lib().ffkggml_compute(
                    self._set, self._ctx, int(layer_idx),
                    activation.data_ptr(), n_tokens, hidden,
                    token_idx.data_ptr(), expert_indices.data_ptr(), expert_weights.data_ptr(),
                    n_assign,
                    out.data_ptr(), self._errbuf, _ERRBUF_LEN)
                fn = "ffkggml_compute"
        if rc != 0:
            raise BackendComputeError(
                f"{fn} rc={rc}: {self._errbuf.value.decode('utf-8', 'replace')}")

    def compute_profiled(self, activation, token_idx, expert_indices, expert_weights,
                         layer_idx: int, out):
        """Run one legacy ggml_cpu request with additive native phase markers.

        This entry is called only by the explicitly request-gated todo-2-38 trace.
        Normal ``compute()`` remains the sole trace-off path. Older libraries and cache
        mode preserve correctness and return no native split.
        """
        lib = _lib()
        if self._cache is not None or not getattr(lib, "ff_has_compute_profile_abi", False):
            self.compute(activation, token_idx, expert_indices, expert_weights, layer_idx, out)
            return None
        profile = _NativeComputeProfile()
        lib.ffkggml_compute_profile_enable(1)
        try:
            self.compute(activation, token_idx, expert_indices, expert_weights, layer_idx, out)
            valid = bool(lib.ffkggml_compute_profile_last(ctypes.byref(profile)))
        finally:
            lib.ffkggml_compute_profile_enable(0)
        if not valid:
            return None
        return {name: int(getattr(profile, name)) for name, _ in profile._fields_}

    def cache_stats_json(self):
        """A JSON snapshot of the cache stats (per-layer hit-rate + latency summaries), or None
        when the cache is off. For evidence; never on the hot path."""
        if self._cache is None:
            return None
        lib = _LIB
        if lib is None:
            return None
        # todo-2-25 gap-fix-1 F2 — retry-on-outgrew. The stats live behind a LIVE mover thread that can
        # grow the JSON (new layer / longer float fields) BETWEEN the size query and the fill, so a
        # single fill sized from a stale query silently truncates mid-structure (Codex: 8/100 truncated
        # under concurrent mover activity — need=903 got=915 cap=904). The C-API already returns the
        # TRUE current length on the fill call, so honor it: if the fill reports it outgrew the buffer,
        # resize to the reported length and refill, bounded (the stats grow at most once per layer move;
        # 8 attempts is astronomically generous). This is the evidence path, never the hot path.
        need = lib.ffkggml_cache_stats_json(self._cache, None, 0)
        if need <= 0:
            return None
        buf = None
        for _ in range(8):
            cap = need + 1
            buf = ctypes.create_string_buffer(cap)
            got = lib.ffkggml_cache_stats_json(self._cache, buf, cap)
            if got <= 0:
                return None
            if got <= cap - 1:                 # the fill FIT — a complete, self-consistent snapshot
                return buf.value.decode("utf-8", "replace")
            need = got                         # grew between calls -> refill at the reported length
        # Pathological: the stats grew on every one of 8 refills. Return None rather than a knowingly
        # truncated (invalid) JSON — a caller must never mistake a partial capture for a whole one.
        return None

    def shutdown(self) -> None:
        """Free the native handles. Idempotent. Holds the lifecycle lock, so it can never
        free the set/ctx under an in-flight compute() (see the compute docstring)."""
        with self._lifecycle_lock:
            lib = _LIB
            if lib is not None:
                # todo-2-20f G3: emit the final dispatch witness (mirror-vs-reuse) at teardown —
                # never silent; the 2-20f engine rung reads this to confirm which compute path served.
                try:
                    wj = self._read_dispatch_witness(lib)
                    if wj is not None:
                        print(f"{self.KIND}: dispatch_witness={wj}", file=sys.stderr, flush=True)
                except Exception:
                    pass
                if self._ctx is not None:
                    lib.ffkggml_ctx_free(self._ctx)
                if self._set is not None:
                    lib.ffkggml_free(self._set)
                if self._cache is not None:
                    lib.ffkggml_cache_free(self._cache)   # todo-2-23: joins the mover
            self._ctx = None
            self._set = None
            self._cache = None
            self._cache_cfg = None
            self._footprint = 0
            self._residency_json = None
            self._loaded_experts = []
            self._layout_by_layer = {}
            self._ready = False
