"""todo-2-23 — Python cache-MODE tier (test-plan §1 T-6). Config guards + import-safety +
describe/ownership. The compute-correctness proof is owned by the C++ tier
(test-ff-kcache-capi drives the device="CPU" cache ABI); here we prove the Python plumbing:
the env-var config surface, the fail-fast guards, AC-9 (absent knob = legacy path), and that
constructing a cache-configured backend never dlopens/touches CUDA (D-122 (startup BACKENDS-registry dispatch) import safety).

Guard cells need NO native lib (they raise before bind); the drive cell SKIPs cleanly when
FF_KGGML_LIB is absent.
"""
from __future__ import annotations

import os

import pytest
import torch

import ff_backends
from ff_backends import GgmlCpuBackend, GgmlCudaBackend, GgmlVulkanBackend
from ff_backends.base import BackendConfig, BackendLoadError, ModelMetadata

LAYER = 10
N = 8


def _mm():
    return ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=512, activation_fn="silu",
        activation_dtype=torch.float32, quant_scheme="q4_k_m", n_experts_per_layer=256)


def _cfg(device_id=0):
    hints = {"num_threads": 4}
    if device_id is not None:
        hints["device_id"] = device_id
    return BackendConfig(
        expert_shard_root="/nonexistent/shards",
        expert_assignment=[(LAYER, e) for e in range(N)],
        model_metadata=_mm(), resource_hints=hints)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("FF_KCACHE_LAYER_BYTES", raising=False)
    monkeypatch.delenv("FF_KCACHE_ROSTER", raising=False)
    monkeypatch.delenv("FF_KCACHE_PINNED", raising=False)
    monkeypatch.delenv("FF_KGGML_RESIDENCY", raising=False)
    monkeypatch.delenv("FF_KGGML_DROP_AFTER_LOAD", raising=False)
    yield


# --- config-parse guards (no native lib needed; they raise before bind) ------------------

def test_cache_allowed_only_on_cuda_lane(monkeypatch):
    """FF_KCACHE_LAYER_BYTES on a ggml_cpu (or vulkan) lane fails fast; a ggml_cuda lane
    accepts it at the config-parse level (the mode is device-only, D-169 (cache MODE via env))."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    # CPU lane: _CACHE_ALLOWED False -> reject (we drive the guard directly so no dlopen).
    assert GgmlCpuBackend._CACHE_ALLOWED is False
    assert GgmlVulkanBackend._CACHE_ALLOWED is False
    assert GgmlCudaBackend._CACHE_ALLOWED is True
    # The parse itself accepts a positive int regardless of lane.
    n, roster, pinned = GgmlCpuBackend._resolve_cache_config()
    assert n == 67108864 and roster is None and pinned is False


def test_roster_without_budget_fails():
    """A roster with no budget is a config error (parse layer, no native calls)."""
    os.environ.pop("FF_KCACHE_LAYER_BYTES", None)
    os.environ["FF_KCACHE_ROSTER"] = "/tmp/whatever.json"
    try:
        n, roster, pinned = GgmlCpuBackend._resolve_cache_config()
        assert n is None and roster == "/tmp/whatever.json" and pinned is False
        # the load() guard is what rejects roster-without-budget; assert the shape here and
        # the full guard in test_guard_matrix below.
    finally:
        os.environ.pop("FF_KCACHE_ROSTER", None)


@pytest.mark.parametrize("val", ["0", "-5", "notanint", "1.5"])
def test_non_positive_or_nonint_budget_fails(monkeypatch, val):
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", val)
    with pytest.raises(BackendLoadError):
        GgmlCpuBackend._resolve_cache_config()


def test_absent_knob_is_cache_off_ac9(monkeypatch):
    """AC-9: with the knob unset, config resolves to cache OFF (the exact legacy path)."""
    n, roster, pinned = GgmlCudaBackend._resolve_cache_config()
    assert n is None and roster is None and pinned is False


# --- todo-2-3 (D-197 (pinned static-residency mode)): pinned config surface -----------------

def test_pinned_config_resolves(monkeypatch):
    """FF_KCACHE_PINNED=1 resolves pinned True; '0'/unset -> False (parse layer, no native calls)."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    monkeypatch.setenv("FF_KCACHE_ROSTER", "/tmp/r.json")
    monkeypatch.setenv("FF_KCACHE_PINNED", "1")
    n, roster, pinned = GgmlCudaBackend._resolve_cache_config()
    assert n == 67108864 and roster == "/tmp/r.json" and pinned is True
    monkeypatch.setenv("FF_KCACHE_PINNED", "0")
    assert GgmlCudaBackend._resolve_cache_config()[2] is False


@pytest.mark.parametrize("val", ["2", "true", "yes", "on", "-1", ""])
def test_pinned_bad_value_fails(monkeypatch, val):
    """A non-0/1 FF_KCACHE_PINNED is a fail-fast config error (positive+forced-fail, lesson-57).
    gap-fix-1 F3: a set-but-EMPTY "" is invalid too — only UNSET means off (strict 0/1 contract)."""
    monkeypatch.setenv("FF_KCACHE_PINNED", val)
    with pytest.raises(BackendLoadError, match="FF_KCACHE_PINNED must be"):
        GgmlCudaBackend._resolve_cache_config()


def test_pinned_unset_is_off_not_error(monkeypatch):
    """gap-fix-1 F3: UNSET FF_KCACHE_PINNED resolves to off (never an error) — the empty-string
    rejection above must NOT snare the unset case."""
    monkeypatch.delenv("FF_KCACHE_PINNED", raising=False)
    assert GgmlCudaBackend._resolve_cache_config()[2] is False


# --- todo-2-28 (D-237 (tier model)): the storage-tier config surface -----------------------------------

def test_tier_config_resolves(monkeypatch):
    """FF_KCACHE_RAM_BUDGET_BYTES + FF_KCACHE_O_DIRECT resolve (parse layer, no native calls)."""
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", "536870912")
    monkeypatch.setenv("FF_KCACHE_O_DIRECT", "1")
    ram, od = GgmlCudaBackend._resolve_tier_config()
    assert ram == 536870912 and od is True


def test_tier_config_absent_is_full_resident(monkeypatch):
    """Unset budget => None => full-resident (config 1, byte-identical); o_direct off."""
    monkeypatch.delenv("FF_KCACHE_RAM_BUDGET_BYTES", raising=False)
    monkeypatch.delenv("FF_KCACHE_O_DIRECT", raising=False)
    ram, od = GgmlCudaBackend._resolve_tier_config()
    assert ram is None and od is False


def test_tier_config_auto_is_sentinel(monkeypatch):
    """todo-2-31 (W2): FF_KCACHE_RAM_BUDGET_BYTES=auto => the kRamBudgetAuto sentinel (-1); the C++
    init() sizes it to the working set (holds the resident floor, deletes the SI-041 thrash)."""
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", "auto")
    monkeypatch.delenv("FF_KCACHE_O_DIRECT", raising=False)
    ram, od = GgmlCudaBackend._resolve_tier_config()
    assert ram == -1 and od is False


@pytest.mark.parametrize("val", ["0", "-5", "notanint", "1.5"])
def test_tier_ram_budget_bad_value_fails(monkeypatch, val):
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", val)
    with pytest.raises(BackendLoadError):
        GgmlCudaBackend._resolve_tier_config()


@pytest.mark.parametrize("val", ["2", "true", "on", "-1", ""])
def test_tier_o_direct_bad_value_fails(monkeypatch, val):
    """Strict 0/1 (set-but-empty "" invalid too — only UNSET means off), matching FF_KCACHE_PINNED."""
    monkeypatch.setenv("FF_KCACHE_O_DIRECT", val)
    with pytest.raises(BackendLoadError, match="FF_KCACHE_O_DIRECT must be"):
        GgmlCudaBackend._resolve_tier_config()


# --- import safety (D-122 (startup BACKENDS-registry dispatch)): constructing a cache-configured backend never dlopens ----------

def test_construct_cache_backend_never_dlopens(monkeypatch):
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    import ff_backends.ggml_cpu as mod
    before = mod._LIB
    b = GgmlCudaBackend(_cfg())            # construction only
    assert b._cache is None and b._set is None
    assert mod._LIB is before              # no dlopen at construction (deferred to load())
    assert b._device() == "CUDA0"


# --- roster parser (Python side mirrors the C++ strict contract) --------------------------

def test_roster_parse_strict(tmp_path):
    b = GgmlCudaBackend(_cfg())
    owned = [(0, 17), (0, 4), (1, 8)]
    good = tmp_path / "r.json"
    good.write_text('{"version":1,"layers":{"0":[17,4],"1":[8]}}')
    pl, pe = b._parse_roster(str(good), owned)
    assert list(zip(pl, pe)) == [(0, 17), (0, 4), (1, 8)]   # hottest-first order preserved
    for bad in ('{"version":2,"layers":{}}', '{"layers":{}}',
                '{"version":1,"layers":{"01":[1]}}', '{"version":1,"layers":{"0":[17,17]}}',
                '{"version":1,"layers":{"0":[true]}}', '{"version":1,"layers":{"0":[99]}}',
                # gap-fix-1 F3: align with the C++ parse_roster_json strict contract —
                '{"version":true,"layers":{"0":[17]}}',            # bool version (True == 1 in Python)
                '{"version":1.0,"layers":{"0":[17]}}',             # float version
                '{"version":1,"layers":{"0":[17]},"junk":2}',      # unexpected root key
                '{"version":1}',                                   # missing layers
                '{"version":1,"layers":[]}'):                      # layers not an object
        p = tmp_path / "bad.json"
        p.write_text(bad)
        with pytest.raises(BackendLoadError):
            b._parse_roster(str(p), owned)


def test_roster_empty_layers_yields_zero_pairs(tmp_path):
    """gap-fix-1 F2 (condition): an empty-'layers' roster parses OK but yields ZERO prewarm pairs —
    the state the pinned+empty-roster fail-fast keys on (the load() guard is exercised in
    test_load_guard_pinned_empty_roster_fails when the native lib is present)."""
    b = GgmlCudaBackend(_cfg())
    p = tmp_path / "empty.json"
    p.write_text('{"version":1,"layers":{}}')
    pl, pe = b._parse_roster(str(p), [(LAYER, e) for e in range(N)])
    assert pl == [] and pe == []


# --- the load() guard matrix (needs the native lib to reach the branch; SKIP if absent) ---

def _lib_available():
    try:
        import ff_backends.ggml_cpu as mod
        mod._lib()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _lib_available(),
                    reason="DECLARED SKIP: libffkggml absent (set FF_KGGML_LIB / build target ffkggml)")
def test_load_guard_cache_on_cpu_lane_fails(monkeypatch):
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    b = GgmlCpuBackend(_cfg(device_id=None))
    with pytest.raises(BackendLoadError, match="only available on a ggml_cuda lane"):
        b.load()


@pytest.mark.skipif(not _lib_available(),
                    reason="DECLARED SKIP: libffkggml absent")
def test_load_guard_roster_without_budget_fails(monkeypatch):
    monkeypatch.setenv("FF_KCACHE_ROSTER", "/tmp/x.json")
    b = GgmlCudaBackend(_cfg())
    with pytest.raises(BackendLoadError, match="requires an enabled cache budget"):
        b.load()


@pytest.mark.skipif(not _lib_available(),
                    reason="DECLARED SKIP: libffkggml absent")
def test_load_guard_pinned_without_roster_fails(monkeypatch):
    """D-197 (pinned static-residency mode): pinned/static-residency without a roster is a config error (pinning nothing)."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    monkeypatch.setenv("FF_KCACHE_PINNED", "1")
    b = GgmlCudaBackend(_cfg())
    with pytest.raises(BackendLoadError, match="without FF_KCACHE_ROSTER"):
        b.load()


@pytest.mark.skipif(not _lib_available(),
                    reason="DECLARED SKIP: libffkggml absent")
def test_load_guard_pinned_empty_roster_fails(monkeypatch, tmp_path):
    """gap-fix-1 F2: pinned + a roster that yields 0 prewarm pairs (empty 'layers') fails fast
    BEFORE bind — pinning nothing is a config error. Runs the REAL loader path; the guard fires
    before ffkggml_cache_new (so the /nonexistent shards are never touched)."""
    roster = tmp_path / "empty.json"
    roster.write_text('{"version":1,"layers":{}}')
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    monkeypatch.setenv("FF_KCACHE_ROSTER", str(roster))
    monkeypatch.setenv("FF_KCACHE_PINNED", "1")
    b = GgmlCudaBackend(_cfg())
    with pytest.raises(BackendLoadError, match="requires a non-empty roster"):
        b.load()


@pytest.mark.skipif(not _lib_available(),
                    reason="DECLARED SKIP: libffkggml absent")
def test_load_guard_pinned_without_budget_fails(monkeypatch):
    """D-197 (pinned static-residency mode): pinned with a roster but no budget still fails on the budget guard first."""
    monkeypatch.setenv("FF_KCACHE_ROSTER", "/tmp/x.json")
    monkeypatch.setenv("FF_KCACHE_PINNED", "1")
    b = GgmlCudaBackend(_cfg())
    with pytest.raises(BackendLoadError, match="requires an enabled cache budget"):
        b.load()


class _FakeLib:
    """gap-fix-1 F2: the minimal libffkggml surface the cache SUCCESS path touches, so a
    startup can reach _ready WITHOUT a native build. ffkggml_cache_new returns a truthy opaque
    handle; the ABI-tier flags advertise dev+cache (the path the CUDA cache lane takes) and
    withhold the residency tier (keeps _footprint=0 / no residency witness — the honest legacy
    path when a lib predates that rider). NO real shards are read — cache_new is faked."""
    ff_has_dev_abi = True
    ff_has_cache_abi = True
    ff_has_pinned_abi = True
    ff_has_residency_abi = False
    ff_has_cache_new_ex = True   # todo-2-28 G7: the SEPARATE _ex capability tier

    def __init__(self):
        self.cache_new_calls = 0
        self.cache_new_ex_calls = 0

    def ffkggml_cache_new(self, *args):
        self.cache_new_calls += 1
        return 0xCACE01  # a truthy opaque handle (c_void_p-like)

    def ffkggml_cache_new_ex(self, *args):
        # todo-2-28 (D-237 (tier model)): the tier-aware entry (ram_budget + o_direct).
        self.cache_new_ex_calls += 1
        self.cache_new_calls += 1
        return 0xCACE01


class _FakeOldLib(_FakeLib):
    """todo-2-28 gap-fix-1 (G7): a PRE-2-28 library — the cache ABI present, ffkggml_cache_new_ex
    ABSENT. Additive means additive: the default tier config must still bind through the OLD
    symbol; tier knobs against it must fail fast NAMING the missing symbol."""
    ff_has_cache_new_ex = False

    def ffkggml_cache_new_ex(self, *args):   # calling it would be the G7 bug
        raise AssertionError("pre-2-28 lib: ffkggml_cache_new_ex must not be called")


def _mm_act(activation_fn):
    return ModelMetadata(
        hidden_size=2048, ffn_intermediate_size=512, activation_fn=activation_fn,
        activation_dtype=torch.float32, quant_scheme="q4_k_m", n_experts_per_layer=256)


@pytest.mark.parametrize("activation, expect", [("relu_sqr", "ungated"), ("silu", "gated_separate")])
def test_cache_startup_success_derives_layout(monkeypatch, activation, expect):
    """gap-fix-1 F2: the cache SUCCESS path — cache_new returns a handle, readiness is reached,
    and the per-layer FFN layout is derived from the (swarm-declared, cache_new-validated)
    activation. This is the uncovered member the 793 suite never hit: its cache cells cover the
    fail-fast GUARDS (they raise before bind), never a bound cache reaching _ready. With the no-arg
    _derive_layout_by_layer() bug this load() TypeError'd post-handle/pre-ready; the fix passes the
    activation, so an ungated (relu²) lane derives 'ungated', a gated one 'gated_separate'.

    Drives a fake C ABI (no native lib): the cache handle is faked, so /nonexistent shards are
    never read. Both derivation branches are exercised (relu² -> ungated, silu -> gated_separate)."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    import ff_backends.ggml_cpu as mod
    fake = _FakeLib()
    monkeypatch.setattr(mod, "_LIB", fake)
    cfg = BackendConfig(
        expert_shard_root="/nonexistent/shards",
        expert_assignment=[(LAYER, e) for e in range(N)],
        model_metadata=_mm_act(activation), resource_hints={"num_threads": 4, "device_id": 0})
    b = GgmlCudaBackend(cfg)
    b.load()
    assert fake.cache_new_calls == 1                       # the cache handle was actually bound
    assert b._cache == 0xCACE01 and b._set is None          # cache mode, not the whole-set path
    assert b.ready() is True                                # readiness REACHED (the bug's crash point)
    assert b._layout_by_layer == {LAYER: expect}            # layout DERIVED from the activation
    # describe() surfaces the derived map — the schema-2 per-lane effective layout source.
    assert b.describe().ffn_layout_by_layer == {LAYER: expect}


def test_old_lib_default_tier_falls_back_to_cache_new(monkeypatch):
    """todo-2-28 gap-fix-1 (G7): a pre-2-28 library (no ffkggml_cache_new_ex) with the DEFAULT tier
    config binds through the OLD ffkggml_cache_new — the whole cache ABI stays usable (additive
    means additive; the old one-probe lump marked it all unavailable)."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    monkeypatch.delenv("FF_KCACHE_RAM_BUDGET_BYTES", raising=False)
    monkeypatch.delenv("FF_KCACHE_O_DIRECT", raising=False)
    import ff_backends.ggml_cpu as mod
    fake = _FakeOldLib()
    monkeypatch.setattr(mod, "_LIB", fake)
    cfg = BackendConfig(
        expert_shard_root="/nonexistent/shards",
        expert_assignment=[(LAYER, e) for e in range(N)],
        model_metadata=_mm_act("silu"), resource_hints={"num_threads": 4, "device_id": 0})
    b = GgmlCudaBackend(cfg)
    b.load()
    assert fake.cache_new_calls == 1 and fake.cache_new_ex_calls == 0   # OLD symbol used, _ex never
    assert b.ready() is True


def test_old_lib_with_tier_knobs_fails_named(monkeypatch):
    """todo-2-28 gap-fix-1 (G7): tier knobs against a pre-2-28 library fail fast NAMING the missing
    symbol (never a silent unconditional _ex call = AttributeError mid-load)."""
    monkeypatch.setenv("FF_KCACHE_LAYER_BYTES", "67108864")
    monkeypatch.setenv("FF_KCACHE_RAM_BUDGET_BYTES", "1048576")
    import ff_backends.ggml_cpu as mod
    fake = _FakeOldLib()
    monkeypatch.setattr(mod, "_LIB", fake)
    cfg = BackendConfig(
        expert_shard_root="/nonexistent/shards",
        expert_assignment=[(LAYER, e) for e in range(N)],
        model_metadata=_mm_act("silu"), resource_hints={"num_threads": 4, "device_id": 0})
    b = GgmlCudaBackend(cfg)
    with pytest.raises(BackendLoadError, match="ffkggml_cache_new_ex"):
        b.load()


def test_derive_layout_requires_activation_arg():
    """gap-fix-1 F2 forced-FAIL negative: _derive_layout_by_layer REQUIRES the activation — the
    exact contract the :516 no-arg call violated. A no-arg call is a TypeError (pinning the bug
    so a future no-arg regression fails loudly rather than at cache-startup)."""
    b = GgmlCudaBackend(_cfg())
    b._loaded_experts = [(LAYER, 0)]
    with pytest.raises(TypeError):
        b._derive_layout_by_layer()                         # missing required 'activation'
    assert b._derive_layout_by_layer("relu_sqr") == {LAYER: "ungated"}


def test_pinned_abi_bound_when_lib_present():
    """D-197 (pinned static-residency mode): a current libffkggml exposes the pinned ABI tier (ff_has_pinned_abi True).
    SKIP-free assertion of the capability flag when the lib is loadable; else a declared skip."""
    if not _lib_available():
        pytest.skip("DECLARED SKIP: libffkggml absent")
    import ff_backends.ggml_cpu as mod
    assert mod._lib().ff_has_pinned_abi is True


def test_cache_off_backend_has_no_cache_handle():
    """AC-9: absent the knob, a constructed backend carries no cache state."""
    b = GgmlCudaBackend(_cfg())
    assert b._cache is None and b._cache_cfg is None
    assert b.cache_stats_json() is None


# --- todo-2-3a (D-201 (kggml host-residency ABI)) residency config surface (no native lib; parse layer only) ---------

def test_residency_default_legacy(monkeypatch):
    """Unset FF_KGGML_RESIDENCY resolves to legacy/off (AC: the exact current behavior)."""
    code, name, drop = GgmlCpuBackend._resolve_residency_config()
    assert code == 0 and name == "legacy" and drop is False


def test_residency_modes_parse(monkeypatch):
    """Each valid mode maps to its facade code (own FF_KGGML_* namespace, disjoint from FF_KCACHE_*)."""
    for name, code in {"legacy": 0, "prefault": 1, "mlock-best-effort": 2, "mlock-required": 3}.items():
        monkeypatch.setenv("FF_KGGML_RESIDENCY", name)
        assert GgmlCpuBackend._resolve_residency_config()[:2] == (code, name)


def test_residency_bad_mode_fails_fast(monkeypatch):
    """A garbage residency mode is a strict fail-fast (lesson-57), never a silent legacy coerce."""
    monkeypatch.setenv("FF_KGGML_RESIDENCY", "mlock")   # not a valid mode
    with pytest.raises(BackendLoadError, match="FF_KGGML_RESIDENCY must be one of"):
        GgmlCpuBackend._resolve_residency_config()


@pytest.mark.parametrize("val", ["", " ", "\t", "   "])
def test_residency_empty_or_whitespace_fails_fast(monkeypatch, val):
    """gap-fix-1 A-F5: a set-but-EMPTY/whitespace FF_KGGML_RESIDENCY is a fail-fast config error
    naming the enum — it must NOT silently coerce to legacy (the exact empty-string hole the rider
    closed in FF_KCACHE_PINNED). Only UNSET means off (proven by test_residency_default_legacy)."""
    monkeypatch.setenv("FF_KGGML_RESIDENCY", val)
    with pytest.raises(BackendLoadError, match="FF_KGGML_RESIDENCY must be one of"):
        GgmlCpuBackend._resolve_residency_config()


def test_residency_unset_stays_legacy(monkeypatch):
    """gap-fix-1 A-F5 companion: UNSET stays legacy (the empty-string rejection must not snare it)."""
    monkeypatch.delenv("FF_KGGML_RESIDENCY", raising=False)
    assert GgmlCpuBackend._resolve_residency_config()[:2] == (0, "legacy")


def test_residency_whitespace_padded_mode_ok(monkeypatch):
    """A valid mode with surrounding whitespace strips to the mode (unset vs empty is the only
    axis that changed; a real value stays accepted)."""
    monkeypatch.setenv("FF_KGGML_RESIDENCY", "  mlock-required  ")
    assert GgmlCpuBackend._resolve_residency_config()[:2] == (3, "mlock-required")


@pytest.mark.parametrize("val", ["1"])
def test_drop_after_load_strict_01(monkeypatch, val):
    """FF_KGGML_DROP_AFTER_LOAD is strict 0/1; a bare/garbage/EMPTY value fails fast (A-F5:
    the empty-string "" is rejected too — it already shared the strict pattern, now pinned)."""
    monkeypatch.setenv("FF_KGGML_DROP_AFTER_LOAD", val)
    assert GgmlCpuBackend._resolve_residency_config()[2] is True
    for bad in ("yes", "", " ", "2"):
        monkeypatch.setenv("FF_KGGML_DROP_AFTER_LOAD", bad)
        with pytest.raises(BackendLoadError, match="FF_KGGML_DROP_AFTER_LOAD must be"):
            GgmlCpuBackend._resolve_residency_config()


def test_residency_abi_bound_when_lib_present():
    """D-201 (kggml host-residency ABI): a current libffkggml exposes the residency ABI tier (ff_has_residency_abi True)."""
    if not _lib_available():
        pytest.skip("DECLARED SKIP: libffkggml absent")
    import ff_backends.ggml_cpu as mod
    assert mod._lib().ff_has_residency_abi is True


def test_cache_stats_json_retries_on_outgrew(monkeypatch):
    """todo-2-25 gap-fix-1 F2: the wrapper's two-call stats protocol must RETRY-ON-OUTGREW. A live
    mover can grow the JSON between the size query and the fill; the C-API returns the TRUE current
    length on the fill, so the wrapper must honor it (refill at the reported length) rather than return
    a capture truncated to the stale cap. Fake lib: the fill sees a GROWN json (len(J1) > len(J0)) —
    the pre-fix single-fill wrapper returned J1 truncated to len(J0); the fixed one returns full J1."""
    import ff_backends.ggml_cpu as g

    J0 = '{"device":"CPU","layers":[]}'
    J1 = '{"device":"CPU","layers":[{"layer":6,"lookups":123456789,"hit_rate":0.333333}]}'
    assert len(J1) > len(J0)

    class FakeLib:
        def __init__(self, jsons):
            self.jsons = jsons
            self.calls = 0

        def ffkggml_cache_stats_json(self, cache, out, cap):
            cur = self.jsons[min(self.calls, len(self.jsons) - 1)]
            self.calls += 1
            if out is None:                      # size query
                return len(cur)
            out.value = cur.encode()[: cap - 1]  # fill: copy min(len,cap-1), TRUNCATING if it outgrew
            return len(cur)                      # return the TRUE current length (may exceed cap-1)

    # call0 size-query -> J0; call1 fill sees the GROWN J1 (outgrew len(J0)); call2 fill -> stable J1 fits.
    fake = FakeLib([J0, J1, J1, J1, J1])
    b = object.__new__(g.GgmlCpuBackend)
    b._cache = object()                          # truthy sentinel -> not the cache-off path
    monkeypatch.setattr(g, "_LIB", fake)

    got = b.cache_stats_json()
    assert got == J1, f"wrapper must retry-on-outgrew and return the COMPLETE grown JSON, got {got!r}"
    assert len(got) == len(J1) and got.endswith("}"), "the returned snapshot is complete, not truncated"


def test_read_dispatch_witness_retries_on_outgrew(monkeypatch):
    """todo-2-20f gap-fix-2 R2: the dispatch-witness reader's two-call protocol must RETRY-ON-OUTGREW,
    exactly like cache_stats_json. The witness is process-global; a concurrent compute() can bump the
    counts (widening the JSON — e.g. mirror_count 999->1000 adds a digit) BETWEEN the size query and the
    fill, so a single fill sized from the stale query truncates mid-structure → invalid JSON. Fake lib:
    the fill sees a GROWN json (len(J1) > len(J0)); the pre-fix single-fill reader returned J1 truncated
    to len(J0), the fixed one refills at the reported length and returns complete J1."""
    import ff_backends.ggml_cpu as g

    J0 = '{"mirror_count":9,"reuse_count":0,"last_layer":1,"last_reuse":true}'
    J1 = '{"mirror_count":1530,"reuse_count":15,"last_layer":25,"last_reuse":true}'
    assert len(J1) > len(J0)   # more digits in the counts -> the JSON widened between the two calls

    class FakeLib:
        ff_has_dispatch_witness_abi = True

        def __init__(self, jsons):
            self.jsons = jsons
            self.calls = 0

        def ffkggml_dispatch_witness_json(self, out, cap):
            cur = self.jsons[min(self.calls, len(self.jsons) - 1)]
            self.calls += 1
            if out is None:                      # size query
                return len(cur)
            out.value = cur.encode()[: cap - 1]  # fill: copy min(len,cap-1), TRUNCATING if it outgrew
            return len(cur)                      # return the TRUE current length (may exceed cap-1)

    # call0 size-query -> J0; call1 fill sees the GROWN J1 (outgrew len(J0)); call2 fill -> stable J1 fits.
    fake = FakeLib([J0, J1, J1, J1, J1])
    b = object.__new__(g.GgmlCpuBackend)

    got = b._read_dispatch_witness(fake)
    assert got == J1, f"reader must retry-on-outgrew and return the COMPLETE grown witness JSON, got {got!r}"
    assert got.endswith("}") and '"last_reuse":true' in got, "the returned witness is complete, not truncated"
    # sanity: the OLD single-fill reader would have returned J1 truncated to len(J0) -> invalid JSON.
    import json
    json.loads(got)   # must parse — a torn read would raise here
