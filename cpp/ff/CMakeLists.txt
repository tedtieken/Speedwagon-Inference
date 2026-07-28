# Speedwagon v0 — ff_core CMake unit (todo-1 scaffolding).
#
# This directory is added ONLY from the fork's guarded flag-on path
# (add_subdirectory(../ff) inside `if (LLAMA_SPEEDWAGON)`), so nothing here is
# configured, fetched, or compiled in a stock (flag-off) build. See
# IMPLEMENTATION_DECISIONS.md D-002 (attachment), D-004 (ZeroMQ acquisition),
# D-005 (test framework).
#
# Pins (verified reachable 2026-07-03; see D-004):
#   libzmq  v4.3.5  -> static target `libzmq-static`
#   cppzmq  v4.10.0 -> header-only (zmq.hpp), consumed by include dir only

cmake_minimum_required(VERSION 3.16)

# ============================================================================
# ff_ghost — the ghost-tensor loader support library (todo-7 / T5).
#
# Zmq-FREE (ghost §9 "no new external dependencies"): stdlib + ggml public
# headers only. Linked PRIVATE into libllama by the fork's guarded CMake hook so
# the loader's thin guarded call sites resolve `ff::ghost_*`. Defined BEFORE the
# ZeroMQ block so it is unmistakably independent of zmq (D-037 (ff_ghost placement) / hld D1). Under
# BUILD_SHARED_LIBS=ON its objects land inside libllama.so (lesson-2 — the
# symbol sweeps in ci.sh assert `_ZN2ff` present there flag-on / absent flag-off).
# ============================================================================
add_library(ff_ghost STATIC
    src/ghost/metadata.cpp
    src/ghost/classify.cpp
    src/ghost/state.cpp
    src/ghost/live.cpp        # todo-2-5: live-load synthesis + one-shot override (fifth disposition)
)
target_include_directories(ff_ghost PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# ggml/gguf public headers (and, transitively, the symbols at libllama link time).
target_link_libraries(ff_ghost PUBLIC ggml)
target_compile_features(ff_ghost PUBLIC cxx_std_17)
# -fPIC so ff_ghost objects can be linked into the shared libllama.
set_target_properties(ff_ghost PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# ff_seam — the Seam patch-point support library (todo-8 / T6).
#
# Zmq-FREE (seam §9, same D-036 (flag widening) / D-037 (ff_ghost placement) boundary
# as ff_ghost): stdlib + ggml public
# headers + ff/ghost.h only. Linked PRIVATE into libllama by the fork's guarded CMake
# hook so the four guarded patch points resolve `ff::seam_*`. Depends on ff_ghost for
# is_ghost_tensor/ghost_state (PP3 + planless fallback). -fPIC so its objects can land
# inside the shared libllama.so (the ci.sh `_ZN2ff` sweeps cover it).
# ============================================================================
add_library(ff_seam STATIC
    src/seam/state.cpp
    src/seam/validate.cpp
    src/seam/callback.cpp
)
target_include_directories(ff_seam PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ff_seam PUBLIC ggml ff_ghost)
target_compile_features(ff_seam PUBLIC cxx_std_17)
set_target_properties(ff_seam PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# ff_kcpp — the naive native fp32 expert-FFN kernel + `.gguf_ff` loader (T21; see D-105 (no-mmap mlock flag)).
#
# Zmq-FREE (ggml public headers only, same D-037 (zmq-free loader) boundary as ff_ghost/ff_seam): a C++ shard
# loader (gguf reader + dequant-to-fp32 via ggml type traits) + an ExpertBackend-faithful fp32
# compute mirroring the shipped pytorch_cpu math. The K_cpp datum of the T21 kernel verdict and
# the seed of the todo-10 fused kernel. -fPIC so it can be linked into executable-side tools
# (ff-worker-cpp, the inproc receiver, and the U-1/U-2 unit tests). OpenMP if available (the
# kernel parallelizes each GEMV over its output dim — deterministic; see ff/kcpp.h).
# ============================================================================
find_package(OpenMP QUIET)
find_package(Threads REQUIRED)
add_library(ff_kcpp STATIC src/profile/kcpp.cpp)
target_include_directories(ff_kcpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ff_kcpp PUBLIC ggml)
if (OpenMP_CXX_FOUND)
    target_link_libraries(ff_kcpp PUBLIC OpenMP::OpenMP_CXX)
endif()
target_compile_features(ff_kcpp PUBLIC cxx_std_17)
set_target_properties(ff_kcpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# ff_kggml — the head's OWN ggml-Q4 routed-expert kernel, remote (T23; hld D1).
#
# Zmq-FREE (ggml public headers only, same D-037 (zmq-free loader library) boundary as ff_kcpp / bench-ff-kggml): a
# RAW-quantized `.gguf_ff` shard assembler (per-layer 3-D Q4_K/Q6_K tensors, NO dequant) + the
# build_moe_ffn mirror graph (ggml_mul_mat_id). Links ggml (which transitively provides the
# ggml-cpu online-repack symbol ggml_backend_cpu_repack_buffer_type, as bench-ff-kggml does).
# -fPIC so it links into the worker + inproc receiver + the U-tests.
# ============================================================================
# todo-2-20f (SI-035): the fork's EXTRACTED MoE-FFN builder (ff_build_moe_ffn) is compiled here
# WITHOUT LLAMA_SPEEDWAGON — so the Seam block vanishes and the TU is pure ggml (no ff::seam / no
# llama-runtime symbol reaches libffkggml; verified by ci.sh stage-5's zmq/symbol sweeps). This is
# the ONE fork-tree source the worker links; the fork headers it pulls (llama-graph.h et al.) are
# type/enum-only (llm_ffn_op_type, llm_arch, the gating enum) — the shallow coupling SI-035 papers.
set(FF_FORK_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
set(FF_FORK_INC ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/include)
# todo-2-28 (D-236 (colibri uring.h reader)/D-237 (tier model)): tier_io.cpp — the batched positioned reader behind the NVMe storage
# tier — compiles into ff_kggml (packet §4). Its io_uring engine is the vendored colibri header
# (third_party/colibri/uring.h, Apache-2.0, header-only raw syscalls — NO -luring); the src/profile
# dir carries tier_io.h (kcache.cpp includes it as a sibling). The colibri dir is PRIVATE so the
# Apache-2.0 boundary stays crisp (our tree is MIT; the copied file lives in one labeled place).
add_library(ff_kggml STATIC src/profile/kggml.cpp src/profile/tier_io.cpp ${FF_FORK_SRC}/llama-graph-moe.cpp)
target_include_directories(ff_kggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(ff_kggml PRIVATE ${FF_FORK_SRC} ${FF_FORK_INC}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/colibri
    ${CMAKE_CURRENT_SOURCE_DIR}/src/profile)
target_link_libraries(ff_kggml PUBLIC ggml)
target_compile_features(ff_kggml PUBLIC cxx_std_17)
set_target_properties(ff_kggml PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# ff_kcache — the per-layer hot-expert VRAM cache (todo-2-23; D-168 (HotExpertCache authority in C++)..D-173 (additive cache C ABI)).
#
# A cache MODE layered ABOVE the todo-2-6 ggml_cuda whole-set-resident worker (composes
# ff_kggml's ExpertSet/Compute/compute_request; never forks them). Zmq-FREE (ggml public
# headers only, the ff_kggml / bench-ff-kggml zero-fork-edit precedent). -fPIC so it links
# into the shared facade + the hermetic unit binary + the bench tool. Threads for the mover.
# ============================================================================
# todo-2-29 (D-238 (placement policy)): roster_policy.cpp — the partial-residency placement POLICY (the 256-token ring,
# the cost-aware admission threshold + 25% hysteresis, the versioned JSON heatmap persistence). Its
# own worker-side unit (the tier_io precedent); NOT the fork, NOT a 2-28 seam. Compiled into ff_kcache
# and installed on the §9 seams from HotExpertCache::init (partial_mode_ + FF_KCACHE_HEATMAP gated).
# todo-2-30 (D-246 (prediction architecture)): roster_predict.cpp — the PREDICTION + ROSTER-BUILDING layer (Predictor/Belief,
# RosterBuilder/RosterSource/TargetRoster; HeatmapPredictor, ChainPredictor, GreedyBenefitBuilder,
# CompositeBuilder, StaticRosterSource). roster_prefetch.cpp — the PrefetchExecutor (own thread + own
# TierIo, add-only reconcile, waste accounting). Both are 2-30's OWN worker-side code (the tier_io /
# roster_policy precedent); NOT the fork, NOT a 2-28/2-29 seam they consume. Additive-only.
add_library(ff_kcache STATIC src/profile/kcache.cpp src/profile/roster_policy.cpp
            src/profile/roster_predict.cpp src/profile/roster_prefetch.cpp)
target_include_directories(ff_kcache PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# roster_policy.h lives beside kcache.cpp in src/profile (kcache.cpp includes it as a sibling).
target_include_directories(ff_kcache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/profile)
target_link_libraries(ff_kcache PUBLIC ff_kggml ggml Threads::Threads)
target_compile_features(ff_kcache PUBLIC cxx_std_17)
set_target_properties(ff_kcache PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ============================================================================
# libffkggml — the extern "C" facade SHARED lib (todo-2-15; productize ggml_cpu).
#
# Wraps ff_kggml's ExpertSet/Compute/compute_request in an opaque-handle C ABI so the
# packaged PYTHON ff-worker can host the head's ggml-Q4 kernel IN-PROCESS via ctypes and
# register it as backend kind `ggml_cpu` in ff_backends.BACKENDS — the
# D-122 (startup BACKENDS-registry dispatch) point, previously N/A-declared "the Python
# ff-worker cannot host it", now closed.
# Zero fork edits: this facade + target live in cpp/ff/ (NOT cpp/ff_llama.cpp/). Zmq-FREE:
# links ff_kggml + ggml only (both zmq-free), so ci.sh stage-5's zmq-leak sweep over every
# *.so under build-ff-on stays green. $ORIGIN rpath so the loaded .so finds its sibling
# libggml.so in the same bin/ dir at ctypes.CDLL time (packaged-locate policy, D-144 (libffkggml shared-lib + locate policy)).
# ============================================================================
add_library(ffkggml SHARED src/profile/ffkggml_capi.cpp)
target_include_directories(ffkggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ffkggml PRIVATE ff_kcache ff_kggml ggml)
target_compile_features(ffkggml PRIVATE cxx_std_17)
set_target_properties(ffkggml PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN")

# --- ZeroMQ via FetchContent, pinned, static, build-tree-local (nothing installed) ---
include(FetchContent)

# libzmq build knobs — no tests/tools/docs/drafts; static only. Set as cache vars
# BEFORE MakeAvailable so libzmq's own option()s pick them up.
set(BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED     OFF CACHE BOOL "" FORCE)
set(BUILD_STATIC     ON  CACHE BOOL "" FORCE)
set(WITH_PERF_TOOL   OFF CACHE BOOL "" FORCE)
set(WITH_DOCS        OFF CACHE BOOL "" FORCE)
set(ENABLE_DRAFTS    OFF CACHE BOOL "" FORCE)
set(ENABLE_CPACK     OFF CACHE BOOL "" FORCE)
set(ENABLE_CURVE     OFF CACHE BOOL "" FORCE)
set(WITH_TLS         OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    libzmq
    GIT_REPOSITORY https://github.com/zeromq/libzmq.git
    GIT_TAG        v4.3.5   # commit 622fc6dde99ee172ebaa9c8628d85a7a1995a21d
    GIT_SHALLOW    TRUE
)

# cppzmq is a single header (zmq.hpp). We deliberately do NOT add_subdirectory it —
# its CMake wants an installed/exported ZeroMQ package. Point SOURCE_SUBDIR at a
# nonexistent path so MakeAvailable downloads the source but skips configuring it;
# we then consume ${cppzmq_SOURCE_DIR} as an include directory.
FetchContent_Declare(
    cppzmq
    GIT_REPOSITORY https://github.com/zeromq/cppzmq.git
    GIT_TAG        v4.10.0  # commit c94c20743ed7d4aa37835a5c46567ab0790d4acc
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  _ff_headers_only_no_configure_
)

FetchContent_MakeAvailable(libzmq cppzmq)

# --- ff_core: the FF library that genuinely links libzmq. Now also the REOP dispatch
#     stack (todo-9 / T8): Planner + Dispatcher + Scheduler + the wire codec. Executable
#     -side only (NEVER linked into libllama — libllama stays zmq-free, D-036 (flag widening) boundary).
#     Needs ggml public headers (dispatch.h -> ff/seam.h -> ggml.h; reop_wire.h ->
#     ggml.h) — satisfied via the ggml target the same way ff_ghost/ff_seam get it.
add_library(ff_core STATIC
    src/ff_build_info.cpp
    src/core/reop_wire.cpp
    src/core/ffsw_wire.cpp      # todo-11 / T10: FFSW codec + validate_plan + utf8_valid
    src/core/net.cpp
    src/core/planner.cpp
    src/core/dispatcher.cpp
    src/core/scheduler.cpp
    src/core/telemetry.cpp      # todo-11 / T10: TelemetryPublisher (PUB channel)
)
target_include_directories(ff_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${cppzmq_SOURCE_DIR}
)
target_link_libraries(ff_core PUBLIC libzmq-static ggml)
target_compile_features(ff_core PUBLIC cxx_std_17)
target_compile_definitions(ff_core PUBLIC LLAMA_SPEEDWAGON)

# --- ff_provision: the reusable seam CONTROL/PROVISIONING unit (todo-2-32, D-278 (reusable ff_provision unit)).
#     The provisioning that was inline in ff-head's main() — Dispatcher bring-up + plan-sync
#     REP control thread + ModelFacts assembly + live-ghost arming + ff::seam_install —
#     lifted into a library ff-head AND the seam-enabled frontends (_ff_llama-cli /
#     _ff_llama-server) both link, so provisioning is SHARED, not copy-pasted. Unlike ff_core
#     it reaches into llama_model_* + ff_ghost/ff_seam, so it links `llama` — hence a SEPARATE
#     target (ff_core stays llama-free so test-ff-smoke links it without libllama). Executable
#     -side only: NEVER linked into libllama (zmq rides in transitively through ff_core).
add_library(ff_provision STATIC src/core/provision.cpp)
target_include_directories(ff_provision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# llama-ext.h (llama_model_n_expert) is PRIVATE to the fork's src/ — same include the ff-head
# and 4.3 exec tests reach for. PRIVATE: only provision.cpp needs it, not ff_provision consumers.
target_include_directories(ff_provision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
target_link_libraries(ff_provision PUBLIC llama ff_core ff_seam ff_ghost ggml)
target_compile_features(ff_provision PUBLIC cxx_std_17)
target_compile_definitions(ff_provision PUBLIC LLAMA_SPEEDWAGON)

# --- ctest smoke test (framework decision D-005: ctest, label "ff") ---
# enable_testing() here guarantees the FF tests register even if the fork was
# configured with LLAMA_BUILD_TESTS=OFF; calling it again is harmless.
enable_testing()

add_executable(test-ff-smoke tests/test-ff-smoke.cpp)
target_link_libraries(test-ff-smoke PRIVATE ff_core)
# Keep the expected-version assertion in sync with the libzmq pin above (D-004).
target_compile_definitions(test-ff-smoke PRIVATE
    FF_EXPECTED_ZMQ_MAJOR=4
    FF_EXPECTED_ZMQ_MINOR=3
)

add_test(NAME test-ff-smoke COMMAND test-ff-smoke)
set_tests_properties(test-ff-smoke PROPERTIES LABELS "ff")

# ============================================================================
# Group 4.2 — ghost tensor loader tests (todo-7 / T5). Labels: ff, ff-4.2.
# These link the patched libllama + ff_ghost and load real `ff split` heads.
# Artifacts are (re)generated by a FIXTURES_SETUP test so even a bare
# `ctest -L ff-4.2` is self-contained; ci.sh also generates them explicitly.
# ============================================================================
set(FF42_ARTIFACT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.ff42-artifacts"
    CACHE PATH "Directory holding the generated group-4.2 GGUF fixtures")
set(FF42_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_executable(test-ff-ghost-load   tests/test-ff-ghost-load.cpp)
add_executable(test-ff-ghost-reject tests/test-ff-ghost-reject.cpp)
add_executable(test-ff-ghost-unit   tests/test-ff-ghost-unit.cpp)
foreach(_t test-ff-ghost-load test-ff-ghost-reject test-ff-ghost-unit)
    target_link_libraries(${_t} PRIVATE llama ff_ghost)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_features(${_t} PRIVATE cxx_std_17)
endforeach()

# --- todo-2-5 live-load synthesis + fifth-disposition unit tier -------------
# Gate-0.1 (override drives parse_and_validate with NO fork call-site change),
# L-SYNTH (synthesized set == baked head_ghost set), L-INTENT (one-shot/path-bound
# lifecycle), L-STOCK-UNCHANGED, L-MMAP policy, L-PREFILL. ff_ghost + gguf only
# (NO libllama: it calls ff::synthesize_live_ghost_state + ff::parse_and_validate
# and reads the fixture GGUFs with gguf_init_from_file — no model load). Reuses the
# .ff42-artifacts toy_source.gguf + head_ghost.gguf_ff pair (same source, so the
# metadata-identity comparison is exact).
add_executable(test-ff-ghost-live tests/test-ff-ghost-live.cpp)
target_link_libraries(test-ff-ghost-live PRIVATE ff_ghost)
target_include_directories(test-ff-ghost-live PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_features(test-ff-ghost-live PRIVATE cxx_std_17)

# End-to-end: a REAL live-load of a stock `.gguf` through the generic fork path,
# forced non-mmap (§C2), asserting the live GhostState == the split head's
# (Gate-0.1 airtight + Gate-2). Links libllama like the other whole-file loaders.
add_executable(test-ff-ghost-live-load tests/test-ff-ghost-live-load.cpp)
target_link_libraries(test-ff-ghost-live-load PRIVATE llama ff_ghost)
target_include_directories(test-ff-ghost-live-load PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_features(test-ff-ghost-live-load PRIVATE cxx_std_17)

# todo-2-5 BLOCKER-1 L-CLASSIFY: C++/Python classifier equivalence over the committed
# golden (generated from the Python split authority; a pytest drift test keeps it fresh).
add_executable(test-ff-classify-equiv tests/test-ff-classify-equiv.cpp)
target_link_libraries(test-ff-classify-equiv PRIVATE ff_ghost)
target_compile_features(test-ff-classify-equiv PRIVATE cxx_std_17)
# The ghost-ctx ownership is pinned two complementary ways:
#  (a) ci.sh stage-5a — a SUBPROCESS smoke greps the flag-on head_ghost fit-probe's
#      output for memory_breakdown's GGML_ASSERT(bufs.size() == 1); it must be ABSENT
#      (the ghost ctx must NOT enter pimpl->ctxs_bufs; Bug-1/gap-fix-1).
#  (b) the in-process ff-4.2.1b no_alloc leg below (test_head_ghost_no_alloc_registers)
#      pins review-2 Bug 3: the ghost state must be published ACROSS stock's
#      `if (ml.no_alloc) return true;` early return, else the ghost ctx is freed with
#      the loader while tensors_by_name still aliases it (use-after-free).
# Traced endpoint (review-2 correction, NOT inferred): post-fix the flag-on fit-probe
# COMPLETES with no abort — the no_alloc load registers the ghost state and
# graph_reserve builds the MoE graph on live ghost descriptors (graph-build plans
# allocation, never reads ghost data; there is no ghost §4 sharp-edge abort here).
# See D-047 (out-of-band ghost-context ownership)'s dated correction + the todo-7
# lab-notes handoff. See scripts/ci.sh.

# Fixture-generation setup test (idempotent; uv is self-contained).
add_test(NAME ff-4.2-setup
         COMMAND bash "${FF42_REPO_ROOT}/scripts/gen_ff42_artifacts.sh" "${FF42_ARTIFACT_DIR}")
set_tests_properties(ff-4.2-setup PROPERTIES LABELS "ff;ff-4.2" FIXTURES_SETUP ff42-artifacts)

macro(ff42_test name)
    add_test(NAME ${name} COMMAND ${ARGN})
    set_tests_properties(${name} PROPERTIES LABELS "ff;ff-4.2" FIXTURES_REQUIRED ff42-artifacts)
endmacro()

# --- positive loads ---------------------------------------------------------
ff42_test(ff-4.2.1-positive-loads       test-ff-ghost-load ${FF42_ARTIFACT_DIR})
ff42_test(ff-4.2.11-mtp-and-units       test-ff-ghost-unit ${FF42_ARTIFACT_DIR})
# todo-2-5 live-load: ctest names use the `ff-2-5-` prefix (the todo-numbering
# convention). The PN-8 gate selects them with `ctest -R "ff-2-5-" --no-tests=error`
# (an empty match is RED, never a silent green). Rides the ff42-artifacts fixture.
ff42_test(ff-2-5-ghost-live             test-ff-ghost-live ${FF42_ARTIFACT_DIR})
ff42_test(ff-2-5-ghost-live-load        test-ff-ghost-live-load ${FF42_ARTIFACT_DIR})
# L-CLASSIFY equivalence: consumes the committed golden vector (no model fixture).
add_test(NAME ff-2-5-classify-equiv
         COMMAND test-ff-classify-equiv ${CMAKE_CURRENT_SOURCE_DIR}/tests/vectors/classify_golden.txt)
set_tests_properties(ff-2-5-classify-equiv PROPERTIES LABELS "ff;ff-4.2")

# --- rejection matrix: one add_test per row (file;branch). ------------------
# Format below: <ctest-name> <fixture-file> <expected-branch-id>.
set(FF42_REJECT
    "ff-4.2.10-shard-to-loader|real_shard.gguf_ff|file_kind_expert_shard"
    "ff-4.2.10-shard-renamed-gguf|real_shard_renamed.gguf|file_kind_expert_shard"
    "ff-4.2.10-unknown-kind|n03_kind_unknown.gguf_ff|file_kind_unknown"
    "ff-4.2.10-kind-missing|n01_kind_missing.gguf_ff|file_kind_missing"
    "ff-4.2.x-kind-wrong-type|n05_kind_wrong_type.gguf_ff|file_kind_wrong_type"
    "ff-4.2.x-schema-999|n06_schema_999.gguf_ff|schema_version_unsupported"
    "ff-4.2.x-schema-first|n06b_schema_first.gguf_ff|schema_version_unsupported"
    "ff-4.2.x-schema-missing|n07_schema_missing.gguf_ff|schema_version_wrong_type"
    "ff-4.2.c-contract-unknown|n22_contract_unknown.gguf_ff|canonical_contract_unknown"
    "ff-4.2.c-dense-id-missing|n23_dense_id_missing.gguf_ff|canonical_dense_head_id"
    "ff-4.2.c-bank-id-type|n24_bank_id_wrong_type.gguf_ff|canonical_expert_bank_id"
    "ff-4.2.c-role-prefill|n25_canonical_prefill.gguf_ff|canonical_role_mismatch"
    "ff-4.2.c-legacy-mixed|n26_ids_without_contract.gguf_ff|canonical_legacy_mixed"
    "ff-4.2.x-names-wrong-type|n08_names_wrong_type.gguf_ff|ghost_names_wrong_type"
    "ff-4.2.x-layers-wrong-type|n08b_layers_wrong_type.gguf_ff|ghost_layers_wrong_type"
    "ff-4.2.5-duplicate-name|n09_duplicate_name.gguf_ff|ghost_names_duplicate"
    "ff-4.2.x-bad-utf8-name|n10_bad_utf8_name.gguf_ff|ghost_names_bad_utf8"
    "ff-4.2.4-non-routed-name|n11_non_routed_name.gguf_ff|ghost_name_not_routed_expert"
    "ff-4.2.4-shexp-name|n11b_shexp_name.gguf_ff|ghost_name_not_routed_expert"
    "ff-4.2.x-name-not-in-ti|n12_name_not_in_ti.gguf_ff|ghost_name_not_in_tensor_info"
    "ff-4.2.x-offset-noncontig|n13_offset_noncontig.gguf_ff|raw:has offset"
    "ff-4.2.6-bidir-forward|n14_bidir_forward.gguf_ff|ghost_layer_bidirectional"
    "ff-4.2.6-bidir-backward|n15_bidir_backward.gguf_ff|ghost_layer_bidirectional"
    "ff-4.2.7-prefill-with-names|n16_prefill_with_names.gguf_ff|ghost_names_forbidden"
    "ff-4.2.7-prefill-with-layers|n17_prefill_with_layers.gguf_ff|ghost_layers_forbidden"
    "ff-4.2.x-headghost-empty-names|n18_headghost_empty_names.gguf_ff|ghost_names_required"
    "ff-4.2.x-headghost-empty-layers|n18b_headghost_empty_layers.gguf_ff|ghost_layers_required"
    "ff-4.2.11-range-negative|n19_range_negative.gguf_ff|ghost_layers_out_of_range"
    "ff-4.2.x-n-layers-missing|n21_n_layers_missing.gguf_ff|n_layers_missing"
)
foreach(_row IN LISTS FF42_REJECT)
    string(REPLACE "|" ";" _parts "${_row}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _file)
    list(GET _parts 2 _branch)
    ff42_test(${_name} test-ff-ghost-reject "${FF42_ARTIFACT_DIR}/${_file}" "${_branch}")
endforeach()

# ============================================================================
# Group 4.3 — Seam patch-point tests (todo-8 / T6). Labels: ff, ff-4.3.
# Four binaries (test-plan §A/§B/§C/§ZD): unit (no model), graph (build-only via
# llama_graph_reserve), exec (real llama_decode with mock Schedulers), zd (direct
# all-decline zero-drift E2E). All link the patched libllama + ff_seam and, for
# graph/exec/zd, load the .ff42-artifacts heads.
# ============================================================================
add_executable(test-ff-seam-unit  tests/test-ff-seam-unit.cpp)
add_executable(test-ff-seam-graph tests/test-ff-seam-graph.cpp)
add_executable(test-ff-seam-exec  tests/test-ff-seam-exec.cpp)
add_executable(test-ff-seam-zd    tests/test-ff-seam-zd.cpp)
foreach(_t test-ff-seam-unit test-ff-seam-graph test-ff-seam-exec test-ff-seam-zd)
    target_link_libraries(${_t} PRIVATE llama ff_seam)
    target_include_directories(${_t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
        # llama-ext.h (llama_graph_reserve + the guarded FF pass setter) is PRIVATE to
        # libllama; the graph/exec tests need it to build/inspect graphs and set pass.
        ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
    target_compile_definitions(${_t} PRIVATE LLAMA_SPEEDWAGON)
    target_compile_features(${_t} PRIVATE cxx_std_17)
endforeach()

macro(ff43_test name)
    add_test(NAME ${name} COMMAND ${ARGN})
    set_tests_properties(${name} PROPERTIES LABELS "ff;ff-4.3" FIXTURES_REQUIRED ff42-artifacts)
endmacro()

# unit needs no fixtures, but riding the setup fixture keeps a bare `ctest -L ff-4.3`
# self-contained (harmless — the setup is idempotent).
ff43_test(ff-4.3-unit  test-ff-seam-unit)
ff43_test(ff-4.3-graph test-ff-seam-graph ${FF42_ARTIFACT_DIR})
ff43_test(ff-4.3-exec  test-ff-seam-exec  ${FF42_ARTIFACT_DIR})
# §ZD direct all-decline zero-drift E2E (review-1 landed harness).
ff43_test(ff-4.3-zd    test-ff-seam-zd    ${FF42_ARTIFACT_DIR})

# ============================================================================
# Group 4.4 — Dispatcher-side REOP tests (todo-9 / T8). Labels: ff, ff-4.4.
# The codec + Planner/Scheduler units + mock-Receiver fault injection link ONLY ff_core
# (no llama, no ff_seam): they exercise the zmq-linked dispatch stack in isolation with
# in-process scripted REP peers (hld D12) on short tmpdir ipc:// endpoints. The live
# leg (test-ff-dispatch-live) is added below and additionally links llama + ff_seam.
# ============================================================================
add_executable(test-ff-reop-wire tests/test-ff-reop-wire.cpp)
add_executable(test-ff-dispatch  tests/test-ff-dispatch.cpp)
foreach(_t test-ff-reop-wire test-ff-dispatch)
    target_link_libraries(${_t} PRIVATE ff_core)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_features(${_t} PRIVATE cxx_std_17)
endforeach()

add_test(NAME ff-4.4.1-codec COMMAND test-ff-reop-wire)
set_tests_properties(ff-4.4.1-codec PROPERTIES LABELS "ff;ff-4.4")
add_test(NAME ff-4.4-dispatch COMMAND test-ff-dispatch)
# fault-injection deadlines are small (250-300ms) but ~30 rig setups run serially.
set_tests_properties(ff-4.4-dispatch PROPERTIES LABELS "ff;ff-4.4" TIMEOUT 180)

# --- live C++<->Python round-trip (todo-9 / T8, test-plan §4). Additionally links llama +
#     ff_seam (loads a head, installs the real Scheduler via seam_install, drives decode).
#     Needs llama-ext.h (llama_ff_set_pass) like the 4.3 exec tests.
add_executable(test-ff-dispatch-live tests/test-ff-dispatch-live.cpp)
target_link_libraries(test-ff-dispatch-live PRIVATE llama ff_seam ff_core)
target_include_directories(test-ff-dispatch-live PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
target_compile_definitions(test-ff-dispatch-live PRIVATE LLAMA_SPEEDWAGON)
target_compile_features(test-ff-dispatch-live PRIVATE cxx_std_17)

# Live legs ride label ff-4.4-live (also ff;ff-4.4). The shell wrapper generates artifacts,
# launches ff-worker subprocess(es), runs the binary, and tears down. 300s budget: torch
# import (~30-45s) x readiness + the crash leg's bounded panic wait.
set(FF44_LIVE "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run_ff44_live.sh")
foreach(_leg single split crash)
    add_test(NAME ff-4.4-live-${_leg}
             COMMAND bash "${FF44_LIVE}" ${_leg} $<TARGET_FILE:test-ff-dispatch-live> "${FF42_REPO_ROOT}")
    set_tests_properties(ff-4.4-live-${_leg} PROPERTIES LABELS "ff;ff-4.4;ff-4.4-live" TIMEOUT 300)
endforeach()

# ============================================================================
# Group 4.7 — ff seam control plane (todo-11 / T10). Labels: ff, ff-4.7.
#
#  * ff-head           : the head-session binary (hld D2/D10) — the E2E harness + T12 seed.
#  * test-ff-ffsw-wire : FFSW codec cross-impl + golden vectors (Phase B).
#  * test-ff-plan-sync : the §3.2 rejection matrix in-process over Python-built vectors +
#                        R8a / disp_send_timeout riders (Phase C + F).
#  * test-ff-telemetry : TelemetryPublisher structure + forced-HWM loss (Phase D).
# ============================================================================

# --- ff-head: the head-session binary. Exactly the test-ff-dispatch-live link shape
#     (llama + common(via llama) + ff_seam + ff_core) plus llama-ext.h (llama_ff_set_pass).
#     todo-2-22 (D-1): the PPL/KLD eval LOOP is a sibling TU (tools/ff_ppl_kld.cpp) linked
#     in here; its pure math lives header-only in tools/ff_ppl_kld.h (verbatim upstream lift,
#     D-2) so the V-1 unit tier below can link the header WITHOUT libllama.
add_executable(ff-head tools/ff_head.cpp tools/ff_ppl_kld.cpp)
target_link_libraries(ff-head PRIVATE llama ff_seam ff_core ff_provision)
target_include_directories(ff-head PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
target_compile_definitions(ff-head PRIVATE LLAMA_SPEEDWAGON)
target_compile_features(ff-head PRIVATE cxx_std_17)

# --- ff_core-only unit tests (no llama, no ff_seam): FFSW codec, validate_plan matrix,
#     telemetry publisher. Consume the committed Python-produced vectors under
#     cpp/ff/tests/vectors (Phase B/C cross-impl even at the unit level).
add_executable(test-ff-ffsw-wire tests/test-ff-ffsw-wire.cpp)
add_executable(test-ff-plan-sync tests/test-ff-plan-sync.cpp)
add_executable(test-ff-telemetry tests/test-ff-telemetry.cpp)
# rename-ff gap-fix (Opus M1): PRODUCER-level pin on the "ff: [token]" reason prefix —
# calls the real reject_reason()/Dispatcher panic/Scheduler-miss constructors so a fixture
# can never again pin a string the code does not emit.
add_executable(test-ff-reason-prefix tests/test-ff-reason-prefix.cpp)
foreach(_t test-ff-ffsw-wire test-ff-plan-sync test-ff-telemetry test-ff-reason-prefix)
    target_link_libraries(${_t} PRIVATE ff_core)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_features(${_t} PRIVATE cxx_std_17)
endforeach()

# SI-043: load real qwen3moe/qwen2moe/qwen35moe GGUFs without arming ghost
# state, then prove shared ff_provision uses llama.cpp's normalized MoE hparams.
add_executable(test-ff-provision-model-facts tests/test-ff-provision-model-facts.cpp)
target_link_libraries(test-ff-provision-model-facts PRIVATE ff_provision)
target_include_directories(test-ff-provision-model-facts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../ff_llama.cpp/src)
target_compile_features(test-ff-provision-model-facts PRIVATE cxx_std_17)

set(FF_VECTORS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vectors/ffsw_vectors.txt")
target_compile_definitions(test-ff-ffsw-wire PRIVATE FF_VECTORS_FILE="${FF_VECTORS}")
target_compile_definitions(test-ff-plan-sync PRIVATE FF_VECTORS_FILE="${FF_VECTORS}")

add_test(NAME ff-4.7-ffsw-wire COMMAND test-ff-ffsw-wire)
add_test(NAME ff-4.7-plan-sync COMMAND test-ff-plan-sync)
add_test(NAME ff-4.7-telemetry COMMAND test-ff-telemetry)
add_test(NAME ff-4.7-reason-prefix COMMAND test-ff-reason-prefix)
set_tests_properties(ff-4.7-ffsw-wire ff-4.7-plan-sync ff-4.7-telemetry ff-4.7-reason-prefix
                     PROPERTIES LABELS "ff;ff-4.7")
add_test(NAME ff-4.7-provision-model-facts-si043
         COMMAND test-ff-provision-model-facts
                 "${FF42_ARTIFACT_DIR}/toy_source.gguf"
                 "${FF42_ARTIFACT_DIR}/fixtures/toy_moe_shexp.gguf"
                 "${FF42_ARTIFACT_DIR}/qwen35moe_top8_source.gguf")
set_tests_properties(ff-4.7-provision-model-facts-si043 PROPERTIES
                     LABELS "ff;ff-4.7" FIXTURES_REQUIRED ff42-artifacts)

# --- E2E self-provisioning harness (Phase E, FF47-E1 killer assertion). Extends
#     run_ff44_live.sh: toy split -> 2 workers -> baseline (ff-head --facts) vs
#     self-provisioned (ff run) -> byte-identity. 300s budget (two sessions + torch).
set(FF47_E2E "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run_ff47_e2e.sh")
add_test(NAME ff-4.7-e2e
         COMMAND bash "${FF47_E2E}" $<TARGET_FILE:ff-head> "${FF42_REPO_ROOT}")
set_tests_properties(ff-4.7-e2e PROPERTIES LABELS "ff;ff-4.7;ff-4.7-live" TIMEOUT 360)

# --- T12 (D-H1): ff-head prompt/parity extension. Toy all-DECLINE head, no workers; proves
#     the additive prompt flags + D-014 (token-hash serialization) tokens-out + the guard-liveness rows (PN-6 can-fail
#     + defeat proofs). FIXTURES_REQUIRED so a bare `ctest -L ff-4.7` regenerates the head.
set(FF_HEAD_PROMPT "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run_ff_head_prompt.sh")
add_test(NAME ff-4.7-head-prompt
         COMMAND bash "${FF_HEAD_PROMPT}" $<TARGET_FILE:ff-head> "${FF42_REPO_ROOT}" "${FF42_ARTIFACT_DIR}")
set_tests_properties(ff-4.7-head-prompt PROPERTIES LABELS "ff;ff-4.7" FIXTURES_REQUIRED ff42-artifacts TIMEOUT 120)

# --- T13 D-084 (intercept-timeout knob): the --intercept-timeout-ms knob wiring, ctest arg-parse leg (no model).
#     Uses the --print-dispatcher-cfg introspection (which routes through make_dispatcher_cfg,
#     the same builder facts/wire modes use). PN-6 both halves: ENGAGE (flag sets both the
#     deadline and the rcvtimeo backstop to 60000) + DEFEAT (omitted -> the hardcoded 5000
#     default; toy/pass-1 paths unchanged). See hld H-2.
set(FF_HEAD_ICTO "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run_ff_head_intercept_timeout.sh")
add_test(NAME ff-4.7-head-intercept-timeout
         COMMAND bash "${FF_HEAD_ICTO}" $<TARGET_FILE:ff-head>)
set_tests_properties(ff-4.7-head-intercept-timeout PROPERTIES LABELS "ff;ff-4.7" TIMEOUT 60)

# --- T21 D-104 (profiling config): the --no-mmap/--mlock load flags, U-6. Engage/defeat via --print-load-cfg
#     introspection (no model, no fixtures). PN-6 both halves proven in the script; the
#     defaults (use_mmap=1/use_mlock=0) reproduce today's hardcode exactly. See hld §6 / D-104 (profiling config).
set(FF_HEAD_LOADFLAGS "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/run_ff_head_loadflags.sh")
add_test(NAME ff-t21-head-loadflags
         COMMAND bash "${FF_HEAD_LOADFLAGS}" $<TARGET_FILE:ff-head>)
set_tests_properties(ff-t21-head-loadflags PROPERTIES LABELS "ff;ff-t21" TIMEOUT 60)

# ============================================================================
# Group 4.6 — T15 §6 advisory perf instrumentation (todo-15). Labels: ff, ff-6.
# Test-side ONLY (zero product edits): §6.1 zero-copy SEND allocation counter (link-wrapped
# malloc on THIS executable only) + §6.3 seam/telemetry micro-overhead bench. Numbers are
# ADVISORY baselines; the ctest pass/fail is only the mechanism (send-window zero-copy holds).
# ============================================================================
# --- §6.1: zero-copy send. Links ff_core (make_activation_frame + Dispatcher/Planner) and
#     wraps malloc/calloc/realloc/posix_memalign on the TEST BINARY ONLY (never product code).
add_executable(test-ff-zerocopy-send tests/test-ff-zerocopy-send.cpp)
target_link_libraries(test-ff-zerocopy-send PRIVATE ff_core)
target_include_directories(test-ff-zerocopy-send PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_options(test-ff-zerocopy-send PRIVATE
    "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign")
target_compile_features(test-ff-zerocopy-send PRIVATE cxx_std_17)
add_test(NAME ff-6.1-zerocopy-send COMMAND test-ff-zerocopy-send)
set_tests_properties(ff-6.1-zerocopy-send PROPERTIES LABELS "ff;ff-6" TIMEOUT 60)

# --- §6.3: micro-overhead bench. Links ff_seam (seam_* fns) + ff_core (Scheduler/Publisher).
add_executable(test-ff-seam-bench tests/test-ff-seam-bench.cpp)
target_link_libraries(test-ff-seam-bench PRIVATE ff_seam ff_core)
target_include_directories(test-ff-seam-bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_features(test-ff-seam-bench PRIVATE cxx_std_17)
add_test(NAME ff-6.3-micro-overhead COMMAND test-ff-seam-bench)
set_tests_properties(ff-6.3-micro-overhead PROPERTIES LABELS "ff;ff-6" TIMEOUT 60)

# ============================================================================
# Group T21 — profiling decomposition scaffolding. Labels: ff, ff-t21.
#   U-1 test-ff-kcpp-load   : ff_kcpp shard loader (dequant, orientation, square-reject, identity)
#   U-2 test-ff-kcpp-golden : ff_kcpp compute vs shipped-pytorch_cpu golden vectors + determinism
# Fixtures (toy .gguf_ff shards + golden.txt) are (re)generated by a FIXTURES_SETUP test so a
# bare `ctest -L ff-t21` is self-contained (uv is hermetic). See tests/gen_kcpp_golden.py.
# ============================================================================
set(FF_T21_FIXDIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.ff-t21-fixtures"
    CACHE PATH "Directory holding the generated T21 ff_kcpp fixtures")
set(FF_T21_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_test(NAME ff-t21-fixtures-setup
         COMMAND bash "${FF_T21_REPO_ROOT}/scripts/gen_kcpp_fixtures.sh" "${FF_T21_FIXDIR}" "${FF_T21_REPO_ROOT}")
set_tests_properties(ff-t21-fixtures-setup PROPERTIES LABELS "ff;ff-t21" FIXTURES_SETUP ff-t21-fixtures TIMEOUT 180)

add_executable(test-ff-kcpp-load   tests/test-ff-kcpp-load.cpp)
add_executable(test-ff-kcpp-golden tests/test-ff-kcpp-golden.cpp)
foreach(_t test-ff-kcpp-load test-ff-kcpp-golden)
    target_link_libraries(${_t} PRIVATE ff_kcpp)
    target_compile_features(${_t} PRIVATE cxx_std_17)
endforeach()

add_test(NAME ff-t21-kcpp-load   COMMAND test-ff-kcpp-load   "${FF_T21_FIXDIR}")
add_test(NAME ff-t21-kcpp-golden COMMAND test-ff-kcpp-golden "${FF_T21_FIXDIR}/golden.txt")
set_tests_properties(ff-t21-kcpp-load ff-t21-kcpp-golden
                     PROPERTIES LABELS "ff;ff-t21" FIXTURES_REQUIRED ff-t21-fixtures)

# ============================================================================
# Group T20 — K_ggml microbench (todo-20 Part A). Labels: ff, ff-t20.
#   bench-ff-kggml : loads the REAL blk.{L}.ffn_{gate,up,down}_exps from the staged source
#   GGUF (targeted reads, no full mmap), replays build_moe_ffn's mul_mat_id expert-FFN at
#   batch-1 with re-randomized top-8 ids per iteration. Measures K_ggml (the local Q4_K/Q6_K
#   expert cost the seam replaces). ff-core / ggml-only (ff_kcpp zero-fork-edit precedent).
#   No ctest add_test: it needs the 21 GB source GGUF (not a hermetic fixture) so it is an
#   evidence-producing tool run by hand / from the run script, not a gated ctest leg.
# ============================================================================
add_executable(bench-ff-kggml tests/bench-ff-kggml.cpp)
target_link_libraries(bench-ff-kggml PRIVATE ggml)
target_compile_features(bench-ff-kggml PRIVATE cxx_std_17)

# ============================================================================
# todo-2-6 leg (b) — ff-dev-probe: the b-0 device-lane evidence tool (V-b0b..V-b0f):
#   registry smoke, the standalone D-b2 op-support probe, CPU-vs-device toy parity
#   (ULP/rel-err distribution), 5x on-device determinism, the isolation K-sweep.
#   ggml + ff_kggml only (zero fork edits; the bench-ff-kggml precedent). Evidence-
#   producing tool run by hand (real shards), no ctest add_test.
# ============================================================================
add_executable(ff-dev-probe tools/ff_dev_probe.cpp)
target_link_libraries(ff-dev-probe PRIVATE ff_kggml ggml)
target_compile_features(ff-dev-probe PRIVATE cxx_std_17)

# ============================================================================
# todo-2-3b — ff-load-probe: the loader-isolated cold/warm A/B measurement tool.
#   ONE ExpertSet::load per process (the LOAD path only — no REOP/network/compute),
#   residency mode set through the deployed process-global policy, cold state VERIFIED
#   per-shard via mincore (fail-closed), and the 2-3a residency witness + getrusage
#   faults + /proc/vmstat swap deltas emitted as one JSON line. ggml + ff_kggml only
#   (zero fork edits; the ff-dev-probe precedent). Evidence-producing tool run by hand
#   (real staged shards), no ctest add_test — but built by the gate via ff-tests below.
# ============================================================================
add_executable(ff-load-probe tools/ff_load_probe.cpp)
target_link_libraries(ff-load-probe PRIVATE ff_kggml ggml)
target_compile_features(ff-load-probe PRIVATE cxx_std_17)

# todo-2-3b gap-fix-1 (F1 / PN-6): the per-shard cold/warm assertion self-test. HERMETIC — writes a
# tiny synthetic shard set under a scratch dir and RUNS the positive fixtures (all-cold expect-cold,
# all-warm expect-warm) PLUS the forced-FAIL negative (ONE warm shard among many, expect cold -> MUST
# be rejected; the OLD aggregate frac<=1% rule accepted it — Codex's defeat). Always runs (auto-joins
# `ctest -L ff`); SKIPs (77) only if the fs cannot be evicted to cold. Label ff — no ci.sh edit.
add_test(NAME ff-load-probe-selftest
         COMMAND ff-load-probe selftest "${CMAKE_CURRENT_BINARY_DIR}/ff-loadprobe-scratch")
set_tests_properties(ff-load-probe-selftest PROPERTIES LABELS "ff;ff-2-3b" SKIP_RETURN_CODE 77 TIMEOUT 60)

# --- todo-2-5 Gate-0.2 mmap-residency experiment (§C2). Evidence-producing tool
#     (needs the 21 GB source GGUF; the bench-ff-kggml precedent — no ctest add_test).
#     Links libllama (real load) + ff_ghost (synthesis/override). ---
add_executable(ff-live-mmap-probe tools/ff_live_mmap_probe.cpp)
target_link_libraries(ff-live-mmap-probe PRIVATE llama ff_ghost)
target_compile_features(ff-live-mmap-probe PRIVATE cxx_std_17)

# --- todo-2-5 BLOCKER-1: classifier-equivalence probe (ff_ghost only, no ctest). ---
add_executable(ff-classify-probe tools/ff_classify_probe.cpp)
target_link_libraries(ff-classify-probe PRIVATE ff_ghost)
target_compile_features(ff-classify-probe PRIVATE cxx_std_17)

# ============================================================================
# Group T23 — ff_kggml unit tier (todo-23; test-plan §U). Labels: ff, ff-t23.
#   test-ff-kggml <subtest> <shards-root> [source-gguf] — one binary, subtest-dispatched into
#   ctest names test-ff-kggml-{load,byteident,golden,reject,smoke}. Real-artifact test (the
#   bench-ff-kggml precedent — needs the staged Q4_K/Q6_K shards, not a hermetic fixture): it
#   SKIPs (rc 77, SKIP_RETURN_CODE) when the shards are absent, exactly like the kcpp load test's
#   fixture gating. Links ff_profile (-> ff_kggml + ff_kcpp + ff_core) + gguf.
# ============================================================================
set(FF_T23_SHARDS "/path/to/scratch/splits/gate21/shards"
    CACHE PATH "Staged gate21 Q4 expert shards for the T23 ff_kggml unit tier")
set(FF_T23_SRC_GGUF "/path/to/scratch/models/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf"
    CACHE FILEPATH "Staged source GGUF for the T23 U-1 loader byte-equality reference")

add_executable(test-ff-kggml tests/test-ff-kggml.cpp)
target_link_libraries(test-ff-kggml PRIVATE ff_profile ggml)
target_compile_features(test-ff-kggml PRIVATE cxx_std_17)
foreach(_sub load byteident golden reject smoke)
    if (_sub STREQUAL load)
        add_test(NAME test-ff-kggml-${_sub} COMMAND test-ff-kggml ${_sub} "${FF_T23_SHARDS}" "${FF_T23_SRC_GGUF}")
    else()
        add_test(NAME test-ff-kggml-${_sub} COMMAND test-ff-kggml ${_sub} "${FF_T23_SHARDS}")
    endif()
    set_tests_properties(test-ff-kggml-${_sub} PROPERTIES LABELS "ff;ff-t23" SKIP_RETURN_CODE 77 TIMEOUT 180)
endforeach()

# --- U-TOPO (todo-2-4): parametric-activation topology unit tier. HERMETIC — writes tiny
#     synthetic .gguf_ff shard sets (gguf C API) with frankenfence.activation_fn in
#     {silu,gelu,relu} + malformed variants, so it needs NO staged model and always runs.
#     gap-fix-1: also hosts the U-KCPP activation legs (links ff_kcpp) and the U-RPK-1
#     Q8_0 repack-probe pin (issue-4). Label ff (picked up by ctest -L ff). ---
add_executable(test-ff-kggml-topology tests/test-ff-kggml-topology.cpp)
target_link_libraries(test-ff-kggml-topology PRIVATE ff_kggml ff_kcpp ggml)
target_compile_features(test-ff-kggml-topology PRIVATE cxx_std_17)
add_test(NAME test-ff-kggml-topology
         COMMAND test-ff-kggml-topology "${CMAKE_CURRENT_BINARY_DIR}/ff-topo-scratch")
set_tests_properties(test-ff-kggml-topology PROPERTIES LABELS "ff;ff-2-4" TIMEOUT 120)

# --- todo-2-20c (D-218 (fused ffn_gate_up enabler)): the FUSED-expert compute ORACLE (U-FUSED-*). HERMETIC — synthetic F32
#     fused weights in-memory; byte-exact fused-path == separate-path reference + forced-FAIL
#     view-split / gate-up-swap / wrong-axis negatives. The correctness gate a future bespoke
#     fused kernel is validated against (build_fused_moe_graph is the extension point). ---
add_executable(test-ff-kggml-fused tests/test-ff-kggml-fused.cpp)
target_link_libraries(test-ff-kggml-fused PRIVATE ff_kggml ggml)
target_compile_features(test-ff-kggml-fused PRIVATE cxx_std_17)
add_test(NAME test-ff-kggml-fused COMMAND test-ff-kggml-fused)
set_tests_properties(test-ff-kggml-fused PROPERTIES LABELS "ff;ff-2-20c" TIMEOUT 120)

# --- todo-2-20f (SI-035): the ff::kggml REUSE-fallback oracle (ff_build_moe_ffn == hand mirror,
#     bit-exact) + the dispatch-witness policy + the recorded dev-CPU perf datum. Links ff_kggml
#     (which links the fork's extracted llama-graph-moe.cpp, WITHOUT LLAMA_SPEEDWAGON). ---
add_executable(test-ff-kggml-reuse tests/test-ff-kggml-reuse.cpp)
target_link_libraries(test-ff-kggml-reuse PRIVATE ff_kggml ggml)
target_compile_features(test-ff-kggml-reuse PRIVATE cxx_std_17)
add_test(NAME test-ff-kggml-reuse COMMAND test-ff-kggml-reuse)
set_tests_properties(test-ff-kggml-reuse PROPERTIES LABELS "ff;ff-2-20f" TIMEOUT 120)

# --- todo-2-20g: the TRUE shape-aware universal reuse — the widened axes (arch map / gated_fused /
#     per-expert scale / SwiGLU clamp) + the AUTO-ENGAGE demo through compute_request (a mirror-lacking
#     shape routes to reuse with NO force + computes correctly, witnessed). Links ff_kggml. ---
add_executable(test-ff-kggml-reuse-2-20g tests/test-ff-kggml-reuse-2-20g.cpp)
target_link_libraries(test-ff-kggml-reuse-2-20g PRIVATE ff_kggml ggml)
target_compile_features(test-ff-kggml-reuse-2-20g PRIVATE cxx_std_17)
add_test(NAME test-ff-kggml-reuse-2-20g COMMAND test-ff-kggml-reuse-2-20g)
set_tests_properties(test-ff-kggml-reuse-2-20g PROPERTIES LABELS "ff;ff-2-20g" TIMEOUT 120)

# --- todo-2-23: HotExpertCache unit tier (test-plan §1, T-0..T-5). HERMETIC — writes tiny
#     synthetic .gguf_ff shard sets (gguf C API) + drives the pure LruLayer state machine, the
#     fake-mover async policy, the mixed hit/miss partition helper at device="CPU", the C ABI
#     cache handle, and the roster parser. Needs NO staged model / no GPU, so it ALWAYS runs
#     and auto-joins `ctest -L ff` (LABELS "ff;ff-2-23" — the issue-2 durable design, NO ci.sh
#     edit). Links the SHARED facade (cache ABI) + ff_kcache (direct refs) + ggml. ---
add_executable(test-ff-kcache tests/test-ff-kcache.cpp)
target_link_libraries(test-ff-kcache PRIVATE ffkggml ff_kcache ff_kggml ggml Threads::Threads)
# todo-2-28: src/profile carries tier_io.h (the NVMe-tier reader interface the tierio red drives).
target_include_directories(test-ff-kcache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src/profile)
target_compile_features(test-ff-kcache PRIVATE cxx_std_17)
foreach(_sub lru async split capi roster arch tierio offlock partial ragged seams)
    add_test(NAME test-ff-kcache-${_sub}
             COMMAND test-ff-kcache ${_sub} "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
    set_tests_properties(test-ff-kcache-${_sub} PROPERTIES LABELS "ff;ff-2-23" TIMEOUT 120)
endforeach()
# todo-2-27: the promotion-SOURCE reds (the RAM arm) ride the same hermetic shard harness; labeled
# ff-2-27 so it selects under `ctest -L ff` alongside the rest (NO ci.sh edit).
add_test(NAME test-ff-kcache-promosrc
         COMMAND test-ff-kcache promosrc "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
set_tests_properties(test-ff-kcache-promosrc PROPERTIES LABELS "ff;ff-2-27" TIMEOUT 120)
# gap-fix-1 G4: the causal-A/B harness --smoke path wired into ctest (label ff-2-27). SKIPs (rc 77)
# when the bench/gate21 shards are absent — hermetic-CI-safe, needs no GPU (CPU device only).
add_test(NAME ff-2-27-causal-ab-smoke
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/run_t227_causal_ab.sh" --smoke)
set_tests_properties(ff-2-27-causal-ab-smoke PROPERTIES LABELS "ff;ff-2-27" SKIP_RETURN_CODE 77 TIMEOUT 300)
# gap-fix-2 R3: the REJECTING-arg negative — an unknown --part value MUST exit nonzero with a usage
# message (fail-closed parse). This is a pure parse check (fails before any apparatus probe), so it
# needs no bench/shards/GPU. WILL_FAIL flips the expected status: the harness returning nonzero PASSES.
add_test(NAME ff-2-27-causal-ab-arg-reject
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/run_t227_causal_ab.sh" --smoke --part invalid)
set_tests_properties(ff-2-27-causal-ab-arg-reject PROPERTIES LABELS "ff;ff-2-27" WILL_FAIL TRUE TIMEOUT 60)
# gap-fix-3 R1: the fail-closed COLD-VERIFY negative (non-hollow). Init loads REAL shards and
# SUCCEEDS, then the TEST-ONLY --cold-verify-survey-dir points the verifier at (a) an EMPTY dir
# (n_files==0 abort) and (b) an UNREADABLE shard (open-for-eviction abort) — exercising the
# verifier's OWN abort limbs, which the old nonexistent-shards-root case never reached (it died at
# init rc=2). Each case asserts nonzero rc AND that the abort names the verifier. Runs the built
# bench + real gate21 shards if present, else SKIPs (rc 77) hermetically.
add_test(NAME ff-2-27-cold-verify-failclosed
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/t227_cold_verify_failclosed.sh")
set_tests_properties(ff-2-27-cold-verify-failclosed PROPERTIES LABELS "ff;ff-2-27" SKIP_RETURN_CODE 77 TIMEOUT 60)
# todo-2-29: the placement-policy LAW sub (PO-2 victim-hint + R-PLACEMENT-INVARIANT) rides the same
# hermetic shard harness; labeled ff-2-29 so it selects under `ctest -L ff` (NO ci.sh edit).
add_test(NAME test-ff-kcache-policy
         COMMAND test-ff-kcache policy "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
set_tests_properties(test-ff-kcache-policy PROPERTIES LABELS "ff;ff-2-29" TIMEOUT 120)
# todo-2-3 (D-197 (pinned static-residency mode)): the pinned/static-residency e2e rides the same
# hermetic CPU tier (roster FILE -> prewarm -> freeze -> non-roster trace stays resident). Labeled
# ff-2-3 so it selects under `ctest -L ff` alongside the rest, NO ci.sh edit (issue-2 design).
add_test(NAME test-ff-kcache-pinned
         COMMAND test-ff-kcache pinned "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
set_tests_properties(test-ff-kcache-pinned PROPERTIES LABELS "ff;ff-2-3" TIMEOUT 120)
# todo-2-3 gap-fix-1 F1 (D-199 (pinned mover-drain guard)): the live-toggle mover-drain guard — a
# promotion queued while unpinned that reaches the mover after set_pinned(true) is DROPPED (never
# admitted). Same hermetic CPU tier + ff-2-3 label as the pinned e2e; NO ci.sh edit.
add_test(NAME test-ff-kcache-pintoggle
         COMMAND test-ff-kcache pintoggle "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
set_tests_properties(test-ff-kcache-pintoggle PROPERTIES LABELS "ff;ff-2-3" TIMEOUT 120)
# todo-2-3a (D-201 (kggml host-residency ABI)): the residency ABI (legacy/prefault/mlock-best-effort/mlock-required) + the
# mode-aware drop-after-load + footprint-honesty tier. HERMETIC CPU (synthetic shards); the
# RLIMIT_MEMLOCK forced-FAIL cells fork a child (dev ulimit -l is unlimited). Same ff-2-3 label.
add_test(NAME test-ff-kcache-residency
         COMMAND test-ff-kcache residency "${CMAKE_CURRENT_BINARY_DIR}/ff-kcache-scratch")
set_tests_properties(test-ff-kcache-residency PROPERTIES LABELS "ff;ff-2-3" TIMEOUT 120)

# todo-2-29 (D-238 (placement policy)/D-239 (heatmap persistence)/D-240 (placement measurement)): the RosterPolicy unit tier — the pure placement-policy logic
# (256-token ring, cost-aware threshold + 25% hysteresis, versioned-JSON persistence, burst
# convergence). HERMETIC (RosterPolicy(nullptr,...) + test seams; no shards, no GPU) so it ALWAYS
# runs and auto-joins `ctest -L ff` (the D-203 (evidence packet) always-run design, NO ci.sh edit). Links ff_kcache.
add_executable(test-ff-roster-policy tests/test-ff-roster-policy.cpp)
target_link_libraries(test-ff-roster-policy PRIVATE ff_kcache ff_kggml ggml Threads::Threads)
target_include_directories(test-ff-roster-policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/profile)
target_compile_features(test-ff-roster-policy PRIVATE cxx_std_17)
foreach(_sub ring admit hysteresis burst2 burst_partial costfloor tiebreak persist precedence burst)
    add_test(NAME test-ff-roster-policy-${_sub} COMMAND test-ff-roster-policy ${_sub})
    set_tests_properties(test-ff-roster-policy-${_sub} PROPERTIES LABELS "ff;ff-2-29" TIMEOUT 120)
endforeach()
# R-POLICY-E2E: replay the committed REAL gate21 decode trace (arm A plain-LRU vs arm B the policy)
# — the release-number sim. Hermetic (the fixture is committed); the Python evidence harness
# (todo_2_29_e2e.py) bootstraps the CI. Skipped-clean (rc 77) if the fixture is absent.
add_test(NAME test-ff-roster-policy-e2e
         COMMAND test-ff-roster-policy e2e
                 "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/evidence/todo-2-29/traces/gate21-decode.jsonl")
set_tests_properties(test-ff-roster-policy-e2e PROPERTIES LABELS "ff;ff-2-29" SKIP_RETURN_CODE 77 TIMEOUT 180)

# R-PREFETCH-E2E (todo-2-30): arms A(2-29)/B(+heatmap)/C(+chain) over the committed >=4-owned-layer
# REAL routing trace. Hermetic; the Python evidence harness (test_todo_2_30_e2e.py) bootstraps the CI.
add_test(NAME test-ff-roster-policy-e2e30
         COMMAND test-ff-roster-policy e2e30
                 "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/evidence/todo-2-30/traces/gate21-4layer-decode.jsonl")
set_tests_properties(test-ff-roster-policy-e2e30 PROPERTIES LABELS "ff;ff-2-30" SKIP_RETURN_CODE 77 TIMEOUT 180)

# todo-2-30 (D-246 (prediction architecture)/D-247 (waste accounting)): the PREDICTION + ROSTER-BUILDING + PREFETCH-EXECUTOR unit tier. HERMETIC
# (pure inference/build/source/executor logic, no shards, no GPU) so it ALWAYS runs and auto-joins
# `ctest -L ff` (the D-203 (evidence packet) always-run design, NO ci.sh edit). Links ff_kcache.
add_executable(test-ff-roster-predict tests/test-ff-roster-predict.cpp)
target_link_libraries(test-ff-roster-predict PRIVATE ff_kcache ff_kggml ggml Threads::Threads)
target_include_directories(test-ff-roster-predict PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/profile)
target_compile_features(test-ff-roster-predict PRIVATE cxx_std_17)
foreach(_sub heatmap couple builder composite source)
    add_test(NAME test-ff-roster-predict-${_sub} COMMAND test-ff-roster-predict ${_sub})
    set_tests_properties(test-ff-roster-predict-${_sub} PROPERTIES LABELS "ff;ff-2-30" TIMEOUT 120)
endforeach()
# R-PREFETCH-* executor cases (Stage 2) — hermetic, driven through the real LruLayer + a fake TierIo.
# `laws` (review-1 ledger #6): queue!=inflight, supersede abandons QUEUED only, demand-first vs a REAL mover queue.
foreach(_sub reconcile demand_first laws drop_race waste hint invariant)
    add_test(NAME test-ff-roster-predict-${_sub} COMMAND test-ff-roster-predict ${_sub})
    set_tests_properties(test-ff-roster-predict-${_sub} PROPERTIES LABELS "ff;ff-2-30" TIMEOUT 120)
endforeach()
# pass-2 (i) B2 — R-PREFETCH-CONCURRENCY: the threaded hammer (note_* vs reconcile/drain vs stats()) that
# proves the executor's internal mutex guards the shared state at every entry point. Catches races as
# crashes/UB on the normal build; the direct proof under -fsanitize=thread. Longer TIMEOUT for the joins.
add_test(NAME test-ff-roster-predict-concurrency COMMAND test-ff-roster-predict concurrency)
set_tests_properties(test-ff-roster-predict-concurrency PROPERTIES LABELS "ff;ff-2-30" TIMEOUT 180)
# review-1 ledger #1 — THE LIVE-ACTIVE RUNG: drives the REAL bench in config-2 with FF_KCACHE_PREFETCH
# active; asserts the live executor issues speculative moves (prefetch block nonzero), inertness when
# unset, and BYTE-IDENTICAL output off==on. SKIPs (77) hermetically when the gate21 shards are absent.
add_test(NAME ff-2-30-prefetch-live-active
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/t230_prefetch_live_active.sh")
set_tests_properties(ff-2-30-prefetch-live-active PROPERTIES LABELS "ff;ff-2-30;ff-2-30-live" SKIP_RETURN_CODE 77 TIMEOUT 120)

# review-1 pass-2 (iv) — THE ENV-CONTRACT PROBE: the prefetch flags are SELF-SUFFICIENT (FF_KCACHE_
# HEATMAP is not a prerequisite); each flag combination yields the documented "prefetch" stats-block
# presence. SKIPs (77) hermetically when the gate21 shards are absent.
add_test(NAME ff-2-30-env-contract-probe
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/t230_env_contract_probe.sh")
set_tests_properties(ff-2-30-env-contract-probe PROPERTIES LABELS "ff;ff-2-30;ff-2-30-live" SKIP_RETURN_CODE 77 TIMEOUT 120)

# T-0 — the todo-scoped zero-fork-edit red pin (ci.sh stage-1 owns the global check; this is
# the todo restatement + the reviewer re-run). Fails if HEAD or the working tree touch any path
# under cpp/ff_llama.cpp/ or cpp/fork-patches/ff-fork.patch. PN-6 defeat: a harmless temporary
# tracked-path fixture under the fork dir -> RED; remove -> GREEN (recorded in the evidence).
add_test(NAME test-ff-kcache-t0
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/ci_kcache_t0.sh")
set_tests_properties(test-ff-kcache-t0 PROPERTIES LABELS "ff;ff-2-23" TIMEOUT 60)

# --- todo-2-23: ff-kcache-bench — the clean hit/miss-latency + hit-rate-sim instrument
#     (replays a trace directly through HotExpertCache::compute, isolating cache mechanics from
#     REOP transport). ff_kcache + ggml only (zmq-free, the ff-dev-probe precedent). Evidence-
#     producing tool run by hand / the the-reference-workstation + hitrate harnesses; no ctest add_test. ---
add_executable(ff-kcache-bench tools/ff_kcache_bench.cpp)
target_link_libraries(ff-kcache-bench PRIVATE ff_kcache ff_kggml ggml Threads::Threads)
target_compile_features(ff-kcache-bench PRIVATE cxx_std_17)

# --- U-FACADE (todo-2-15): libffkggml C ABI round-trip + facade==direct bit-identity.
#     Links the SHARED facade (ffkggml) + ff_kggml (direct reference leg) + ggml. Reuses the
#     T23 staged shards; SKIPs rc 77 when absent (real-artifact test, bench precedent). ---
add_executable(test-ff-ffkggml-capi tests/test-ff-ffkggml-capi.cpp)
target_link_libraries(test-ff-ffkggml-capi PRIVATE ffkggml ff_kggml ggml)
target_compile_features(test-ff-ffkggml-capi PRIVATE cxx_std_17)
add_test(NAME test-ff-ffkggml-capi COMMAND test-ff-ffkggml-capi "${FF_T23_SHARDS}")
set_tests_properties(test-ff-ffkggml-capi PROPERTIES LABELS "ff;ff-t23;ff-2-15" SKIP_RETURN_CODE 77 TIMEOUT 180)

# --- T24 inc-1 — head-side speculative-decode pure-logic unit tier (todo-24; test-plan U-1..U-4).
#     Tests ff/spec_decode.h (accept-walk, argmax tie rule, replay cursor, ngram-simple lift
#     parity) in isolation from libllama — a hermetic, header-only unit (no shards, no model).
#     Labels: ff, ff-t24. See D-132 (speculative loop)..D-135 (guard arithmetic). ---
add_executable(test-ff-spec tests/test-ff-spec.cpp)
target_include_directories(test-ff-spec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test-ff-spec PRIVATE cxx_std_17)
add_test(NAME ff-t24-spec COMMAND test-ff-spec)
set_tests_properties(ff-t24-spec PROPERTIES LABELS "ff;ff-t24" TIMEOUT 60)

# ============================================================================
# todo-2-22 (V-1) — PPL/KLD lifted-math unit tier. Labels: ff, ff-2-22.
#   test-ff-ppl-kld : the verbatim-lifted codec + KLD accumulation + stats + base-file IO
#   (tools/ff_ppl_kld.h). HERMETIC — synthetic logit rows + a toy _logits_ file written to a
#   scratch tmpdir, no model, no shards, no corpus. Links ONLY the header (Threads for the
#   lifted process_logits worker pool); NO libllama — that is the whole point of splitting the
#   pure math into the header. See test-plan §2 (V-1.1..V-1.4) + the PN-6 magic-check defeat.
# ============================================================================
add_executable(test-ff-ppl-kld tests/test-ff-ppl-kld.cpp)
target_include_directories(test-ff-ppl-kld PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(test-ff-ppl-kld PRIVATE Threads::Threads)
target_compile_features(test-ff-ppl-kld PRIVATE cxx_std_17)
add_test(NAME ff-2-22-ppl-kld COMMAND test-ff-ppl-kld "${CMAKE_CURRENT_BINARY_DIR}/ff-2-22-scratch")
set_tests_properties(ff-2-22-ppl-kld PROPERTIES LABELS "ff;ff-2-22" TIMEOUT 60)

# --- ff_profile: the shared expert_compute/describe handlers (null + kcpp), reused by
#     ff-worker-cpp AND the inproc receiver. Links ff_core (REOP codec) + ff_kcpp. ---
add_library(ff_profile STATIC src/profile/handlers.cpp)
target_include_directories(ff_profile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ff_profile PUBLIC ff_core ff_kcpp ff_kggml)
target_compile_features(ff_profile PUBLIC cxx_std_17)
set_target_properties(ff_profile PROPERTIES POSITION_INDEPENDENT_CODE ON)

# U-3 null-handler unit (full-bytes structural proof + malformed + bad-magic + kcpp wrapper).
add_executable(test-ff-null-handler tests/test-ff-null-handler.cpp)
target_link_libraries(test-ff-null-handler PRIVATE ff_profile)
target_compile_features(test-ff-null-handler PRIVATE cxx_std_17)
add_test(NAME ff-t21-null-handler COMMAND test-ff-null-handler "${FF_T21_FIXDIR}")
set_tests_properties(ff-t21-null-handler PROPERTIES LABELS "ff;ff-t21" FIXTURES_REQUIRED ff-t21-fixtures)

# --- ff_worker_core: the ff-worker-cpp serve loop (3 sockets, options-before-bind) + binary.
#     Links ff_profile (→ ff_core → zmq). The P2 (null) / P4 (kernel) transport instrument. ---
add_library(ff_worker_core STATIC src/profile/worker_cpp.cpp)
target_include_directories(ff_worker_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ff_worker_core PUBLIC ff_profile)
target_compile_features(ff_worker_core PUBLIC cxx_std_17)
set_target_properties(ff_worker_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(ff-worker-cpp tools/ff_worker_cpp.cpp)
target_link_libraries(ff-worker-cpp PRIVATE ff_worker_core)
target_compile_features(ff-worker-cpp PRIVATE cxx_std_17)

# T21 A.3(3): ff-head links ff_worker_core so run_facts_mode can start the in-head
# InprocReceiver thread (P5 = K_cpp in-main-binary, P2i = inproc null). Additive: the inproc
# path is inert unless a facts receiver uses the inproc:// scheme (byte-preserving otherwise).
# ff-head is an ff_core tool built ONLY flag-on (the flag-off purity sweep is unaffected).
target_link_libraries(ff-head PRIVATE ff_worker_core)

# U-4 worker loop: describe + expert_compute round-trips + REP reset/recovery on bad magic.
add_executable(test-ff-worker-cpp-loop tests/test-ff-worker-cpp-loop.cpp)
target_link_libraries(test-ff-worker-cpp-loop PRIVATE ff_worker_core Threads::Threads)
target_compile_features(test-ff-worker-cpp-loop PRIVATE cxx_std_17)
add_test(NAME ff-t21-worker-cpp-loop COMMAND test-ff-worker-cpp-loop "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(ff-t21-worker-cpp-loop PROPERTIES LABELS "ff;ff-t21" TIMEOUT 60)

# U-5 test-ff-profile-dispatch: a REAL ff::Dispatcher (ff_core) → {ipc null worker, inproc null,
# inproc kcpp}. Full R1–R8b validation runs unchanged; recombine correctness (kcpp case vs a
# direct kcpp::compute reference); the byte-size guard liveness is the U-3 defeat (recorded).
# Links ff_worker_core (WorkerCpp/InprocReceiver/Handler) + ff_core (Dispatcher/Planner) + ggml.
add_executable(test-ff-profile-dispatch tests/test-ff-profile-dispatch.cpp)
target_link_libraries(test-ff-profile-dispatch PRIVATE ff_worker_core ff_core ggml Threads::Threads)
target_include_directories(test-ff-profile-dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_features(test-ff-profile-dispatch PRIVATE cxx_std_17)
add_test(NAME ff-t21-profile-dispatch COMMAND test-ff-profile-dispatch "${FF_T21_FIXDIR}")
set_tests_properties(ff-t21-profile-dispatch PROPERTIES LABELS "ff;ff-t21" FIXTURES_REQUIRED ff-t21-fixtures TIMEOUT 60)

# U-7 test-ff-inproc-bench: the ε_inproc microbench (inproc null round-trip vs a direct in-thread
# Handler call). Advisory — measures + emits ff-t21-inproc-bench.yaml (p50/p95 + ε); the ctest
# pass is only that every round-trip returned a full-size response. Feeds the algebra as ε.
add_executable(test-ff-inproc-bench tests/test-ff-inproc-bench.cpp)
target_link_libraries(test-ff-inproc-bench PRIVATE ff_worker_core Threads::Threads)
target_compile_features(test-ff-inproc-bench PRIVATE cxx_std_17)
add_test(NAME ff-t21-inproc-bench COMMAND test-ff-inproc-bench "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(ff-t21-inproc-bench PROPERTIES LABELS "ff;ff-t21" TIMEOUT 90)

# ============================================================================
# issue-2 (durable): an umbrella `ff-tests` target depending on EVERY ff-labeled test
# executable + ff-head. ci.sh stage-4 builds `--target ff-tests` so future test targets
# join the class at declaration point here (closing the class, not the instance).
# The meta-check test_ff47_umbrella.py asserts every ff-labeled ctest is a dependency.
# ============================================================================
add_custom_target(ff-tests DEPENDS
    llama llama-cli llama-completion
    test-ff-smoke
    test-ff-ghost-load test-ff-ghost-reject test-ff-ghost-unit test-ff-ghost-live test-ff-ghost-live-load test-ff-classify-equiv
    test-ff-seam-unit test-ff-seam-graph test-ff-seam-exec test-ff-seam-zd
    test-ff-reop-wire test-ff-dispatch test-ff-dispatch-live
    test-ff-ffsw-wire test-ff-plan-sync test-ff-telemetry test-ff-reason-prefix
    test-ff-provision-model-facts
    test-ff-zerocopy-send test-ff-seam-bench
    test-ff-kcpp-load test-ff-kcpp-golden test-ff-null-handler
    test-ff-worker-cpp-loop ff-worker-cpp
    test-ff-profile-dispatch test-ff-inproc-bench
    test-ff-kggml bench-ff-kggml ff-dev-probe ff-load-probe ff-live-mmap-probe ff-classify-probe
    test-ff-ffkggml-capi ffkggml
    test-ff-kggml-topology test-ff-kggml-fused test-ff-kggml-reuse test-ff-kggml-reuse-2-20g
    test-ff-kcache ff-kcache-bench
    test-ff-roster-policy
    test-ff-roster-predict
    test-ff-spec
    test-ff-ppl-kld
    ff-head)
