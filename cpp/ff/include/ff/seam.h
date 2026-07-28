// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam patch points support (todo-8 / T6).
//
// This is the C++ Seam library specified by seam_patch_points_v0_v5 (the patch-point
// authority). It is CONSUMED by the four guarded patch points inside ff_llama.cpp:
//   PP1  routing outputs captured as named graph tensors (build_moe_ffn)
//   PP2  the GGML_OP_CUSTOM seam node + the sched eval-callback hook (execution)
//   PP3  ghost-deref defense in depth (graph-construction guard + pre-compute sweep)
//   PP4  Seam state initialised from the Builder's (mock, T6) placement plan
//
// Dependency policy (seam §9 / D-036 (flag widening) / D-037 (ff_ghost placement)):
// stdlib + ggml public headers + ff/ghost.h
// ONLY. NO ZeroMQ, NO llama internals — llama_model is an opaque registry key
// (forward-declared, never dereferenced here). The real Scheduler/Dispatcher is T8;
// this header owns ONLY the Seam side of the seam §5 interface (lesson-16).
//
// Interfaces below are transcribed VERBATIM from seam §5/§7/§8 (lesson-11); see
// todo-8 hld D7. See _sahltt/IMPLEMENTATION_DECISIONS.md D-048 (Seam callback mechanism) and
// the following todo-8 entries.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"          // ggml public C header (ggml_tensor, ggml_type, ggml_cgraph)
#include "ggml-backend.h"  // ggml_backend_sched_t + ggml_backend_sched_eval_callback
#include "ff/ghost.h"      // is_ghost_tensor / ghost_state / ff_metadata (todo-7 surface)

struct llama_model;

namespace ff {

// ---------------------------------------------------------------------------
// Enums (seam §3/§6)
// ---------------------------------------------------------------------------

// Pass type — an EXPLICIT graph-build input (seam §6 "pass-type source of truth").
// NOTHING infers this from n_tokens (grep-able acceptance).
enum class ff_pass_type : int { PREFILL = 0, DECODE = 1 };

// Per-layer placement mode (seam §3 PP4). `dynamic` is reserved in v0 — rejected at
// install (guardrail line, hld D3).
enum class LayerMode : int { DENSE = 0, DECLINE = 1, INTERCEPT = 2, DYNAMIC = 3 };

// Head-file kind (from the loader's ff_metadata). Determines the §6 decision for an
// intercept-mode layer under each pass.
enum class FileKind : int { UNKNOWN = 0, HEAD_GHOST = 1, HEAD_PREFILL_LOCAL = 2 };

// The graph-construction-time outcome of the §6 decision (hld D3).
enum class GraphDecision : int { LOCAL_STOCK = 0, SEAM_NODE = 1 };

// ---------------------------------------------------------------------------
// Scheduler interface (seam §5 — the T8 boundary; field lists VERBATIM, hld D7)
// ---------------------------------------------------------------------------

struct DispatchResult {
    bool        success = false;            // false on fatal failure
    uint64_t    dispatcher_request_id = 0;  // matches REOP header request_id
    int         retry_count = 0;            // 0 if first attempt succeeded, >0 if retried
    size_t      bytes_written = 0;          // bytes the Dispatcher wrote into output_buffer
    std::string failure_reason;             // empty on success
};

struct TelemetryRecord {                    // seam §8, field list verbatim
    int         layer_idx = 0;
    int         n_tokens = 0;
    int         n_assignments = 0;
    int         n_unique_experts_in_assignment = 0;
    uint64_t    intercept_start_ns = 0;
    uint64_t    intercept_end_ns = 0;
    uint64_t    dispatcher_request_id = 0;
    int         retry_count = 0;
    bool        success = false;
    std::string failure_reason;
};

// Read-only borrowed view of an activation (seam §7). Valid through the callback's
// return only. dtype carries the tensor's ACTUAL ggml type (T6 toys: f32; real-model
// bf16 wire conversion is T8/T12 — spec OQ5, hld D8).
struct ActivationView {
    const void * data = nullptr;
    size_t       nbytes = 0;
    ggml_type    dtype = GGML_TYPE_F32;
    int64_t      n_tokens = 0;
    int64_t      hidden_dim = 0;
    bool         contiguous_zero_copy = false; // false ⇒ view points at a staging buffer
};

// SoA assignment arrays (seam §5/§6): length n_tokens*router_top_k, ordered token-row
// then top-k rank — convertible without reordering to reo-p §5 (cited, not owned here).
struct AssignmentArrays {
    std::vector<uint32_t> token_idx;
    std::vector<uint32_t> expert_id;
    std::vector<float>    weight;
    size_t size() const { return token_idx.size(); }
};

// Pre-allocated output target (seam §5). For the eval-hook mechanism the graph
// tensor's own storage IS the buffer (hld D7 zero-copy-receive) — data points at
// t->data, capacity = ggml_nbytes(t).
struct ActivationBuffer {
    void * data = nullptr;
    size_t capacity = 0;
};

class SchedulerIface {                      // seam §5 Scheduler — signatures verbatim
public:
    virtual DispatchResult dispatch_layer(
        int layer_idx,
        const ActivationView   & activation,
        const AssignmentArrays & assignments,
        ActivationBuffer       & output_buffer) = 0;
    virtual void publish_telemetry(const TelemetryRecord & record) = 0;
    virtual LayerMode get_layer_mode(int layer_idx) const = 0;
    virtual ~SchedulerIface() = default;
};

// ---------------------------------------------------------------------------
// Placement plan + Seam state (seam §3 PP4). Mock plans are built by T6 tests; the
// real plan-sync is T10 (lesson-16 — only this side is recorded here).
// ---------------------------------------------------------------------------

struct SeamPlan {
    std::vector<LayerMode> modes;                  // size == n_layers (main stack only)
    uint32_t max_tokens_per_request = 8192;        // seam §4 step 3 default
    uint32_t max_assignments_per_request = 65536;  // seam §4 step 3 default
};

// Architecture params captured at install for validation + telemetry (seam §3 PP4).
struct SeamArchParams {
    int       n_layers = 0;
    int       n_routed_experts = 0;
    int       router_top_k = 0;
    int       hidden_dim = 0;
    ggml_type activation_dtype = GGML_TYPE_F32;
    uint32_t  max_tokens_per_request = 8192;
    uint32_t  max_assignments_per_request = 65536;
};

struct SeamState;

// Per-layer callback context (seam §4). Owned by SeamState (stable address across
// rebuilds — hld D4). `build_pass` is frozen at graph build; the live session pass is
// read from the hook at execution time (D9).
struct SeamCallbackContext {
    int          layer_idx = -1;
    ff_pass_type build_pass = ff_pass_type::PREFILL;
    FileKind     head_kind = FileKind::UNKNOWN;
    bool         planless = false;
    SeamState *  state = nullptr;    // arch params + scheduler
};

struct SeamState {
    SeamPlan                         plan;
    SeamArchParams                   arch;
    FileKind                         file_kind = FileKind::UNKNOWN;
    SchedulerIface *                 scheduler = nullptr;    // borrowed (T6: test mock)
    std::vector<SeamCallbackContext> contexts;               // size n_layers, stable
    bool                             planless = false;       // D5: ghost-set-only fallback

    LayerMode get_layer_mode(int layer_idx) const;           // O(1); DENSE-ish default OOR
    bool      is_intercept(int layer_idx) const;
};

// ---------------------------------------------------------------------------
// Install / query / release — model-keyed out-of-band registry
// (D-038 (out-of-band ghost-state registry) pattern)
// ---------------------------------------------------------------------------

// Install a validated (mock, in T6) placement plan for `model`. Rejects a `dynamic`
// mode with a thrown ff: [seam_dynamic_reserved] (hld D3 guardrail).
// `sched` is borrowed and must outlive the model's Seam state (test owns it in T6).
void            seam_install(const llama_model & model, SeamPlan plan,
                             SeamArchParams arch, FileKind file_kind,
                             SchedulerIface * scheduler);
SeamState *     seam_state(const llama_model & model);       // nullptr if none installed
const SeamState * seam_state_c(const llama_model & model);
void            release_seam_state(const llama_model & model); // clears plan + eval hook

// ---------------------------------------------------------------------------
// The §6 graph-construction decision (hld D3, table VERBATIM). Pure — unit-routable.
// ---------------------------------------------------------------------------
GraphDecision seam_graph_decision(LayerMode mode, FileKind kind, ff_pass_type pass);

// The decision as consulted at a build site: combines get_layer_mode + planless
// fallback (D5). Returns SEAM_NODE / LOCAL_STOCK. `layer_is_ghost` is the loader's
// is_ghost_tensor verdict for this layer's routed-expert weights (drives the
// planless structural guard only — never a dispatch decision).
GraphDecision seam_build_decision(const llama_model & model, int layer_idx,
                                  ff_pass_type pass, bool layer_is_ghost);

// Obtain the stable per-layer SeamCallbackContext for an intercepted build site.
// If a plan is installed, returns &state->contexts[il] (planless=false). If no plan
// but the ghost set is active (D5), LAZILY provisions a planless SeamState for the
// model (from the passed arch params) and returns the planless context. Updates the
// context's build_pass/head_kind each call (rewritten at each rebuild — hld D4).
SeamCallbackContext * seam_context_for(const llama_model & model, int layer_idx,
                                       ff_pass_type pass, const SeamArchParams & arch,
                                       bool layer_is_ghost);

// ---------------------------------------------------------------------------
// Pure validation free functions (seam §4 steps 1-3; unit-routable — no allocation)
// ---------------------------------------------------------------------------

// seam §4 step 3: size bounds with overflow-safe (uint64 widened) arithmetic. Returns
// true iff within bounds; on false, *token = "[seam_bounds]".
bool seam_validate_bounds(int64_t n_tokens, int64_t router_top_k, int64_t hidden_dim,
                          const SeamArchParams & arch, std::string * token);

// seam §4 step 1: shape/dtype/layer validation over ggml tensor metadata (ne/nb/type
// — never the human notation). Returns true iff valid; on false *token = "[seam_validate]".
bool seam_validate_shapes(int layer_idx, const SeamArchParams & arch,
                          const ggml_tensor * activation,
                          const ggml_tensor * topk,
                          const ggml_tensor * weights,
                          std::string * token);

// seam §4 steps 4-6: build SoA assignment arrays from materialized routing tensors
// (topk i32, weights f32), read through strides. Validates expert ids ∈ [0,n_experts)
// and u32-representable, weights finite. Returns true on success; on false
// *token = "[seam_validate]".
bool seam_build_assignments(const ggml_tensor * topk, const ggml_tensor * weights,
                            const SeamArchParams & arch, AssignmentArrays * out,
                            std::string * token);

// seam §7: attempt a zero-copy activation view; falls back to `staging` if
// non-contiguous or dtype mismatch. `staging` is filled only on the fallback path.
ActivationView seam_make_activation_view(const ggml_tensor * activation,
                                         const SeamArchParams & arch,
                                         std::vector<uint8_t> & staging);

// ---------------------------------------------------------------------------
// PP3 pre-compute sweep (seam §3 PP3 runtime leg; hld D10 Guard 2). Walks the
// allocated cgraph; any node src that is_ghost_tensor(model,src) is fatal. Returns
// true iff clean; on false *token = "[seam_ghost_consumed_exec]" + names the layer.
// ggml stays byte-stock — this is the host-side "pre-kernel" realization.
// ---------------------------------------------------------------------------
bool seam_sweep_graph(const llama_model & model, const ggml_cgraph * gf,
                      std::string * token);

// ---------------------------------------------------------------------------
// PP2 graph node + execution hook
// ---------------------------------------------------------------------------

// Build the GGML_OP_CUSTOM seam node "ff_seam_intercept-<il>" (ggml_custom_4d).
// args = {input_activation, selected_experts, weights}; output ne = {n_embd,
// n_tokens} / dtype = out_type (== moe_out's). The custom fun is a NON-DISPATCHING
// stub (dispatch runs in the eval hook — hld D1). `ctx_slot` is the per-layer
// SeamCallbackContext (stable) captured as userdata. The node is expanded into gf.
ggml_tensor * seam_build_node(ggml_context * ctx0, ggml_cgraph * gf,
                              ggml_tensor * input_activation,
                              ggml_tensor * selected_experts,
                              ggml_tensor * weights,
                              ggml_type out_type, int64_t n_embd, int64_t n_tokens,
                              SeamCallbackContext * ctx_slot,
                              int layer_idx);

// Install the FF sched eval-callback hook for `model` (whenever it has Seam state OR
// an active ghost set — the planless case still needs the loud [seam_no_plan] abort).
// Chains any user-supplied cb_eval (imatrix-style). `live_pass` is the current
// session pass (D9 cross-check source). Idempotent per (model,sched); survives
// ggml_backend_sched_reset (the hook persists — hld D1 trace).
void seam_install_eval_hook(ggml_backend_sched_t sched, const llama_model & model,
                            ff_pass_type live_pass,
                            ggml_backend_sched_eval_callback user_cb, void * user_ud);

// True iff `model` needs the FF hook installed (Seam state or active ghost set).
bool seam_hook_needed(const llama_model & model);

// After a failed graph_compute, retrieve + clear the last fatal token the hook
// recorded for `model` (so the fork can route it through llama's logger). Returns
// true iff a token was pending.
bool seam_take_error(const llama_model & model, std::string * out);

// True iff the (allocated) cgraph contains any ff_seam_intercept node — used by the
// [seam_hook_missing] pre-compute assert (hld D1 hazard).
bool seam_graph_has_seam_node(const ggml_cgraph * gf);

// True iff the FF hook is the sched's currently-installed eval callback (the
// [seam_hook_missing] assert consults this).
bool seam_hook_installed(ggml_backend_sched_t sched, const llama_model & model);

// Test-only seam (test-plan seam_exec_hook_missing_abort): when set, the next
// seam_install_eval_hook call for `model` is a no-op, simulating "the install site
// was bypassed" so the [seam_hook_missing] pre-compute assert can fire. Cleared
// after one skipped install.
void seam_debug_skip_next_hook_install(const llama_model & model, bool skip);

// Test-only seam (test-plan T-23, todo-9): drive the ask=false seam-node dispatch path
// (the ADR-003 hook-entry pending-error check + the intercept) directly on `node`, with a
// caller-supplied `state` and `preset_error`. Proves the pending-error guard's liveness by
// a doctored route (the default arm — dispatch after a recorded fatal — is engine-internal
// -future/multi-split; lesson-20 bend clause). Returns the dispatch result; *out_error =
// the resulting pending token (the ORIGINAL preset, unchanged, iff the guard refused).
bool seam_debug_drive_seam_dispatch(SeamState * state, ggml_tensor * node,
                                    const std::string & preset_error,
                                    std::string * out_error);

// Test-only seam (test-plan seam_exec_wrong_pass_abort, hld D9): overwrite the
// installed hook's live pass WITHOUT rebuilding, so a reused decode graph (seam node
// present) executes while the session claims PREFILL — the "should never happen"
// tuple. Doctored-state route (lesson-8). Returns false if no hook is installed.
bool seam_debug_set_live_pass(const llama_model & model, ff_pass_type pass);

} // namespace ff
