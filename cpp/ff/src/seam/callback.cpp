// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam graph node + execution hook + pre-compute sweep.
// (todo-8 / T6.) The 11-step §4 callback contract runs here, in the eval-hook's
// blocking-safe post-synchronize context (hld D1). ggml stays byte-stock.

#include "ff/seam.h"
#include "seam_internal.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>

namespace ff {

// --- PP2 custom-op stub -----------------------------------------------------
// The GGML_OP_CUSTOM fun runs on CPU threadpool workers during graph_compute — the
// exact context seam §4 names INCOMPATIBLE with a blocking dispatch. It is therefore
// a NON-DISPATCHING no-op stub: the real dispatch happens later, in the eval-hook,
// which overwrites this node's data post-synchronize (hld D1). Leaving dst untouched
// is safe: nothing reads it until the eval hook has filled it.
static void ff_seam_stub_fun(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) dst; (void) ith; (void) nth; (void) userdata;
}

// ggml stores the custom op params ({fun, n_tasks, userdata}) at the start of
// t->op_params via ggml_set_op_params (ggml.c). We replicate the layout to read them
// back with ONLY public headers (ggml_custom_op_t is public in ggml.h). This is the
// robust seam-node identity: op==GGML_OP_CUSTOM AND fun == our stub — it survives the
// arch caller renaming the node.
namespace {
struct ff_custom_params_layout {
    ggml_custom_op_t fun;
    int              n_tasks;
    void *           userdata;
};
} // namespace

bool seam_is_seam_node(const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_CUSTOM) { return false; }
    ff_custom_params_layout p;
    std::memcpy(&p, t->op_params, sizeof(p));
    return p.fun == &ff_seam_stub_fun;
}

SeamCallbackContext * seam_node_context(const ggml_tensor * t) {
    if (!seam_is_seam_node(t)) { return nullptr; }
    ff_custom_params_layout p;
    std::memcpy(&p, t->op_params, sizeof(p));
    return reinterpret_cast<SeamCallbackContext *>(p.userdata);
}

ggml_tensor * seam_build_node(ggml_context * ctx0, ggml_cgraph * gf,
                              ggml_tensor * input_activation,
                              ggml_tensor * selected_experts,
                              ggml_tensor * weights,
                              ggml_type out_type, int64_t n_embd, int64_t n_tokens,
                              SeamCallbackContext * ctx_slot,
                              int layer_idx) {
    ggml_tensor * args[3] = { input_activation, selected_experts, weights };
    ggml_tensor * node = ggml_custom_4d(ctx0, out_type, n_embd, n_tokens, 1, 1,
                                        args, 3, &ff_seam_stub_fun, 1, ctx_slot);
    char name[64];
    std::snprintf(name, sizeof(name), "ff_seam_intercept-%d", layer_idx);
    ggml_set_name(node, name);
    ggml_build_forward_expand(gf, node);
    return node;
}

// --- graph inspection helpers ----------------------------------------------
bool seam_graph_has_seam_node(const ggml_cgraph * gf) {
    if (!gf) { return false; }
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n; ++i) {
        if (seam_is_seam_node(ggml_graph_node(const_cast<ggml_cgraph *>(gf), i))) {
            return true;
        }
    }
    return false;
}

// --- PP3 Guard 2: pre-compute cgraph sweep (hld D10) ------------------------
bool seam_sweep_graph(const llama_model & model, const ggml_cgraph * gf,
                      std::string * token) {
    if (!gf) { return true; }
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && is_ghost_tensor(model, src)) {
                if (token) {
                    *token = std::string("[seam_ghost_consumed_exec] node '") +
                             node->name + "' src '" + src->name +
                             "' is a ghost tensor entering the allocated graph";
                }
                return false;
            }
        }
    }
    return true;
}

// --- the 11-step callback contract (seam §4; hld D8) ------------------------
static uint64_t now_ns() { return (uint64_t) ggml_time_us() * 1000ull; }

bool seam_run_intercept(SeamHook & hook, ggml_tensor * t) {
    const uint64_t t_start = now_ns();
    auto abort_with = [&](const std::string & tok) {
        hook.last_error = tok;
        std::fprintf(stderr, "frankenfence: %s\n", tok.c_str());
        return false;   // cancel the graph (seam §4 error handling)
    };

    // The per-layer context is the custom op's userdata (set at build) — robust to
    // the arch caller renaming the node. It carries layer_idx + the owning SeamState.
    SeamCallbackContext * cctx = seam_node_context(t);
    if (!cctx) {
        return abort_with("[seam_validate] seam node missing its callback context");
    }
    const int layer_idx = cctx->layer_idx;

    // Step 1/2 setup: resolve state from the context (stable; planless state is
    // provisioned at build — hld D5).
    SeamState * state = cctx->state;
    if (!state) {
        return abort_with("[seam_no_plan] layer " + std::to_string(layer_idx) +
                          ": intercept executed with no Seam state");
    }
    if (state->planless || cctx->planless) {
        return abort_with("[seam_no_plan] layer " + std::to_string(layer_idx) +
                          ": intercept executed without an installed placement plan");
    }

    // Step 1 (seam §4 step 1 bullet 1, defense in depth): re-check that layer_idx is
    // still in the LIVE plan's intercept set. The seam node's build-time decision is
    // not trusted at execute time — if the plan was re-installed between graph build
    // and this callback (the overwrite path is public), a reused seam node can now sit
    // on a layer whose live mode is DECLINE/DENSE. Reading get_layer_mode off the
    // node's own SeamState (stable address across an in-place re-install — state.cpp)
    // reflects the current plan. DYNAMIC is install-rejected, so INTERCEPT is the only
    // valid live mode for an executing seam node; anything else must abort BEFORE any
    // allocation or dispatch.
    if (state->get_layer_mode(layer_idx) != LayerMode::INTERCEPT) {
        return abort_with("[seam_layer_not_intercept] layer " + std::to_string(layer_idx) +
                          ": seam node executing on a layer whose live plan mode is not "
                          "intercept (plan re-installed after graph build)");
    }
    const SeamArchParams & arch = state->arch;

    // Step 2: wrong-pass defensive cross-check (D9). The head_prefill_local prefill
    // graph must NOT contain a seam node; if it executes under a PREFILL live pass it
    // is the "should never happen" tuple.
    if (state->file_kind == FileKind::HEAD_PREFILL_LOCAL &&
        hook.live_pass == ff_pass_type::PREFILL) {
        return abort_with("[seam_wrong_pass] layer " + std::to_string(layer_idx) +
                          ": seam node executed on a head_prefill_local prefill pass");
    }

    ggml_tensor * act     = t->src[0];
    ggml_tensor * topk    = t->src[1];
    ggml_tensor * weights = t->src[2];

    // Step 1: shape/dtype/layer validation.
    std::string tok;
    if (!seam_validate_shapes(layer_idx, arch, act, topk, weights, &tok)) {
        return abort_with(tok);
    }

    const int64_t n_tokens   = act->ne[1];
    const int64_t top_k      = topk->ne[0];
    const int64_t hidden_dim = act->ne[0];

    // Step 3: size bounds BEFORE any allocation / dispatch.
    if (!seam_validate_bounds(n_tokens, top_k, hidden_dim, arch, &tok)) {
        return abort_with(tok);
    }

    // Steps 4-6: SoA assignment construction + activation view.
    AssignmentArrays assign;
    if (!seam_build_assignments(topk, weights, arch, &assign, &tok)) {
        return abort_with(tok);
    }
    std::vector<uint8_t> staging;
    ActivationView view = seam_make_activation_view(act, arch, staging);

    // Step 7: dispatch (in-process; T6 = mock Scheduler). Zero-copy receive: the
    // graph tensor's own storage IS the output buffer (hld D7).
    if (!state->scheduler) {
        return abort_with("[seam_validate] layer " + std::to_string(layer_idx) +
                          ": no Scheduler installed for a non-planless plan");
    }
    const size_t expected_bytes = ggml_nbytes(t);
    ActivationBuffer out;
    out.data     = t->data;
    out.capacity = expected_bytes;
    DispatchResult dr = state->scheduler->dispatch_layer((int) layer_idx, view, assign, out);

    // Step 8: validate the recombined output.
    if (!dr.success) {
        return abort_with("[seam_dispatch_failed] layer " + std::to_string(layer_idx) +
                          ": " + dr.failure_reason);
    }
    // (todo-9 / T8, ADR-003 Consequences (3)) bytes_written tightening: a REAL
    // Dispatcher always reports the bytes it wrote, so the step-8 check is now
    // unconditional. The former `!= 0` leniency ("0 == unreported") is dropped — a
    // success DispatchResult that fails to report expected_bytes is a contract
    // violation and aborts here. (todo-8's Echo/Zero mocks already report capacity.)
    if (dr.bytes_written != expected_bytes) {
        return abort_with("[seam_validate] layer " + std::to_string(layer_idx) +
                          ": dispatch bytes_written != expected output size");
    }
    // Step 9: output already resides in t->data (zero-copy receive — the mock wrote
    // directly into out.data == t->data). No extra copy.

    // Step 10: telemetry (Seam-owned + Scheduler-returned fields; fire-and-forget).
    std::unordered_set<uint32_t> uniq(assign.expert_id.begin(), assign.expert_id.end());
    TelemetryRecord rec;
    rec.layer_idx                      = (int) layer_idx;
    rec.n_tokens                       = (int) n_tokens;
    rec.n_assignments                  = (int) assign.size();
    rec.n_unique_experts_in_assignment = (int) uniq.size();
    rec.intercept_start_ns             = t_start;
    rec.intercept_end_ns               = now_ns();
    rec.dispatcher_request_id          = dr.dispatcher_request_id;
    rec.retry_count                    = dr.retry_count;
    rec.success                        = dr.success;
    rec.failure_reason                 = dr.failure_reason;
    state->scheduler->publish_telemetry(rec);

    // Step 11: continue the graph.
    return true;
}

// --- hook-entry pending-error check (ADR-003 recorded risk (1); todo-9 / T8) ---
// Within a split, a callback-false skips the split's remaining nodes (no
// dispatch-after-fatal). But ACROSS splits the executor's outer loop continues, so a
// later split could re-enter the hook and dispatch after a fatal was already recorded
// (latent under v0's single-split CPU graphs; live when T8/GPU work makes graphs
// multi-split). The fix: at ask=false seam-node entry, if a fatal is already recorded,
// refuse to dispatch. Crucially we do NOT record a NEW token — the ORIGINAL fatal must
// remain the one the post-compute drain (ff::seam_take_error) surfaces. A debug line
// notes the refusal (below llama-log reach, like the abort path).
bool seam_dispatch_seam_node(SeamHook & hook, ggml_tensor * t) {
    if (!hook.last_error.empty()) {
        std::fprintf(stderr,
                     "ff: [seam_pending_error_refused] refusing dispatch — a "
                     "fatal is already recorded this session (original: %s)\n",
                     hook.last_error.c_str());
        return false;   // original last_error preserved for the drain
    }
    return seam_run_intercept(hook, t);
}

// --- test-only direct drive of the ask=false path (test-plan T-23) ----------
// The pending-error guard's default arm (dispatch after a recorded fatal) is
// engine-internal-future (multi-split graphs), so its liveness is proven by a doctored
// direct invocation (lesson-20 bend clause, recorded). Builds a transient SeamHook with
// `preset_error` and drives seam_dispatch_seam_node on `node`. Returns the dispatch
// result; *out_error receives the resulting last_error (the original, unchanged, iff the
// guard refused). Bypasses the registry — `state`/`node` are supplied by the test.
bool seam_debug_drive_seam_dispatch(SeamState * state, ggml_tensor * node,
                                    const std::string & preset_error,
                                    std::string * out_error) {
    SeamHook h;
    h.state      = state;
    h.live_pass  = ff_pass_type::DECODE;
    h.last_error = preset_error;
    const bool r = seam_dispatch_seam_node(h, node);
    if (out_error) { *out_error = h.last_error; }
    return r;
}

} // namespace ff
