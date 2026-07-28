// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam library internals shared across ff_seam TUs (todo-8 / T6).
// Not installed; not part of the public ff/seam.h surface.
#pragma once

#include "ff/seam.h"
#include <string>

namespace ff {

// The FF eval-callback hook state (per model). Owns the chained user callback + the
// last fatal token so the fork can route it through llama's logger (hld D1 / D8).
struct SeamHook {
    const llama_model *                 model = nullptr;
    SeamState *                         state = nullptr;   // nullptr ⇒ planless (no plan)
    ff_pass_type                        live_pass = ff_pass_type::PREFILL;
    ggml_backend_sched_eval_callback    user_cb = nullptr;
    void *                              user_ud = nullptr;
    ggml_backend_sched_t                sched = nullptr;
    bool                                installed = false;
    std::string                         last_error;        // pending fatal token
};

// The eval-hook execution contract (callback.cpp). Returns true to continue the
// graph, false to cancel (records the fatal token into hook.last_error).
bool seam_run_intercept(SeamHook & hook, ggml_tensor * t);

// The ask=false seam-node dispatch entry (callback.cpp). Wraps seam_run_intercept
// with the ADR-003 recorded-risk (1) hook-entry pending-error check (todo-9 / T8):
// if a fatal is ALREADY recorded for this hook (a prior split, in a future
// multi-split graph), refuse to dispatch — return false WITHOUT recording a new
// token, so the ORIGINAL fatal stays the one the post-compute drain surfaces. The
// trampoline routes ask=false seam nodes through here.
bool seam_dispatch_seam_node(SeamHook & hook, ggml_tensor * t);

// True iff `t` is a Seam intercept node — identified ROBUSTLY by op==GGML_OP_CUSTOM
// AND the custom fun == the Seam stub (survives the arch caller renaming the node to
// "ffn_moe_out-<il>"; NOT name-based). Defined in callback.cpp where the stub lives.
bool seam_is_seam_node(const ggml_tensor * t);

// The per-layer SeamCallbackContext captured as the custom op's userdata (nullptr if
// `t` is not a seam node).
SeamCallbackContext * seam_node_context(const ggml_tensor * t);

} // namespace ff
