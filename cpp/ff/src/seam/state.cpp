// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam state, model-keyed registry, §6 decision, eval-hook wiring.
// (todo-8 / T6.) Zmq-free; stdlib + ggml public headers + ff/ghost.h only.

#include "ff/seam.h"
#include "seam_internal.h"

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ff {

// ---------------------------------------------------------------------------
// SeamState member queries (seam §3 PP4: O(1) lookup; OOR ⇒ not-intercepted)
// ---------------------------------------------------------------------------
LayerMode SeamState::get_layer_mode(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= (int) plan.modes.size()) {
        // Out-of-range (e.g. an MTP index — main-stack-only sizing, seam §3 forward
        // note) is defensively reported as DECLINE (not intercepted).
        return LayerMode::DECLINE;
    }
    return plan.modes[layer_idx];
}

bool SeamState::is_intercept(int layer_idx) const {
    return get_layer_mode(layer_idx) == LayerMode::INTERCEPT;
}

namespace {

struct Registry {
    std::mutex                                         mtx;
    std::unordered_map<const llama_model *, SeamState> states;
    std::unordered_map<const llama_model *, SeamHook>  hooks;
    std::unordered_map<const llama_model *, bool>      skip_next_install;
};

Registry & registry() {
    static Registry r;
    return r;
}

// Wire per-layer contexts to point back at their owning state.
void rebind_contexts(SeamState & st) {
    for (auto & c : st.contexts) {
        c.state = &st;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// The §6 decision table — VERBATIM (hld D3 / seam §6). Pure.
// ---------------------------------------------------------------------------
GraphDecision seam_graph_decision(LayerMode mode, FileKind kind, ff_pass_type pass) {
    switch (mode) {
        case LayerMode::DENSE:
            // No MoE compute path entered — build_moe_ffn is not even called for a
            // true dense layer. Reported as LOCAL_STOCK (N/A-by-arch, hld D3).
            return GraphDecision::LOCAL_STOCK;
        case LayerMode::DECLINE:
            // Local routed-expert FFN as upstream; the head file has the weights.
            return GraphDecision::LOCAL_STOCK;
        case LayerMode::INTERCEPT:
            if (kind == FileKind::HEAD_GHOST) {
                return GraphDecision::SEAM_NODE;                 // any pass
            }
            if (kind == FileKind::HEAD_PREFILL_LOCAL) {
                return (pass == ff_pass_type::DECODE)
                           ? GraphDecision::SEAM_NODE            // decode → callback
                           : GraphDecision::LOCAL_STOCK;         // prefill → local
            }
            // Unknown head kind with an intercept plan: treat as ghost (fail-safe to
            // the seam node — never build a local node we can't back).
            return GraphDecision::SEAM_NODE;
        case LayerMode::DYNAMIC:
            // Reserved in v0; rejected at install, so this is unreachable. Treated as
            // intercept per the table if it ever appears.
            return GraphDecision::SEAM_NODE;
    }
    return GraphDecision::LOCAL_STOCK;
}

GraphDecision seam_build_decision(const llama_model & model, int layer_idx,
                                  ff_pass_type pass, bool layer_is_ghost) {
    SeamState * st = seam_state(model);
    if (st) {
        return seam_graph_decision(st->get_layer_mode(layer_idx), st->file_kind, pass);
    }
    // Planless fallback (D5): a ghost routed-expert weight must NEVER enter an
    // executable node — build the (planless) seam node structurally. Non-ghost layers
    // fall through stock. This uses the loader's ghost SET only; no dispatch decision.
    if (layer_is_ghost && ghost_state(model) && ghost_state(model)->active()) {
        return GraphDecision::SEAM_NODE;
    }
    return GraphDecision::LOCAL_STOCK;
}

// ---------------------------------------------------------------------------
// Install / query / release
// ---------------------------------------------------------------------------
void seam_install(const llama_model & model, SeamPlan plan, SeamArchParams arch,
                  FileKind file_kind, SchedulerIface * scheduler) {
    // Guardrail (hld D3): `dynamic` in a v0 plan is fatal at install.
    for (size_t il = 0; il < plan.modes.size(); ++il) {
        if (plan.modes[il] == LayerMode::DYNAMIC) {
            throw std::runtime_error(
                "ff: [seam_dynamic_reserved] layer " + std::to_string(il) +
                ": dynamic placement mode is reserved in v0");
        }
    }
    arch.max_tokens_per_request      = plan.max_tokens_per_request;
    arch.max_assignments_per_request = plan.max_assignments_per_request;
    if (arch.n_layers == 0) {
        arch.n_layers = (int) plan.modes.size();
    }

    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    // Update the model's state IN PLACE (operator[] default-constructs it on first
    // install). This overwrites any existing state — e.g. a planless state lazily
    // provisioned during a prior context-init reserve — so an explicit install always
    // wins, while PRESERVING the contexts vector's storage when the layer count is
    // unchanged. That storage stability is load-bearing for the seam §4 step-1
    // defense-in-depth re-check: a seam node built under a prior plan captures
    // &contexts[il] as its userdata; a same-shape plan re-install must leave that
    // pointer valid so the reused node can be re-checked (and aborted) against the new
    // plan rather than dereferencing freed memory (callback.cpp intercept-set re-check).
    SeamState & st = reg.states[&model];
    st.plan      = std::move(plan);
    st.arch      = arch;
    st.file_kind = file_kind;
    st.scheduler = scheduler;
    st.planless  = false;
    st.contexts.resize(st.arch.n_layers);   // keeps the buffer when size is unchanged
    for (int il = 0; il < st.arch.n_layers; ++il) {
        st.contexts[il].layer_idx = il;
        st.contexts[il].head_kind = file_kind;
        st.contexts[il].planless  = false;
    }
    rebind_contexts(st);
}

SeamState * seam_state(const llama_model & model) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto it = reg.states.find(&model);
    return it == reg.states.end() ? nullptr : &it->second;
}

const SeamState * seam_state_c(const llama_model & model) {
    return seam_state(model);
}

void release_seam_state(const llama_model & model) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    reg.states.erase(&model);
    reg.hooks.erase(&model);
    reg.skip_next_install.erase(&model);
}

SeamCallbackContext * seam_context_for(const llama_model & model, int layer_idx,
                                       ff_pass_type pass, const SeamArchParams & arch,
                                       bool layer_is_ghost) {
    (void) layer_is_ghost;
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);

    auto it = reg.states.find(&model);
    if (it == reg.states.end()) {
        // Planless — lazily provision a ghost-set-only SeamState (D5).
        SeamState st;
        st.arch      = arch;
        st.file_kind = FileKind::HEAD_GHOST; // ghost set active ⇒ treat as ghost head
        st.scheduler = nullptr;
        st.planless  = true;
        int n = arch.n_layers > 0 ? arch.n_layers : (layer_idx + 1);
        st.plan.modes.assign(n, LayerMode::INTERCEPT);
        st.contexts.resize(n);
        for (int il = 0; il < n; ++il) {
            st.contexts[il].layer_idx = il;
            st.contexts[il].head_kind = FileKind::HEAD_GHOST;
            st.contexts[il].planless  = true;
        }
        it = reg.states.emplace(&model, std::move(st)).first;
        rebind_contexts(it->second);
    }
    SeamState & st = it->second;
    // Refresh model-derived arch fields from the live build (the plan's operational
    // BOUNDS — max_tokens/max_assignments — are authoritative and preserved; the
    // shape fields come from the actual model so validation matches the graph).
    if (arch.n_routed_experts > 0) { st.arch.n_routed_experts = arch.n_routed_experts; }
    if (arch.router_top_k    > 0) { st.arch.router_top_k     = arch.router_top_k; }
    if (arch.hidden_dim      > 0) { st.arch.hidden_dim       = arch.hidden_dim; }
    if (arch.n_layers        > 0) { st.arch.n_layers         = arch.n_layers; }
    st.arch.activation_dtype = arch.activation_dtype;
    if (layer_idx < 0 || layer_idx >= (int) st.contexts.size()) {
        st.contexts.resize(layer_idx + 1);
        for (int il = 0; il < (int) st.contexts.size(); ++il) {
            if (st.contexts[il].layer_idx < 0) {
                st.contexts[il].layer_idx = il;
                st.contexts[il].head_kind = st.file_kind;
                st.contexts[il].planless  = st.planless;
            }
        }
        rebind_contexts(st);
    }
    SeamCallbackContext & c = st.contexts[layer_idx];
    c.build_pass = pass;      // rewritten at each rebuild (hld D4)
    c.planless   = st.planless;
    c.head_kind  = st.file_kind;
    return &c;
}

// ---------------------------------------------------------------------------
// Eval-hook wiring
// ---------------------------------------------------------------------------
bool seam_hook_needed(const llama_model & model) {
    if (seam_state(model) != nullptr) {
        return true;
    }
    const GhostState * gs = ghost_state(model);
    return gs && gs->active();
}

extern "C" bool ff_seam_eval_cb_trampoline(ggml_tensor * t, bool ask, void * ud);

void seam_install_eval_hook(ggml_backend_sched_t sched, const llama_model & model,
                            ff_pass_type live_pass,
                            ggml_backend_sched_eval_callback user_cb, void * user_ud) {
    auto & reg = registry();
    SeamHook * hook = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto sk = reg.skip_next_install.find(&model);
        if (sk != reg.skip_next_install.end() && sk->second) {
            sk->second = false;          // one-shot
            return;                      // simulate a bypassed install site (test)
        }
        SeamHook & h = reg.hooks[&model];
        h.model     = &model;
        h.state     = reg.states.count(&model) ? &reg.states.at(&model) : nullptr;
        h.live_pass = live_pass;
        h.user_cb   = user_cb;
        h.user_ud   = user_ud;
        h.sched     = sched;
        h.installed = true;
        hook = &h;
    }
    ggml_backend_sched_set_eval_callback(sched, &ff_seam_eval_cb_trampoline, hook);
}

bool seam_hook_installed(ggml_backend_sched_t sched, const llama_model & model) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto it = reg.hooks.find(&model);
    return it != reg.hooks.end() && it->second.installed && it->second.sched == sched;
}

void seam_debug_skip_next_hook_install(const llama_model & model, bool skip) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    reg.skip_next_install[&model] = skip;
}

bool seam_debug_set_live_pass(const llama_model & model, ff_pass_type pass) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto it = reg.hooks.find(&model);
    if (it == reg.hooks.end() || !it->second.installed) { return false; }
    it->second.live_pass = pass;
    return true;
}

bool seam_take_error(const llama_model & model, std::string * out) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto it = reg.hooks.find(&model);
    if (it == reg.hooks.end() || it->second.last_error.empty()) {
        return false;
    }
    if (out) { *out = it->second.last_error; }
    it->second.last_error.clear();
    return true;
}

// The trampoline routes to the contract implementation (callback.cpp). Kept extern
// "C" so it is a plain function pointer the ggml sched can hold.
extern "C" bool ff_seam_eval_cb_trampoline(ggml_tensor * t, bool ask, void * ud) {
    SeamHook * h = reinterpret_cast<SeamHook *>(ud);
    const bool is_seam = seam_is_seam_node(t);
    if (ask) {
        bool ff_need   = is_seam;
        bool user_need = h && h->user_cb ? h->user_cb(t, true, h->user_ud) : false;
        return ff_need || user_need;
    }
    if (is_seam) {
        return seam_dispatch_seam_node(*h, t);   // entry-check + intercept (todo-9 / T8)
    }
    return h && h->user_cb ? h->user_cb(t, false, h->user_ud) : true;
}

} // namespace ff
