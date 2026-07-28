// SPDX-License-Identifier: MIT
// Speedwagon v0 — out-of-band ghost-state registry + §5 post-load validation
// (todo-7 / T5).
//
// Ghost state is stored out-of-band (a process-global map keyed by the model
// pointer) rather than as a llama_model member, because llama-model.h is
// included by an out-of-target TU and a guarded member would diverge struct
// layout across TUs in a flag-on build (arch.md ABI hazard; hld D2). The model
// pointer is used ONLY as an opaque key — never dereferenced here. See ffseam
// _sahltt/IMPLEMENTATION_DECISIONS.md D-038 (out-of-band ghost-state registry).
#include "ff/ghost.h"

#include "ggml.h"

#include <map>
#include <mutex>
#include <stdexcept>

namespace ff {

namespace {
std::mutex                                 g_mtx;
std::map<const llama_model *, GhostState>  g_registry;

const std::unordered_set<std::string> & empty_name_set() {
    static const std::unordered_set<std::string> e;
    return e;
}

[[noreturn]] void ff_fatal(const char * branch, const std::string & msg) {
    throw std::runtime_error(std::string("ff: [") + branch + "] " + msg);
}
} // namespace

bool is_ghost_name(const GhostState & st, const std::string & name) {
    return st.ghost_names.find(name) != st.ghost_names.end();
}

void post_load_validate(GhostState & st,
                        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors,
                        bool no_alloc) {
    if (!st.active()) { return; }
    const std::string & path = st.meta.source_path;
    st.ghost_tensors.clear();

    // Index the loaded tensors by name for §5.4 resolution.
    // (One pass — cold path, O(N); ghost §7.)
    // §5.4/§5.5/§5.6: storage invariants over every loaded persistent weight.
    size_t seen_ghosts = 0;
    for (const auto & [name, t] : tensors) {
        const bool is_ghost = is_ghost_name(st, name);
        if (is_ghost) {
            ++seen_ghosts;
            st.ghost_tensors[name] = t; // expose the descriptor for T6 / tests
            // §5.4: ghost has NO backing storage (CPU: data==nullptr).
            if (t->data != nullptr) {
                ff_fatal("ghost_has_storage",
                         "internal loader error: ghost tensor '" + name + "' in " + path +
                         " has data != nullptr; this is a Speedwagon ff_llama.cpp bug.");
            }
            // §5.6: ghost placed on no compute backend (no buffer attached).
            if (t->buffer != nullptr) {
                ff_fatal("ghost_on_backend",
                         "internal loader error: ghost tensor '" + name + "' in " + path +
                         " was placed on a compute backend; this is a Speedwagon "
                         "ff_llama.cpp bug.");
            }
        } else {
            // §5.5: non-ghost persistent weight MUST have backing storage.
            // Skipped on a no_alloc fit-probe load: the probe simulates allocation
            // so real weights are storage-less too and this would false-fire
            // (review-2 Bug 3; gap-fix-2). Probe models are discarded — the Seam
            // never sees them, so the check protects nothing here.
            if (!no_alloc && t->data == nullptr && t->buffer == nullptr) {
                ff_fatal("nonghost_missing_storage",
                         "internal loader error: tensor '" + name + "' in " + path +
                         " has no backing storage but is not in the ghost set; this is a "
                         "Speedwagon ff_llama.cpp bug.");
            }
        }
    }

    // §5.4 (membership consistency): every declared ghost name resolved to a
    // loaded tensor. seen_ghosts counts ghost-named loaded tensors; it must
    // equal the declared count (also re-affirms §5.3 no-duplicate).
    if (seen_ghosts != st.ghost_names.size()) {
        ff_fatal("ghost_name_not_in_tensor_info",
                 "post-load: " + std::to_string(seen_ghosts) + " of " +
                 std::to_string(st.ghost_names.size()) + " declared ghost tensors resolved to a "
                 "loaded tensor in " + path + "; a ghost name has no tensor.");
    }
}

void register_ghost_state(const llama_model & m, GhostState st) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_registry[&m] = std::move(st);
}

void release_ghost_state(const llama_model & m) {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_registry.erase(&m);
}

const GhostState * ghost_state(const llama_model & m) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_registry.find(&m);
    return it == g_registry.end() ? nullptr : &it->second;
}

bool is_ghost_tensor(const llama_model & m, const std::string & name) {
    const GhostState * st = ghost_state(m);
    return st != nullptr && is_ghost_name(*st, name);
}

bool is_ghost_tensor(const llama_model & m, const ggml_tensor * t) {
    if (t == nullptr) { return false; }
    return is_ghost_tensor(m, std::string(ggml_get_name(t)));
}

const std::unordered_set<std::string> & ghost_set(const llama_model & m) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_registry.find(&m);
    return it == g_registry.end() ? empty_name_set() : it->second.ghost_names;
}

const ggml_tensor * ghost_tensor(const llama_model & m, const std::string & name) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_registry.find(&m);
    if (it == g_registry.end()) { return nullptr; }
    auto jt = it->second.ghost_tensors.find(name);
    return jt == it->second.ghost_tensors.end() ? nullptr : jt->second;
}

const FFMetadata * ff_metadata(const llama_model & m) {
    const GhostState * st = ghost_state(m);
    return st == nullptr ? nullptr : &st->meta;
}

GhostStats ghost_stats(const llama_model & m) {
    GhostStats out;
    const GhostState * st = ghost_state(m);
    if (st != nullptr) {
        out.ghost_count       = st->ghost_names.size();
        out.real_data_extent  = st->real_data_extent;
    }
    return out;
}

} // namespace ff
