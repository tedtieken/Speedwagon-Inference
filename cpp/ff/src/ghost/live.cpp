// SPDX-License-Identifier: MIT
// Speedwagon v0 — live-load ghost-set synthesis + one-shot path-bound override
// (todo-2-5). THE ZERO-FORK-EDIT CHANNEL (Gate-0).
//
// A stock `.gguf` carries no artifact-namespace metadata, so parse_and_validate
// (metadata.cpp) would fall through to the stock path. Live-load synthesizes the
// SAME GhostState the offline splitter would have baked — from the source tensor
// table + the swarm placement — and arms a process-global, one-shot, path-bound
// override. parse_and_validate consumes it as the FIFTH disposition without any
// fork call-site change: the (meta, fname, arch) signature is untouched; the
// override is sourced entirely inside this editable library. See spec-arch-hld
// §C1/§C2/§3 and SPEC_ISSUES SI-1/SI-2/SI-3.
//
// Dependency policy (ghost §9): stdlib + ggml public headers ONLY — no YAML, no
// sha256, no llama internals. The swarm→placement parse and the sha256(--swarm)
// are the CALLER's job (ff_head / the plan_push layer modes); this TU only turns
// a parsed LivePlacement + source tensor table into a validated GhostState. The
// routed-expert classifier is the C++ is_routed_expert_tensor_name — a SECOND
// implementation vs the splitter's Python gguf-py TensorNameMap, held equivalent by
// the committed L-CLASSIFY leg (ctest ff-2-5-classify-equiv over classify_golden.txt)
// + fail-closed unknown arch (SI-016 re-filed: two implementations, proven-by-test).
#include "ff/ghost.h"

#include "gguf.h"
#include "ggml.h"

#include <algorithm>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace ff {

namespace {

[[noreturn]] void ff_fatal(const char * branch, const std::string & msg) {
    throw std::runtime_error(std::string("ff: [") + branch + "] " + msg);
}

// ff-split ghost-name layer convention == stock weight_name_comparer:
// sscanf(name, "blk.%d.", &il). Returns -1 if no layer index parses. (Same shape
// as metadata.cpp's layer_of; kept TU-local so the two disposition paths stay
// independent compilation units.)
int layer_of(const std::string & name) {
    int il = -1;
    sscanf(name.c_str(), "blk.%d.", &il);
    return il;
}

// Canonicalize a path for override binding. weakly_canonical resolves a
// non-existent tail and collapses `.`/`..` without requiring the file to exist;
// on any error we fall back to the raw string (still an exact-match contract).
std::string canonical(const std::string & p) {
    if (p.empty()) { return p; }
    try {
        return std::filesystem::weakly_canonical(std::filesystem::path(p)).string();
    } catch (...) {
        return p;
    }
}

// ---- the process-global one-shot override (mirrors state.cpp's g_registry) ----
// Bound to BOTH the exact canonical source path AND the arming thread: take() consumes
// only when the caller's thread and path both match, so a concurrent unrelated load on
// another thread can never steal the override (it proceeds stock). v0 loads one model
// per process on one thread (ff_head arms + loads on the same thread), so same-thread
// consume always holds in practice; the owner-thread bind is defense for that invariant.
std::mutex                  g_ov_mtx;
bool                        g_ov_armed = false;
std::string                 g_ov_path;   // canonicalized
std::thread::id             g_ov_thread; // the thread that armed it (owner)
std::unique_ptr<GhostState> g_ov_state;  // move-only owner (GhostState holds a ggml_context_ptr)
// Monotonic arm generation (gap-fix-3 M1): stamped on every arm. The RAII guard records
// the generation it armed and its destructor clears ONLY if the currently-armed override
// is still that same generation — so a guard whose window failed AFTER its override was
// consumed and a NEWER override was armed can never clear the newer one (the Codex
// interleaving: arm A -> consume A -> arm B -> A's guard destructs -> B must survive).
// Monotonic within any process lifetime: one increment per model-load arm; wraps only
// after 2^64 arms (unreachable). Generation 0 is reserved as "never armed" (the guard's default).
uint64_t                    g_ov_generation = 0;

} // namespace

GhostState synthesize_live_ghost_state(const gguf_context * source_meta,
                                       const LivePlacement & pl) {
    GhostState st;
    st.meta.arch             = pl.arch;
    st.meta.source_path      = pl.source_path;
    st.meta.ff_path          = true;
    st.meta.live_synthesized = true;
    st.meta.schema_version   = 1;
    st.meta.n_layers         = pl.n_layers;
    st.meta.has_n_layers     = (pl.n_layers > 0);
    st.meta.mtp_layers       = pl.mtp_layers;
    st.meta.swarm_yaml_sha256 = pl.swarm_yaml_sha256;

    // effective alignment (general.alignment or 32) — same rule as the split path.
    {
        const int64_t kid = gguf_find_key(source_meta, "general.alignment");
        if (kid >= 0 && gguf_get_kv_type(source_meta, kid) == GGUF_TYPE_UINT32) {
            const uint32_t a = gguf_get_val_u32(source_meta, kid);
            st.meta.alignment = (a != 0) ? a : 32;
        } else {
            st.meta.alignment = 32;
        }
    }

    // declined / dense layers derive from placement alone (independent of ghosting
    // — the split bakes declined_layers even for a prefill_local head). Sorted,
    // deduped, matching the splitter's ascending layer lists.
    for (const auto & [L, mode] : pl.layer_modes) {
        if (mode == FF_LAYER_DECLINE) { st.meta.declined_layers.push_back(L); }
        else if (mode == FF_LAYER_DENSE) { st.meta.dense_layers.push_back(L); }
    }
    std::sort(st.meta.declined_layers.begin(), st.meta.declined_layers.end());
    std::sort(st.meta.dense_layers.begin(),   st.meta.dense_layers.end());

    if (pl.prefill_local) {
        // HEAD_PREFILL_LOCAL: all weights local, empty ghost set — may mmap (§C2).
        st.meta.file_kind      = "head_prefill_local";
        st.meta.force_non_mmap = false;
        return st;
    }

    // HEAD_GHOST: enumerate the source tensor table; a tensor on an INTERCEPT layer
    // that classifies as a routed expert (C++ classifier, equivalence-proven per SI-016) becomes a ghost.
    st.meta.file_kind      = "head_ghost";
    st.meta.force_non_mmap = true;   // §C2 invariant (the enforcing caller sets use_mmap=false)

    std::vector<std::string> names;                 // insertion order for bidir check
    std::unordered_set<uint32_t> ghost_layer_set;   // intercept layers that produced ≥1 ghost
    const int64_t n_tensors = gguf_get_n_tensors(source_meta);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(source_meta, i);
        const int il = layer_of(name);
        if (il < 0) { continue; }
        auto it = pl.layer_modes.find((uint32_t) il);
        if (it == pl.layer_modes.end() || it->second != FF_LAYER_INTERCEPT) { continue; }
        if (!is_routed_expert_tensor_name(pl.arch, name)) { continue; }
        if (st.ghost_names.count(name)) {
            ff_fatal("live_synth_duplicate",
                     "source " + pl.source_path + " has duplicate routed-expert tensor '" +
                     name + "'; the source GGUF is malformed.");
        }
        st.ghost_names.insert(name);
        names.push_back(name);
        ghost_layer_set.insert((uint32_t) il);
    }

    // ghost_tensor_layers = sorted intercept layers that actually yielded a ghost.
    st.meta.ghost_tensor_layers.assign(ghost_layer_set.begin(), ghost_layer_set.end());
    std::sort(st.meta.ghost_tensor_layers.begin(), st.meta.ghost_tensor_layers.end());

    // Internal consistency (mirrors the split-path §2d/§2f/§5.9 invariants). A
    // head_ghost with no ghost is a placement error (an intercept layer that has
    // no routed-expert tensor in the source, or an all-decline swarm without
    // prefill_local — the caller should have chosen prefill_local instead).
    if (st.ghost_names.empty()) {
        ff_fatal("live_synth_no_ghosts",
                 "live HEAD_GHOST synthesis for " + pl.source_path + " produced an empty ghost "
                 "set: no intercept layer carries a routed-expert tensor. For an all-local head, "
                 "select prefill_local.");
    }
    // Every intercept layer that carries routed experts must be represented; every
    // ghost name's layer must be declared (bidirectional, ghost §5.9) — true by
    // construction here, asserted defensively.
    for (uint32_t L : st.meta.ghost_tensor_layers) {
        bool found = false;
        for (const auto & n : names) { if (layer_of(n) == (int) L) { found = true; break; } }
        if (!found) {
            ff_fatal("live_synth_bidirectional",
                     "internal: synthesized ghost layer " + std::to_string(L) +
                     " has no ghost name in " + pl.source_path + ".");
        }
    }
    return st;
}

uint64_t set_live_ghost_override(const std::string & canonical_path, GhostState st) {
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    if (g_ov_armed) {
        ff_fatal("live_override_nested",
                 "a live-ghost override is already armed for '" + g_ov_path +
                 "'; arming a second override (for '" + canonical(canonical_path) +
                 "') is a lifecycle error. Load one model at a time.");
    }
    g_ov_armed      = true;
    g_ov_path       = canonical(canonical_path);
    g_ov_thread     = std::this_thread::get_id();
    g_ov_state      = std::make_unique<GhostState>(std::move(st));
    g_ov_generation += 1;                    // stamp a fresh generation for this arm
    return g_ov_generation;                  // the RAII guard records this to scope its clear
}

bool take_live_ghost_override(const std::string & path, GhostState & out) {
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    if (!g_ov_armed) { return false; }
    if (canonical(path) != g_ov_path) {
        // Path mismatch: do NOT consume — this load is not the armed one (it may be an
        // unrelated stock load on any thread); it proceeds through the stock path. The
        // armed override waits for its path. No token: this is not a misuse.
        return false;
    }
    if (std::this_thread::get_id() != g_ov_thread) {
        // Cross-thread consume of the EXACT armed path: a lifecycle error. Fail closed
        // with a distinct stable branch token rather than silently downgrading this load
        // to stock (which would lose the live intent). The override stays armed for its
        // owner thread (not consumed / not cleared here).
        ff_fatal("live_override_cross_thread",
                 "the live-ghost override for '" + g_ov_path + "' was armed on a different "
                 "thread; consuming it from this thread is a lifecycle error. Arm and load on "
                 "the same thread (v0 loads one model per process).");
    }
    out = std::move(*g_ov_state);   // single-consumer: hand off the synthesized state
    g_ov_state.reset();
    g_ov_armed  = false;
    g_ov_path.clear();
    g_ov_thread = std::thread::id();
    return true;
}

void clear_live_ghost_override() {
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    g_ov_armed  = false;
    g_ov_path.clear();
    g_ov_thread = std::thread::id();
    g_ov_state.reset();
}

bool live_ghost_override_armed() {
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    return g_ov_armed;
}

std::string live_ghost_override_path() {
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    return g_ov_path;
}

// RAII guard (gap-fix-2 M1, hardened gap-fix-3): arm on construct recording the arm
// GENERATION; the destructor clears ONLY the override IT armed (same generation), so it
// can never clear a NEWER override armed after its own was consumed.
LiveGhostOverrideGuard::LiveGhostOverrideGuard(const std::string & canonical_path, GhostState st) {
    // set returns the generation it stamped. If it throws [live_override_nested], the
    // ctor body is abandoned — generation_ stays 0 (never a real generation, since arms
    // start at 1) so the destructor's generation-scoped clear is a guaranteed no-op.
    generation_ = set_live_ghost_override(canonical_path, std::move(st));
}

LiveGhostOverrideGuard::~LiveGhostOverrideGuard() {
    if (!active_) { return; }   // disarmed after a successful consuming load
    std::lock_guard<std::mutex> lk(g_ov_mtx);
    // Clear ONLY if the currently-armed override is still the one WE armed (same
    // generation). If our override was consumed and someone re-armed a newer one, the
    // generations differ and we leave the newer override untouched (the Codex interleaving).
    if (g_ov_armed && g_ov_generation == generation_) {
        g_ov_armed  = false;
        g_ov_path.clear();
        g_ov_thread = std::thread::id();
        g_ov_state.reset();
    }
}

} // namespace ff
