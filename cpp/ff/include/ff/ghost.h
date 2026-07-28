// SPDX-License-Identifier: MIT
// Speedwagon v0 — ghost tensor loader support (todo-7 / T5).
//
// This is the T6-facing + loader-facing surface of the ghost-tensor patch
// specified by ghost_tensor_patch_v0_v5 (the loader contract authority). The
// loader (guarded call sites inside ff_llama.cpp's libllama TUs) POPULATES this
// state; the Seam (T6) later CONSUMES it. This todo (T5) only parses/exposes —
// nothing here acts on layer modes (declined/dense/dynamic) or intercepts
// compute. See ffseam _sahltt/IMPLEMENTATION_DECISIONS.md D-037 (ff_ghost placement) /
// D-038 (out-of-band ghost-state registry).
//
// Dependency policy (ghost §9): stdlib + ggml public headers ONLY. No ZeroMQ,
// no llama internals — llama_model is used purely as an opaque registry key
// (never dereferenced here), so this header forward-declares it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <utility>

// ggml public C++ header — for ggml_context_ptr (RAII owner of the storage-less
// ghost descriptor context). Still ggml-public-headers-only per the §9 dependency
// policy; pulls in ggml.h, so the forward decls below for gguf_context/ggml_tensor
// remain (ggml-cpp.h does not declare gguf_context).
#include "ggml-cpp.h"

struct gguf_context;
struct llama_model;

namespace ff {

// Parsed speedwagon.* metadata (ghost §3 step 2g "exposed to other
// Speedwagon components"). declined/dense/dynamic are carried for T6 but NOT
// acted on here (lesson-16: this record is the loader's, not the Seam's).
struct FFMetadata {
    bool                  ff_path = false;   // true iff the file entered the Speedwagon load path
    bool                  stray_keys_ignored = false; // stock path with stray speedwagon.* keys
    std::string           file_kind;         // "head_ghost" | "head_prefill_local"
    uint32_t              schema_version = 0;
    std::string           artifact_contract; // canonical explicit branch; empty for legacy/live
    std::string           dense_head_id;
    std::string           expert_bank_id;
    bool                  has_n_layers = false;
    uint32_t              n_layers = 0;
    std::vector<uint32_t> mtp_layers;         // absent/empty for every v0 file
    std::vector<uint32_t> ghost_tensor_layers;
    std::vector<uint32_t> declined_layers;    // for T6
    std::vector<uint32_t> dense_layers;       // for T6
    std::string           arch;
    std::string           source_path;
    size_t                alignment = 32;     // effective alignment (general.alignment or 32)
    // --- todo-2-5 live-load (SI-1/SI-3) ------------------------------------
    // Set when the GhostState was SYNTHESIZED at load time from a stock `.gguf`
    // + swarm placement (the fifth disposition) rather than parsed from baked
    // speedwagon.* metadata. force_non_mmap records the §C2 invariant: a live
    // HEAD_GHOST source physically carries the routed-expert (ghost) bytes
    // interspersed among real tensors, so whole-file mmap would leave them
    // resident (unmap_fragment trims edges only) — the enforcing caller (ff_head)
    // MUST load with use_mmap=false. swarm_yaml_sha256 is computed at load from
    // the --swarm bytes (SI-3: preserves the F-a1 bind a live head cannot inherit
    // from a baked key); assemble_facts sources it from here for the C8 plan bind.
    bool                  live_synthesized = false;
    bool                  force_non_mmap   = false;
    std::string           swarm_yaml_sha256; // hex; empty when unknown (split path reads the baked key)
    // Non-fatal notices (ghost §3.1 / §5-optional). The guarded loader emits these
    // through llama's logger so tests can capture them (never fprintf — lesson-1).
    std::vector<std::string> warnings;        // WARN level (e.g. stock_extension_ff_kind)
    std::vector<std::string> notices;         // DEBUG level (e.g. stray_ff_keys_ignored)
};

// The out-of-band ghost state built by the loader for one loaded model.
struct GhostState {
    std::unordered_set<std::string> ghost_names;   // O(1) membership — ghost §7
    FFMetadata                      meta;
    size_t                          real_data_extent = 0; // max(offs+nbytes) over non-ghost weights
    // Ghost name → constructed storage-less descriptor (populated post-load). The
    // Seam introspects these for shape (ghost §4 "walkable in the tensor map");
    // owned by this state via ghost_ctx (below), so valid until the model is freed.
    std::unordered_map<std::string, ggml_tensor *> ghost_tensors;
    // Out-of-band owner of the no_alloc ggml context holding the ghost tensor
    // descriptors. The loader transfers it here (NOT into llama_model's
    // pimpl->ctxs_bufs — memory_breakdown() asserts exactly one dummy buffer per
    // no_alloc ctxs_bufs entry, and a ghost ctx has zero buffers; Bug-1/gap-fix-1).
    // Released when this GhostState leaves the registry in ~llama_model, matching
    // the ctxs_bufs lifecycle (D-047 (out-of-band ghost-context ownership)). Makes
    // GhostState move-only (fine: it is only
    // ever moved into/out of the registry, never copied).
    ggml_context_ptr ghost_ctx;

    bool active() const { return meta.ff_path; }
};

// Test-support snapshot (ghost §10 units).
struct GhostStats {
    size_t ghost_count = 0;
    size_t real_data_extent = 0;
};

// ---------------------------------------------------------------------------
// Loader-facing API (called from the guarded fork call sites)
// ---------------------------------------------------------------------------

// Decision tree 2a-2g + 3a (offset alignment) + early §5.4 (name resolves to a
// tensor-info entry) + §5.9 (bidirectional layer cross-check). Returns a
// GhostState whose meta.ff_path indicates whether the Speedwagon load path is
// active. Throws std::runtime_error("ff: [<branch_id>] ...") on any
// fatal (hld D5 tokens). `fname` may be empty (file* entry path, spec OQ3): an
// empty extension is treated as the ".gguf" rows (file_kind authoritative).
GhostState parse_and_validate(const gguf_context * meta,
                              const std::string & fname,
                              const std::string & arch);

// Ghost-name membership (used by the guarded loader to divert construction and
// skip byte-range validation). Cheap O(1).
bool is_ghost_name(const GhostState & st, const std::string & name);

// ---------------------------------------------------------------------------
// todo-2-5 — live-load synthesis + one-shot path-bound override (SI-1/SI-2/SI-3)
//
// The fifth load disposition. A stock `.gguf` carries NO speedwagon.* keys, so
// parse_and_validate would fall through to the stock path (metadata.cpp:130-146).
// Live-load synthesizes the SAME GhostState the splitter would have baked, from
// the source tensor table + swarm placement, and arms a process-global one-shot
// override BOUND to the exact source path. parse_and_validate, seeing a stock
// `.gguf` + absent file_kind + an armed override for that exact path, returns the
// synthesized state (ff_path=true) — WITHOUT any fork call-site change (the
// (meta, fname, arch) signature is not widened; the override is sourced inside
// this editable library). This is the Gate-0 zero-fork-edit channel.
// ---------------------------------------------------------------------------

// Per-layer placement mode (swarm §placement). A layer absent from layer_modes
// is treated as dense/local (never ghosted).
enum FFLayerMode { FF_LAYER_DENSE = 0, FF_LAYER_INTERCEPT = 1, FF_LAYER_DECLINE = 2 };

// The parsed placement a live head resolves before load. The swarm→placement
// parse is the CALLER's job — in v0 ff_head receives it as the `--live-placement`
// argv descriptor that `ff run` derives from the SAME validated plan it pushes
// (SI-017 / D-167 (live placement descriptor); the plan_push structural bootstrap was DEFERRED) —
// this library stays stdlib+ggml-only (§9) and never parses YAML. The classifier
// that turns (tensor table + intercept layers) into a ghost set is the C++
// is_routed_expert_tensor_name — a SECOND implementation vs the splitter's Python
// gguf-py TensorNameMap, held equivalent by the committed L-CLASSIFY leg (ctest
// ff-2-5-classify-equiv) + fail-closed unknown arch (SI-016 re-filed: two
// implementations, equivalence-proven-by-test — NOT a shared classifier).
struct LivePlacement {
    std::string arch;                             // == source general.architecture
    std::string source_path;                      // canonical path the override binds to
    uint32_t    n_layers = 0;                      // normalized trunk block count
    std::vector<uint32_t> mtp_layers;              // v0: empty for supported arches
    bool        prefill_local = false;             // all-local => HEAD_PREFILL_LOCAL, empty ghost set
    std::unordered_map<uint32_t, int> layer_modes; // layer -> FFLayerMode
    std::string swarm_yaml_sha256;                 // sha256(--swarm bytes) hex (SI-3), may be empty
};

// Build the synthesized GhostState from the pre-scanned stock source metadata
// (tensor table + arch + alignment) and the parsed placement. HEAD_GHOST when any
// intercept layer yields ≥1 routed-expert ghost (force_non_mmap set, §C2);
// HEAD_PREFILL_LOCAL when prefill_local (empty ghost set, may mmap). Mirrors the
// splitter's normalization so the synthesized set == the baked set (L-SYNTH).
// Throws ff: [<branch>] on an internally inconsistent placement.
GhostState synthesize_live_ghost_state(const gguf_context * source_meta,
                                       const LivePlacement & pl);

// One-shot, path-bound, owner-thread-bound, fail-closed live-ghost override (mirrors
// the g_registry out-of-band idiom in state.cpp). set arms it; a second arm while armed
// is fail-closed (ff: [live_override_nested]). take consumes it iff BOTH the
// path (exact after weakly_canonical) AND the arming thread match, clearing the arm
// (single-consumer). A path mismatch does NOT consume and returns false (an unrelated
// load proceeds stock). A cross-thread consume of the EXACT armed path is a lifecycle
// error and fails closed (ff: [live_override_cross_thread]) — a distinct stable
// branch token — rather than silently downgrading that load to stock; the override stays
// armed for its owner. clear is idempotent (exception-cleanup path).
// set returns the monotonic arm GENERATION it stamped (the RAII guard records it to scope
// its clear; other callers may ignore it). Generations start at 1 (0 is "never armed").
uint64_t    set_live_ghost_override(const std::string & canonical_path, GhostState st);
bool        take_live_ghost_override(const std::string & path, GhostState & out);
void        clear_live_ghost_override();
bool        live_ghost_override_armed();
std::string live_ghost_override_path();

// RAII arm-and-auto-clear guard for the single-model live-load window (gap-fix-2 M1,
// hardened gap-fix-3). Constructing it arms the override for `canonical_path` (may throw
// [live_override_nested], in which case nothing was armed and there is nothing to clean)
// and records the arm GENERATION. Unless disarm() was called, its destructor clears the
// override ONLY IF the currently-armed override is still the guard's own generation — so
// if the model load between arm and consume THROWS (or returns null), the leaked armed
// override is cleared, but a NEWER override armed by another thread after this guard's own
// was consumed is never clobbered. The caller calls disarm() only after a successful load
// has consumed the override.
class LiveGhostOverrideGuard {
public:
    LiveGhostOverrideGuard(const std::string & canonical_path, GhostState st);
    ~LiveGhostOverrideGuard();
    void disarm() noexcept { active_ = false; }
    LiveGhostOverrideGuard(const LiveGhostOverrideGuard &)             = delete;
    LiveGhostOverrideGuard & operator=(const LiveGhostOverrideGuard &) = delete;
private:
    bool     active_     = true;   // destructor clears while active
    uint64_t generation_ = 0;      // the arm generation this guard owns (0 = never armed)
};

// Conservative per-architecture routed-expert classifier (ghost §2.6). Unknown
// arch ⇒ false ⇒ reject ("the right failure mode"). Anchored matching, not a
// substring test. Also usable stand-alone by the classifier unit test.
bool is_routed_expert_tensor_name(const std::string & arch, const std::string & name);

// §5 post-load validation over the model's loaded (name, tensor) pairs. The
// guarded caller passes model.tensors_by_name (this lib never reaches into
// llama internals). Throws on any §5 failure with the hld D5 token. As a side
// effect, populates st.ghost_tensors (the name→descriptor map T6 introspects).
// Also the unit-route target for the three internal-error branches (doctored
// state) — hence the non-const GhostState.
//
// `no_alloc` = true for a fit-probe (common_fit_params) load: the loader
// simulates allocation, so EVERY persistent weight — ghost and non-ghost alike —
// is storage-less, and the §5.5 "non-ghost must have backing storage" leg would
// false-fire. Under no_alloc that leg is skipped; the ghost §5.4/§5.6 storage
// invariants and the descriptor-map population still run (review-2 Bug 3 fix;
// probe models are discarded, so the skipped check never protects a live model).
void post_load_validate(GhostState & st,
                        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors,
                        bool no_alloc = false);

// ---------------------------------------------------------------------------
// Out-of-band registry keyed by const llama_model * (ghost §4 / hld D2)
// ---------------------------------------------------------------------------
void register_ghost_state(const llama_model & m, GhostState st); // at end of a successful load
void release_ghost_state (const llama_model & m);                // from the model-free path
const GhostState * ghost_state(const llama_model & m);           // nullptr for a stock load

// ---------------------------------------------------------------------------
// T6-facing queries (seam_patch_points §3/§4 consume these; not user-facing)
// ---------------------------------------------------------------------------
bool is_ghost_tensor(const llama_model & m, const std::string & name);
bool is_ghost_tensor(const llama_model & m, const ggml_tensor * t); // ptr→name via t->name
const std::unordered_set<std::string> & ghost_set(const llama_model & m); // empty set for stock loads
const ggml_tensor * ghost_tensor(const llama_model & m, const std::string & name); // nullptr if not a ghost
const FFMetadata * ff_metadata(const llama_model & m);            // nullptr for a stock load
GhostStats ghost_stats(const llama_model & m);

} // namespace ff
