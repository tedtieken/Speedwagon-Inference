// SPDX-License-Identifier: MIT
// ff::kggml::HotExpertCache — todo-2-23: basic hot-expert VRAM caching, per-layer LRU.
//
// A cache MODE layered ABOVE the todo-2-6 ggml_cuda whole-set-resident worker (never a fork
// of it). Each MoE layer gets its OWN fixed VRAM budget, its OWN LRU list, and fixed
// preallocated per-layer slabs; on a miss the routed expert is computed on the CPU IMMEDIATELY
// (the hot path never stalls on a VRAM load) and promoted into VRAM AFTERWARD, asynchronously
// on a dedicated mover thread + second device stream. Zmq-FREE (ggml public headers only, the
// ff_kggml / bench-ff-kggml zero-fork-edit precedent). See _sahltt/todos/todo-2-23/spec-arch-hld.md
// and D-168 (HotExpertCache authority in C++)..D-173 (additive cache C ABI).
//
// Structure:
//   LruLayer         — the PURE per-layer LRU + slot state machine (no ggml). Unit-tested
//                      directly (test-plan T-1) with fake capacities/budgets. Owns residency
//                      map, LRU order, pending/dedup set, per-layer counters.
//   HotExpertCache   — composes LruLayer + a full CPU ExpertSet (miss engine) + device slabs
//                      + a Compute per role + the mover thread. Owns the compute() hit/miss
//                      split and the async promotion.
#pragma once

#include "ff/kggml.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// todo-2-28 (D-236 (colibri uring.h reader)/D-237 (tier model)): the NVMe-tier batched reader lives in src/profile/tier_io.h (its own
// Apache-boundary-adjacent unit). Forward-declared here; kcache.cpp includes the full header so
// kcache.h stays consumable without adding src/profile to every downstream include path.
namespace ff { namespace tier { class TierIo; } }

namespace ff {
namespace kggml {

// todo-2-29 (D-238 (placement policy)): the placement/eviction POLICY for the partial-residency regime. Its own
// worker-side unit (src/profile/roster_policy.{h,cpp}, the tier_io precedent) — NOT the fork, NOT a
// 2-28 seam it consumes. Forward-declared so kcache.h holds a unique_ptr<RosterPolicy> without the
// full type (~HotExpertCache is already out-of-line, so the incomplete-type member is fine).
class RosterPolicy;
// todo-2-30 live wiring (review-1 ledger #1): the predictive-prefetch surface. Forward-declared so the
// public header stays free of roster_prefetch.h; held via pointers, constructed ONLY when
// FF_KCACHE_PREFETCH / FF_KCACHE_TARGET_ROSTER opted in (the inertness law — no object otherwise).
class Predictor;
class RosterBuilder;
class RosterSource;
class PrefetchExecutor;
class PrefetchTarget;

enum class SlotState { Empty, Loading, Ready };

// Per-layer counters (a snapshot copy is returned to tests / the stats JSON). All monotonic.
struct LayerStats {
    int64_t budget_bytes = 0;
    int64_t slot_bytes = 0;         // allocator-real per-expert {gate,up,down} bytes
    int64_t allocated_bytes = 0;    // Σ actual slab allocation (<= budget)
    int     capacity = 0;
    int     residents = 0;          // current Ready count (live, not monotonic)
    int64_t lookups = 0;
    int64_t ready_hits = 0;
    int64_t cold_misses = 0;
    int64_t pending_misses = 0;     // miss while queued/Loading
    int64_t evictions = 0;
    int64_t promo_queued = 0;
    int64_t promo_deduped = 0;
    int64_t promo_dropped = 0;      // queue full or no evictable slot
    int64_t pinned_dropped = 0;     // todo-2-3 F1 (D-199 (pinned mover-drain guard)): dropped at the mover drain because the
                                    // cache was pinned AFTER the promotion was queued (never admitted)
    int64_t promo_started = 0;
    int64_t promo_completed = 0;
    int64_t promo_failed = 0;
};

// A lease on a Ready slot returned by lookup(); the caller must release() it after compute so a
// leased slot is never evicted mid-request.
struct Lease {
    bool     hit = false;
    int      slot = -1;
    uint64_t generation = 0;
    int      expert = -1;
    // todo-2-30 pass-2 (i) B1: this Ready hit landed on a slot the prefetch executor had SPECULATIVELY
    // promoted and that had NOT yet served a demand hit — a prefetch WIN. lookup() clears the slot's
    // speculative flag and reports it here; compute() fires note_demand_hit off the LruLayer lock.
    // Additive; default false (a demand-promoted or already-hit slot is never speculative).
    bool     was_speculative = false;
};

// The PURE per-layer LRU + slot state machine — NO ggml, NO device, fully hermetic-testable.
// One internal mutex ("one mutex per layer"). Slots are logical: they carry state + which
// expert + a generation + a lease count; the physical VRAM slabs live in HotExpertCache and are
// indexed by the slot id this class hands out.
class LruLayer {
public:
    LruLayer() = default;
    LruLayer(int layer, int capacity, int64_t slot_bytes, int64_t budget_bytes);

    int  layer() const { return layer_; }
    int  capacity() const { return capacity_; }

    // Foreground hit test. Records a lookup; on a Ready match increments the lease + touches
    // MRU and returns true with *out populated; otherwise records the miss class and returns
    // false. A Loading slot is DELIBERATELY a miss (safe publication).
    bool lookup(int expert, Lease * out);
    void release(const Lease & lease);

    // Enqueue decision (called under the same lock discipline by the foreground before pushing
    // to the worker-global move queue). Deduplicates against resident + pending.
    enum class Enq { Queued, Deduped, AlreadyResident };
    Enq try_enqueue(int expert);
    // Undo a Queued reservation that could not be pushed (queue full) — drops with counter.
    void cancel_pending(int expert);
    // todo-2-3 F1 (D-199 (pinned mover-drain guard)): drop a previously-Queued promotion that must
    // NOT be admitted because the cache was pinned AFTER it was enqueued. Erases the pending
    // reservation (so a later miss re-queues cleanly if unpinned) and counts pinned_dropped. Unlike
    // admit(), it never touches residency — the frozen roster is left byte-untouched.
    void drop_pending_pinned(int expert);

    // Mover-side reservation. Returns a Reserved slot (victim evicted / empty filled, marked
    // Loading, generation bumped) or NoSlot (all slots leased — dropped) or AlreadyPresent
    // (raced to resident/gone from pending — nothing to do). Only experts previously Queued
    // reach here.
    // todo-2-30 pass-2 (i) B1: `evicted_speculative_expert` reports a VICTIM that was a speculative-unused
    // VRAM slab (its slot's speculative flag was still set when admit() evicted it) — a MISPREDICTION. -1
    // when no eviction happened or the victim was not speculative-unused. The mover fires note_eviction for
    // it OFF the LruLayer lock. Additive; the frozen demand path ignores it (default -1 unless a
    // speculative slot is evicted).
    struct Admit { enum Kind { Reserved, NoSlot, AlreadyPresent } kind; int slot; uint64_t generation;
                   int evicted_speculative_expert = -1; };
    // todo-2-29 (§2.4, D-238 (placement policy)): the config-1-null-safe preferred-victim hint. When a FREE slot exists
    // it is filled (no eviction). When FULL, `preferred_victim_expert` (if that expert is currently
    // Ready && unleased) is the slot evicted — the 2-29 policy's coldest-by-heatmap choice; otherwise
    // it falls back to find_lru_victim_locked() (correctness unaffected — any valid drop). DEFAULT
    // -1 => pure LRU => BYTE-IDENTICAL to the pre-2-29 admit (PO-2; config 1 + the null policy path).
    // todo-2-30 pass-2 (i) B1: `speculative` (DEFAULT false => byte-identical demand path) marks the slot
    // this admission reserves so that, on its first demand hit, lookup() reports a prefetch WIN, and if it
    // is evicted unused first, admit() reports the misprediction via Admit::evicted_speculative_expert.
    Admit admit(int expert, int preferred_victim_expert = -1, bool speculative = false);

    // Publish the result of a promotion copy for (slot, generation). success => Ready + resident
    // + MRU; failure => Empty + retryable (expert stays CPU-served). todo-2-30 pass-2 (i) B1:
    // `speculative` (DEFAULT false) records whether the just-completed promotion was a speculative one, so
    // the published Ready slot carries the flag until its first demand hit (or eviction).
    void publish(int slot, uint64_t generation, int expert, bool success, bool speculative = false);

    // Introspection (tests). resident_ready lists Ready expert ids MRU->LRU.
    LayerStats stats() const;
    std::vector<int> lru_order() const;                 // MRU front .. LRU back (Ready only)
    std::vector<int> resident_experts() const;          // Ready expert ids, ASCENDING (identity test)
    // Re-establish the LRU recency order for the given resident experts (front = MRU = evicted
    // LAST). Used by roster prewarm so the HOTTEST retained expert is MRU, not LRU (gap-fix-3
    // item 3). Only currently-resident experts in `mru_to_lru` are placed; others are ignored.
    void set_mru_order(const std::vector<int> & mru_to_lru);
    bool is_ready(int expert) const;
    SlotState slot_state(int slot) const;
    std::vector<int> eviction_victims() const;          // bounded debug ring (tests only)
    // todo-2-30 pass-2 (i) B1: the count of Ready slots still flagged speculative (never demand-hit) — the
    // VRAM-tier resident-unused channel at session end (the RamEntry.speculative mirror). Additive.
    int speculative_resident_count() const;

private:
    // todo-2-30 pass-2 (i) B1: `speculative` marks a slot the prefetch executor promoted ahead of demand
    // and that has NOT yet served a demand hit (the RamEntry.speculative mirror for the VRAM tier). It
    // clears on the first demand hit (lookup — a WIN) and, if the slot is evicted while still set, is a
    // MISPREDICTION (admit reports it). Additive; default false (a demand-promoted slot is never
    // speculative), so the frozen 2-28 demand path is byte-identical.
    struct Slot { SlotState state = SlotState::Empty; int expert = -1; uint64_t generation = 0; int leases = 0; bool speculative = false; };
    mutable std::mutex mu_;
    int layer_ = -1;
    int capacity_ = 0;
    int64_t slot_bytes_ = 0;
    int64_t budget_bytes_ = 0;
    std::vector<Slot> slots_;
    std::unordered_map<int, int> resident_;   // Ready expert -> slot
    std::unordered_set<int> pending_;          // queued or Loading (dedup)
    std::list<int> lru_;                        // MRU front .. LRU back (Ready experts)
    LayerStats st_;
    std::vector<int> victims_ring_;             // bounded

    void touch_locked(int expert);
    int  find_empty_locked() const;
    int  find_lru_victim_locked() const;        // Ready && leases==0, LRU end; -1 if none
    int  find_victim_expert_locked(int expert) const;   // todo-2-29: that expert's slot iff Ready && unleased; else -1
};

// The worker-global cache. Composes the pure LruLayer with the real weight machinery.
class HotExpertCache {
public:
    // Constructor + destructor are defined OUT-OF-LINE in kcache.cpp (where ff::tier::TierIo is a
    // complete type) — the unique_ptr<TierIo> member forbids an inline/defaulted special member in
    // a TU that only sees the forward declaration (todo-2-28).
    HotExpertCache();
    ~HotExpertCache();
    HotExpertCache(const HotExpertCache &) = delete;
    HotExpertCache & operator=(const HotExpertCache &) = delete;

    // Bring the cache up: load the FULL (layer,expert) set on the CPU miss engine, size each
    // layer's slabs from `layer_budget_bytes` on `device` (nullptr/"CPU" runs the whole thing
    // on CPU for the hermetic unit tier), start the mover, and synchronously pre-warm the
    // (prewarm_layers, prewarm_experts) roster pairs. Returns false + *err on any structural
    // failure (empty set, budget below one slot naming the layer, device/VRAM OOM, ...).
    // todo-2-28 (D-237 (tier model)): `ram_budget_bytes` (appended, DEFAULT 0) selects the RAM-residency config.
    //   0 / >= full-set  => FULL-resident (config 1) — cpu_experts_ holds every owned pair; byte-
    //                       identical to pre-2-28 (every existing rung runs here).
    //   < full-set       => PARTIAL (config 2) — cpu_experts_ holds only the hot subset that fits;
    //                       the cold remainder is served from NVMe via tier_io on demand.
    // `o_direct` (DEFAULT false) is the --kcache-o-direct knob threaded into the tier reader.
    bool init(const std::string & root, const std::string & quant_tag,
              const std::vector<std::pair<int, int>> & pairs,
              const char * device, int num_threads, int64_t layer_budget_bytes,
              const std::vector<std::pair<int, int>> & prewarm,
              std::string * err,
              int64_t ram_budget_bytes = 0, bool o_direct = false);

    // todo-2-31 (W2, D-265 (working-set budget)): the ram_budget_bytes sentinel that requests AUTO working-set sizing.
    // Threaded through the int64 ABI (ffkggml_cache_new_ex) so `--kcache-ram-budget-bytes=auto`
    // resolves host-side to this value and the C++ sizes the budget to the measured working set.
    static constexpr int64_t kRamBudgetAuto = -1;

    // todo-2-28 introspection: is the cache in the partial-residency regime (config 2)?
    bool partial_mode() const { return partial_mode_; }
    // todo-2-31 (W2, D-265 (working-set budget)): the working-set arithmetic + the capacity-limited classification.
    // `capacity_limited()` is true iff the configured RAM budget is BELOW the full owned working
    // set (⇒ the RAM tier cannot hold the resident floor and a full-sweep pattern LRU-thrashes) —
    // a legal CAPACITY-tier config, but DECLARED: such a lane can never back a resident-floor
    // performance claim (the W2 defense against silently shipping the SI-041 thrash config again).
    bool    capacity_limited() const { return capacity_limited_; }
    int64_t working_set_full_bytes() const { return working_set_full_bytes_; }         // Σ all owned expert bytes
    int64_t working_set_anchor_bytes() const { return working_set_anchor_bytes_; }     // Σ one anchor/owned layer
    int64_t working_set_nonanchor_bytes() const { return working_set_full_bytes_ - working_set_anchor_bytes_; }
    // Ascending NVMe-cold expert ids for a layer — the owned non-anchor experts NOT currently
    // RAM-resident. gap-fix-1 (G1): DYNAMIC — an admitted expert leaves the cold set; an evicted
    // one rejoins it (the NVMe<->RAM boundary is a live LRU, not a load-time constant).
    std::vector<int> layer_cold_experts(int layer) const;
    // --- gap-fix-1 (G1): the REAL NVMe->RAM boundary introspection (the §9.3 seam surface). ---
    // The dynamic RAM hot-set is a plain LRU over NON-ANCHOR members (MRU front .. LRU back),
    // byte-budgeted, eviction = drop; anchors (one per owned layer, permanently in cpu_experts_ —
    // the G2 floor) never appear in the LRU and are never evicted.
    std::vector<std::pair<int, int>> ram_tier_order() const;   // (layer,expert) MRU..LRU
    bool    ram_tier_resident(int layer, int expert) const;
    int64_t ram_tier_used_bytes() const;
    int64_t ram_tier_budget_bytes() const;                     // the NON-ANCHOR budget slice (G2)
    std::vector<int> layer_anchor_experts(int layer) const;    // the anchor floor (ascending)
    // gap-fix-2 (R1) / pass-4 (B3): the observed max of (resident+pinned bytes + the serve's
    // current transient staging + the mover's current Phase-A staging). Exact for the sequential
    // no-retention serve design + the single mover. The documented bound is
    // ram_tier_budget_bytes() + ONE expert PER CONCURRENT STAGING ACTOR (serve, mover — two in
    // v0); the wide-request red pins the single-actor case, the composition red the two-actor case.
    int64_t ram_tier_peak_live_bytes() const;
    int64_t ram_tier_transient_serves() const;

    // One request. Splits assignments into HIT (Ready, GPU/device over slabs) and MISS
    // (cold/pending, CPU now over the full set), sums the partials into `out` (row-major
    // [token][hidden]), releases leases, then enqueues unique misses (off the hot path).
    bool compute(int layer_idx, const float * activation, int n_tokens, int hidden,
                 const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
                 int n_assignments, float * out, std::string * err);

    int hidden() const { return cpu_experts_.hidden(); }
    int inter()  const { return cpu_experts_.inter(); }
    const char * device_name() const { return device_.c_str(); }
    std::vector<int> layers() const { return cpu_experts_.layers(); }

    // A JSON stats snapshot (per-layer LayerStats + worker-global latency summaries). Never
    // changes correctness; safe to call any time.
    std::string stats_json() const;

    // todo-2-29 (§2.1, D-238 (placement policy)): the running-mean cost context the RosterPolicy predicate consults
    // for per_hit_saving_us (the cache's authority for the measured costs). Read-only, additive,
    // taken under stats_mu_. mean_read_us/mean_h2d_us mirror the AdmitCtx means; per_hit_saving_us
    // is max(0, mean(cpu/nvme-serve) - mean(gpu-slab-serve)) — a per-serve proxy (the accumulators
    // are per-subgraph-request, not per-assignment; the honest wording is in D-238 (placement policy)).
    struct CostMeans { double mean_read_us = 0, mean_h2d_us = 0, per_hit_saving_us = 0; int64_t n_promos = 0; };
    CostMeans cost_means() const;

    // ======================= todo-2-28 §9: the five 2-29 policy seams =======================
    // All default to null / always-admit / deterministic, so config 1 is byte-identical to pre-2-28
    // and every rung stays green by construction. 2-29 supplies the real policy behind each.
    //
    // §9.1 per-token expert-SELECTION observer (the heatmap source). Fired ONCE inside compute()
    // after the token-major partition is validated, with the RAW per-token assignments. 2-28 does
    // NOT build the last-256-observed-step window/ring — that is 2-29's. Allocation-free, null by default.
    using SelectionObserver = std::function<void(int layer, const uint32_t * expert_id,
                                                 int n_assignments, int n_tokens)>;
    void set_selection_observer(SelectionObserver o) { selection_observer_ = std::move(o); }
    //
    // §9.2 per-promotion COST observer (measured H2D per promotion). Fired at the END of Phase B
    // with the measured read_us (Phase A) + h2d_us (Phase B). 2-29's cost model reads these.
    using PromotionCostObserver = std::function<void(int layer, int expert, double read_us, double h2d_us)>;
    void set_promotion_cost_observer(PromotionCostObserver o) { promo_cost_observer_ = std::move(o); }
    //
    // §9.5 the pluggable ADMISSION predicate (cost-aware CPU->GPU). Consulted BEFORE admit() so a
    // "don't admit" verdict is a clean skip (no slot churn) and NEVER affects correctness (a
    // non-admitted expert is still CPU/NVMe-served — same numbers). 2-28's default returns true
    // (always admit — today's behavior). This is the single most important 2-29 seam.
    // todo-2-30 addendum C (D-247 (waste accounting)): `n_tokens` = the triggering request's batch size (the compute path
    // knows it). DEFAULT 1 (decode bs=1) — additive, so every existing AdmitCtx{...} construction is
    // unchanged and byte-identical. A batch-aware predicate (FF_KCACHE_BATCH_AWARE_ADMIT) counts the
    // request's OWN hits at batch size in the benefit term: a prefill-sized request (n_tokens>>1) can
    // justify its promotion within itself (H2D amortizes across the batch — the 2-27 A/B insight that
    // "promotion wins more often during prefill"). Decode NULL is the recorded contrast (D-249 (measurement)).
    struct AdmitCtx { int layer; int expert; double est_read_us; double est_h2d_us; int current_residents; int capacity; int n_tokens = 1; };
    using AdmitPredicate = std::function<bool(const AdmitCtx &)>;
    void set_admit_predicate(AdmitPredicate p) { admit_predicate_ = std::move(p); }
    //
    // §9.4 session-end hook — the point 2-29 serializes its heatmap. todo-2-29 (D-239 (heatmap persistence)): wired
    // out-of-line to policy_->save() (atomic temp+rename, idempotent); a no-op when no policy is
    // installed (config 1 / no FF_KCACHE_HEATMAP). Also invoked from ~HotExpertCache as the
    // production save trigger (no other caller exists). Format/location/versioning are 2-29's.
    void on_session_end();
    //
    // §9.3 the NVMe<->RAM boundary recency verb — gap-fix-1 (G1): the REAL boundary. RAM hot-set
    // membership is DYNAMIC: a cold-served expert is ADMITTED to the RAM tier (single-expert
    // resident set, loaded through tier_io) and the coldest NON-ANCHOR member is LRU-evicted when
    // the byte budget is exceeded (the human's "NVMe->processor = plain LRU; recency alone
    // decides" ruling; eviction = drop, read-only weights). The verb reuses the LruLayer
    // discipline (MRU front / LRU back / evict coldest) over (layer,expert) keys with a byte
    // budget; NO cost fields at this boundary — 2-29 inherits the plain-LRU verb unchanged.
    // Introspection: ram_tier_order() / ram_tier_resident() / ram_tier_used_bytes().

    // todo-2-3a (D-201 (kggml host-residency ABI)): the CPU miss-engine residency witness — the SAME process policy the
    // whole-set path applies (mlock/prefault), with drop-after-load OVERRIDDEN off here (the mover
    // re-reads raw shards; the witness records requested=<policy> vs effective=false so the override
    // is observable, never silent).
    const ResidencyReport & residency_report() const { return cpu_experts_.residency_report(); }
    // Allocator-real resident CPU bytes of the full miss-engine set (Σ buffer_get_size) — the honest
    // cache-mode footprint (replaces the backend's footprint=0 under-report). D-201 (kggml host-residency ABI) §3d.
    int64_t cpu_nbytes_resident() const { return (int64_t) cpu_experts_.nbytes_resident_alloc(); }

    // todo-2-3 (D-197 (pinned static-residency mode); F1 semantics tightened by
    // D-199 (pinned mover-drain guard)): the first-class PINNED / static-residency mode. When
    // enabled, residency is FROZEN from the toggle onward: (1) compute() stops feeding the move
    // queue, AND (2) the mover DROPS any promotion that was already queued-but-unadmitted when the
    // toggle flipped (counted as pinned_dropped) rather than admitting it — so no admission and no
    // eviction ever churns the resident set under non-roster traffic. A non-roster miss is still
    // served on the CPU (exactly as in LRU mode); it is simply never promoted to VRAM. A promotion
    // already MID-ADMIT (reserved + copying) when the toggle flips does complete — but the deployed
    // path pins immediately after cache_new, BEFORE any compute(), so the move queue is empty and
    // that case never arises in production (a warm toggle is exercised only by the F1 unit test).
    // This is the named, deployable form of the `cache-static` bench path (which froze residency via
    // the set_queue_bound_for_test(0) hook); it reuses the SAME per-layer LRU machinery and the SAME
    // synchronous roster prewarm. Set AFTER init() (prewarm has already populated residency).
    // Idempotent + thread-safe; an operator reaches it from config via FF_KCACHE_PINNED / the
    // ff-worker --kcache-pinned flag.
    void set_pinned(bool p) { pinned_.store(p, std::memory_order_relaxed); }
    bool pinned() const { return pinned_.load(std::memory_order_relaxed); }

    // Test seams (never used on the deployed path):
    //  * a copy hook replaces the real raw-shard read + H2D so the mover policy / state machine
    //    run deterministically with no CUDA (T-1/T-2). It returns success/failure.
    using CopyHook = std::function<bool(int layer, int expert, int slot)>;
    void set_copy_hook_for_test(CopyHook h) { copy_hook_ = std::move(h); }
    // Force the mixed hit subgraph to pad with a REPEATED plane id (the pre-fix bug) so the
    // distinctness backstop assert can be exercised (D-174 (distinct-plane padding) repeats-guard test). Off in production.
    void set_force_pad_repeat_for_test(bool b) { force_pad_repeat_ = b; }
    // Force the mixed hit subgraph to pad with a specific (range-valid, NON-Ready) plane id so the
    // Ready backstop can be exercised (gap-fix-3 item 2). -1 = off. Off in production.
    void set_force_pad_slot_for_test(int slot) { force_pad_slot_ = slot; }
    // SI-055 / D-336 (ragged partial-kcache prefill) mutation hook: restore the pre-fix uniform-count hard-reject at compute() entry
    // (n_assignments % n_tokens != 0 -> "not a positive multiple of n_tokens"). Lets a test DEFEAT the
    // ragged fix in-binary and confirm the exact named assert returns for a subset-owning partial lane.
    void set_force_legacy_uniform_stride_for_test(bool b) { force_legacy_uniform_stride_for_test_ = b; }
    bool is_stopping() const { return stopping_.load(); }
    // Block until the move queue is empty AND the mover is idle (tests only).
    void drain_for_test();

    // todo-2-28 Stage 1 test seams (off-lock promotion). NEVER used on the deployed path.
    //  * gap-fix-1 (G10) / gap-fix-2 (R5 honest scope): a probe BRACKETING the tier read — fires
    //    on the entry AND exit edge of each positioned read (uring: after submit / through reap).
    //    R-OFFLOCK spawns a thread inside it to prove gpu_mu_ is acquirable at both edges of the
    //    I/O — a regression locking around the read (any scope that spans an edge) is caught; a
    //    lock strictly inside the syscall window is the stated residual (tier_io.h Config).
    //    Call AFTER init(), before any compute.
    void set_tierio_read_probe_for_test(std::function<void()> fn);
    //  * force the PRE-2-28 bug — hold gpu_mu_ across the Phase-A read — so the off-lock red's
    //    negative can prove the guard is real (PN-6 defeat).
    void set_force_lock_across_read_for_test(bool b) { force_lock_across_read_ = b; }
    bool gpu_try_lock_for_test() { return gpu_mu_.try_lock(); }
    void gpu_unlock_for_test() { gpu_mu_.unlock(); }
    //  * the resident slot of an expert (R-PROMO-SOURCE), and a readback of one slab plane's raw
    //    bytes (device tensor_get), so byte-identity vs the shard file can be asserted directly.
    int  debug_slot_of_for_test(int layer, int expert) const;
    bool debug_read_slab_plane_for_test(int layer, int slot, int which,
                                        std::vector<uint8_t> * out, std::string * err) const;

    // todo-2-27: the promotion-SOURCE witnesses + the new-arm test seams. Additive (the cost_means()
    // additive-accessor precedent) — nothing existing changes.
    //  * the per-arm promotion-source counters: `ram` promotions served from a resident tensor
    //    (memcpy, no file), `nvme` from a shard file read, `ram_fallback` = a Ram verdict that fell
    //    back to the NVMe arm because the source entry was evicted between verdict and read (an
    //    accidental-eviction race → the old correct path, counted, never wrong bytes).
    struct PromoSourceStats { int64_t ram = 0, nvme = 0, ram_fallback = 0; };
    PromoSourceStats promo_source_stats() const;

    // todo-2-31 (W1, D-267 (phase-trace oracle)): the SI-041 phase-trace — the RELOAD term made a first-class, COUNTED
    // oracle (counters, not function names, are the oracle — packet W1a). A RAM-tier MISS serve
    // re-materializes the expert: one gguf re-probe (validate_cold_shard) + one payload read
    // (layer_expert_bytes) + one fresh backend buffer copy of the same size. A HIT serve is a
    // handle copy (nothing here increments). So `payload_read_bytes` collapsing to ~0 over a warm
    // steady serve set IS the proof the reload term is deleted (by W2 residency or W3 mmap) — the
    // reviewer's "deleted vs shifted" check reads these, per-cell, before/after. Zero cost unless
    // FF_KCACHE_PHASE_TRACE is set (timers); the byte/serve COUNTERS are always maintained (cheap
    // integer adds on the miss path, which is exactly where the cost is).
    struct PhaseTrace {
        int64_t serves = 0;              // RAM-tier expert serves (hits + misses)
        int64_t reload_loads = 0;        // serves that re-materialized (miss: admit or transient)
        int64_t probe_count = 0;         // validate_cold_shard gguf re-probes on the serve path
        int64_t payload_read_bytes = 0;  // bytes read from shard files on the serve path
        int64_t buffer_copy_bytes = 0;   // bytes copied into fresh backend buffers on the serve path
        // TOTAL-deletion closure (todo-2-31 W1 fix): the SHIFT detectors. prefetch_* count the SAME
        // reload term when it is paid speculatively on the promotion path — so the oracle sees work
        // moved into prefetch, not deleted. intercepts / intercept_us_sum are the phase-sum-closure
        // denominator: reload share = reload_us_sum / intercept_us_sum (whole wall, not reload+compute).
        int64_t prefetch_loads = 0;      // materializations paid on the speculative prefetch path
        int64_t prefetch_read_bytes = 0;
        int64_t prefetch_copy_bytes = 0;
        int64_t intercepts = 0;          // compute() intercept walls counted (closure denominator)
        // phase timers (µs; populated only when FF_KCACHE_PHASE_TRACE is set)
        double  reload_us_sum = 0;       // Σ time in the load (probe+read+copy) per miss serve
        double  compute_us_sum = 0;      // Σ time in the k=1 compute per serve
        double  prefetch_us_sum = 0;     // Σ time in the prefetch-path load
        double  intercept_us_sum = 0;    // Σ whole compute() intercept wall (closure denominator)
    };
    PhaseTrace phase_trace_stats() const;
    //  * a probe fired BETWEEN the plane copies inside read_expert_planes_ram (the G10
    //    set_tierio_read_probe_for_test pattern, but for the memcpy arm). R-OFFLOCK-RAM spawns a
    //    thread inside it to prove gpu_mu_ is acquirable during the Ram-arm read; the negative
    //    (force_lock_across_read) must make it fail. Call after init(), before any compute.
    void set_ram_read_probe_for_test(std::function<void()> fn) { ram_read_probe_ = std::move(fn); }
    //  * a probe fired AFTER the selector verdict, BEFORE the read (do_promotion_copy). R-RAM-PIN
    //    evicts the source ram_cache_ entry inside it to force the selector-to-read TOCTOU window
    //    (the NVMe fallback path). Signature (layer, expert). Call after init(), before any compute.
    void set_promo_pre_read_probe_for_test(std::function<void(int,int)> fn) { promo_pre_read_probe_ = std::move(fn); }
    //  * R-RAM-PIN drain witnesses (gap-fix-1 G3). Σ pins across ram_cache_ (must drain to 0 after a
    //    race) and Σ acc_live_ (must return to the resident-only level once the mover's staging actor
    //    retires) — the packet's "pins→0; acc_live_→resident-only post-race" assertions, made real.
    int64_t debug_ram_pins_total_for_test() const;   // Σ RamEntry.pins under ram_mu_
    int64_t debug_acc_live_for_test() const;          // acc_live_ under acc_mu_ (all in-flight charges)
    //  * the PN-6 DEFEAT knob (gap-fix-1 G3): when true, the hoisted PinGuard SKIPS its --pins
    //    decrement, so a pin taken by read_expert_planes_ram is NEVER released — the drain assertion
    //    (pins→0) MUST then fail. This makes the pin-decrement's necessity RUNNABLE-provable (the
    //    force_lock_across_read PN-6 pattern, but for the pin-leak defect). Default OFF (byte-inert).
    void set_disable_pin_decrement_for_test(bool b) { disable_pin_decrement_ = b; }

    LayerStats layer_stats(int layer) const;
    std::vector<int> layer_resident_experts(int layer) const;   // Ready expert ids ascending (T-5 identity)
    std::vector<int> layer_lru_order(int layer) const;          // MRU..LRU (T-5 order, gap-fix-3 item 3)
    void set_queue_bound_for_test(size_t b) { queue_bound_ = b; }

    // Latency accumulators (worker-global; guarded by stats_mu_). Public so the stats-JSON
    // free helper can read them.
    struct Acc { int64_t n=0; double min=0, max=0, sum=0, sumsq=0; void add(double v); };

private:
    struct Slab { ggml_tensor * gate = nullptr; ggml_tensor * up = nullptr; ggml_tensor * down = nullptr; };
    // review-1 ledger #8: n_tokens travels WITH the queued promotion (the compute that triggered it),
    // not via a later-overwritten per-layer slot — fixes the stale batch-read at the compute->mover
    // boundary. DEFAULT 1 (additive): a promotion enqueued with batch-aware OFF carries n_tokens=1, so
    // the mover's AdmitCtx is byte-identical to 2-29.
    // todo-2-30 pass-2 (i) B1: `speculative` (DEFAULT false) tags a promotion the prefetch executor
    // enqueued ahead of demand. It rides the SAME move queue as demand promotions (additive-only — the
    // mover/slot machinery is 2-28-frozen); the mover reads it to tag the admitted slot + to route the
    // drop/publish outcome to the executor. A demand miss enqueues {layer,expert,n_tokens} => speculative
    // stays false => byte-identical to pre-2-30.
    struct PromoKey { int layer; int expert; int n_tokens = 1; bool speculative = false; };

    // todo-2-28 (D-237 (tier model)): the promotion tier selector — the seam todo-2-27 plugs its RAM arm into.
    // In v0 it returns Nvme for every expert (status quo, now off-lock + batched). 2-27 makes it
    // return Ram when the expert is resident in cpu_experts_ and promotes via memcpy.
    enum class PromotionSource { Ram, Nvme };
    PromotionSource select_promotion_tier(int layer, int expert) const;

    // todo-2-28 (D-237 (tier model)) + gap-fix-1 (G1/G2): the RAM-tier split. `roster` (may be null)
    // is the CLI roster order (roster > deterministic id-order — the 2-29 precedence seam; 2-28 does
    // NOT read a heatmap file). OUTPUTS: `anchors` = one expert per owned layer (first-seen in
    // roster-then-ascending order) — the PERMANENT floor, resident in cpu_experts_, never evicted;
    // `hot_nonanchor` = the non-anchor experts the NON-ANCHOR budget slice admits at start (they
    // prewarm the dynamic RAM tier, hottest-first = MRU); `cold` = the initial NVMe remainder.
    // G2 FLOOR SEMANTICS: the budget is enforced over the NON-ANCHOR remainder (non-anchor slice =
    // ram_budget - anchor_bytes); anchors are admitted from the budget FIRST, and if the anchors
    // ALONE exceed ram_budget the load FAILS LOUD naming the minimum viable budget (never a silent
    // multi-layer overshoot — the OOM the knob exists to prevent). 2-29 consumes these semantics.
    bool select_hot_set(const std::vector<std::pair<int, int>> & pairs, int64_t ram_budget,
                        const std::vector<std::pair<int, int>> * roster,
                        std::vector<std::pair<int, int>> * anchors,
                        std::vector<std::pair<int, int>> * hot_nonanchor,
                        std::vector<std::pair<int, int>> * cold, std::string * err);
    // Σ ggml_nbytes(gate,up,down) of one representative (layer,expert) shard (uniform within a
    // layer), from the shard metadata (no data read). Used to size the hot set against the RAM budget.
    bool layer_expert_bytes(int layer, int expert, int64_t * out_bytes, std::string * err) const;
    // todo-2-31 (W2, D-265 (working-set budget)): the working-set arithmetic — the page-rounded union of every owned
    // expert's payload bytes (`full`) and the anchor floor (one expert per owned layer, `anchor`).
    // Computed by probing each owned layer's representative shard once (populates layer_expert_bytes_,
    // no payload read). The non-anchor working set = full - anchor. Drives `auto` sizing + the
    // capacity-limited WARN. NOT a representative-expert multiplication across layers — every owned
    // pair is summed at its own layer's byte size (layers differ; uneven shard sizes are honored).
    bool probe_working_set(const std::vector<std::pair<int, int>> & pairs,
                           int64_t * full, int64_t * anchor, std::string * err);
    // gap-fix-1 (G1): the RAM/NVMe-tier serve. For each unique non-anchor expert referenced by
    // `tok_ram`: RAM-tier HIT -> touch MRU + serve from the cached resident set (no I/O); MISS ->
    // load a single-expert resident set THROUGH tier_io (O_DIRECT/engine honored) and ADMIT it to
    // the RAM tier (LRU eviction of the coldest non-anchor while over budget; eviction = drop).
    // Each expert's weighted contribution is computed via compute_request (k=1 over all tokens) and
    // accumulated per token in RANK order — byte-identical to a resident compute of the same
    // experts for single-tier tokens (the add chain matches the reference graph's rank order).
    bool compute_ram_tier(int layer_idx, const float * activation, int n_tokens, int hidden,
                          const uint32_t * expert_id, const float * weight,
                          const std::vector<std::vector<int>> & tok_ram,
                          float * ram_partial, std::string * err);
    // Load one single-expert resident set through tier_io (the RAM-tier load vehicle). Caller holds
    // ram_mu_ when admitting.
    bool load_single_expert_set(int layer, int expert, ExpertSet * out, std::string * err);
    // gap-fix-4 (CLASS FIX 2 — validator-by-reuse; subsumes the gap-fix-2/3 re-enumerated
    // validators, both DELETED): the ONE cold-shard validator. It calls the LOADER'S OWN
    // single-shard routine (probe_shard_spec -> read_shard_specs, kggml.cpp — the same code
    // config-1's full load runs per shard) so acceptance semantics match config-1 in BOTH
    // directions BY CONSTRUCTION (schema {1,2}, v1 layout defaulting, the closed-world tensor
    // inventory, clamp legality, sidecar admission — the 2-20f lesson: reuse the authority, never
    // mirror it). It then applies the CACHE's own two concerns on the parsed spec: (a) the
    // cache-admissibility boundary (no bias/scale/clamp/fused/ungated — the same axes config-1's
    // cache INIT rejects on a whole set), and (b) spec-parity with the recorded layer spec
    // (hidden/inter/activation/arch + per-component type & dims; identity keys read-and-discarded matching the loader — the filename is the identity authority, gap-fix-5 F1).
    // Fail-loud naming the shard + the axis. Runs on BOTH tier arms (RAM-tier load pre-loader +
    // the promotion read).
    bool validate_cold_shard(const std::string & path, int layer, int expert, std::string * err) const;

    bool alloc_layer_slabs(int layer, const LayerTensors * lt, int64_t budget, std::string * err);
    // (gap-fix-3 other-arms audit: the legacy single-component read_expert_component — the ONLY
    // remaining unvalidated shard-read arm — was DEAD since the Stage-1 restructure and is REMOVED,
    // so no future caller can re-adopt an unvalidated byte path.)
    // todo-2-28: the NVMe arm of Phase A — read all three gate/up/down planes for (layer,expert)
    // batched via tier_io (one gguf parse + one batched submission), validating each against the
    // slab plane. `staging[3]` receives the raw component bytes. OFF gpu_mu_.
    bool read_expert_planes_nvme(int layer, int expert, std::vector<uint8_t> staging[3],
                                 std::string * err);
    // todo-2-27: the RAM arm of Phase A — fill `staging[3]` by COPYING the resident plane bytes of
    // (layer,expert) instead of reading the shard file. Sources, in order: cpu_experts_ (config 1:
    // every owned expert; config 2: the per-layer anchors) then, in partial_mode_, a ram_cache_
    // member (hot non-anchor) held under a PinGuard against the serve thread's eviction. On a
    // resident source it runs the SAME slab-plane type/dims/nbytes guard the NVMe arm runs (evaluated
    // on the resident tensor) and does ONE ggml_backend_tensor_get per plane (a Plain CPU buffer, so
    // a memcpy). `*resident` reports whether a source was found: false ⇒ neither tier resident (the
    // caller falls back to the NVMe arm — NOT an error). Opens no file, does NO filesystem I/O; the
    // source bytes were validated at materialization (the full loader / load_single_expert_set →
    // validate_cold_shard). Runs OFF gpu_mu_. Fires ram_read_probe_ between plane copies (R-OFFLOCK-RAM).
    bool read_expert_planes_ram(int layer, int expert, std::vector<uint8_t> staging[3],
                                bool * resident, std::string * err);
    bool do_promotion_copy(int layer, int expert, int slot, std::string * err);   // real copy
    bool compute_over_slabs(int layer, const float * activation, int n_tokens, int hidden,
                            const int32_t * slot_ids, const float * wsel, int k,
                            float * out, std::string * err);
    void mover_loop();
    void enqueue_locked_miss(int layer, int expert);

    std::string root_, quant_tag_, device_;
    int num_threads_ = 1;
    bool on_device_ = false;

    ExpertSet cpu_experts_;              // full RAM-resident miss engine
    Compute   cpu_compute_;             // miss compute
    Compute   gpu_compute_;             // foreground hit compute (device or CPU-as-device)
    Compute   copy_compute_;           // mover H2D stream (2nd device handle)

    std::unordered_map<int, LruLayer> layers_;
    std::unordered_map<int, Slab>     slabs_;
    ggml_context * slab_ctx_ = nullptr;
    ggml_backend_buffer_t slab_buf_ = nullptr;

    // Worker-global bounded move queue + mover.
    size_t queue_bound_ = 4096;
    std::deque<PromoKey> queue_;
    mutable std::mutex queue_mu_;   // mutable: mover_idle_now() (const, the PrefetchTarget seam) reads it
    std::condition_variable queue_cv_;
    std::thread mover_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> mover_busy_{false};
    std::thread::id mover_tid_;
    // todo-2-3 (D-197 (pinned static-residency mode)): pinned/static-residency toggle. When true,
    // compute() skips the miss-enqueue entirely — the roster stays frozen (no promotion/eviction).
    std::atomic<bool> pinned_{false};
    CopyHook copy_hook_;
    bool force_pad_repeat_ = false;   // test-only: inject a repeated pad id (D-174 (distinct-plane padding) guard test)
    int  force_pad_slot_ = -1;        // test-only: inject a non-Ready pad id (gap-fix-3 item 2)
    bool force_legacy_uniform_stride_for_test_ = false;  // test-only: restore the pre-SI-055 uniform-count reject; D-336 (ragged partial-kcache prefill)

    // todo-2-28 (D-237 (tier model)): the NVMe-tier reader (Phase A). Constructed in init() from o_direct_.
    std::unique_ptr<ff::tier::TierIo> tier_io_;
    bool o_direct_ = false;                 // --kcache-o-direct / FF_KCACHE_O_DIRECT (Stage 3 wires it)
    // todo-2-28 (D-237 (tier model)) + gap-fix-1 (G1): partial residency (config 2). partial_mode_
    // is true iff the RAM budget engaged (< full set); when false compute() takes the EXACT
    // pre-2-28 code path (config-1 byte-identity). Keys are (layer*1000000 + expert).
    bool partial_mode_ = false;
    std::unordered_set<long long> owned_set_;    // every owned pair (config 2 classification)
    std::unordered_set<long long> anchor_set_;   // the per-layer anchor floor (in cpu_experts_)
    // ================= gap-fix-4 (CLASS FIX 1): the ONE ownership model =================
    // Every actor that materializes expert bytes holds a TierCharge for EXACTLY the lifetime of
    // the materialization: RESIDENT membership (each RamEntry owns one), the serve's TRANSIENT
    // staging, the MOVER's Phase-A staging, and the RAM-tier prewarm (a RamEntry admission). The
    // charge lands at CONSTRUCTION (live + resident counters + the peak tracker), the credit at
    // DESTRUCTION — there is NO manual charge/credit site anywhere, so a leak, a double-credit,
    // or an unobserved actor is impossible by construction (this subsumes and retires the manual
    // ram_used_/ram_transient_live_/mover_stage_live_ bookkeeping of gap-fix-2/pass-4).
    // LEASE bookkeeping is RAII (LeaseGuard) with exactly TWO named exemptions (pass-5 F3):
    //   (1) debug_slot_of_for_test's paired lookup/release — test-only introspection, two adjacent
    //       lines, no branch between them (an exit cannot interpose);
    //   (2) compute()'s idempotent release_all lambda — the SUCCESS-path early release that
    //       preserves the pre-2-28 release-BEFORE-enqueue ordering; the LeaseGuard still backstops
    //       it (release_all clears the vector, so the guard's destructor is a no-op after it).
    // No other manual lease site exists; any new one must be RAII or join this list with a reason.
    //
    // THE LIVE BOUND (stated ONCE, derived from the design):
    //     live tier bytes = resident_bytes + Σ (in-flight transient/staging charges)
    //   * resident_bytes <= the non-anchor budget — enforced by EVICT-THEN-ALLOCATE (evict
    //     unpinned LRU victims BEFORE charging the incoming resident; a pinned entry is never
    //     evicted; over-budget-after-pins => the serve degrades to a TRANSIENT charge instead).
    //   * each staging actor holds AT MOST ONE transient charge at a time (the serve loop is
    //     sequential with no retained container; the single mover stages one expert per
    //     promotion).
    //   => live <= ram_tier_budget_bytes() + ONE expert PER CONCURRENT STAGING ACTOR
    //      (v0 has exactly two actors: the serve thread and the mover; worst case budget + 2
    //      experts, reached only when a cold serve overlaps an in-flight promotion).
    //   The composition red proves the bound (mover parked mid-stage + wide cold serve + a
    //   structural-error request, composed). acc_mu_ is a LEAF mutex (taken inside ram_mu_ at
    //   eviction, never the reverse; never held across I/O or callbacks).
    class TierCharge {
    public:
        TierCharge() = default;
        TierCharge(HotExpertCache * c, int64_t bytes, bool resident) : c_(c), bytes_(bytes), resident_(resident) {
            if (c_ && bytes_ > 0) {
                std::lock_guard<std::mutex> lk(c_->acc_mu_);
                c_->acc_live_ += bytes_;
                if (resident_) c_->acc_resident_ += bytes_;
                if (c_->acc_live_ > c_->acc_peak_) c_->acc_peak_ = c_->acc_live_;
            } else { c_ = nullptr; }
        }
        ~TierCharge() { release(); }
        TierCharge(const TierCharge &) = delete;
        TierCharge & operator=(const TierCharge &) = delete;
        TierCharge(TierCharge && o) noexcept : c_(o.c_), bytes_(o.bytes_), resident_(o.resident_) { o.c_ = nullptr; }
        TierCharge & operator=(TierCharge && o) noexcept {
            if (this != &o) { release(); c_ = o.c_; bytes_ = o.bytes_; resident_ = o.resident_; o.c_ = nullptr; }
            return *this;
        }
        void release() {
            if (c_) {
                std::lock_guard<std::mutex> lk(c_->acc_mu_);
                c_->acc_live_ -= bytes_;
                if (resident_) c_->acc_resident_ -= bytes_;
                c_ = nullptr;
            }
        }
        int64_t bytes() const { return c_ ? bytes_ : 0; }
    private:
        HotExpertCache * c_ = nullptr;
        int64_t bytes_ = 0;
        bool resident_ = false;
    };
    friend class TierCharge;
    mutable std::mutex acc_mu_;      // LEAF: the TierCharge counters only
    int64_t acc_live_ = 0;           // Σ all in-flight charges (resident + transient + mover staging)
    int64_t acc_resident_ = 0;       // Σ resident (RamEntry) charges — the budget-governed subset
    int64_t acc_peak_ = 0;           // max(acc_live_) ever observed (the bound witness)

    // The DYNAMIC RAM hot-set (G1): plain LRU over non-anchor members, byte-budgeted, eviction =
    // drop (the entry's TierCharge credits at destruction — release and credit coincide by
    // construction). `pins` counts in-flight serves; a pinned entry is never evicted (eviction
    // deferred to unpin; a PinGuard RAII in the serve loop makes pin leaks impossible).
    // gap-fix-5 (pass-5 F2): declaration order is LOAD-BEARING — `charge` is declared BEFORE
    // `set`, so destruction (reverse order) releases the set FIRST and credits the charge LAST:
    // the credit never precedes the actual memory release (the same rule as the serve loop's
    // transient_charge/use_set pair; the credit-at-release invariant holds on eviction too).
    // review-1 pass-2 (i): `speculative` marks a RAM entry that was cold-inserted by the prefetch
    // executor (prefetch_to_ram) and has NOT YET served a demand hit. It clears on the first demand hit
    // (a WIN — note_demand_hit) and, if the entry is LRU-evicted while still set, is a MISPREDICTION
    // (note_eviction). This is the LIVE outcome loop: without it the executor's inflight_ never drains
    // and it self-jams at the queue cap (the counters read structural zeros). Additive; default false
    // (a demand-admitted entry is never speculative).
    struct RamEntry { TierCharge charge; ExpertSet set; int pins = 0; bool speculative = false; std::list<long long>::iterator lru_it; };
    // gap-fix-4 / todo-2-27: the ONE PinGuard. A pinned ram_cache_ entry can never leak a pin on ANY
    // exit (success, failure, throw). Hoisted from compute_ram_tier to class scope so the serve loop
    // AND the promotion read (read_expert_planes_ram) share ONE definition — two divergent local
    // copies of a class-rule RAII is how the pass-4/5 defects happened; one definition, two users.
    struct PinGuard {
        HotExpertCache * c = nullptr; long long key = 0;
        void arm(HotExpertCache * cc, long long k) { c = cc; key = k; }
        ~PinGuard() {
            if (!c) return;
            // gap-fix-1 G3: the PN-6 defeat seam. Skipping the decrement here (test-only) leaks the
            // pin so the drain assertion (pins→0) fails — proving the decrement is load-bearing.
            if (c->disable_pin_decrement_) return;
            std::lock_guard<std::mutex> lk(c->ram_mu_);
            auto it = c->ram_cache_.find(key);
            if (it != c->ram_cache_.end() && it->second.pins > 0) --it->second.pins;
        }
    };
    std::unordered_map<long long, RamEntry> ram_cache_;
    std::list<long long> ram_lru_;               // MRU front .. LRU back (non-anchor members only)
    int64_t ram_budget_nonanchor_ = 0;           // ram_budget - anchor_bytes (the G2 floor split)
    // todo-2-31 (W2, D-265 (working-set budget)): the working-set arithmetic + capacity-limited classification, all
    // recorded at init BEFORE the tier binds (emitted in stats_json "working_set" + on the init WARN).
    int64_t working_set_full_bytes_ = 0;         // Σ all owned expert bytes (0 when not probed)
    int64_t working_set_anchor_bytes_ = 0;       // Σ one anchor per owned layer
    int64_t configured_ram_budget_ = 0;          // the RAM budget after auto-resolution (0 = full-resident)
    int64_t host_mem_available_bytes_ = 0;       // /proc/meminfo MemAvailable at init (0 if unknown)
    bool    ram_budget_auto_ = false;            // `auto` was requested (kRamBudgetAuto sentinel)
    bool    capacity_limited_ = false;           // configured budget < full working set (declared)
    int64_t ram_admits_ = 0, ram_evictions_ = 0, ram_tier_hits_ = 0, ram_tier_loads_ = 0;
    int64_t ram_transient_serves_ = 0;           // informational counter (serves without admission)
    // todo-2-27: the promotion-source witnesses (guarded by stats_mu_, same as read_*_us_). ram = a
    // promotion served from a resident tensor (memcpy); nvme = from a shard file; ram_fallback = a
    // Ram verdict that raced an eviction and degraded to the NVMe arm (counted, never wrong bytes).
    int64_t promo_src_ram_ = 0, promo_src_nvme_ = 0, promo_ram_fallback_ = 0;
    // todo-2-31 (W1, D-267 (phase-trace oracle)): the SI-041 phase-trace counters (guarded by stats_mu_). The reload
    // term = probe + payload read + buffer copy on a MISS serve; a HIT serve increments only
    // pt_serves_. FF_KCACHE_PHASE_TRACE enables the phase TIMERS (the byte/serve counters are
    // always on — they are the deletion oracle and cost a few integer adds on the miss path).
    bool    phase_trace_ = false;
    int64_t pt_serves_ = 0, pt_reload_loads_ = 0, pt_probe_count_ = 0;
    int64_t pt_payload_read_bytes_ = 0, pt_buffer_copy_bytes_ = 0;
    double  pt_reload_us_sum_ = 0, pt_compute_us_sum_ = 0;
    // todo-2-31 (W1 fix / SI-041): the TOTAL-deletion closure. The serve-path counters above prove
    // the reload term is gone from the SERVE path — but a full oracle must show the work was DELETED,
    // not SHIFTED into speculative prefetch or hidden by a shrinking serve/growing wall. So the
    // materialization done on the prefetch (promotion) path is counted SEPARATELY (same reload term,
    // on the executor thread), and the whole compute() intercept wall is timed so A1's "reload share
    // < N% of the INTERCEPT wall" (phase-sum closure) is computable — not just reload/(reload+compute).
    int64_t pt_prefetch_loads_ = 0, pt_prefetch_read_bytes_ = 0, pt_prefetch_copy_bytes_ = 0;
    int64_t pt_intercepts_ = 0;                  // compute() intercept walls counted (closure denom)
    double  pt_prefetch_us_sum_ = 0, pt_intercept_us_sum_ = 0;
    std::unordered_map<int, int64_t> layer_expert_bytes_;   // per-layer per-expert bytes (probed once)
    // The per-layer spec recorded at init from the VALIDATED anchor set; validate_cold_shard
    // compares every cold shard's probe_shard_spec result against it (spec-parity — the cache's
    // own concern layered on the loader's acceptance). int types are ggml_type values.
    struct LayerSpec {
        int hidden = 0, inter = 0;
        Activation act = Activation::Silu;
        std::string arch;
        int gtype = -1, utype = -1, dtype = -1;
        int64_t gne0 = 0, gne1 = 0, une0 = 0, une1 = 0, dne0 = 0, dne1 = 0;
    };
    std::unordered_map<int, LayerSpec> layer_spec_;
    mutable std::mutex ram_mu_;
    bool force_lock_across_read_ = false;   // test-only: reproduce the pre-2-28 lock-across-read bug
    bool disable_pin_decrement_ = false;    // test-only (gap-fix-1 G3): the PN-6 pin-leak defeat
    // todo-2-27: the promotion-source override. Auto = RAM-if-resident-else-NVMe (the fix's default);
    // ForceNvme = every promotion reads the shard file (the A/B BEFORE arm + an emergency revert).
    // Read from FF_KCACHE_PROMO_SOURCE (auto|nvme) via getenv in init() — env-only, NO CLI flag
    // (a diagnostic/measurement knob, not an operator surface; the 2-29 FF_KCACHE_HEATMAP precedent).
    enum class PromoSourceOverride { Auto, ForceNvme };
    PromoSourceOverride promo_source_override_ = PromoSourceOverride::Auto;
    // test-only: fired BETWEEN plane copies in read_expert_planes_ram so R-OFFLOCK-RAM observes the
    // lock state during the memcpy arm (the G10 read-probe pattern, for the RAM transport).
    std::function<void()> ram_read_probe_;
    // test-only: fired AFTER the selector verdict, BEFORE the read (do_promotion_copy) so R-RAM-PIN can
    // evict the source entry in the TOCTOU window and drive the NVMe fallback. Signature (layer,expert).
    std::function<void(int,int)> promo_pre_read_probe_;
    // review-1 ledger #8 (the inertness fix): n_tokens for the mover's AdmitCtx now travels WITH the
    // queued promotion (PromoKey.n_tokens, set at enqueue from the triggering request) — NOT via a
    // per-layer slot overwritten on every compute(). This removes the stale batch-read at the
    // compute->mover boundary AND the prior unconditional queue_mu_ lock+write per compute; the
    // flags-off path is byte-identical at the locking level to pre-2-30.
    bool batch_aware_admit_ = false;   // FF_KCACHE_BATCH_AWARE_ADMIT — set at init; enqueue reads it
    // todo-2-28 §9 the 2-29 policy seams (null / always-admit by default).
    SelectionObserver     selection_observer_;
    PromotionCostObserver promo_cost_observer_;
    AdmitPredicate        admit_predicate_;
    // todo-2-29 (D-238 (placement policy)): the placement policy. Constructed in init() ONLY in partial_mode_ with
    // FF_KCACHE_HEATMAP set — null otherwise, so config 1 and the un-opted partial path take the
    // exact 2-28 default (always-admit) and stay byte-identical. Owns the ring/threshold/persistence
    // and installs itself on the three seams above; the mover reads policy_->victim_for(layer).
    std::unique_ptr<RosterPolicy> policy_;

    // ================= todo-2-30 LIVE WIRING (review-1 ledger #1) =================
    // The predictive-prefetch stack, constructed in init() ONLY when FF_KCACHE_PREFETCH (predictor) or
    // FF_KCACHE_TARGET_ROSTER (static source) opted in — otherwise ALL of these stay null/absent (the
    // inertness law: no object, no thread, no observer tee, no stats block). The executor runs on its
    // OWN thread (colibri analog).
    //
    // review-1 pass-2 (ii) — THE TIER-IO HONESTY: v1's speculative RAM reads SHARE the cache's single
    // `tier_io_` (through the frozen `load_single_expert_set` cold-load verb — additive-only forbids
    // rewiring that verb's transport). The isolation is at the THREAD, not a second ring: speculative
    // reads run on the executor thread while demand Phase-A reads run on the mover/compute threads, so
    // they never issue on the same thread; the per-instance ring lock inside `tier_io_` serializes them
    // safely (the pread engine holds no lock across the syscall; the uring engine serializes submissions
    // at the ring — either way correctness holds). A DEDICATED speculative ring (a true second TierIo,
    // eliminating the shared-lock contention) is the recorded async-TierIo seam (OQ-3), NOT built in v1.
    // The prior `prefetch_tier_io_` member was constructed but NEVER threaded into the read path — a dead
    // member whose header claim ("own TierIo, separate ring lock") contradicted the .cpp truth. REMOVED
    // (this comment is now the sound-and-honest account the .cpp already told).
    std::unique_ptr<Predictor>        predictor_;
    std::unique_ptr<RosterBuilder>    prefetch_builder_;
    std::unique_ptr<RosterSource>     roster_source_;
    std::unique_ptr<PrefetchTarget>   prefetch_adapter_;   // the CachePrefetchTarget bridging exec->cache
    std::unique_ptr<PrefetchExecutor> executor_;
    std::thread                       prefetch_thread_;    // the executor's OWN thread (colibri analog)
    // the executor thread consumes observed-layer events posted by the observer tee (decode only).
    std::mutex                        prefetch_ev_mu_;
    std::condition_variable           prefetch_ev_cv_;
    std::deque<int>                   prefetch_events_;     // owned-layer decode observations to process
    std::atomic<bool>                 prefetch_stopping_{false};
    void prefetch_loop();                                   // the executor thread body
    // The additive PrefetchTarget verbs the live cache implements (used only by the executor). ADD-ONLY.
    bool prefetch_to_ram(int layer, int expert, std::string * err);   // speculative NVMe->RAM cold-insert
    bool prefetch_to_vram(int layer, int expert, std::string * err);  // speculative VRAM promotion (mover)
    bool mover_idle_now() const;                                       // mover idle AND move queue empty
    friend struct CachePrefetchTarget;   // the adapter reaches the private verbs

    // Serializes ALL device (GPU) operations — the foreground hit graph and the mover's H2D
    // must not touch the same CUDA context concurrently (a real illegal-memory-access on the-reference-workstation
    // otherwise). With one-intercept-in-flight the mover simply takes the GPU in the idle gap
    // between requests (the guaranteed off-thread posture; no during-compute overlap claim).
    std::mutex gpu_mu_;

    mutable std::mutex stats_mu_;
    // todo-2-28 (D-237 (tier model)): read_us_ times Phase A (host read, off gpu_mu_) separately from h2d_us_
    // (Phase B, H2D under gpu_mu_) so the lock-hold delta (read+H2D -> H2D-only) is measurable.
    Acc miss_lat_us_, hit_lat_us_, promo_delay_us_, h2d_us_, read_us_;
    // todo-2-27: per-arm Phase-A read time. read_us_ stays the AGGREGATE the frozen 2-28/2-29
    // consumers (cost_means()/AdmitCtx.est_read_us) read — its mean now honestly BLENDS memcpy- and
    // file-sourced promotions, which IS the expected future promotion cost (no semantic change;
    // D-244 (the RAM promotion arm)).
    // read_ram_us_/read_nvme_us_ decompose it for the A/B (Part A).
    Acc read_ram_us_, read_nvme_us_;
};

// Roster JSON (v1) parse: { "version":1, "layers": { "0":[17,4,92], ... } } — hottest-first per
// layer. Strict: object root, exact version, canonical decimal layer keys, integer/nonnegative/
// unique/in-range expert ids, every pair owned by `owned`. Returns false + *err on any violation.
// `n_experts_total` bounds the id range; `owned` is the set of (layer,expert) this lane serves.
bool parse_roster_json(const std::string & json_text, int n_experts_total,
                       const std::vector<std::pair<int, int>> & owned,
                       std::vector<std::pair<int, int>> * out_pairs, std::string * err);

} // namespace kggml
} // namespace ff
