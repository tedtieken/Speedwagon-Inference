// SPDX-License-Identifier: MIT
// ff::kggml::PrefetchExecutor — todo-2-30 (D-247 (waste accounting)): the speculative prefetch executor (concern (2)).
//
// Reconciles the CURRENT residency against a TARGET roster (from a Predictor+RosterBuilder, or a
// RosterSource) by speculatively moving experts AHEAD of demand across the NVMe->RAM and RAM/NVMe->VRAM
// boundaries — with MISPREDICTION WASTE as a first-class reported metric.
//
// The cadence (D-247 (waste accounting), no wall-clock, no fixed token cadence — the colibri PILOT+REPIN reading):
//   1. EVENT-DRIVEN incremental (the PILOT analog): on each owned layer L's decode observation, query
//      beliefs(L') for the next owned layer and reconcile ONLY L''s delta, bounded to PREFETCH_K
//      issues per event. The latency-critical path — the horizon-1 couple/chain belief is acted on
//      inside the head-side gap before L''s request arrives.
//   2. PERIODIC full reconcile (the REPIN analog): every REPIN_STEPS observed steps per layer, run the
//      builder (or poll the roster source) over all owned layers and reconcile, bounded by the queue
//      cap. The drift-correction path — and how a static/planner roster gets applied and re-applied.
//
// The laws (PO-1..PO-5): ADD-ONLY (never evicts/demotes — 2-29 stays the sole retention authority);
// demand-first STRUCTURAL bound (speculative VRAM enqueue ONLY when the mover is idle => at most one
// speculative promotion ahead of any demand miss); the 2-29 admission predicate is the SOLE VRAM gate
// (beliefs enter via expected_hits_hint with horizon expiry); RAM prefetch cold-inserts (a mispredicted
// prefetch is the next victim); abandon-on-supersede; the executor writes nothing computational.
//
// The executor drives a PrefetchTarget seam (the abstract move/introspection verbs). The live cache
// implements it over its additive prefetch_to_ram/prefetch_to_vram verbs (+ the mover-idle accessor);
// the hermetic sim/reds implement it over a fake residency machine — so ALL of this is testable with
// no CUDA (the roster_policy hermetic-sim precedent). Zero fork edits; additive-only.
//
// Design authority: _sahltt/todos/todo-2-30/execution-packet.md (§3/§4) + D-247 (waste accounting).
#pragma once

#include "roster_predict.h"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ff {
namespace kggml {

// Waste accounting — never hidden, never a footnote (packet §4). The executor's stats block; the SAME
// counters feed the §7 measurement (the reported waste IS the shipped instrumentation).
struct PrefetchStats {
    int64_t issued_ram = 0, issued_vram = 0;      // speculative moves issued (dedup-passed)
    int64_t bytes_issued = 0;                     // = (issued_ram+issued_vram) * bytes_per_expert
    int64_t declined = 0;                         // predicate said no (VRAM gate)
    int64_t abandoned = 0;                        // superseded before issue (seq bump dropped it)
    int64_t deferred_busy = 0;                    // demand-first skips (mover busy / queue non-empty)
    int64_t dedup = 0;                            // already resident / in-flight => not re-issued
    int64_t inflight_demand_hits = 0;             // a demand miss deduped an in-flight prefetch (partial win)
    int64_t used = 0;                             // a speculative entry served >=1 demand hit before eviction
    int64_t evicted_unused = 0;                   // evicted with the speculative flag still set (MISPREDICTION)
    int64_t evicted_unused_bytes = 0;
    int64_t resident_unused = 0;                  // flagged, never hit, still resident at session end
    // pass-2 (i) B1: an ISSUED speculative move the mover DROPPED before it ever became resident (predicate
    // decline at the mover / no evictable slot / pinned-drop / publish failure). It never reached VRAM, so
    // it is neither used, evicted-unused, nor resident-unused — a distinct DRAIN-ONLY terminal state. It
    // MUST be counted so the completeness identity holds: every issued move reaches exactly one terminal
    // bucket. Without this the queue=2 probe's complete-drainage assertion could never balance.
    int64_t dropped_at_mover = 0;
    int64_t couple_unpaired = 0;                  // predictor-side pairing drops (mirrored from the predictor)
    // review-1 pass-2 (i): the silent-inertness diagnosability fix — the early-return paths in
    // enqueue_intent were unobservable (a full queue or an in-burst layer dropped intents with no
    // trace, so "the executor did nothing" was indistinguishable from "the executor was never asked").
    int64_t dropped_queue_full = 0;               // enqueue refused: queued+inflight >= prefetch_queue cap
    int64_t dropped_burst = 0;                     // enqueue refused: the layer is in its 2-29 profiling burst
    // review-1 ledger #7: per-slice attribution CONNECTED to usage/waste. For a CompositeBuilder target,
    // each issued entry is attributed to the slice that claimed it; when the outcome lands (used vs
    // evicted-unused) it is credited to that slice — so the composer is a MEASUREMENT INSTRUMENT, not
    // just a config knob. Empty for non-composite arms.
    struct SliceOutcome { int64_t issued = 0, used = 0, evicted_unused = 0; };
    std::unordered_map<std::string, SliceOutcome> per_slice;
    double  waste_ratio() const { return bytes_issued > 0 ? (double) evicted_unused_bytes / (double) bytes_issued : 0.0; }
    // pass-2 (i) B1: total ISSUED speculative moves (both tiers) and the sum of their TERMINAL outcomes.
    // COMPLETE DRAINAGE holds iff terminal_outcomes() + resident_unused == issued() at session end — every
    // issued move has either been used, evicted-unused, dropped-at-mover, or is still resident-but-unused.
    // The live rung asserts exactly this (not merely issued>cap): the executor's inflight_ fully drains.
    int64_t issued() const { return issued_ram + issued_vram; }
    int64_t terminal_outcomes() const { return used + evicted_unused + dropped_at_mover; }
    bool complete_drainage() const { return terminal_outcomes() + resident_unused == issued(); }
    std::string to_json() const;
};

// The move/introspection seam the executor drives. The live cache and the hermetic sim both implement
// it. All verbs are ADD-ONLY from the executor's side (it never asks for an eviction).
class PrefetchTarget {
public:
    virtual ~PrefetchTarget() = default;
    // Speculative NVMe->RAM (cold-insert: the entry is admitted at the LRU-COLD position, so a
    // misprediction is the next victim). Returns true if the move was issued (false => dedup/failure).
    virtual bool prefetch_to_ram(int layer, int expert, std::string * err) = 0;
    // Speculative VRAM promotion, enqueued into the existing move queue tagged speculative. Returns
    // true if enqueued (false => dedup/predicate-decline/queue-full). The 2-29 predicate is consulted
    // on the mover; here the executor only enqueues when the demand-first structural bound permits.
    virtual bool prefetch_to_vram(int layer, int expert, std::string * err) = 0;
    // Current VRAM residents (ascending) — for target-current delta.
    virtual std::vector<int> resident_vram(int layer) const = 0;
    // Current RAM-tier residents (ascending) for a layer.
    virtual std::vector<int> resident_ram(int layer) const = 0;
    // Demand-first structural gate: is the mover idle AND the move queue empty? (=> at most ONE
    // speculative promotion can ever sit ahead of a demand miss — the D-247 (waste accounting) bound.)
    virtual bool mover_idle() const = 0;
    // Is (layer,expert) in its 2-29 profiling burst? While bursting, the executor is OFF for the layer
    // (the burst is the cost calibration; speculative transfers would contaminate the measured means).
    virtual bool in_burst(int layer) const = 0;
    // Supply the belief to the 2-29 admission predicate (the sole VRAM gate). No-op if no policy.
    virtual void expected_hits_hint(int layer, int expert, float hits, int horizon_steps) = 0;
};

class PrefetchExecutor {
public:
    struct Config {
        int prefetch_k     = 2;    // FF_KCACHE_PREFETCH_K — per-event issue bound (§3.1)
        int prefetch_queue = 8;    // FF_KCACHE_PREFETCH_QUEUE — pending-intent cap (§3.4)
        int repin_steps    = 64;   // FF_KCACHE_REPIN_STEPS — periodic full reconcile (0 = event-only)
        int64_t bytes_per_expert = 0;  // for the waste bytes accounting
    };

    // `owned` = the (layer,expert) set this worker serves (fixes the owned consecutive-layer adjacency).
    // `predictor` (may be null when a roster source drives), `builder`, and optionally a `source` are
    // borrowed. `target` is the move/introspection seam (borrowed). All construction is caller-side so
    // the executor is null unless FF_KCACHE_PREFETCH / FF_KCACHE_TARGET_ROSTER opted in (the inertness
    // law — no object, no thread, no stats block otherwise).
    PrefetchExecutor(PrefetchTarget * target, Predictor * predictor, RosterBuilder * builder,
                     RosterSource * source, std::vector<std::pair<int,int>> owned,
                     const Budgets & budgets, const Costs & costs, const Config & cfg);

    // EVENT-DRIVEN reconcile (the PILOT analog): call on each owned layer L's decode observation. Reads
    // beliefs(next_owned(L)) and reconciles that successor's delta, <= prefetch_k issues. Also drives
    // the REPIN_STEPS periodic full reconcile off this same per-layer observed-step clock.
    void on_layer_observed(int layer);

    // Reconcile a specific target roster (used by the periodic path AND the roster-source path). ADD-
    // ONLY: issues prefetches for target-minus-current; never evicts. Bounded by the queue cap.
    void reconcile(const TargetRoster & target);

    // Waste-accounting hooks the target (cache/sim) calls back so the executor can attribute outcomes.
    // pass-2 (i) B2: EACH takes mu_ internally (they run on the demand compute/mover threads, concurrent
    // with the executor thread's reconcile/drain and the stats() reader). LEAF: they touch ONLY the
    // executor's own state (inflight_/slice_of_/stats_) and NEVER call back out into the target/kcache, so
    // taking mu_ here can never invert against a kcache lock (the lock-order rule; see the .cpp header).
    void note_demand_hit(int layer, int expert, bool was_speculative_resident, bool was_inflight);
    void note_eviction(int layer, int expert, bool was_speculative_unused);
    // pass-2 (i) B1: an issued VRAM speculative move the MOVER dropped before residency (predicate decline
    // at the mover / no slot / pinned / publish fail). Drains inflight_ and counts the drain-only terminal.
    void note_prefetch_dropped(int layer, int expert);
    void note_session_end(int resident_unused_count);

    // pass-2 (i) B2: a SNAPSHOT copy taken under mu_ (a returned reference would race the demand-thread
    // note_* mutators + the executor thread). Callers that chain (.stats().issued_vram) bind a temporary.
    PrefetchStats stats() const;
    int next_owned(int layer) const;                 // -1 if L has no owned successor

    // review-1 ledger #6: a real QUEUED-INTENT stage (queue != inflight). A decided prefetch is first
    // ENQUEUED as an intent (queued, not yet handed to the mover/TierIo); drain_queue() then issues from
    // the queue to the target verbs, moving the intent queued -> inflight. Supersession abandons QUEUED
    // intents ONLY (they were never issued); IN-FLIGHT reads complete and are waste-accounted (D-247 (waste accounting)'s
    // no-cancel rule — v1 does not cancel in-flight reads).
    struct Intent { int layer; int expert; float hits; int horizon; bool to_vram; };
    // Enqueue a decided intent (dedup + burst gate applied here; the queue cap bounds it). Returns true
    // if newly queued.
    bool enqueue_intent(int layer, int expert, float hits, int horizon, bool to_vram, const TargetRoster * attr);
    // Issue as many queued intents as the per-event bound + the demand-first structural bound permit,
    // moving them queued -> inflight. Called after each event/reconcile decision pass.
    void drain_queue();

    PrefetchTarget * target_ = nullptr;
    Predictor *      predictor_ = nullptr;
    RosterBuilder *  builder_ = nullptr;
    RosterSource *   source_ = nullptr;
    Budgets          budgets_;
    Costs            costs_;
    Config           cfg_;
    std::vector<std::pair<int,int>> owned_;
    std::unordered_map<int,int> next_owned_;         // L -> owned successor (-1 if none)
    std::unordered_map<int,int64_t> observed_;       // per-layer observed-step clock (executor's own)
    std::unordered_map<int,int64_t> last_repin_;     // per-layer last REPIN observed step
    // review-1 pass-2 (vii): PER-TARGET-LAYER supersession seq. A new belief seq for target layer L
    // abandons that layer's stale QUEUED intents — but a scalar conflated layers (two owned pairs whose
    // per-layer seqs collide would each suppress the other's supersession, and a bump on one layer would
    // wrongly gate another). Keyed by the TARGET layer (Lp / the layer the roster entry belongs to).
    std::unordered_map<int, uint64_t> last_target_seq_;   // target layer -> last acted-on belief seq
    int pending_this_event_ = 0;                     // per-event issue budget (reset each event)
    std::deque<Intent> queued_;                      // QUEUED intents (decided, not yet issued) — ledger #6
    std::unordered_set<long long> queued_keys_;      // dedup for the queue
    std::unordered_set<long long> inflight_;         // (layer*1e6+expert) speculative intents IN FLIGHT (issued)
    std::unordered_map<long long, std::string> queued_slice_;  // slice attribution for a queued intent
    // review-1 ledger #7: the slice that claimed each issued (layer,expert) — for per-slice usage/waste
    // attribution when the outcome lands. Set from the target roster's attribution map at reconcile.
    std::unordered_map<long long, std::string> slice_of_;
    PrefetchStats stats_;
    // pass-2 (i) B2: THE one internal mutex guarding ALL shared executor state (queued_/inflight_/
    // slice_of_/stats_ and the executor-thread scalars). Held at EVERY entry point (on_layer_observed,
    // reconcile, enqueue_intent, drain_queue, note_*, stats()). LOCK ORDER — mu_ is a LEAF above the
    // target verbs: it is RELEASED before any target_-> call (drain_queue unlocks around the verb, which
    // takes kcache's queue_mu_/ram_mu_) and the note_* callbacks (which run UNDER a kcache lock's tail on
    // the demand threads) take mu_ without ever calling back out. So the only ordering is
    // kcache-lock -> mu_ (note_* path) and mu_ -> (release) -> target-verb -> kcache-lock (drain path);
    // mu_ is never held across an out-call, so no inversion is possible.
    mutable std::mutex mu_;
};

} // namespace kggml
} // namespace ff
