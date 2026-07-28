// SPDX-License-Identifier: MIT
// ff::kggml — todo-2-30: predictive roster preload (PREDICTION + the (1)->(4) ROSTER-BUILDING bridge).
//
// The pluggable prediction architecture the human design requirement (status.yaml 2026-07-18) ruled:
//   (1) PREDICTION   — arbitrary predictors behind ONE `Predictor` interface producing a common
//                      `Belief` (per-layer EXPECTED-DEMAND-HITS scores + an observed-steps horizon +
//                      a supersession seq). Pure inference over observed selections; NO data movement.
//   (1)->(4) BRIDGE  — the `RosterBuilder`: beliefs + budgets + costs -> a `TargetRoster` (what should
//                      be resident where). Separately pluggable, so predictors and roster-construction
//                      strategies compose freely (the v1 GreedyBenefitBuilder reuses the 2-29 predicate
//                      arithmetic term-for-term; the addendum-B CompositeBuilder is a META-strategy).
//   ROSTER SOURCE    — a full target roster pushed from OUTSIDE prediction (`RosterSource`). v1 ships a
//                      file-fed StaticRosterSource; a future planner-pushed source (the ktwind
//                      `set_roster` lineage) is just another implementer of the SAME seam — worker-local
//                      prediction and planner-pushed rosters are interchangeable inputs by construction.
//
// The executor (roster_prefetch.{h,cpp}) reconciles current-vs-target through the 2-28 verbs. This
// header owns only the PURE inference + build + source layer — no threads, no I/O, hermetic-testable.
//
// The one law (PO-1/PO-3): prediction and roster-building change WHERE compute happens and WHEN bytes
// move, never WHAT is computed. All of this is READ-ONLY over the observation stream + the live config;
// nothing here touches `out`, leases, assignments, or routing. CACHE_ROUTE stays out.
//
// v1 predictor set: HeatmapPredictor (wraps the 2-29 ring, horizon 256) + CouplePredictor / the
// addendum-A ChainPredictor (online cross-layer conditional table over consecutive OWNED-layer pairs;
// colibri COUPLE reimplemented-with-citation — cite JustVugg/colibri, Apache-2.0). Router-lookahead
// feasibility verdict (D-246 (prediction architecture)): true head-side lookahead is NOT worker-side feasible (the REOP wire
// carries no logits / early assignments; a wire change is OUT) — recorded FUTURE option (OQ-2). What IS
// feasible worker-side is the routing-statistics correlation table, which is exactly colibri's COUPLE.
//
// Design authority: _sahltt/todos/todo-2-30/execution-packet.md (§1/§2) + D-246 (the architecture).
#pragma once

#include "roster_policy.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ff {
namespace kggml {

// ============================ (1) PREDICTION ============================

// The common belief output. `score[e]` = EXPECTED NUMBER OF DEMAND HITS for expert `e` at `layer`
// over the next `horizon_steps` observed steps (2-29 clock semantics). Units are HITS so the
// RosterBuilder's benefit arithmetic (score * per_hit_saving_us) reuses the 2-29 cost model term-for-
// term — one benefit algebra across prediction and caching, no unit conversion. `horizon_steps` is
// per-belief because the v1 predictors genuinely differ (256 vs 1); the builder/executor must not
// treat a one-step lookahead as a window-stable fact. `seq` is a monotonic supersession counter
// (per predictor instance) the executor uses to abandon stale queued intents.
struct Belief {
    int                layer         = -1;
    std::vector<float> score;              // length n_experts_total; expected demand hits over horizon
    int                horizon_steps = 0;  // validity, in the TARGET layer's observed steps
    uint64_t           seq           = 0;  // monotonic supersession counter (per predictor instance)
};

// PREDICTION — pure inference over observed selections. No data movement, ever.
class Predictor {
public:
    virtual ~Predictor() = default;
    // Tee of the §9.1 selection observer feed (same signature semantics; decode ticks the horizon,
    // prefill builds tables but never advances horizons — the observed-steps ruling).
    virtual void on_selection(int layer, const uint32_t * expert_id, int n_assignments, int n_tokens) = 0;
    // Beliefs about `layer`. false => no belief yet (cold start / unowned layer) — caller falls through.
    virtual bool beliefs(int layer, Belief * out) const = 0;
    virtual const char * name() const = 0;   // "heatmap" | "couple" | "chain" | future
};

// v1 predictor (a): HeatmapPredictor — wraps the existing 2-29 ring (near-free). score[e] =
// window_count(layer,e) (already "hits per 256-step window" — units line up by construction),
// horizon_steps = 256. Its own on_selection is a NO-OP (the policy already observes via the §9.1
// slot; this predictor only READS through the additive window_counts() accessor). `seq` bumps per
// observed step of the queried layer (from the policy's observed_steps clock).
class HeatmapPredictor : public Predictor {
public:
    explicit HeatmapPredictor(const RosterPolicy * policy) : policy_(policy) {}
    void on_selection(int, const uint32_t *, int, int) override {}   // policy observes; we only read
    bool beliefs(int layer, Belief * out) const override;
    const char * name() const override { return "heatmap"; }
private:
    const RosterPolicy * policy_ = nullptr;   // borrowed (the cache owns both)
};

// v1 predictor (b): CouplePredictor / the addendum-A ChainPredictor.
//
// An ONLINE cross-layer conditional table built purely from observed selections — colibri's COUPLE
// method, reimplemented (cite JustVugg/colibri, Apache-2.0). For each adjacent OWNED-layer pair
// (L -> L'), a co-activation count matrix cp[e][e'] accumulates live. Prediction on L's frame {e_i}:
//   score(L', e') = sum_i cp[e_i][e'] / max(1, row_obs(e_i))  scaled to expected hits for horizon 1.
//
// The addendum-A CHAIN framing is the SAME table read as CONDITIONAL PROBABILITIES: P(e' @ L' | e @ L)
// = cp[e][e'] / row_obs(e). A high-confidence threshold (chain_threshold_) surfaces the (near-)
// deterministic chains (the ktwind discovery: some (e@L)->(e'@L+1) links are ~100% — reproduced by the
// FAITHFUL token-faithful derivation (tests/integration/derive_ktwind_chain_table.py): 58 exact-1.00
// top1->top1 links (122 P>=0.90), obs>=10, lb95 min 0.7411; D-246 (prediction architecture)/D-250 (review-1 rework). The prior "66" was the
// non-token-faithful count, superseded). When following a
// deterministic link, the belief is emitted at FULL expected-hit weight (score >= 1.0 for the link's
// target). Multi-hop chain-following (confidence compounds across L->L'->L''-...) is supported when the
// executor queries successive owned layers; each single-hop belief carries the per-hop conditional.
//
// The writer's chain-vs-couple call (D-246 (prediction architecture)): ChainPredictor IS the CouplePredictor with explicit
// conditional probabilities + a determinism threshold — ONE plugin, two lenses. `chain_only(true)`
// makes it emit beliefs ONLY for links clearing the threshold (the "follow the deterministic links
// first" mode — the human's named deliverable); default (false) emits the full soft correlation
// (colibri COUPLE) with the deterministic links floored to full weight. name() reports "chain" in
// chain-only mode, "couple" otherwise, so the measurement can attribute each arm.
//
// Cold-start: no belief for a pair until MIN_PAIR_OBS observed paired frames (below that beliefs()
// returns false — honest cold behavior, no guessing). Pairing rule under one-intercept-in-flight
// decode (layers arrive ascending per token): L's frame pairs with the NEXT L' frame observed before
// L fires again; if L fires again first (dispatch omitted L''s empty part), the pending frame is
// dropped and counted (couple_unpaired). Well-defined worker-locally; no global clock needed.
class ChainPredictor : public Predictor {
public:
    struct Config {
        int   min_pair_obs   = 64;    // MIN_PAIR_OBS — cold-start warmup per pair (packet §1.3)
        float chain_threshold = 0.90f; // P>=this surfaces a link as a (near-)deterministic chain (addendum A)
        bool  chain_only     = false; // emit ONLY threshold-clearing links (the "follow the chain" mode)
    };
    // `owned` = the (layer,expert) set this worker serves; the OWNED consecutive-layer pairs are the
    // ones we correlate. `n_experts_total` sizes the per-pair matrices. `cfg` per the config surface.
    ChainPredictor(int n_experts_total, std::vector<std::pair<int,int>> owned, const Config & cfg);

    void on_selection(int layer, const uint32_t * expert_id, int n_assignments, int n_tokens) override;
    bool beliefs(int layer, Belief * out) const override;
    const char * name() const override { return cfg_.chain_only ? "chain" : "couple"; }

    // Introspection / measurement (additive, hermetic).
    int64_t unpaired() const { return unpaired_; }                     // couple_unpaired counter
    int64_t pair_obs(int src_layer, int src_expert) const;             // row_obs for a source (l,e)
    // The conditional P(dst_expert @ src_layer+1 | src_expert @ src_layer). 0 if the pair is cold /
    // unowned / below MIN_PAIR_OBS. The chain-determinism read the addendum-A discovery names.
    float conditional(int src_layer, int src_expert, int dst_expert) const;

private:
    struct Pair {                        // one adjacent OWNED-layer pair L -> L'
        int Lp = -1;                     // the successor layer L' (== L+1 by owned-adjacency)
        std::vector<uint32_t> cp;        // n*n co-activation counts, row-major cp[src*n + dst]
        std::vector<uint32_t> row_obs;   // per source-expert observation total (denominator)
    };
    const uint32_t * cp_row(const Pair & p, int src) const { return p.cp.data() + (size_t) src * n_; }
    int n_ = 0;
    Config cfg_;
    std::unordered_map<int,int> next_owned_;    // L -> L' (owned adjacency; -1 if L has no owned successor)
    std::unordered_map<int, Pair> pairs_;       // keyed by source layer L (only owned pairs)
    // Pending source frame awaiting its successor observation (the pairing rule). Keyed by source L.
    struct Pending { std::vector<int> ids; bool armed = false; };
    std::unordered_map<int, Pending> pending_;
    uint64_t seq_ = 0;                          // monotonic supersession (bumps per decode observation)
    std::unordered_map<int,uint64_t> layer_seq_; // per successor-layer seq (bumps when that layer's belief changes)
    int64_t unpaired_ = 0;
};

// ======================= (1)->(4) ROSTER BUILDING =======================

struct Budgets {   // from the live cache config (introspection, not re-parsed)
    std::unordered_map<int,int> vram_capacity;   // per owned layer: VRAM slab slot capacity
    int64_t ram_budget_bytes = 0;                // the RAM non-anchor budget in bytes
    // Anchors (permanently RAM-resident, never targeted for eviction) — per owned layer, so the RAM
    // builder can keep them in and spend only the remaining budget. Empty => none known.
    std::unordered_map<int, std::vector<int>> ram_anchors;
};
struct Costs {     // the 2-29 §5 chain, verbatim (never a constant)
    double  read_us = 0, h2d_us = 0, saving_us = 0;
    int64_t bytes_per_expert = 0;
};
struct TargetRoster {
    std::unordered_map<int, std::vector<int>> vram;  // per owned layer: desired VRAM expert set (<= cap)
    std::unordered_map<int, std::vector<int>> ram;   // per owned layer: desired RAM set (anchors always in)
    uint64_t seq = 0;                                // supersession
    // addendum B (per-slice attribution): for each targeted (layer,expert,tier) entry, WHICH composite
    // slice claimed it (the strategy name). Empty for non-composite builders. The measurement instrument.
    // Keyed "L:e:v" / "L:e:r" (v=vram, r=ram) -> slice name. Dedup: an expert wanted by two slices is
    // attributed to the FIRST (highest-priority) slice that claimed it (the dedup accounting rule).
    std::unordered_map<std::string, std::string> attribution;
    // review-1 ledger #3: the FAITHFUL per-entry belief economics carried to the executor so the
    // periodic reconcile's predicate hint stays in expected-hits-over-horizon units (no projection).
    // Keyed (layer*1000000 + expert) -> (expected_hits_over_horizon, horizon_steps). Empty for a
    // planner/static source (a pushed roster is authoritative, not a belief — the executor uses a
    // horizon-scoped default there). Builders populate this from the belief they targeted on.
    struct EntryEcon { float hits = 0.0f; int horizon = 0; };
    std::unordered_map<long long, EntryEcon> econ;
};

class RosterBuilder {
public:
    virtual ~RosterBuilder() = default;
    virtual TargetRoster build(const std::vector<Belief> & beliefs, const Budgets &, const Costs &) = 0;
    virtual const char * name() const = 0;
};

// v1 strategy: greedy expected-benefit-per-byte under the budget. Per owned layer: VRAM set = the
// top vram_capacity experts by benefit(e) = score(e)*saving_us whose benefit clears the SAME admission
// arithmetic 2-29 rules (benefit >= read_us + h2d_us) — a prediction the caching policy would decline
// is never targeted (coherence with the executor's predicate authority). RAM set = anchors first,
// then next-ranked greedily until ram_budget_bytes is spent (uniform per-expert bytes => score order).
// Tie-break: higher score, then lower id (the 2-29 determinism convention).
class GreedyBenefitBuilder : public RosterBuilder {
public:
    TargetRoster build(const std::vector<Belief> & beliefs, const Budgets &, const Costs &) override;
    const char * name() const override { return "greedy"; }
};

// addendum B: the CompositeBuilder — a META-strategy giving an arbitrary % of a tier's budget to an
// arbitrary number of sub-strategies, per tier. Partitions each tier's budget into slices, delegates
// each slice to a sub-strategy over the SAME beliefs, composes the target from the slices (dedup: an
// expert wanted by two slices counts ONCE, attributed to the first/highest-priority slice). PER-SLICE
// ATTRIBUTION is recorded in TargetRoster.attribution so the measurement can compare strategy mixes —
// that is what makes the composer a MEASUREMENT INSTRUMENT, not just a config knob.
//
// A sub-strategy is a named (fraction, RosterBuilder) — fraction is the % of THAT TIER's budget it
// governs. Slices are applied in declared order (highest priority first) so the dedup credit is
// deterministic. Fractions per tier need not sum to 1 (a mix can under-subscribe deliberately); a
// slice's effective budget is floor(fraction * tier_budget), clamped so the running total never
// exceeds the tier budget.
class CompositeBuilder : public RosterBuilder {
public:
    struct Slice {
        std::string name;                       // the slice's strategy label (attribution key)
        double vram_fraction = 0.0;             // % of each layer's VRAM capacity
        double ram_fraction  = 0.0;             // % of the RAM non-anchor budget
        std::shared_ptr<RosterBuilder> builder; // the delegated sub-strategy
    };
    explicit CompositeBuilder(std::vector<Slice> slices) : slices_(std::move(slices)) {}
    TargetRoster build(const std::vector<Belief> & beliefs, const Budgets &, const Costs &) override;
    const char * name() const override { return "composite"; }
    const std::vector<Slice> & slices() const { return slices_; }
    // review-1 ledger #7: a CUMULATIVE-100% cap. If the declared slice fractions for a tier sum to
    // MORE than 1.0 (100% over-allocation), the builder REJECTS loudly — build() returns an empty
    // roster and ok()==false with error() set. Under-subscription (sum<1) is legitimate (a mix can
    // deliberately leave budget unspent). Checked once at build() time against the actual tier budgets.
    bool ok() const { return ok_; }
    const std::string & error() const { return error_; }
private:
    std::vector<Slice> slices_;
    bool ok_ = true;
    std::string error_;
};

// ============================ ROSTER SOURCE ============================

// A full target roster pushed from OUTSIDE prediction. v1: StaticRosterSource (file-fed). The future
// planner-pushed source (ktwind set_roster lineage) implements the SAME interface — interchangeability
// is proven by R-ROSTER-SOURCE swapping a fake planner source for the static one.
class RosterSource {
public:
    virtual ~RosterSource() = default;
    virtual bool target_roster(TargetRoster * out) = 0;   // false => nothing to push (fall through)
    virtual const char * name() const = 0;
};

// StaticRosterSource — file-fed via FF_KCACHE_TARGET_ROSTER. Reuses the roster JSON v1 schema +
// parse_roster_json strictness (the packet §5). The file names the VRAM target set per layer; the RAM
// target is the same set unioned with anchors (a static roster pins its named experts across both
// tiers). Loaded ONCE at construction; target_roster() returns it (with a fixed seq) until reloaded.
class StaticRosterSource : public RosterSource {
public:
    // `owned` bounds the (layer,expert) pairs the file may name; `n_experts_total` bounds ids; the
    // parse is strict (fail-fast). `err` is set + ok()==false on any violation. `anchors` (per layer)
    // are always unioned into the RAM target.
    StaticRosterSource(const std::string & json_text, int n_experts_total,
                       const std::vector<std::pair<int,int>> & owned,
                       const std::unordered_map<int, std::vector<int>> & anchors,
                       std::string * err);
    bool ok() const { return ok_; }
    bool target_roster(TargetRoster * out) override;
    const char * name() const override { return "static"; }
private:
    bool ok_ = false;
    TargetRoster roster_;
};

} // namespace kggml
} // namespace ff
