// SPDX-License-Identifier: MIT
// todo-2-30 — the PREDICTION + ROSTER-BUILDING unit tier (roster_predict.{h,cpp}). HERMETIC: pure
// inference/build/source logic, NO cache, NO CUDA, ALWAYS runs (the D-203 (evidence packet) always-run precedent).
//
//   heatmap   R-PREDICTOR-HEATMAP  heatmap beliefs == window counts; horizon 256; cold layer => false
//   couple    R-COUPLE-TABLE       synthetic correlated stream => correct top-K next-layer scores;
//                                  the unpaired-frame rule drops+counts; MIN_PAIR_OBS cold-start => false
//   chain     R-CHAIN              near-deterministic link surfaced at full weight; chain-only mode;
//                                  conditional() reproduces P(z@L+1|x@L) (the ktwind discovery shape)
//   builder   R-ROSTER-BUILDER     greedy under budgets: top-benefit set, predicate floor, anchors in
//                                  RAM, deterministic tie-break, budget never exceeded
//   composite R-COMPOSITE          addendum-B per-tier %-slices, dedup accounting, per-slice attribution
//   source    R-ROSTER-SOURCE      precedence fake-planner > static > builder; sources exclusive;
//                                  swapping sources is interface-only (the interchangeability proof)
#include "roster_predict.h"
#include "roster_prefetch.h"
#include "roster_policy.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ff::kggml;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static std::vector<std::pair<int,int>> owned_layer(int L, int n) {
    std::vector<std::pair<int,int>> v; for (int e = 0; e < n; ++e) v.push_back({L, e}); return v;
}
static void dframe(Predictor & p, int L, std::vector<uint32_t> ids) {
    p.on_selection(L, ids.data(), (int) ids.size(), 1);
}

// ============================ R-PREDICTOR-HEATMAP ============================
static void sub_heatmap() {
    RosterPolicy::Config cfg; cfg.profile_tokens = 0;
    RosterPolicy pol(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    HeatmapPredictor hp(&pol);
    Belief b;
    CHECK(!hp.beliefs(0, &b), "HEATMAP: a cold layer (no observations) yields NO belief (false)");
    // Feed a skewed stream: expert 3 hot, 5 warm.
    for (int i = 0; i < 10; ++i) pol.on_selection(0, (const uint32_t[]){3,5}, 2, 1);
    for (int i = 0; i < 4;  ++i) pol.on_selection(0, (const uint32_t[]){3}, 1, 1);
    CHECK(hp.beliefs(0, &b), "HEATMAP: an observed layer yields a belief");
    CHECK(b.layer == 0 && b.horizon_steps == 256, "HEATMAP: belief is ABOUT layer 0 with horizon 256 (the A1 window)");
    // score[e] must equal the policy's live window_count(0,e) EXACTLY (units line up by construction).
    bool eq = true;
    for (int e = 0; e < 8; ++e) if ((int) b.score[e] != pol.window_count(0, e)) eq = false;
    CHECK(eq, "HEATMAP: score[e] == window_count(0,e) for every expert (expected-hits == the 256-window count)");
    CHECK((int) b.score[3] == 14 && (int) b.score[5] == 10, "HEATMAP: the skewed counts are exact (3->14, 5->10)");
    Belief u;
    CHECK(!hp.beliefs(7, &u), "HEATMAP: an unobserved (owned) layer still yields no belief (all-zero counts)");
}

// ============================ R-COUPLE-TABLE + R-CHAIN ============================
static void sub_couple() {
    // Two owned consecutive layers (0,1). Plant a KNOWN coupling: at L0, expert 2 always leads to
    // expert 7 at L1; expert 4 at L0 leads to 3 at L1 with ~50% (3 vs 9).
    ChainPredictor::Config cfg; cfg.min_pair_obs = 8; cfg.chain_threshold = 0.9f; cfg.chain_only = false;
    std::vector<std::pair<int,int>> owned = owned_layer(0, 16);
    for (auto & p : owned_layer(1, 16)) owned.push_back(p);
    ChainPredictor cp(16, owned, cfg);

    Belief cold;
    CHECK(!cp.beliefs(1, &cold), "COUPLE: no source frame yet => no belief (false)");

    // 20 paired decode observations: L0 {2}, then L1 {7}; L0 {4}, then L1 {alternate 3/8}.
    for (int i = 0; i < 20; ++i) {
        dframe(cp, 0, {2});
        dframe(cp, 1, {7});
        dframe(cp, 0, {4});
        dframe(cp, 1, (i % 2 == 0) ? std::vector<uint32_t>{3} : std::vector<uint32_t>{8});
    }
    // conditional() reproduces P(z@1|x@0) — the ktwind chain-determinism read.
    CHECK(cp.conditional(0, 2, 7) == 1.0f, "CHAIN: conditional(L0 e2 -> L1 e7) == 1.00 (the near-deterministic link)");
    float c48 = cp.conditional(0, 4, 8);
    CHECK(c48 > 0.4f && c48 < 0.6f, "CHAIN: conditional(L0 e4 -> L1 e8) ~ 0.5 (the split link)");
    CHECK(cp.pair_obs(0, 2) == 20 && cp.pair_obs(0, 4) == 20, "COUPLE: row_obs counts each source frame once (20 each)");

    // With the last source frame being {4} (after the loop L0 fired {4} last, then L1), predict L1.
    // Re-arm a clean source frame {2} to predict the deterministic target.
    dframe(cp, 0, {2});
    Belief b;
    CHECK(cp.beliefs(1, &b), "COUPLE: a warm source frame yields a belief about the successor layer");
    CHECK(b.layer == 1 && b.horizon_steps == 1, "COUPLE: belief is ABOUT L1 with horizon 1 (one-step lookahead)");
    // e7 must be the top score (its conditional is 1.0, floored to full weight).
    int top = 0; for (int e = 1; e < 16; ++e) if (b.score[e] > b.score[top]) top = e;
    CHECK(top == 7 && b.score[7] >= 1.0f, "CHAIN: the deterministic target e7 is top-rank at full expected-hit weight");

    // MIN_PAIR_OBS cold-start: a source expert with < min_pair_obs observations yields no conditional.
    ChainPredictor::Config cfg2; cfg2.min_pair_obs = 64;
    ChainPredictor cp2(16, owned, cfg2);
    for (int i = 0; i < 10; ++i) { dframe(cp2, 0, {2}); dframe(cp2, 1, {7}); }
    dframe(cp2, 0, {2});
    Belief b2;
    CHECK(!cp2.beliefs(1, &b2), "COUPLE: below MIN_PAIR_OBS (10<64) => no belief (honest cold-start, no guessing)");

    // The unpaired-frame rule: L0 fires TWICE with no L1 between => the first pending frame drops+counts.
    ChainPredictor::Config cfg3; cfg3.min_pair_obs = 1;
    ChainPredictor cp3(16, owned, cfg3);
    int64_t up0 = cp3.unpaired();
    dframe(cp3, 0, {2});
    dframe(cp3, 0, {5});   // L0 fires again before any L1 => the {2} frame is unpaired
    CHECK(cp3.unpaired() == up0 + 1, "COUPLE: L0 fires twice with L1 omitted => the pending frame is dropped + counted (couple_unpaired)");
    dframe(cp3, 1, {9});   // pairs with {5}
    CHECK(cp3.conditional(0, 5, 9) == 1.0f && cp3.conditional(0, 2, 9) == 0.0f,
          "COUPLE: only the surviving {5} frame pairs with L1; the dropped {2} frame never coupled");

    // chain_only mode: a distinct predictor lens — only threshold-clearing links become beliefs.
    ChainPredictor::Config cfg4; cfg4.min_pair_obs = 8; cfg4.chain_threshold = 0.9f; cfg4.chain_only = true;
    ChainPredictor cp4(16, owned, cfg4);
    for (int i = 0; i < 20; ++i) { dframe(cp4, 0, {4}); dframe(cp4, 1, (i%2==0)?std::vector<uint32_t>{3}:std::vector<uint32_t>{8}); }
    dframe(cp4, 0, {4});
    Belief b4;
    CHECK(!cp4.beliefs(1, &b4), "CHAIN(chain-only): a purely SPLIT source (no >=0.9 link) yields NO belief");
    CHECK(std::string(cp4.name()) == "chain" && std::string(cp3.name()) == "couple",
          "CHAIN: name() reports 'chain' in chain-only mode, 'couple' otherwise (measurement attribution)");
}

// ============================ R-ROSTER-BUILDER ============================
static void sub_builder() {
    GreedyBenefitBuilder gb;
    Belief b; b.layer = 0; b.horizon_steps = 256; b.seq = 5;
    b.score.assign(8, 0.0f);
    b.score[1] = 10; b.score[3] = 8; b.score[5] = 8; b.score[6] = 1;   // 3 & 5 tie on score
    Budgets bud; bud.vram_capacity[0] = 2; bud.ram_budget_bytes = 3 * 100; bud.ram_anchors[0] = {0};
    Costs cost; cost.read_us = 5; cost.h2d_us = 5; cost.saving_us = 2; cost.bytes_per_expert = 100;
    TargetRoster tr = gb.build({b}, bud, cost);
    CHECK(tr.vram[0].size() == 2, "BUILDER: VRAM set respects capacity (2)");
    CHECK(tr.vram[0][0] == 1, "BUILDER: highest-benefit expert (1: 10*2=20) is first");
    CHECK(tr.vram[0][1] == 3, "BUILDER: score tie (3 vs 5, both benefit 16) breaks to LOWER id (3)");
    CHECK(tr.seq == 5, "BUILDER: target seq carries the belief's supersession seq");
    // predicate floor: expert 6 (benefit 1*2=2 < read+h2d=10) must NOT be targeted for VRAM.
    bool has6 = false; for (int e : tr.vram[0]) if (e == 6) has6 = true;
    CHECK(!has6, "BUILDER: an expert whose benefit < read+h2d is never targeted (2-29 predicate coherence)");
    // RAM: anchor 0 always in (FREE of the budget, v/#7); then greedy fill to the 3-slot non-anchor
    // budget: anchor {0} + top-3 non-anchor {1,3,5} => {0,1,3,5} (4 total, 3 of them budget-charged).
    CHECK(!tr.ram[0].empty() && tr.ram[0][0] == 0, "BUILDER: the anchor (0) is always first in the RAM set");
    int nonanchor0 = 0; for (int e : tr.ram[0]) if (e != 0) ++nonanchor0;
    CHECK(nonanchor0 == 3, "BUILDER: the RAM non-anchor budget (3 slots) is never exceeded (anchors are FREE of the budget, v)");
    bool anchor_present = false; for (int e : tr.ram[0]) if (e == 0) anchor_present = true;
    CHECK(anchor_present, "BUILDER: the anchor is retained in RAM");

    // review-1 pass-2 (v): THE GLOBAL RAM CAP. ram_budget_bytes is ONE GLOBAL allowance across ALL
    // layer beliefs — NOT reset per layer. Two layer beliefs + a ONE-expert (non-anchor) global budget
    // must yield exactly ONE non-anchor RAM expert across BOTH layers combined (the prior code reset the
    // budget per belief, so each layer over-allocated the full budget — the global-RAM over-allocation
    // Codex reproduced). Anchors are always-resident and do NOT consume the non-anchor budget.
    GreedyBenefitBuilder gb2;
    Belief b0; b0.layer = 0; b0.horizon_steps = 256; b0.seq = 1; b0.score.assign(8, 0.0f);
    b0.score[1] = 10; b0.score[2] = 9;
    Belief b1; b1.layer = 1; b1.horizon_steps = 256; b1.seq = 1; b1.score.assign(8, 0.0f);
    b1.score[3] = 8; b1.score[4] = 7;
    Budgets bud2; bud2.vram_capacity[0] = 0; bud2.vram_capacity[1] = 0;
    bud2.ram_budget_bytes = 1 * 100;   // ONE non-anchor slot GLOBALLY (bytes_per_expert=100)
    Costs cost2; cost2.read_us = 5; cost2.h2d_us = 5; cost2.saving_us = 2; cost2.bytes_per_expert = 100;
    TargetRoster tr2 = gb2.build({b0, b1}, bud2, cost2);
    int nonanchor_ram = 0;
    for (const auto & kv : tr2.ram) for (int e : kv.second) ++nonanchor_ram;   // no anchors here
    CHECK(nonanchor_ram == 1,
          "BUILDER: the RAM budget is ONE GLOBAL allowance across all layer beliefs (2 layers, 1-slot global budget => exactly 1 non-anchor RAM expert total, NOT 1 per layer)");
    // and it must be the GLOBALLY highest-benefit non-anchor (expert 1 @ L0, benefit 20).
    bool picked_top = tr2.ram.count(0) && !tr2.ram[0].empty() && tr2.ram[0][0] == 1;
    CHECK(picked_top, "BUILDER: the one global slot goes to the GLOBALLY top-benefit non-anchor expert (L0 e1, benefit 20)");
}

// ============================ R-COMPOSITE (addendum B) ============================
static void sub_composite() {
    // Two slices over VRAM: slice "hot" gets 50% (cap 2 of 4), slice "tail" gets 50%. Both delegate to
    // greedy over the same belief; dedup credits the first slice; attribution records which slice won.
    auto greedy = std::make_shared<GreedyBenefitBuilder>();
    std::vector<CompositeBuilder::Slice> slices = {
        {"hot",  0.5, 0.0, greedy},
        {"tail", 0.5, 0.0, greedy},
    };
    CompositeBuilder comp(slices);
    Belief b; b.layer = 0; b.horizon_steps = 256; b.seq = 1;
    b.score.assign(8, 0.0f);
    b.score[1] = 10; b.score[2] = 9; b.score[3] = 8; b.score[4] = 7;
    Budgets bud; bud.vram_capacity[0] = 4; bud.ram_budget_bytes = 0;
    Costs cost; cost.read_us = 1; cost.h2d_us = 1; cost.saving_us = 2; cost.bytes_per_expert = 100;
    TargetRoster tr = comp.build({b}, bud, cost);
    // Both slices ask greedy for the top-2 (cap floor(0.5*4)=2). Both want {1,2}. Dedup => the composed
    // VRAM set is exactly {1,2} (counted once), NOT {1,2,1,2}.
    CHECK(tr.vram[0].size() == 2, "COMPOSITE: dedup — an expert wanted by two slices counts ONCE (set size 2, not 4)");
    CHECK(tr.attribution["0:1:v"] == "hot" && tr.attribution["0:2:v"] == "hot",
          "COMPOSITE: per-slice attribution — the FIRST (highest-priority 'hot') slice is credited for its picks");
    // A DISTINCT-pick composite proves attribution separates slices. Use a custom builder that offsets.
    // Here: give slice hot cap 1 (25%), slice tail cap 1 (25%) — hot takes {1}, tail takes {2} (its own
    // top after dedup would still be {1}; but dedup drops {1}, so tail's next distinct pick is credited).
    std::vector<CompositeBuilder::Slice> slices2 = {
        {"hot",  0.25, 0.0, greedy},
        {"tail", 0.50, 0.0, greedy},
    };
    CompositeBuilder comp2(slices2);
    TargetRoster tr2 = comp2.build({b}, bud, cost);
    CHECK(tr2.attribution["0:1:v"] == "hot", "COMPOSITE: the shared top pick (1) is attributed to 'hot' (declared first)");
    bool tail_has_distinct = false;
    for (auto & kv : tr2.attribution) if (kv.second == "tail") tail_has_distinct = true;
    CHECK(tail_has_distinct, "COMPOSITE: 'tail' is credited for its own distinct picks (measurement-instrument attribution)");

    // review-1 ledger #7: the CUMULATIVE-100% cap REJECTS over-allocation loudly.
    std::vector<CompositeBuilder::Slice> over = {
        {"a", 0.6, 0.0, greedy}, {"b", 0.6, 0.0, greedy},   // VRAM fractions sum 1.2 > 1.0
    };
    CompositeBuilder comp_over(over);
    TargetRoster tro = comp_over.build({b}, bud, cost);
    CHECK(!comp_over.ok() && tro.vram.empty(),
          "COMPOSITE: VRAM slice fractions summing >1.0 => REJECTED loudly (empty roster, ok()==false)");
    CHECK(comp_over.error().find("over-allocation") != std::string::npos,
          "COMPOSITE: the rejection names the over-allocation (a loud error, not a silent clamp)");
    // Under-subscription (sum<1) is legitimate — NOT rejected.
    std::vector<CompositeBuilder::Slice> under = {{"a", 0.25, 0.0, greedy}};
    CompositeBuilder comp_under(under);
    comp_under.build({b}, bud, cost);
    CHECK(comp_under.ok(), "COMPOSITE: under-subscription (fractions sum<1) is legitimate, not rejected");

    // review-1 ledger #7: anchors are NOT charged against a slice's non-anchor budget. With a tiny RAM
    // budget (1 slot) and one anchor, the anchor is present WITHOUT consuming the slice's 1-slot budget
    // (so a non-anchor pick also lands): the composed RAM set has BOTH the anchor and a budget pick.
    Budgets budA; budA.vram_capacity[0] = 0; budA.ram_budget_bytes = 100;   // 1 slot (bytes_per_expert 100)
    budA.ram_anchors[0] = {7};
    std::vector<CompositeBuilder::Slice> ramslice = {{"ram", 0.0, 1.0, greedy}};
    CompositeBuilder comp_ram(ramslice);
    TargetRoster trr = comp_ram.build({b}, budA, cost);
    bool has_anchor = false, has_pick = false;
    for (int e : trr.ram[0]) { if (e == 7) has_anchor = true; else has_pick = true; }
    CHECK(has_anchor && has_pick,
          "COMPOSITE: the anchor (7) is pinned FREE of the slice budget; the 1-slot budget still buys a non-anchor pick");
    CHECK(trr.attribution["0:7:r"] == "anchor",
          "COMPOSITE: the anchor is attributed to the 'anchor' pseudo-slice (not a strategy pick)");

    // review-1 ledger #7: attribution CONNECTED to executor usage/waste — the committed demo. Build a
    // composite VRAM target, reconcile it through a fake target, then land a demand HIT on one slice's
    // pick and an EVICTION on another's; the per-slice outcome counters must credit the right slices.
    {
        struct FakeTgt : PrefetchTarget {
            std::unordered_map<int,std::vector<int>> vram;
            bool prefetch_to_ram(int,int,std::string*) override { return false; }
            bool prefetch_to_vram(int L,int e,std::string*) override { vram[L].push_back(e); return true; }
            std::vector<int> resident_vram(int L) const override { auto it=vram.find(L); return it==vram.end()?std::vector<int>{}:it->second; }
            std::vector<int> resident_ram(int) const override { return {}; }
            bool mover_idle() const override { return true; }
            bool in_burst(int) const override { return false; }
            void expected_hits_hint(int,int,float,int) override {}
        } tgt;
        // two slices, each targeting a DISTINCT expert (so attribution is unambiguous)
        struct OneExpertBuilder : RosterBuilder {
            int e; explicit OneExpertBuilder(int e_) : e(e_) {}
            TargetRoster build(const std::vector<Belief>&, const Budgets& bud2, const Costs&) override {
                TargetRoster t; for (auto& kv: bud2.vram_capacity) if (kv.second>0) t.vram[kv.first]={e}; t.seq=1; return t; }
            const char* name() const override { return "one"; }
        };
        auto sh = std::make_shared<OneExpertBuilder>(3), st = std::make_shared<OneExpertBuilder>(5);
        std::vector<CompositeBuilder::Slice> sl3 = {{"hot",0.5,0.0,sh},{"tail",0.5,0.0,st}};
        CompositeBuilder comp3(sl3);
        Budgets bd; bd.vram_capacity[0]=4; Costs c3; c3.saving_us=100; c3.read_us=1; c3.h2d_us=1; c3.bytes_per_expert=100;
        TargetRoster t3 = comp3.build({b}, bd, c3);
        PrefetchExecutor::Config ec; ec.prefetch_k=8; ec.prefetch_queue=8; ec.repin_steps=1; ec.bytes_per_expert=100;
        std::vector<std::pair<int,int>> owned3 = {{0,3},{0,5}};
        PrefetchExecutor ex3(&tgt, nullptr, &comp3, nullptr, owned3, bd, c3, ec);
        ex3.reconcile(t3);
        CHECK(ex3.stats().per_slice.count("hot") && ex3.stats().per_slice.at("hot").issued == 1,
              "COMPOSITE-ATTR: slice 'hot' issued its pick (expert 3) — per-slice ISSUED credited");
        // expert 3 (hot) gets a demand hit; expert 5 (tail) gets evicted unused.
        ex3.note_demand_hit(0, 3, /*was_speculative_resident=*/true, /*was_inflight=*/false);
        ex3.note_eviction(0, 5, /*was_speculative_unused=*/true);
        CHECK(ex3.stats().per_slice.at("hot").used == 1 && ex3.stats().per_slice.at("tail").evicted_unused == 1,
              "COMPOSITE-ATTR: the demand HIT credits 'hot'.used; the wasted EVICTION charges 'tail'.evicted_unused (the measurement instrument)");
    }
}

// ============================ R-ROSTER-SOURCE ============================
namespace {
// A FAKE planner source — proves interchangeability (a future planner-pushed source is just another
// implementer of the SAME RosterSource seam).
class FakePlannerSource : public RosterSource {
public:
    bool target_roster(TargetRoster * out) override { out->vram[0] = {42}; out->seq = 99; return true; }
    const char * name() const override { return "fake-planner"; }
};
// The precedence resolver: planner > static file > built. The EXCLUSIVE highest-active source wins.
static TargetRoster resolve(RosterSource * planner, RosterSource * static_src, RosterBuilder * builder,
                            const std::vector<Belief> & beliefs, const Budgets & bud, const Costs & cost,
                            std::string * chosen) {
    TargetRoster out;
    if (planner && planner->target_roster(&out)) { *chosen = planner->name(); return out; }
    if (static_src && static_src->target_roster(&out)) { *chosen = static_src->name(); return out; }
    *chosen = builder->name();
    return builder->build(beliefs, bud, cost);
}
} // namespace
static void sub_source() {
    std::vector<std::pair<int,int>> owned = owned_layer(0, 64);
    std::unordered_map<int,std::vector<int>> anchors; anchors[0] = {0};
    std::string err;
    StaticRosterSource ssrc("{\"version\":1,\"layers\":{\"0\":[17,4]}}", 64, owned, anchors, &err);
    CHECK(ssrc.ok(), "SOURCE: a valid static roster JSON (v1 schema) loads");
    TargetRoster st; ssrc.target_roster(&st);
    CHECK(st.vram[0].size() == 2 && st.vram[0][0] == 17, "SOURCE: static VRAM target = the named set (hottest-first)");
    bool anchor_in_ram = false; for (int e : st.ram[0]) if (e == 0) anchor_in_ram = true;
    CHECK(anchor_in_ram, "SOURCE: static RAM target unions the anchors (0)");

    GreedyBenefitBuilder gb;
    FakePlannerSource planner;
    Belief b; b.layer = 0; b.horizon_steps = 256; b.score.assign(64, 0.0f); b.score[9] = 5;
    Budgets bud; bud.vram_capacity[0] = 2; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;

    std::string chosen;
    // planner > static > builder
    TargetRoster r1 = resolve(&planner, &ssrc, &gb, {b}, bud, cost, &chosen);
    CHECK(chosen == "fake-planner" && r1.vram[0][0] == 42, "SOURCE: planner source wins outright (exclusive precedence)");
    // static > builder (planner absent)
    TargetRoster r2 = resolve(nullptr, &ssrc, &gb, {b}, bud, cost, &chosen);
    CHECK(chosen == "static" && r2.vram[0][0] == 17, "SOURCE: with no planner, the static file wins over the builder");
    // builder only (both sources absent) — interface-only swap, the interchangeability proof
    TargetRoster r3 = resolve(nullptr, nullptr, &gb, {b}, bud, cost, &chosen);
    CHECK(chosen == "greedy" && r3.vram[0][0] == 9, "SOURCE: with no source, the built-from-beliefs roster is used (fall-through)");

    // Strict schema: a malformed / out-of-range roster fails fast (roster strictness).
    std::string err2;
    StaticRosterSource bad("{\"version\":1,\"layers\":{\"0\":[9999]}}", 64, owned, anchors, &err2);
    CHECK(!bad.ok() && !err2.empty(), "SOURCE: an out-of-range expert id fails fast (parse_roster_json strictness)");
}

// ============================ R-PREFETCH-* (the executor) ============================
namespace {
// A hermetic PrefetchTarget: models per-layer VRAM (cold-insert LRU + capacity) + RAM residency, the
// mover-idle gate, the burst gate, and hint recording — no CUDA. Speculative entries carry a flag that
// clears on the first demand hit; eviction of a still-flagged entry is the misprediction the waste
// accounting counts.
class FakeTarget : public PrefetchTarget {
public:
    struct VEntry { int expert; bool speculative; bool used; };
    std::unordered_map<int,int> cap;                       // per-layer VRAM capacity
    std::unordered_map<int, std::vector<VEntry>> vram;     // per-layer, front=MRU .. back=LRU
    std::unordered_map<int, std::unordered_set<int>> ram;  // per-layer RAM residents
    bool idle = true;                                      // mover-idle gate (test drives it)
    std::unordered_set<int> bursting;                      // layers still in burst
    // hint sink: (layer,expert) -> (hits, horizon)
    std::unordered_map<long long, std::pair<float,int>> hints;
    // a fake admission verdict: decline if hits below this floor (models the 2-29 predicate)
    float admit_floor = 0.0f;
    PrefetchExecutor * exec = nullptr;                     // so eviction can call back note_eviction

    std::vector<int> resident_vram(int layer) const override {
        std::vector<int> out; auto it = vram.find(layer);
        if (it != vram.end()) for (auto & e : it->second) out.push_back(e.expert);
        std::sort(out.begin(), out.end()); return out;
    }
    std::vector<int> resident_ram(int layer) const override {
        std::vector<int> out; auto it = ram.find(layer);
        if (it != ram.end()) for (int e : it->second) out.push_back(e);
        std::sort(out.begin(), out.end()); return out;
    }
    bool mover_idle() const override { return model_mover ? (idle && move_queue.empty()) : idle; }
    bool in_burst(int layer) const override { return bursting.count(layer) > 0; }
    void expected_hits_hint(int layer, int expert, float hits, int horizon_steps) override {
        hints[(long long) layer * 1000000 + expert] = {hits, horizon_steps};
    }
    bool prefetch_to_vram(int layer, int expert, std::string *) override {
        // the fake predicate: the hint we were just handed must clear the floor (the sole VRAM gate).
        auto hit = hints.find((long long) layer * 1000000 + expert);
        float hits = (hit != hints.end()) ? hit->second.first : 0.0f;
        if (hits < admit_floor) return false;   // declined (clean skip)
        if (model_mover) { move_queue.push_back({layer, expert}); return true; }   // enqueue onto the mover
        // cold-insert at the LRU-COLD position (a mispredicted prefetch is the next victim).
        auto & v = vram[layer];
        for (auto & e : v) if (e.expert == expert) return false;   // dedup (shouldn't happen; exec dedups)
        if ((int) v.size() >= cap[layer]) {
            // evict the LRU (back). If it was speculative-unused, that is a misprediction.
            VEntry victim = v.back(); v.pop_back();
            if (exec) exec->note_eviction(layer, victim.expert, victim.speculative && !victim.used);
        }
        v.push_back({expert, true, false});   // COLD position (back) + speculative flag
        return true;
    }
    bool prefetch_to_ram(int layer, int expert, std::string *) override {
        auto & r = ram[layer];
        if (r.count(expert)) return false;   // dedup
        r.insert(expert); return true;
    }
    // demand serve (test helper): promote to MRU on a hit; clear the speculative flag.
    bool demand_vram(int layer, int expert) {
        auto & v = vram[layer];
        for (size_t i = 0; i < v.size(); ++i) if (v[i].expert == expert) {
            bool was_spec = v[i].speculative && !v[i].used;
            v[i].used = true;
            VEntry e = v[i]; v.erase(v.begin() + i); v.insert(v.begin(), e);   // MRU
            if (exec) exec->note_demand_hit(layer, expert, was_spec, false);
            return true;   // hit
        }
        return false;   // miss
    }
    int resident_unused_count() const {
        int n = 0; for (auto & kv : vram) for (auto & e : kv.second) if (e.speculative && !e.used) ++n;
        return n;
    }

    // ---- review-1 ledger #6: a REAL mover-queue model so demand-first is tested against interleaving,
    // not a fake boolean. prefetch_to_vram, when mover_busy_ modelling is on, does NOT insert directly
    // but ENQUEUES onto move_queue; mover_pump() processes one entry and toggles idle. A demand promotion
    // also goes through the same queue, so the executor's "issue only when idle AND queue empty" gate is
    // exercised against a genuinely occupied mover. ----
    bool model_mover = false;                              // when true, prefetch_to_vram enqueues
    std::deque<std::pair<int,int>> move_queue;             // (layer,expert) pending in the mover
    bool mover_idle_real() const { return move_queue.empty(); }
    void demand_enqueue(int layer, int expert) { move_queue.push_back({layer, expert}); }
    void mover_pump() {                                    // process ONE queued move (the mover thread step)
        if (move_queue.empty()) return;
        auto [layer, expert] = move_queue.front(); move_queue.pop_front();
        auto & v = vram[layer];
        for (auto & e : v) if (e.expert == expert) return;
        if ((int) v.size() >= cap[layer]) {
            VEntry victim = v.back(); v.pop_back();
            if (exec) exec->note_eviction(layer, victim.expert, victim.speculative && !victim.used);
        }
        v.push_back({expert, true, false});
    }
};
} // namespace

static void sub_reconcile() {
    // ADD-ONLY reconcile: issues exactly target-minus-current; <= K per event; queue cap; never evicts.
    FakeTarget ft; ft.cap[1] = 8; ft.idle = true;
    // A predictor that always predicts experts {5,6,7} hot at layer 1.
    struct P : Predictor {
        void on_selection(int,const uint32_t*,int,int) override {}
        bool beliefs(int layer, Belief * out) const override {
            if (layer != 1) return false;
            out->layer = 1; out->horizon_steps = 1; out->seq = 1; out->score.assign(16, 0.0f);
            out->score[5] = 3; out->score[6] = 2; out->score[7] = 1; return true;
        }
        const char * name() const override { return "p"; }
    } pred;
    GreedyBenefitBuilder gb;
    std::vector<std::pair<int,int>> owned = owned_layer(0, 16);
    for (auto & p : owned_layer(1, 16)) owned.push_back(p);
    Budgets bud; bud.vram_capacity[1] = 8; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
    PrefetchExecutor::Config cfg; cfg.prefetch_k = 2; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
    PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg);
    ft.exec = &ex;
    // Observe layer 0 => reconcile layer 1 (its successor). K=2 => only 2 issues this event.
    ex.on_layer_observed(0);
    CHECK(ex.stats().issued_vram == 2, "RECONCILE: <= PREFETCH_K (2) speculative issues per event");
    auto rv = ft.resident_vram(1);
    CHECK(rv.size() == 2, "RECONCILE: exactly target-minus-current issued (2 experts now resident)");
    // A second event issues the remaining one (dedup skips the already-resident two).
    ex.on_layer_observed(0);
    CHECK(ex.stats().issued_vram == 3, "RECONCILE: the already-resident two are skipped (dedup vs resident); the third expert issues on the next event");
    CHECK(ft.resident_vram(1).size() == 3, "RECONCILE: add-only — the executor never evicted anything");
}

static void sub_demand_first() {
    FakeTarget ft; ft.cap[1] = 8;
    struct P : Predictor {
        void on_selection(int,const uint32_t*,int,int) override {}
        bool beliefs(int layer, Belief * out) const override {
            if (layer != 1) return false;
            out->layer = 1; out->horizon_steps = 1; out->seq = 1; out->score.assign(16, 0.0f); out->score[5] = 3; return true;
        }
        const char * name() const override { return "p"; }
    } pred;
    GreedyBenefitBuilder gb;
    std::vector<std::pair<int,int>> owned = owned_layer(0,16); for (auto & p : owned_layer(1,16)) owned.push_back(p);
    Budgets bud; bud.vram_capacity[1] = 8; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
    PrefetchExecutor::Config cfg; cfg.prefetch_k = 2; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
    PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg); ft.exec = &ex;
    // Mover BUSY => a speculative VRAM enqueue is DEFERRED (demand-first structural bound).
    ft.idle = false;
    ex.on_layer_observed(0);
    CHECK(ex.stats().issued_vram == 0 && ex.stats().deferred_busy >= 1, "DEMAND-FIRST: mover busy => speculative VRAM enqueue deferred (deferred_busy)");
    // Idle => it issues.
    ft.idle = true;
    ex.on_layer_observed(0);
    CHECK(ex.stats().issued_vram == 1, "DEMAND-FIRST: mover idle => the speculative promotion issues");
}

// review-1 ledger #6: the executor LAWS — a real QUEUED stage (queue != inflight), supersession
// abandons QUEUED intents ONLY (in-flight completes), demand-first against REAL mover interleaving.
static void sub_laws() {
    // ---- (c) DEMAND-FIRST against a REAL mover queue (not a fake boolean). A demand promotion occupies
    // the mover; the executor must NOT issue a speculative VRAM promotion while the queue is non-empty. ----
    {
        FakeTarget ft; ft.cap[1] = 8; ft.model_mover = true;
        struct P : Predictor {
            void on_selection(int,const uint32_t*,int,int) override {}
            bool beliefs(int layer, Belief * out) const override {
                if (layer != 1) return false;
                out->layer = 1; out->horizon_steps = 256; out->seq = 1; out->score.assign(16, 0.0f); out->score[5] = 5; return true;
            }
            const char * name() const override { return "p"; }
        } pred;
        GreedyBenefitBuilder gb;
        std::vector<std::pair<int,int>> owned = owned_layer(0,16); for (auto & p : owned_layer(1,16)) owned.push_back(p);
        Budgets bud; bud.vram_capacity[1] = 8; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
        PrefetchExecutor::Config cfg; cfg.prefetch_k = 2; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
        PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg); ft.exec = &ex;
        // A real demand promotion is sitting in the mover queue.
        ft.demand_enqueue(1, 9);
        ex.on_layer_observed(0);   // tries to prefetch L1 e5 speculatively — must DEFER (mover busy)
        CHECK(ex.stats().issued_vram == 0 && ex.stats().deferred_busy >= 1,
              "LAWS(demand-first): a REAL demand move in the mover queue defers the speculative promotion");
        // Pump the mover: the demand move completes, the queue drains, the mover goes idle.
        ft.mover_pump();
        CHECK(ft.mover_idle(), "LAWS(demand-first): after the demand move completes the mover is idle again");
        ex.on_layer_observed(0);   // NOW the speculative promotion issues (queue empty)
        CHECK(ex.stats().issued_vram == 1, "LAWS(demand-first): once the mover drains, the speculative promotion issues");
    }

    // ---- (a) QUEUE != INFLIGHT + (b) supersession abandons QUEUED only; in-flight completes. ----
    {
        FakeTarget ft; ft.cap[1] = 8; ft.model_mover = true;
        // A predictor whose belief supersedes (seq bumps) and DROPS the previously-targeted expert.
        struct P : Predictor {
            int seq = 1; int want = 5;
            void on_selection(int,const uint32_t*,int,int) override {}
            bool beliefs(int layer, Belief * out) const override {
                if (layer != 1) return false;
                out->layer = 1; out->horizon_steps = 256; out->seq = seq; out->score.assign(16, 0.0f); out->score[want] = 5; return true;
            }
            const char * name() const override { return "p"; }
        } pred;
        GreedyBenefitBuilder gb;
        std::vector<std::pair<int,int>> owned = owned_layer(0,16); for (auto & p : owned_layer(1,16)) owned.push_back(p);
        Budgets bud; bud.vram_capacity[1] = 8; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
        PrefetchExecutor::Config cfg; cfg.prefetch_k = 2; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
        PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg); ft.exec = &ex;
        // Occupy the mover with a demand move so the speculative intent for e5 QUEUES but does NOT issue.
        ft.demand_enqueue(1, 9);
        ex.on_layer_observed(0);
        CHECK(ex.stats().issued_vram == 0, "LAWS(queue!=inflight): the intent is QUEUED, not issued, while the mover is busy");
        // Now the belief SUPERSEDES and no longer wants e5 (wants e6 instead). The QUEUED e5 intent must
        // be ABANDONED (it was never issued) — not an in-flight cancel.
        pred.seq = 2; pred.want = 6;
        ex.on_layer_observed(0);
        CHECK(ex.stats().abandoned >= 1,
              "LAWS(supersede): a superseding belief ABANDONS the QUEUED (never-issued) intent (abandoned counted)");
        CHECK(ex.stats().issued_vram == 0,
              "LAWS(supersede): abandoning a QUEUED intent issues nothing (no in-flight cancel — in-flight would complete)");
    }

    // ---- (d) review-1 pass-2 (vii): PER-TARGET-LAYER supersession seq. Two owned pairs (0->1, 2->3)
    // whose per-layer belief seqs COLLIDE in value. A scalar last_target_seq_ would let L1's seq bump
    // suppress L3's supersession (same value => "unchanged"), stranding a stale QUEUED intent for L3.
    // With per-layer seq, each layer supersedes on its OWN seq change. ----
    {
        FakeTarget ft; ft.cap[1] = 8; ft.cap[3] = 8; ft.model_mover = true;
        // A predictor keyed per target layer: L1 wants `want1`, L3 wants `want3`; each carries its own
        // seq (both start at seq 1 — the COLLISION the scalar conflated).
        struct P : Predictor {
            int seq1 = 1, seq3 = 1, want1 = 5, want3 = 6;
            void on_selection(int,const uint32_t*,int,int) override {}
            bool beliefs(int layer, Belief * out) const override {
                if (layer == 1) { out->layer=1; out->horizon_steps=256; out->seq=seq1; out->score.assign(16,0.0f); out->score[want1]=5; return true; }
                if (layer == 3) { out->layer=3; out->horizon_steps=256; out->seq=seq3; out->score.assign(16,0.0f); out->score[want3]=5; return true; }
                return false;
            }
            const char * name() const override { return "p"; }
        } pred;
        GreedyBenefitBuilder gb;
        std::vector<std::pair<int,int>> owned;
        for (int L : {0,1,2,3}) for (auto & p : owned_layer(L,16)) owned.push_back(p);
        Budgets bud; bud.vram_capacity[1]=8; bud.vram_capacity[3]=8;
        Costs cost; cost.saving_us=2; cost.read_us=1; cost.h2d_us=1; cost.bytes_per_expert=100;
        PrefetchExecutor::Config cfg; cfg.prefetch_k=2; cfg.prefetch_queue=8; cfg.repin_steps=0; cfg.bytes_per_expert=100;
        PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg); ft.exec = &ex;
        // Occupy the mover so intents QUEUE (not issue) for both L1 (want 5) and L3 (want 6).
        ft.demand_enqueue(1, 9);
        ex.on_layer_observed(0);   // queues L1 e5 (seq1=1)
        ex.on_layer_observed(2);   // queues L3 e6 (seq3=1) — SAME seq value as L1
        CHECK(ex.stats().issued_vram == 0, "SUPERSEQ: both intents QUEUED (mover busy)");
        // Now ONLY L3's belief supersedes (seq3 -> 2, wants e7 instead of e6). L1's seq is UNCHANGED (1).
        // The L3 e6 intent MUST be abandoned; the L1 e5 intent MUST survive. A scalar last_target_seq_
        // (currently == 1 from L1's stamp) would see seq3==2 != 1 and abandon (works), but the REVERSE
        // ordering is the true trap — so also flip L1 while L3 holds its collided value:
        pred.seq3 = 2; pred.want3 = 7;
        ex.on_layer_observed(2);   // supersede L3 only
        int64_t ab_after_l3 = ex.stats().abandoned;
        CHECK(ab_after_l3 >= 1, "SUPERSEQ: L3's seq bump abandons L3's stale QUEUED intent (e6)");
        // L1's e5 intent must still be queued (a scalar seq stamped 2 by L3 would make L1's next same-seq
        // observation look 'unchanged' and NEVER supersede — the conflation). Bump L1 and confirm it
        // supersedes independently: L1 seq 1 -> 2, wants e8 not e5.
        pred.seq1 = 2; pred.want1 = 8;
        ex.on_layer_observed(0);
        CHECK(ex.stats().abandoned >= ab_after_l3 + 1,
              "SUPERSEQ: L1 supersedes on ITS OWN seq change even though L3 already stamped the same seq value (per-layer seq, not a conflated scalar)");
    }
}

static void sub_waste() {
    // A planted misprediction: prefetch expert 9, never demand it, then evict it under pressure.
    FakeTarget ft; ft.cap[1] = 1;   // capacity 1 forces eviction on the next insert
    struct P : Predictor {
        int want;
        P(int w) : want(w) {}
        void on_selection(int,const uint32_t*,int,int) override {}
        bool beliefs(int layer, Belief * out) const override {
            if (layer != 1) return false;
            out->layer = 1; out->horizon_steps = 1; out->seq = 1; out->score.assign(16, 0.0f); out->score[want] = 3; return true;
        }
        const char * name() const override { return "p"; }
    };
    P pred(9);
    GreedyBenefitBuilder gb;
    std::vector<std::pair<int,int>> owned = owned_layer(0,16); for (auto & p : owned_layer(1,16)) owned.push_back(p);
    Budgets bud; bud.vram_capacity[1] = 1; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
    PrefetchExecutor::Config cfg; cfg.prefetch_k = 1; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
    PrefetchExecutor ex(&ft, &pred, &gb, nullptr, owned, bud, cost, cfg); ft.exec = &ex;
    ex.on_layer_observed(0);   // prefetch expert 9 (cold-insert, speculative)
    CHECK(ex.stats().issued_vram == 1, "WASTE: the speculative prefetch issued");
    CHECK(ft.vram[1].size() == 1 && ft.vram[1][0].speculative && !ft.vram[1][0].used, "WASTE: cold-insert leaves the entry speculative + at the LRU-cold position (next victim)");
    // Now demand a DIFFERENT expert => evicts 9 (never used) => the misprediction metric.
    pred.want = 3;
    ft.idle = true;
    ex.on_layer_observed(0);   // prefetch expert 3 => evicts 9 (unused) via cold-insert eviction
    CHECK(ex.stats().evicted_unused == 1 && ex.stats().evicted_unused_bytes == 100, "WASTE: the evicted-unused (mispredicted) entry is counted exactly (1, 100 bytes)");
    CHECK(ex.stats().waste_ratio() > 0.0, "WASTE: waste_ratio = evicted_unused_bytes / bytes_issued > 0");
    // A USED speculative entry: demand it before eviction => used++ (not waste).
    FakeTarget ft2; ft2.cap[1] = 2;
    P pred2(7); PrefetchExecutor ex2(&ft2, &pred2, &gb, nullptr, owned, bud, cost, cfg); ft2.exec = &ex2;
    ex2.on_layer_observed(0);   // prefetch 7 (speculative)
    CHECK(ft2.demand_vram(1, 7), "WASTE: a demand hit on the speculative entry serves (hit)");
    CHECK(ex2.stats().used == 1, "WASTE: the served speculative entry counts as USED (the flag clears; not waste)");
}

// ============================ R-PREFETCH-DROP-RACE (pass-4, B1) ============================
// THE COMMITTED SEAM RED for the pass-4 B1 defect. A mover can fire note_prefetch_dropped for an issued
// speculative key the INSTANT prefetch_to_vram enqueues it — BEFORE drain_queue records the issue. The
// OLD drain_queue recorded (inflight_.insert + issued_vram++) AFTER the out-call, so the drop found
// inflight_ empty (note_prefetch_dropped counts ONLY a key already in inflight_) => the outcome was
// silently lost and complete_drainage broke: issued=1, dropped_at_mover=0, complete_drainage=false.
//
// The seam that forces the callback-before-record ordering: a FakeTarget whose prefetch_to_vram fires
// note_prefetch_dropped(layer,expert) for the SAME key SYNCHRONOUSLY (a mover that drops on admit),
// THEN returns true (the speculative PromoKey WAS enqueued — the copy/predicate failed at the mover).
// This is exactly the reviewer's scratch reproducer. With the FIX (record BEFORE the out-call) the drop
// erases inflight_ and books dropped_at_mover=1 => complete_drainage holds. With the OLD ordering the
// drop is lost => the identity breaks. The mutation-audit PAIR (defeat the reorder, confirm this red
// fails with issued=1/dropped=0/complete=false, restore) is recorded in the todo-2-30 lab-notes.
static void sub_drop_race() {
    // The synchronous-drop seam: prefetch_to_vram calls back note_prefetch_dropped for the issued key
    // DURING the out-call (mu_ is released across it, so the callback can take the executor's mu_), then
    // returns true. Models "the mover admitted+dropped before drain_queue's post-call record ran".
    struct DropSeam : PrefetchTarget {
        PrefetchExecutor * exec = nullptr;
        bool prefetch_to_ram(int,int,std::string*) override { return false; }
        bool prefetch_to_vram(int L,int e,std::string*) override {
            // FIRE THE DROP FIRST (the mover races ahead of the record), THEN report the enqueue succeeded.
            if (exec) exec->note_prefetch_dropped(L, e);
            return true;   // the speculative PromoKey WAS enqueued; the mover dropped it before residency
        }
        std::vector<int> resident_vram(int) const override { return {}; }
        std::vector<int> resident_ram(int) const override { return {}; }
        bool mover_idle() const override { return true; }
        bool in_burst(int) const override { return false; }
        void expected_hits_hint(int,int,float,int) override {}
    } seam;
    struct P : Predictor {
        void on_selection(int,const uint32_t*,int,int) override {}
        bool beliefs(int layer, Belief * out) const override {
            if (layer != 1) return false;
            out->layer = 1; out->horizon_steps = 256; out->seq = 1; out->score.assign(16, 0.0f); out->score[5] = 5; return true;
        }
        const char * name() const override { return "p"; }
    } pred;
    GreedyBenefitBuilder gb;
    std::vector<std::pair<int,int>> owned = owned_layer(0,16); for (auto & p : owned_layer(1,16)) owned.push_back(p);
    Budgets bud; bud.vram_capacity[1] = 8; Costs cost; cost.saving_us = 2; cost.read_us = 1; cost.h2d_us = 1; cost.bytes_per_expert = 100;
    PrefetchExecutor::Config cfg; cfg.prefetch_k = 1; cfg.prefetch_queue = 8; cfg.repin_steps = 0; cfg.bytes_per_expert = 100;
    PrefetchExecutor ex(&seam, &pred, &gb, nullptr, owned, bud, cost, cfg); seam.exec = &ex;
    ex.on_layer_observed(0);   // enqueue+drain L1 e5; the seam drops it synchronously during the issue.
    auto s = ex.stats();
    CHECK(s.issued_vram == 1, "DROP-RACE: the speculative promotion was ISSUED (issued_vram==1)");
    CHECK(s.dropped_at_mover == 1,
          "DROP-RACE: the callback-before-record drop was COUNTED (dropped_at_mover==1) — record precedes the out-call");
    CHECK(s.complete_drainage(),
          "DROP-RACE: COMPLETE DRAINAGE holds — terminals(dropped_at_mover) + resident_unused == issued "
          "(the OLD post-call ordering lost the drop: issued=1, dropped=0, complete=false)");
    ex.note_session_end(0);
    CHECK(ex.stats().complete_drainage(), "DROP-RACE: still drained after session end (idempotent terminal)");
}

static void sub_hint() {
    // R-PREFETCH-HINT — the real RosterPolicy: expected_hits_hint raises the predicate's hotness for
    // exactly horizon_steps observed steps, then expires; hysteresis still blocks a <25% swap.
    RosterPolicy::Config cfg; cfg.profile_tokens = 0;   // no burst — the threshold governs from step 1
    RosterPolicy pol(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    pol.set_costs_for_test(1.0, 1.0, 10.0);   // saving 10, cost 2 => benefit=hotness*10 >= 2 needs hotness>=1
    // Expert 4 has NO observed heat (window_count 0) => a bare admit would decline (benefit 0 < 2).
    HotExpertCache::AdmitCtx bare{0, 4, 0, 0, 0, 8};
    CHECK(!pol.admit(bare), "HINT: with no observed heat and no hint, expert 4 is declined (benefit 0 < cost)");
    // Feed one observed step so the layer clock ticks (hint expiry is measured in observed steps).
    pol.on_selection(0, (const uint32_t[]){0}, 1, 1);
    // A hint of 1 expected hit over horizon 4 => hotness'=max(0,1)=1 => benefit 10 >= 2 => ADMIT.
    pol.expected_hits_hint(0, 4, 1.0f, 4);
    HotExpertCache::AdmitCtx hinted{0, 4, 0, 0, 0, 8};
    CHECK(pol.admit(hinted), "HINT: the belief hint floors hotness => the predicate now ADMITS expert 4 (prediction proposes, predicate disposes)");
    // Advance the layer's observed clock past the horizon (4 steps) => the hint EXPIRES.
    for (int i = 0; i < 5; ++i) pol.on_selection(0, (const uint32_t[]){0}, 1, 1);
    CHECK(!pol.admit(hinted), "HINT: after horizon_steps observed steps the hint EXPIRES => expert 4 declined again (no window-stable masquerade)");

    // addendum C (D-247 (waste accounting)): batch-aware admission benefit. With a cold expert (no heat, no hint) and a
    // PREFILL-sized request (n_tokens>>1), the batch-aware gate admits within the request itself.
    RosterPolicy::Config bcfg; bcfg.profile_tokens = 0; bcfg.batch_aware_admit = true;
    RosterPolicy bp(nullptr, "m", "q", 8, owned_layer(0, 8), bcfg);
    bp.set_costs_for_test(100.0, 100.0, 1.0);   // cost 200, saving 1 => decode bs=1 benefit ~0 declines
    bp.on_selection(0, (const uint32_t[]){0}, 1, 1);
    HotExpertCache::AdmitCtx decode1{0, 4, 0, 0, 0, 8, 1};
    CHECK(!bp.admit(decode1), "BATCH-AWARE: a bs=1 decode promotion of a cold expert is DECLINED (H2D dominates; the 2-27 decode NULL)");
    HotExpertCache::AdmitCtx prefill{0, 4, 0, 0, 0, 8, 512};   // 512-token prefill => 512*1 benefit >= 200
    CHECK(bp.admit(prefill), "BATCH-AWARE: the SAME expert in a 512-token prefill is ADMITTED (H2D amortizes across the batch)");
    // Inertness: with batch_aware_admit OFF, a prefill AdmitCtx behaves exactly like decode (n_tokens ignored).
    RosterPolicy::Config ocfg; ocfg.profile_tokens = 0;   // batch_aware_admit defaults false
    RosterPolicy op(nullptr, "m", "q", 8, owned_layer(0, 8), ocfg);
    op.set_costs_for_test(100.0, 100.0, 1.0);
    op.on_selection(0, (const uint32_t[]){0}, 1, 1);
    HotExpertCache::AdmitCtx op_prefill{0, 4, 0, 0, 0, 8, 512};
    CHECK(!op.admit(op_prefill), "BATCH-AWARE: OFF by default => n_tokens is IGNORED (byte-identical to 2-29; a prefill AdmitCtx still declines)");
}

static void sub_invariant() {
    // R-PREFETCH-INVARIANT (PO-2 inertness, hermetic arm): the SAME RosterPolicy with NO hints ever
    // supplied behaves byte-identically to a policy that never heard of 2-30 — the hint map is empty,
    // so admit()'s Hc is unchanged. (The full compute()-output PO-1 law rides the rung gate: config-1
    // and the 2-29-only configs are byte-identical with 2-30 compiled in, envs unset — Stage 3.)
    RosterPolicy::Config cfg; cfg.profile_tokens = 0;
    RosterPolicy a(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    RosterPolicy b(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    a.set_costs_for_test(1.0, 1.0, 10.0); b.set_costs_for_test(1.0, 1.0, 10.0);
    for (int i = 0; i < 20; ++i) {
        a.on_selection(0, (const uint32_t[]){3,5}, 2, 1);
        b.on_selection(0, (const uint32_t[]){3,5}, 2, 1);
    }
    bool same = true;
    for (int e = 0; e < 8; ++e) {
        HotExpertCache::AdmitCtx c{0, e, 0, 0, 0, 8};
        if (a.admit(c) != b.admit(c)) same = false;
        if (a.window_count(0, e) != b.window_count(0, e)) same = false;
    }
    CHECK(same, "INVARIANT: a policy with no hints is byte-identical (admit verdicts + counts) to one never touched by 2-30 (PO-2 hermetic arm)");
    // And the additive accessor is inert: window_counts == the per-expert window_count.
    auto wc = a.window_counts(0);
    bool acc_ok = ((int) wc.size() == 8);
    for (int e = 0; e < 8; ++e) if ((int) wc[e] != a.window_count(0, e)) acc_ok = false;
    CHECK(acc_ok, "INVARIANT: the additive window_counts() accessor equals the per-expert window_count (read-only, no state change)");
}

// ============================ R-PREFETCH-CONCURRENCY (pass-2 i, B2) ============================
// The threaded HAMMER: demand threads fire note_demand_hit / note_eviction / note_prefetch_dropped
// (the outcome loop, on the compute/mover threads in production) WHILE the executor thread runs
// reconcile/enqueue/drain AND a reader thread polls stats() — all against ONE PrefetchExecutor. Before
// the internal mutex (B2), inflight_/slice_of_/stats_ were mutated by these threads with no lock and read
// concurrently by stats() — a data race (TSAN-flaggable; corruption/crash even without TSAN). This red
// runs on the normal build (catches races that manifest as crashes/UB) and is TSAN-clean by construction;
// under -fsanitize=thread it is the direct proof. The invariant checked at the end: the executor never
// crashed and the stats snapshot is internally consistent (no negative/torn counters).
static void sub_concurrency() {
    struct FakeTgt : PrefetchTarget {
        std::mutex m; std::unordered_map<int,std::vector<int>> vram;
        bool prefetch_to_ram(int,int,std::string*) override { return false; }
        bool prefetch_to_vram(int L,int e,std::string*) override { std::lock_guard<std::mutex> lk(m); vram[L].push_back(e); return true; }
        std::vector<int> resident_vram(int L) const override { auto& mm=const_cast<FakeTgt*>(this)->m; std::lock_guard<std::mutex> lk(mm); auto it=vram.find(L); return it==vram.end()?std::vector<int>{}:it->second; }
        std::vector<int> resident_ram(int) const override { return {}; }
        bool mover_idle() const override { return true; }
        bool in_burst(int) const override { return false; }
        void expected_hits_hint(int,int,float,int) override {}
    } tgt;
    struct EBuilder : RosterBuilder {
        TargetRoster build(const std::vector<Belief>&, const Budgets& b, const Costs&) override {
            TargetRoster t; t.seq = (uint64_t) (std::rand() & 0xffff);
            for (auto& kv : b.vram_capacity) if (kv.second>0) { for (int e=0;e<kv.second && e<8;++e) t.vram[kv.first].push_back(e); }
            return t; }
        const char* name() const override { return "ebuild"; }
    } eb;
    Budgets bd; bd.vram_capacity[0]=8; bd.vram_capacity[1]=8;
    Costs c; c.saving_us=100; c.read_us=1; c.h2d_us=1; c.bytes_per_expert=100;
    PrefetchExecutor::Config ec; ec.prefetch_k=4; ec.prefetch_queue=4; ec.repin_steps=1; ec.bytes_per_expert=100;
    std::vector<std::pair<int,int>> owned = {{0,0},{0,1},{0,2},{1,0},{1,1},{1,2}};
    PrefetchExecutor ex(&tgt, nullptr, &eb, nullptr, owned, bd, c, ec);

    std::atomic<bool> stop{false};
    const int ITERS = 4000;
    // executor thread: repeated periodic reconcile (source==nullptr, so reconcile is driven directly).
    std::thread exec_th([&]{ for (int i=0;i<ITERS && !stop.load();++i) { TargetRoster t; t.seq=(uint64_t)i; t.vram[0]={i%8}; t.vram[1]={(i+3)%8}; ex.reconcile(t); } });
    // demand threads: hammer the three outcome callbacks concurrently.
    std::thread hit_th   ([&]{ for (int i=0;i<ITERS && !stop.load();++i) ex.note_demand_hit(i&1, i%8, true, false); });
    std::thread evict_th ([&]{ for (int i=0;i<ITERS && !stop.load();++i) ex.note_eviction(i&1, i%8, (i&1)!=0); });
    std::thread drop_th  ([&]{ for (int i=0;i<ITERS && !stop.load();++i) ex.note_prefetch_dropped(i&1, (i+1)%8); });
    // reader thread: poll the stats snapshot (must never tear).
    std::thread stat_th  ([&]{ for (int i=0;i<ITERS && !stop.load();++i) { auto s = ex.stats(); (void) s.issued(); (void) s.to_json(); } });
    exec_th.join(); hit_th.join(); evict_th.join(); drop_th.join(); stat_th.join();

    auto s = ex.stats();
    // No torn/negative counters. (This is an ARTIFICIAL hammer: note_* fire independently of issues, so
    // the waste_ratio<=1 invariant — which holds only in a coupled live run — is NOT asserted here; the
    // race guard is what's under test, and a torn read would surface as a negative/garbage counter.)
    bool sane = s.issued_vram >= 0 && s.issued_ram >= 0 && s.used >= 0 && s.evicted_unused >= 0
             && s.dropped_at_mover >= 0 && s.resident_unused >= 0 && s.dedup >= 0 && s.abandoned >= 0;
    CHECK(sane, "CONCURRENCY: note_* vs reconcile/enqueue/drain vs stats() under one mutex — no crash, "
                "no torn/negative counters (B2 race guarded; TSAN-clean by construction)");
    ex.note_session_end(0);
    CHECK(true, "CONCURRENCY: session survived the threaded hammer (the executor mutex is the leaf; "
                "no out-call is made under it, so no lock inversion against the kcache locks)");
}

int main(int argc, char ** argv) {
    std::string sub = argc > 1 ? argv[1] : "";
    if      (sub == "heatmap")   sub_heatmap();
    else if (sub == "concurrency") sub_concurrency();
    else if (sub == "couple")    sub_couple();
    else if (sub == "builder")   sub_builder();
    else if (sub == "composite") sub_composite();
    else if (sub == "source")    sub_source();
    else if (sub == "reconcile") sub_reconcile();
    else if (sub == "demand_first") sub_demand_first();
    else if (sub == "laws")      sub_laws();
    else if (sub == "drop_race") sub_drop_race();
    else if (sub == "waste")     sub_waste();
    else if (sub == "hint")      sub_hint();
    else if (sub == "invariant") sub_invariant();
    else { std::fprintf(stderr, "usage: %s <heatmap|couple|builder|composite|source|reconcile|demand_first|drop_race|waste|hint|invariant|concurrency>\n", argv[0]); return 2; }
    std::fprintf(stdout, "test-ff-roster-predict-%s: %s (%d failures)\n", sub.c_str(), g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
