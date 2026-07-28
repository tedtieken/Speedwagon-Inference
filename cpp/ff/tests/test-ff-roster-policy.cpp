// SPDX-License-Identifier: MIT
// todo-2-29 — RosterPolicy unit tier (the placement policy under partial residency). HERMETIC: the
// pure policy logic drives with NO cache and NO CUDA (RosterPolicy(nullptr, ...) + the test seams),
// exactly the ring/threshold/hysteresis/persistence math. The cache-integration LAW (R-PLACEMENT-
// INVARIANT / PO-2) lives in test-ff-kcache (sub `policy`, where the synthetic-shard harness is).
//
//   ring        R-HEATMAP-RING   the literal 256-observed-step (per-layer) window: exact subtract/add + one-window shift
//   admit       R-ADMIT-THRESHOLD  benefit=hotness*saving >= cost=read+h2d; burst admits unconditionally
//   hysteresis  R-HYSTERESIS       25% swap margin (anti-churn) + coldest-by-heatmap victim
//   persist     R-PERSIST-ROUNDTRIP save->load counts; stale-key reject; device split; malformed fatal
//   precedence  R-PRECEDENCE       disk-heatmap vs burst: the load verdict -> burst-length mapping
//   burst       R-BURST-CONVERGE   cold burst-then-threshold converges to the warm-start ranking
//
// No staged model, no GPU — ALWAYS runs, auto-joins `ctest -L ff` (the D-203 (evidence packet) always-run precedent).

#include "roster_policy.h"
#include "roster_predict.h"
#include "roster_prefetch.h"

#include <cstdio>
#include <string>
#include <vector>

using ff::kggml::RosterPolicy;
using ff::kggml::HotExpertCache;
using ff::kggml::LruLayer;   // R-POLICY-E2E replay uses the real pure LruLayer residency machine
using ff::kggml::Lease;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static std::vector<std::pair<int,int>> owned_layer(int L, int n) {
    std::vector<std::pair<int,int>> v; for (int e = 0; e < n; ++e) v.push_back({L, e}); return v;
}
// feed one decode frame (n_tokens==1) with the given ids for layer L.
static void frame(RosterPolicy & p, int L, std::vector<uint32_t> ids) {
    p.on_selection(L, ids.data(), (int) ids.size(), 1);
}

// ================================ R-HEATMAP-RING ================================
static void sub_ring() {
    // Ruled constants (A1/A2/A3): the production Config carries them verbatim.
    RosterPolicy::Config def;
    CHECK(def.window == 256 && def.hysteresis_shift == 2 && def.profile_tokens == 512,
          "RING_CONSTANTS: WINDOW=256, HYSTERESIS_SHIFT=2 (25%), N_PROFILE=512 (=2*window) are the ruled defaults");

    // A small window (4) makes the exact subtract-expiring / add-new discipline crisp.
    RosterPolicy::Config cfg; cfg.window = 4; cfg.profile_tokens = 0;
    RosterPolicy p(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    frame(p, 0, {1});          // window {1}                -> 1:1
    frame(p, 0, {1});          // window {1,1}              -> 1:2
    frame(p, 0, {2});          // window {1,1,2}            -> 1:2 2:1
    frame(p, 0, {1});          // window {1,1,2,1} (full)   -> 1:3 2:1
    CHECK(p.window_count(0,1) == 3 && p.window_count(0,2) == 1, "RING_EXACT: last-4 window frequencies are exact (1:3, 2:1)");
    frame(p, 0, {3});          // expire frame[0]={1}: 1->2; add 3 -> window {1,2,1,3}
    CHECK(p.window_count(0,1) == 2 && p.window_count(0,2) == 1 && p.window_count(0,3) == 1,
          "RING_SLIDE: the expiring frame is subtracted, the new one added (1:2, 2:1, 3:1)");

    // Hot-set shift mid-stream: hotness follows within EXACTLY one window (256 here would be 256
    // tokens; window=4 makes it 4). Fill with A, then push B — A drains to 0 in exactly `window`.
    RosterPolicy q(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    for (int i = 0; i < 4; ++i) frame(q, 0, {5});   // A=5 fills the window: 5:4
    CHECK(q.window_count(0,5) == 4, "RING_SHIFT: expert 5 saturates the window (count==window)");
    frame(q, 0, {6}); CHECK(q.window_count(0,5) == 3 && q.window_count(0,6) == 1, "RING_SHIFT: after 1 shifted token 5:3, 6:1");
    frame(q, 0, {6}); frame(q, 0, {6}); frame(q, 0, {6});
    CHECK(q.window_count(0,5) == 0 && q.window_count(0,6) == 4,
          "RING_SHIFT: the old hot set drops to 0 within EXACTLY one window; the new one saturates");

    // cumulative tally is monotonic (never subtracted) — the persisted whole-session signal.
    CHECK(q.cumulative(0,5) == 4 && q.cumulative(0,6) == 4, "RING_CUMULATIVE: session tally is monotonic (5:4, 6:4), not the window residue");

    // prefill (n_tokens>1): token-major slicing into per-token frames; does NOT advance the decode burst.
    RosterPolicy r(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    uint32_t pf[6] = {1,2, 1,3, 1,2};   // 3 tokens, k=2
    r.on_selection(0, pf, 6, 3);
    CHECK(r.window_count(0,1) == 3 && r.window_count(0,2) == 2 && r.window_count(0,3) == 1,
          "RING_PREFILL: n_tokens>1 slices token-major into per-token frames (1:3, 2:2, 3:1)");
    CHECK(r.tokens_seen() == 0, "RING_PREFILL: prefill frames build the heatmap but do NOT advance the decode burst counter");
}

// ================================ R-ADMIT-THRESHOLD ================================
static void sub_admit() {
    RosterPolicy::Config cfg; cfg.window = 16; cfg.profile_tokens = 0;   // no burst -> threshold engaged
    RosterPolicy p(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    p.set_costs_for_test(/*read*/100, /*h2d*/100, /*saving*/50);   // cost = 200

    for (int i = 0; i < 5; ++i) frame(p, 0, {3});   // hotness(0,3) = 5 -> benefit 250 >= 200
    for (int i = 0; i < 3; ++i) frame(p, 0, {4});   // hotness(0,4) = 3 -> benefit 150 <  200

    HotExpertCache::AdmitCtx hot{0, 3, 0, 0, /*residents*/0, /*capacity*/4};
    HotExpertCache::AdmitCtx cold{0, 4, 0, 0, 0, 4};
    CHECK(p.admit(hot),  "ADMIT_THRESHOLD: benefit(5*50=250) >= cost(200) -> ADMIT");
    CHECK(!p.admit(cold), "ADMIT_THRESHOLD: benefit(3*50=150) <  cost(200) -> SKIP (clean, same numbers)");
    CHECK(p.victim_for(0) == -1, "ADMIT_THRESHOLD: a free slot (residents<capacity) -> no policy victim (-1 => LRU/empty fill)");

    // The burst admits-on-miss unconditionally (§6): a COLD expert is promoted while the burst is on.
    RosterPolicy b(nullptr, "m", "q", 8, owned_layer(0, 8),
                   [] { RosterPolicy::Config c; c.window = 16; c.profile_tokens = 100; return c; }());
    b.set_costs_for_test(100, 100, 50);
    frame(b, 0, {4});   // hotness 1, tokens_seen 1 < 100 -> in burst
    CHECK(b.in_burst(), "BURST: tokens_seen < N_PROFILE -> burst active");
    HotExpertCache::AdmitCtx during{0, 4, 0, 0, 0, 4};
    CHECK(b.admit(during), "BURST: admit-on-miss is unconditional during the profiling burst (cost calibration)");
}

// ================================ R-HYSTERESIS ================================
static void sub_hysteresis() {
    RosterPolicy::Config cfg; cfg.window = 32; cfg.profile_tokens = 0;
    RosterPolicy p(nullptr, "m", "q", 16, owned_layer(0, 16), cfg);
    p.set_costs_for_test(1, 1, 100);   // cost=2; any positive hotness clears the base threshold
    // residents A=10 (hot) and B=4 (coldest) -> Hr = 4, victim = B.
    p.set_resident_provider_for_test([](int){ return std::vector<int>{10, 11}; });
    for (int i = 0; i < 10; ++i) frame(p, 0, {10});   // resident 10: hotness 10
    for (int i = 0; i < 4;  ++i) frame(p, 0, {11});   // resident 11: hotness 4 (coldest)

    // A FULL slab (residents==capacity==2) is a swap. Challenger within 25%: 5 > 4+(4>>2=1)=5 -> false.
    for (int i = 0; i < 5; ++i) frame(p, 0, {7});     // challenger 7: hotness 5
    HotExpertCache::AdmitCtx near{0, 7, 0, 0, /*residents*/2, /*capacity*/2};
    CHECK(!p.admit(near), "HYSTERESIS: challenger within 25% of the coldest resident -> NO swap (anti-churn)");

    // Push the challenger past +25%: 6 > 5 -> swap; the victim is the COLDEST-BY-HEATMAP resident (11).
    frame(p, 0, {7});   // challenger 7 now hotness 6
    HotExpertCache::AdmitCtx over{0, 7, 0, 0, 2, 2};
    CHECK(p.admit(over), "HYSTERESIS: challenger strictly >1.25x the coldest resident -> SWAP");
    CHECK(p.victim_for(0) == 11, "HYSTERESIS: eviction = COLDEST-BY-HEATMAP (expert 11, hotness 4), not an arbitrary LRU victim");

    // Anti-churn oscillation: a run of near-tie challengers never flips to a swap (no thrash).
    bool any_swap = false;
    for (int step = 0; step < 8; ++step) {
        HotExpertCache::AdmitCtx osc{0, 8 + (step & 1), 0, 0, 2, 2};   // hotness 0 challengers
        if (p.admit(osc)) any_swap = true;
    }
    CHECK(!any_swap, "HYSTERESIS: an adjacent-step near-tie oscillation never swaps (promotion-count does not oscillate)");
}

// ============ WORKER-OBSERVED-STEPS (human ruling 2026-07-18): the burst is PER-LAYER, layer-independent ============
static void sub_burst2() {
    // A 2-owned-layer worker: on_selection fires ONCE PER LAYER per decode compute() in which that
    // layer fires an owned selection. RULED semantics: each layer's burst slides on ITS OWN observed
    // steps and exits at its own N. When BOTH layers observe every step (lockstep), their clocks
    // advance together, so both exit at the SAME step — the well-defined lockstep-when-both-observe
    // case. NOT run 2x too fast (each layer's OWN clock, not a shared per-observer-call count).
    RosterPolicy::Config cfg; cfg.window = 8; cfg.profile_tokens = 4;   // burst = 4 observed steps per layer
    std::vector<std::pair<int,int>> owned;   // 2 layers (3, 7), 6 experts each
    for (int L : {3, 7}) for (int e = 0; e < 6; ++e) owned.push_back({L, e});
    RosterPolicy p(nullptr, "m", "q", 6, owned, cfg);
    p.set_costs_for_test(1000, 1000, 1);   // cost 2000; hotness*1 never clears => post-burst = decline

    auto step = [&](std::vector<uint32_t> l3, std::vector<uint32_t> l7) {
        p.on_selection(3, l3.data(), (int) l3.size(), 1);   // both layers observe this step: each
        p.on_selection(7, l7.data(), (int) l7.size(), 1);   // per-layer clock advances by one
    };
    // step 1..3: both layers in burst (each observed 1,2,3 <= 4). Both see admit-on-miss.
    for (int t = 0; t < 3; ++t) step({1, 2}, {3, 4});
    CHECK(p.observed_steps(3) == 3 && p.observed_steps(7) == 3,
          "BURST2: lockstep-when-both-observe — each layer's OWN observed-step clock reads 3 (not 6)");
    HotExpertCache::AdmitCtx a3{3, 0, 0, 0, 0, 4}, a7{7, 0, 0, 0, 0, 4};
    CHECK(p.in_burst(3) && p.in_burst(7), "BURST2: at step 3 BOTH layers are still in their burst (per-layer)");
    CHECK(p.admit(a3) && p.admit(a7), "BURST2: at step 3 BOTH layers admit-on-miss (in burst)");
    // step 4: each observed 4 <= 4 => STILL in the burst (inclusive of the Nth observed step).
    step({1, 2}, {3, 4});
    CHECK(p.observed_steps(3) == 4 && p.observed_steps(7) == 4, "BURST2: step 4 -> each clock 4");
    CHECK(p.admit(a3) && p.admit(a7), "BURST2: step N=4 is INCLUSIVE — both layers still admit-on-miss (off-by-one fixed)");
    // step 5: each observed 5 > 4 => the threshold engages for BOTH (they were in lockstep).
    step({1, 2}, {3, 4});
    CHECK(p.observed_steps(3) == 5 && p.observed_steps(7) == 5, "BURST2: step 5 -> each clock 5");
    CHECK(!p.admit(a3) && !p.admit(a7),
          "BURST2: lockstep layers exit their bursts at the SAME step (5) — both observed every step");
}

// ============ WORKER-OBSERVED-STEPS: ALTERNATING ownership — layers exit their bursts INDEPENDENTLY ============
static void sub_burst_partial() {
    // The alternating-layer probe (pass-3): dispatch omits empty receiver parts (planner.cpp) and
    // multi-lane receivers skip unowned lanes (receiver.py), so a decode token can touch layer 7 but
    // NOT layer 3. The pass-3 review PROVED no worker-local counter recovers the GLOBAL token index
    // under this (the silent tokens are invisible; MAX undercounts). The human RULED worker-observed-
    // steps: each layer's burst progresses on ITS OWN observations — the global-token expectation no
    // longer applies. Here layer 7 observes every step; layer 3 observes NONE. Layer 7 exits its burst
    // at its own 4th observed step; layer 3, having observed nothing, stays in its (unstarted) burst.
    RosterPolicy::Config cfg; cfg.window = 8; cfg.profile_tokens = 4;   // burst = 4 observed steps per layer
    std::vector<std::pair<int,int>> owned;   // 2 layers (3, 7)
    for (int L : {3, 7}) for (int e = 0; e < 6; ++e) owned.push_back({L, e});
    RosterPolicy p(nullptr, "m", "q", 6, owned, cfg);
    p.set_costs_for_test(1000, 1000, 1);   // post-burst declines (hotness*1 < cost)

    HotExpertCache::AdmitCtx a3{3, 0, 0, 0, 0, 4}, a7{7, 0, 0, 0, 0, 4};
    // FIVE consecutive decode steps in which layer 3 is EMPTY — only layer 7 fires an owned selection.
    for (int t = 0; t < 5; ++t) p.on_selection(7, (const uint32_t[]){3, 4}, 2, 1);   // layer 3 sits out
    CHECK(p.observed_steps(7) == 5 && p.observed_steps(3) == 0,
          "BURST_PARTIAL: each layer's clock counts ITS OWN observations — layer 7 saw 5, layer 3 saw 0");
    // RULED behavior: layer 7 exited its burst at its own 4th observed step (5 > 4) => threshold now
    // gates layer 7. Layer 3 has observed nothing => it is STILL in its (unstarted) burst -> admit-on-
    // miss. Layers exit INDEPENDENTLY; the old global-token "both exit together" expectation is retired.
    CHECK(!p.admit(a7),
          "BURST_PARTIAL: layer 7 exited ITS burst at its own 4th observed step (no admit-all overrun)");
    CHECK(p.in_burst(3) && p.admit(a3),
          "BURST_PARTIAL: layer 3 observed 0 steps => still in ITS burst (admit-on-miss) — layers exit independently");

    // Full-owner exactness still holds on a lone layer: its observed steps == the decode index it has
    // reached, so N is inclusive and N+1 exits.
    RosterPolicy::Config c1; c1.window = 8; c1.profile_tokens = 4;
    RosterPolicy q(nullptr, "m", "q", 6, owned_layer(0, 6), c1);
    q.set_costs_for_test(1000, 1000, 1);
    HotExpertCache::AdmitCtx a0{0, 0, 0, 0, 0, 4};
    for (int t = 0; t < 4; ++t) q.on_selection(0, (const uint32_t[]){1}, 1, 1);
    CHECK(q.observed_steps(0) == 4 && q.admit(a0), "BURST_PARTIAL: 1-layer full-owner — observed step N=4 inclusive (exact)");
    q.on_selection(0, (const uint32_t[]){1}, 1, 1);
    CHECK(q.observed_steps(0) == 5 && !q.admit(a0), "BURST_PARTIAL: 1-layer full-owner — observed step 5 exits the burst (exact)");
}

// ============ G5 (review-1): never a degenerate admit-all + strict trailing-input parity ============
static void sub_costfloor() {
    // A degenerate cost (no cache means, no file system_info, no test override) must NOT collapse the
    // threshold into admit-all. The policy RE-MEASURES (a bounded mini-burst) then ESTIMATES.
    RosterPolicy::Config cfg; cfg.window = 16; cfg.profile_tokens = 0; cfg.mini_burst_tokens = 4;
    cfg.estimate_read_us = 800; cfg.estimate_h2d_us = 190; cfg.estimate_saving_us = 130;   // cost 990
    RosterPolicy p(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    // NO set_costs_for_test, NO cache, NO file => est_read/h2d in the ctx are 0 and current_saving()==0.
    // A COLD expert with hotness 1: a degenerate admit-all would return true forever; the fixed policy
    // first re-measures (mini-burst) then applies the estimate (benefit 1*130=130 < cost 990 => SKIP).
    frame(p, 0, {2});   // hotness(0,2) = 1, tokens_seen 1
    HotExpertCache::AdmitCtx cold{0, 2, /*est_read*/0, /*est_h2d*/0, /*residents*/0, /*capacity*/4};
    // during the armed mini-burst (tokens_seen within remeasure_until) the policy admits-on-miss
    // (bounded re-measurement, NOT admit-all). The window is token-keyed, so tokens must advance —
    // in deployment on_selection advances them per decode step; the test interleaves decode frames.
    int admits = 0;
    for (int i = 0; i < 3; ++i) { if (p.admit(cold)) ++admits; frame(p, 0, {2}); }   // still within the window
    CHECK(admits > 0, "COSTFLOOR: a degenerate cost triggers a BOUNDED mini-burst re-measure (admit-on-miss), not an immediate decline");
    // advance decode tokens PAST the re-measure window (remeasure_until = 1 + mini_burst 4 = 5).
    for (int i = 0; i < 6; ++i) frame(p, 0, {2});   // tokens_seen now well past 5; the window elapsed
    // after the window elapses the ESTIMATE floor gates. hotness(0,2) is now high (many frames) — use
    // a DIFFERENT cold expert with low hotness so the estimate floor's DECLINE is what we assert.
    HotExpertCache::AdmitCtx cold_lo{0, 4, 0, 0, 0, 4};   // expert 4 never selected -> hotness 0
    bool still_admitting = false;
    for (int i = 0; i < 12; ++i) if (p.admit(cold_lo)) still_admitting = true;
    CHECK(!still_admitting,
          "COSTFLOOR: after the re-measure window the ESTIMATE floor engages — a cold (hotness 0) expert is DECLINED, never a degenerate admit-all (measured-else-estimated)");
    // a HOT expert (hotness high enough to clear the estimate) still admits — the floor is a real gate, not a block.
    for (int i = 0; i < 10; ++i) frame(p, 0, {5});   // hotness(0,5) = 10 -> benefit 10*130=1300 >= 990
    HotExpertCache::AdmitCtx hot{0, 5, 0, 0, 0, 4};
    CHECK(p.admit(hot), "COSTFLOOR: a genuinely hot expert clears the estimate floor (benefit 1300 >= cost 990) -> ADMIT");

    // strict trailing-input parity with Python json.load: junk after the JSON root is Malformed.
    RosterPolicy q(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    std::string good = q.serialize();
    RosterPolicy r(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    std::string err;
    CHECK(r.load_from_string(good, &err) == RosterPolicy::LoadVerdict::Ok, "COSTFLOOR: the clean serialized file loads Ok");
    RosterPolicy s(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    CHECK(s.load_from_string(good + "  garbage-after-root", &err) == RosterPolicy::LoadVerdict::Malformed,
          "COSTFLOOR: trailing content after the JSON root -> Malformed (strict parse, parity with Python json.load)");
    RosterPolicy s2(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    CHECK(s2.load_from_string(good + "\n{}", &err) == RosterPolicy::LoadVerdict::Malformed,
          "COSTFLOOR: a second JSON value after the root -> Malformed (no trailing junk accepted)");
}

// ============ G7 (review-1): heatmap ties break by the RULED LRU order ============
static void sub_tiebreak() {
    RosterPolicy::Config cfg; cfg.window = 32; cfg.profile_tokens = 0;
    RosterPolicy p(nullptr, "m", "q", 16, owned_layer(0, 16), cfg);
    p.set_costs_for_test(1, 1, 100);   // cost 2; any positive hotness clears the base threshold
    // residents 8 and 9 TIE on hotness (both selected 3x). The victim must be the LRU-COLDEST, not
    // the lowest id. Inject MRU..LRU = [8, 9] => 9 is the LRU-coldest => 9 is the victim (NOT 8).
    p.set_resident_provider_for_test([](int){ return std::vector<int>{8, 9}; });
    p.set_lru_order_provider_for_test([](int){ return std::vector<int>{8, 9}; });   // MRU..LRU
    for (int i = 0; i < 3; ++i) frame(p, 0, {8});
    for (int i = 0; i < 3; ++i) frame(p, 0, {9});   // 8 and 9 both hotness 3 (a TIE)
    for (int i = 0; i < 7; ++i) frame(p, 0, {12});  // challenger 12: hotness 7 (>1.25*3 => swap)
    HotExpertCache::AdmitCtx c{0, 12, 0, 0, /*residents*/2, /*capacity*/2};
    CHECK(p.admit(c), "TIEBREAK: a hot challenger over the +25% margin swaps");
    CHECK(p.victim_for(0) == 9,
          "TIEBREAK: on a hotness TIE (8,9 both 3) the victim is the LRU-COLDEST (9, last in MRU..LRU), NOT the lowest id (8)");

    // flip the LRU order -> the victim follows recency, proving it consults layer_lru_order (not id).
    RosterPolicy q(nullptr, "m", "q", 16, owned_layer(0, 16), cfg);
    q.set_costs_for_test(1, 1, 100);
    q.set_resident_provider_for_test([](int){ return std::vector<int>{8, 9}; });
    q.set_lru_order_provider_for_test([](int){ return std::vector<int>{9, 8}; });   // MRU..LRU flipped
    for (int i = 0; i < 3; ++i) frame(q, 0, {8});
    for (int i = 0; i < 3; ++i) frame(q, 0, {9});
    for (int i = 0; i < 7; ++i) frame(q, 0, {12});
    HotExpertCache::AdmitCtx c2{0, 12, 0, 0, 2, 2};
    CHECK(q.admit(c2) && q.victim_for(0) == 8,
          "TIEBREAK: flipping MRU..LRU to [9,8] makes 8 the LRU-coldest -> victim 8 (the tie-break follows recency, not id)");
}

// ================================ R-PERSIST-ROUNDTRIP ================================
static std::string replace_all(std::string s, const std::string & a, const std::string & b) {
    size_t i = 0; while ((i = s.find(a, i)) != std::string::npos) { s.replace(i, a.size(), b); i += b.size(); } return s;
}
static void sub_persist() {
    RosterPolicy::Config cfg; cfg.window = 32; cfg.profile_tokens = 0;
    // F3 golden cross-check: the owned-fingerprint must byte-match the Python _owned_fingerprint on
    // the SAME set (test_worker_startup.py pins the same golden) — the dual-parser agreement (D-239 (heatmap persistence)).
    {
        RosterPolicy fp(nullptr, "m", "q", 8, {{0,0},{0,1},{1,0}}, cfg);
        CHECK(fp.owned_fingerprint() == "b88437289da53ba3",
              "PERSIST_FP_GOLDEN: owned_fingerprint({(0,0),(0,1),(1,0)}) == b88437289da53ba3 (F3 Python/C++ parity)");
    }
    RosterPolicy a(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    for (int i = 0; i < 7; ++i) frame(a, 0, {3});
    for (int i = 0; i < 2; ++i) frame(a, 0, {5});
    std::string json = a.serialize();

    // round-trip into a policy with the SAME key + device -> Ok, cumulative identical.
    RosterPolicy b(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    std::string err;
    CHECK(b.load_from_string(json, &err) == RosterPolicy::LoadVerdict::Ok, "PERSIST: same-key same-device load -> Ok");
    CHECK(b.cumulative(0,3) == 7 && b.cumulative(0,5) == 2, "PERSIST: cumulative counts round-trip identically (3:7, 5:2)");
    CHECK(b.warm_started() && b.warm_costs(), "PERSIST: a device-matched file warm-starts both ranking AND cost");

    // staleness: wrong owned-fingerprint / model / n_experts -> whole-file REJECT (soft miss).
    RosterPolicy c(nullptr, "modelX", "q4_k", 8, owned_layer(0, 6), cfg);   // different owned set => different fp
    CHECK(c.load_from_string(json, &err) == RosterPolicy::LoadVerdict::StaleKey, "PERSIST: owned-fingerprint mismatch -> StaleKey (whole-file reject)");
    RosterPolicy d(nullptr, "modelY", "q4_k", 8, owned_layer(0, 8), cfg);
    CHECK(d.load_from_string(json, &err) == RosterPolicy::LoadVerdict::StaleKey, "PERSIST: model_id mismatch -> StaleKey");
    CHECK(!d.warm_started(), "PERSIST: a stale file does NOT warm-start (falls to the burst)");

    // device mismatch: KEEP counts, DISCARD system_info (re-measure). Same key, different device.
    std::string cross = replace_all(json, "\"device\": \"CPU\"", "\"device\": \"cuda:0\"");
    RosterPolicy e(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    CHECK(e.load_from_string(cross, &err) == RosterPolicy::LoadVerdict::DeviceMismatch, "PERSIST: same key, different device -> DeviceMismatch");
    CHECK(e.cumulative(0,3) == 7 && e.warm_started(), "PERSIST: device mismatch KEEPS counts (hotness is model/prompt-portable)");
    CHECK(!e.warm_costs(), "PERSIST: device mismatch DISCARDS system_info costs (hardware-keyed; re-measured)");

    // malformed file the operator pointed at -> fail-fast (Malformed), distinct from a stale-key miss.
    RosterPolicy f(nullptr, "modelX", "q4_k", 8, owned_layer(0, 8), cfg);
    CHECK(f.load_from_string("{ this is not json", &err) == RosterPolicy::LoadVerdict::Malformed, "PERSIST: corrupt JSON -> Malformed (fail-fast)");
    CHECK(f.load_from_string("{\"version\":1}", &err) == RosterPolicy::LoadVerdict::Malformed, "PERSIST: missing key/system_info/counts -> Malformed");
    CHECK(f.load_from_string("{\"version\":2,\"key\":{},\"system_info\":{},\"counts\":{}}", &err) == RosterPolicy::LoadVerdict::Malformed,
          "PERSIST: wrong version -> Malformed");
}

// ================================ R-PRECEDENCE (C++ arm: disk-heatmap vs burst) ================================
static void sub_precedence() {
    // The CLI-roster > disk-heatmap > burst precedence is resolved Python-side (heatmap->prewarm).
    // The C++ arm is the disk-heatmap-vs-burst decision: the load verdict maps to the burst length.
    RosterPolicy::Config cfg; cfg.window = 16; cfg.profile_tokens = 512; cfg.mini_burst_tokens = 64;

    // absent file -> full burst governs cold start (precedence #3).
    RosterPolicy a(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    a.set_path("");   // no path
    std::string err;
    CHECK(a.load_file(&err) == RosterPolicy::LoadVerdict::Absent, "PRECEDENCE: no file -> Absent");
    CHECK(a.profile_tokens() == 512 && !a.warm_started(), "PRECEDENCE: no valid heatmap -> the FULL profiling burst governs (N=512)");

    // a valid device-matched file -> threshold immediate (burst skipped): disk heatmap wins over burst.
    RosterPolicy src(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    for (int i = 0; i < 9; ++i) frame(src, 0, {2});
    std::string json = src.serialize();
    RosterPolicy b(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    CHECK(b.load_from_string(json, &err) == RosterPolicy::LoadVerdict::Ok, "PRECEDENCE: valid disk heatmap loads (Ok)");
    // load_from_string doesn't touch profile_tokens (load_file does); assert the verdict semantics.
    CHECK(b.warm_started() && b.cumulative(0,2) == 9, "PRECEDENCE: a valid disk heatmap warm-starts the ranking (disk > burst)");
}

// ================================ R-BURST-CONVERGE ================================
static void sub_burst() {
    // Cold burst-then-threshold converges to the SAME hot ranking a warm-start-from-file would pick,
    // on a trace with clear locality (experts 2 and 5 dominate). "Converge" = the top experts agree.
    RosterPolicy::Config cfg; cfg.window = 64; cfg.profile_tokens = 128;
    auto hot_of = [](RosterPolicy & p, int L) {
        int best = -1, bh = -1;
        for (int e = 0; e < 8; ++e) { int h = p.hotness(L, e); if (h > bh) { bh = h; best = e; } }
        return best;
    };
    // ARM COLD: build the heatmap live over a locality trace.
    RosterPolicy cold(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    for (int i = 0; i < 200; ++i) { frame(cold, 0, {2, 5}); if (i % 7 == 0) frame(cold, 0, {1}); }
    int cold_hot = hot_of(cold, 0);
    CHECK(cold_hot == 2 || cold_hot == 5, "BURST_CONVERGE: cold burst-then-threshold ranks the true hot experts (2/5) on top");

    // ARM WARM: a file capturing the same distribution warm-starts a fresh policy; its ranking prior
    // must pick the same hot experts (convergence — the two init paths agree).
    std::string json = cold.serialize();
    RosterPolicy warm(nullptr, "m", "q", 8, owned_layer(0, 8), cfg);
    std::string err; warm.load_from_string(json, &err);
    int warm_hot = hot_of(warm, 0);   // ring empty -> hotness uses the warm_prior ranking
    CHECK(warm_hot == 2 || warm_hot == 5, "BURST_CONVERGE: the warm-start-from-file ranking prior picks the SAME hot experts (convergence)");
    CHECK(warm_hot == cold_hot, "BURST_CONVERGE: the burst path and the warm-start path agree on the hottest expert");
}

// ================================ R-POLICY-E2E (the release number) ================================
// Replay a REAL captured gate21 decode trace (tests/evidence/todo-2-29/traces/gate21-decode.jsonl,
// 3 prompts x 255 DECODE TOKENS x 2 layers) hermetically through the REAL LruLayer residency + the
// REAL RosterPolicy. STATIC = full-owned id-order held fixed; plain-LRU = the 2-28 default,
// UNPREWARMED + always-admit; policy = the RATIFIED 2-29 (N=512 burst + §5 cost chain + threshold +
// 25% hysteresis + coldest-by-heatmap + LRU tie-break). Emits per-(layer,capacity) cells as JSON to
// stdout; the Python evidence harness (todo_2_29_e2e.py) bootstraps a paired CI over the 12 cells
// (2 layers x 6 capacities) and writes the honest number (IMPROVEMENT/NULL/REGRESSION). R3
// (gap-fix-2): these 12 cells are NOT independent reps — they all derive from ONE captured trace
// (3 prompts, 1 seed), sharing the prompt stream across layers and the layer stream across
// capacities. The CI is a dispersion CI on THIS trace, not a population CI; e2e-result.json's
// independence_bound states this in full, and this comment matches it (the earlier "36
// genuinely-independent per-prompt reps" claim was false and is removed).
// A REAL trace is MANDATORY: synthetic ids have no routing locality, so static/policy would tie.
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
namespace {
struct Frame { std::string prompt; int layer; std::vector<uint32_t> experts; int n_tokens = 1; };
static std::string parse_prompt(const std::string & line) {
    auto pp = line.find("\"prompt\":");
    if (pp == std::string::npos) return "";
    auto q1 = line.find('"', pp + 9); if (q1 == std::string::npos) return "";
    auto q2 = line.find('"', q1 + 1); if (q2 == std::string::npos) return "";
    return line.substr(q1 + 1, q2 - q1 - 1);
}
static std::vector<Frame> load_trace(const std::string & path) {
    std::vector<Frame> out; std::ifstream f(path); std::string line;
    while (std::getline(f, line)) {
        auto lp = line.find("\"layer\":"); auto ep = line.find("\"experts\"");
        if (lp == std::string::npos || ep == std::string::npos) continue;
        auto br = line.find('[', ep);
        if (br == std::string::npos) continue;
        Frame fr; fr.prompt = parse_prompt(line); fr.layer = std::atoi(line.c_str() + lp + 8);
        auto ntp = line.find("\"n_tokens\":");
        if (ntp != std::string::npos) fr.n_tokens = std::atoi(line.c_str() + ntp + 11);
        size_t i = br + 1; while (i < line.size() && line[i] != ']') {
            if (isdigit((unsigned char) line[i])) { fr.experts.push_back((uint32_t) std::atol(line.c_str() + i)); while (i < line.size() && isdigit((unsigned char) line[i])) ++i; }
            else ++i;
        }
        if (!fr.experts.empty()) out.push_back(std::move(fr));
    }
    return out;
}
struct Cell { long hits, total, promos; };
// G1 (review-1): the baselines are now FAITHFUL to what the deployed stack runs.
//  * `ids` = the FULL owned id-order (0..nexp-1) — the real select_hot_set full-owned ascending
//    order, NOT just the trace-OBSERVED experts (the prior sim let static "see the future" by only
//    ever holding experts the trace touches, an unfaithfully favorable baseline).
//  * plain-LRU starts UNPREWARMED (the real 2-28 default when NO roster/heatmap is given — the VRAM
//    slab is empty at t0 and the miss engine fills it), not id-order-prewarmed.
//  * the policy runs the RATIFIED operating point: N_PROFILE=512 burst, and BURST-MEASURED/ESTIMATED
//    costs via the policy's own §5 chain (no injected {800/190/130} — est_read/h2d/saving are 0 in the
//    ctx so the G5 measured->re-measure->estimate fallback drives, exactly the deployed cost source).

// Arm STATIC: the full-owned id-order hot-set held STATIC (NO promotion/eviction) — placement
// oblivious to routing locality. The packet's primary baseline.
static Cell run_static(const std::vector<Frame> & frames, int L, int cap, int nexp) {
    std::unordered_set<int> res;
    for (int e = 0; e < cap && e < nexp; ++e) res.insert(e);   // full-owned id-order: {0..cap-1}
    Cell c{0, 0, 0};
    for (const auto & fr : frames) { if (fr.layer != L) continue; for (uint32_t e : fr.experts) { ++c.total; if (res.count((int) e)) ++c.hits; } }
    return c;   // promos = 0 (static)
}
// Arm A: plain LRU — the real 2-28 default: UNPREWARMED (empty slab at t0), always-admit, LRU-evict.
static Cell run_lru(const std::vector<Frame> & frames, int L, int cap) {
    LruLayer lc(L, cap, 288, (int64_t) cap * 288);
    Cell c{0, 0, 0};
    for (const auto & fr : frames) {
        if (fr.layer != L) continue;
        std::unordered_set<int> miss_seen; std::vector<int> misses;
        for (uint32_t e : fr.experts) {
            ++c.total; Lease ls;
            if (lc.lookup((int) e, &ls)) { ++c.hits; lc.release(ls); }
            else if (miss_seen.insert((int) e).second) misses.push_back((int) e);
        }
        for (int e : misses) if (lc.try_enqueue(e) == LruLayer::Enq::Queued) { auto ad = lc.admit(e); if (ad.kind == LruLayer::Admit::Reserved) { lc.publish(ad.slot, ad.generation, e, true); ++c.promos; } }
    }
    return c;
}
// Arm B: the 2-29 policy (burst + threshold + hysteresis + coldest-by-heatmap, LRU tie-break),
// RATIFIED config — N_PROFILE=512, the §5 cost chain (no injected costs), UNPREWARMED like plain-LRU.
static Cell run_policy(const std::vector<Frame> & frames, int L, int cap, int nexp) {
    RosterPolicy::Config cfg; cfg.window = 256; cfg.profile_tokens = 512;   // RATIFIED N_PROFILE (2*window)
    std::vector<std::pair<int,int>> owned; for (int e = 0; e < nexp; ++e) owned.push_back({L, e});
    RosterPolicy pol(nullptr, "gate21", "q4_k_m", nexp, owned, cfg);
    // NO set_costs_for_test: the ctx carries est_read/h2d=0 (no live cache means, no file), so the
    // policy's G5 chain (measured -> mini-burst re-measure -> structural ESTIMATE) supplies the cost —
    // the honest deployed source, disclosed per D-204 (honest wording) (sim isolates placement, not wall-time).
    LruLayer lc(L, cap, 288, (int64_t) cap * 288);
    pol.set_resident_provider_for_test([&lc](int){ return lc.resident_experts(); });
    pol.set_lru_order_provider_for_test([&lc](int){ return lc.lru_order(); });   // G7 tie-break source
    Cell c{0, 0, 0};
    for (const auto & fr : frames) {
        if (fr.layer != L) continue;
        pol.on_selection(L, fr.experts.data(), (int) fr.experts.size(), 1);
        std::unordered_set<int> miss_seen; std::vector<int> misses;
        for (uint32_t e : fr.experts) {
            ++c.total; Lease ls;
            if (lc.lookup((int) e, &ls)) { ++c.hits; lc.release(ls); }
            else if (miss_seen.insert((int) e).second) misses.push_back((int) e);
        }
        for (int e : misses) {
            HotExpertCache::AdmitCtx ctx{L, e, 0, 0, lc.stats().residents, cap};   // est costs 0 => §5 chain
            if (!pol.admit(ctx)) continue;   // threshold/hysteresis declined => clean skip (CPU/NVMe-served)
            if (lc.try_enqueue(e) == LruLayer::Enq::Queued) { auto ad = lc.admit(e, pol.victim_for(L)); if (ad.kind == LruLayer::Admit::Reserved) { lc.publish(ad.slot, ad.generation, e, true); ++c.promos; } }
        }
    }
    return c;
}
} // namespace
static int g_skip = 0;
static void sub_e2e(const std::string & trace_path) {
    std::vector<Frame> all = load_trace(trace_path);
    // The committed gate21 fixture is 3 prompts x 255 DECODE TOKENS x 2 layers = 1530 frames. G2
    // (review-1): the honest shape is 3x255, NOT 3x256 — the 256th SAMPLED token never feeds forward
    // (the same rung-arithmetic off-by-one lesson), so the last routing observation per prompt is
    // token 255. Assert the TRUE shape (exactly 1530), not a loose ">=1500".
    if ((int) all.size() < 1530) {
        std::fprintf(stdout, "DECLARED-SKIP: real gate21 trace fixture absent/short (%s) — commit it or run the capture harness\n", trace_path.c_str());
        g_skip = 1;
        return;
    }
    CHECK((int) all.size() == 1530, "E2E: the real gate21 decode trace loaded with the TRUE shape (3 prompts x 255 decode tokens x 2 layers = 1530 frames)");

    // G1/G2 (review-1) — the faithful DEPLOYED session model. A worker's heatmap + profiling burst is
    // session=worker-LIFETIME scoped (saved at session end); the burst happens ONCE over the first
    // N_PROFILE=512 observed steps (per layer), spanning multiple requests, then the cost-aware threshold governs
    // the tail. So the trace's 3 prompts are concatenated into ONE continuous session (765 decode
    // tokens per layer): the burst covers tokens 1..512 (admit-on-miss), the threshold engages on
    // 513..765. Resetting the burst per prompt (255<512) would leave the threshold NEVER engaged —
    // an artifact, not the deployed policy. Cells are (layer x capacity) = 12.
    //
    // INDEPENDENCE BOUND (G2, stated honestly): these 12 cells derive from ONE captured trace (3
    // prompts, 1 seed). They are NOT 12 independent draws — layers share the prompt stream, capacities
    // share the layer stream. The Python harness bootstraps the paired per-cell deltas (a CI on THIS
    // trace's cell dispersion) and the framing labels it a single-trace bound; more prompts/seeds
    // through the capture path is the recorded path to genuine independence (OQ, capture is GPU-gated).
    std::unordered_map<int, std::unordered_set<int>> layer_ids;
    for (const auto & fr : all) for (uint32_t e : fr.experts) layer_ids[fr.layer].insert((int) e);
    int nexp = 0; for (auto & kv : layer_ids) for (int e : kv.second) nexp = std::max(nexp, e + 1);
    std::vector<int> layers; for (auto & kv : layer_ids) layers.push_back(kv.first);
    std::sort(layers.begin(), layers.end());
    CHECK(layer_ids[layers[0]].size() > 40, "E2E: the trace carries REAL routing locality (a long expert tail, not synthetic uniform)");

    const int caps[] = {8, 16, 24, 32, 48, 64};
    long tot_promo_lru = 0, tot_promo_b = 0; double sum_delta_static = 0, sum_delta_lru = 0;
    int cells = 0; bool promo_ok = true;
    std::fprintf(stdout, "E2E_CELLS_BEGIN\n");
    for (int L : layers) {
        for (int cap : caps) {
            Cell s = run_static(all, L, cap, nexp);   // PRIMARY baseline: full-owned id-order STATIC
            Cell a = run_lru(all, L, cap);            // secondary baseline: plain LRU (unprewarmed, 2-28 default)
            Cell b = run_policy(all, L, cap, nexp);   // the RATIFIED 2-29 policy (burst 512 then threshold)
            double hs = s.total ? (double) s.hits / s.total : 0;
            double ha = a.total ? (double) a.hits / a.total : 0, hb = b.total ? (double) b.hits / b.total : 0;
            std::fprintf(stdout, "{\"layer\":%d,\"capacity\":%d,\"total\":%ld,"
                         "\"hitrate_static\":%.6f,\"hitrate_lru\":%.6f,\"hitrate_policy\":%.6f,"
                         "\"promos_lru\":%ld,\"promos_policy\":%ld}\n",
                         L, cap, b.total, hs, ha, hb, a.promos, b.promos);
            if (b.promos > a.promos) promo_ok = false;
            tot_promo_lru += a.promos; tot_promo_b += b.promos;
            sum_delta_static += (hb - hs); sum_delta_lru += (hb - ha); ++cells;
        }
    }
    std::fprintf(stdout, "E2E_CELLS_END\n");
    // G1: the release number is WHATEVER the honest config yields — the C++ sub asserts only the
    // STRUCTURAL invariant (the threshold never promotes MORE than plain LRU) and the cell count. The
    // improvement verdict is the Python bootstrap CI's job (test_todo_2_29_e2e.py), reported honestly
    // per D-204 (honest wording) whether it is IMPROVEMENT, NULL, or REGRESSION — never hard-asserted here.
    CHECK(promo_ok, "R-POLICY-E2E: the policy NEVER promotes MORE than plain LRU (the threshold gates => fewer transfers)");
    CHECK(cells >= 12, "R-POLICY-E2E: n>=12 cells (2 layers x 6 capacities, one concatenated session) for the bootstrap-CI stats (2-3b pattern; single-trace independence bound stated in the framing)");
    std::fprintf(stdout, "  [E2E cells=%d  mean hit-rate delta vs STATIC (primary) = %+.4f  vs plain-LRU (secondary) = %+.4f]\n",
                 cells, sum_delta_static / cells, sum_delta_lru / cells);
    std::fprintf(stdout, "  [E2E total promos: plain-LRU=%ld  policy=%ld  (%.1f%% fewer transfers)]\n",
                 tot_promo_lru, tot_promo_b, tot_promo_lru ? 100.0 * (tot_promo_lru - tot_promo_b) / tot_promo_lru : 0.0);
}

// ================================ R-PREFETCH-E2E (the 2-30 measurement) ================================
// Replay a >=4-consecutive-owned-layer REAL routing trace hermetically through the real RosterPolicy
// (the 2-29 admission gate) + real LruLayer residency + (arms B/C) the real PrefetchExecutor. Arms:
//   A = 2-29 as-is (reactive admission, NO prefetch — the baseline)
//   B = A + HeatmapPredictor prefetch (horizon 256)
//   C = A + ChainPredictor prefetch (the online cross-layer correlation, horizon 1 — the upside arm)
// Metrics per (layer,capacity) cell: VRAM hit-rate; transfers (promotions + speculative issues);
// WASTE (issued / evicted_unused count+bytes / waste_ratio) — waste at the SAME headline rank as
// hit-rate (the honest-measurement obligation). The Python harness bootstraps the paired CI.
namespace ff30 {
using namespace ff::kggml;
// A cache-like PrefetchTarget sharing ONE LruLayer per owned layer with the demand path. Cold-insert
// speculative VRAM (mispredict = next victim); the 2-29 predicate is the sole VRAM gate (via the hint).
struct Sim : PrefetchTarget {
    std::unordered_map<int, LruLayer*> lc;      // borrowed per-layer residency
    std::unordered_map<int, int> cap;
    RosterPolicy * pol = nullptr;               // the sole VRAM gate (via expected_hits_hint + admit)
    std::unordered_map<long long, bool> spec;   // (layer,expert) currently-resident speculative flag
    std::unordered_map<long long, bool> used;   // a speculative resident that served a demand hit
    PrefetchStats * st = nullptr;
    bool idle_ = true;
    std::vector<int> resident_vram(int layer) const override { auto it=lc.find(layer); return it==lc.end()?std::vector<int>{}:it->second->resident_experts(); }
    std::vector<int> resident_ram(int) const override { return {}; }   // RAM tier not modelled in this VRAM-hit sim
    bool mover_idle() const override { return idle_; }
    bool in_burst(int layer) const override { return pol ? pol->in_burst(layer) : false; }
    void expected_hits_hint(int layer, int expert, float hits, int horizon) override { if (pol) pol->expected_hits_hint(layer, expert, hits, horizon); }
    bool prefetch_to_ram(int, int, std::string*) override { return false; }
    bool prefetch_to_vram(int layer, int expert, std::string*) override {
        auto it = lc.find(layer); if (it == lc.end()) return false;
        LruLayer & L = *it->second;
        // the 2-29 predicate is the gate (est costs 0 => §5 chain; the hint was just set).
        HotExpertCache::AdmitCtx ctx{layer, expert, 0, 0, L.stats().residents, cap[layer]};
        if (!pol->admit(ctx)) return false;
        if (L.try_enqueue(expert) != LruLayer::Enq::Queued) return false;
        auto ad = L.admit(expert, pol->victim_for(layer));
        if (ad.kind != LruLayer::Admit::Reserved) { L.cancel_pending(expert); return false; }
        // A victim eviction: if it was speculative-unused, count the misprediction.
        L.publish(ad.slot, ad.generation, expert, true);
        spec[(long long)layer*1000000+expert] = true;   // cold-insert speculative
        used[(long long)layer*1000000+expert] = false;
        return true;
    }
};
} // namespace ff30

static void sub_e2e30(const std::string & trace_path) {
    using namespace ff::kggml;
    std::vector<Frame> all = load_trace(trace_path);
    if ((int) all.size() < 200) {
        std::fprintf(stdout, "DECLARED-SKIP: >=4-layer trace fixture absent/short (%s)\n", trace_path.c_str());
        g_skip = 1; return;
    }
    std::unordered_map<int, std::unordered_set<int>> layer_ids;
    for (const auto & fr : all) for (uint32_t e : fr.experts) layer_ids[fr.layer].insert((int) e);
    int nexp = 0; for (auto & kv : layer_ids) for (int e : kv.second) nexp = std::max(nexp, e + 1);
    std::vector<int> layers; for (auto & kv : layer_ids) layers.push_back(kv.first);
    std::sort(layers.begin(), layers.end());
    CHECK((int) layers.size() >= 4, "E2E30: the trace carries >=4 owned layers (arm C needs >=3 consecutive-layer pairs)");

    std::vector<std::pair<int,int>> owned;
    for (int L : layers) for (int e = 0; e < nexp; ++e) owned.push_back({L, e});
    Budgets bud; Costs cost; cost.saving_us = 130; cost.read_us = 800; cost.h2d_us = 190; cost.bytes_per_expert = 288;
    // arm runner: mode 0=A(no prefetch), 1=B(heatmap), 2=C(chain). Returns per-layer (hits,total,transfers,evicted_unused).
    struct Res { long hits=0, total=0, transfers=0, issued=0, evicted_unused=0, resident_unused=0; };
    // review-1 pass-2 (vi): ARM D (batch-aware admission, addendum C) is DROPPED from the reported
    // measurement — it was CONFOUNDED: arm D replayed the fixture's real n_tokens through BOTH the
    // admission ctx AND the demand-serve loop, while arms A/B/C force n_tokens=1, so arm D differed from
    // the baseline in the whole replay shape, not just the admission term. A clean prefill A/B that
    // isolates the admission term is a WALL-TIME measurement (per-compute rows served, not decode
    // hit-rate) — the recorded-future OQ-5. The mechanism (batch-aware admission) is unit-tested in
    // R-PREFETCH-HINT (test-ff-roster-predict `hint`); the sim reports only the honest decode arms A/B/C.
    // mode 0=A(no prefetch), 1=B(heatmap), 2=C(chain, honest economics).
    auto run_arm = [&](int mode, int cap)->std::unordered_map<int,Res> {
        RosterPolicy::Config pcfg; pcfg.window = 256; pcfg.profile_tokens = 512;
        RosterPolicy pol(nullptr, "m3", "q4_k_m", nexp, owned, pcfg);
        std::unordered_map<int, LruLayer> lcs;
        for (int L : layers) lcs.try_emplace(L, L, cap, (int64_t) 288, (int64_t) cap * 288);
        pol.set_resident_provider_for_test([&](int L){ auto it=lcs.find(L); return it==lcs.end()?std::vector<int>{}:it->second.resident_experts(); });
        pol.set_lru_order_provider_for_test([&](int L){ auto it=lcs.find(L); return it==lcs.end()?std::vector<int>{}:it->second.lru_order(); });
        // predictor + executor (arms B/C/D)
        std::unique_ptr<Predictor> pred;
        if (mode == 1) pred.reset(new HeatmapPredictor(&pol));
        else if (mode == 2) { ChainPredictor::Config cc; cc.min_pair_obs = 16; cc.chain_threshold = 0.9f; cc.chain_only = false; pred.reset(new ChainPredictor(nexp, owned, cc)); }
        GreedyBenefitBuilder gb;
        Budgets b2; for (int L : layers) b2.vram_capacity[L] = cap; b2.ram_budget_bytes = 0;
        PrefetchExecutor::Config ecfg; ecfg.prefetch_k = 2; ecfg.prefetch_queue = 8; ecfg.repin_steps = 64; ecfg.bytes_per_expert = 288;
        ff30::Sim sim; sim.pol = &pol; for (int L : layers) { sim.lc[L] = &lcs[L]; sim.cap[L] = cap; }
        std::unique_ptr<PrefetchExecutor> ex;
        if (mode != 0) ex.reset(new PrefetchExecutor(&sim, pred.get(), &gb, nullptr, owned, b2, cost, ecfg));

        std::unordered_map<int,Res> res;
        for (const auto & fr : all) {
            int L = fr.layer;
            // (vi): all reported arms replay DECODE-shaped (n_tokens=1) — the honest, confound-free
            // comparison. The dropped arm D (batch-aware prefill) is OQ-5 (a wall-time A/B).
            int nt = 1;
            // predictor observes (both policy + predictor); policy first.
            pol.on_selection(L, fr.experts.data(), (int) fr.experts.size(), nt);
            if (pred) pred->on_selection(L, fr.experts.data(), (int) fr.experts.size(), nt);
            // executor event (before the demand serve — the head-side gap: prefetch L's successor).
            // Only decode observations drive the executor cadence (prefill never ticks horizons).
            if (ex && nt <= 1) ex->on_layer_observed(L);
            LruLayer & lc = lcs[L];
            Res & r = res[L];
            std::unordered_set<int> miss_seen; std::vector<int> misses;
            for (uint32_t e : fr.experts) {
                ++r.total; Lease ls;
                if (lc.lookup((int) e, &ls)) {
                    ++r.hits;
                    long long key = (long long) L * 1000000 + e;
                    if (ex && sim.spec.count(key) && sim.spec[key] && !sim.used[key]) { sim.used[key] = true; ex->note_demand_hit(L, e, true, false); }
                    lc.release(ls);
                } else if (miss_seen.insert((int) e).second) misses.push_back((int) e);
            }
            // demand admission (the 2-29 reactive path — arm A's only transfer source; also B/C/D).
            // Arm D carries the request's n_tokens so batch-aware admission can amortize the H2D across
            // the prefill batch (addendum C).
            for (int e : misses) {
                HotExpertCache::AdmitCtx ctx{L, e, 0, 0, lc.stats().residents, cap, nt};
                if (!pol.admit(ctx)) continue;
                if (lc.try_enqueue(e) == LruLayer::Enq::Queued) {
                    auto ad = lc.admit(e, pol.victim_for(L));
                    if (ad.kind == LruLayer::Admit::Reserved) { lc.publish(ad.slot, ad.generation, e, true); ++r.transfers; }
                }
            }
            // HONEST WASTE: a demand admission (or a later prefetch) can evict a still-speculative,
            // never-hit entry via LRU pressure — count it as evicted_unused (the sim's prefetch_to_vram
            // only catches the eviction it does itself; DEMAND evictions of speculative-cold entries are
            // caught here). Reconcile the tracked speculative set against live residency for THIS layer.
            if (ex) {
                std::vector<int> live = lc.resident_experts();
                std::unordered_set<int> liveset(live.begin(), live.end());
                for (auto it = sim.spec.begin(); it != sim.spec.end(); ) {
                    int sl = (int)(it->first / 1000000), se = (int)(it->first % 1000000);
                    if (sl == L && it->second && !liveset.count(se)) {
                        if (!sim.used[it->first]) ex->note_eviction(sl, se, /*speculative_unused=*/true);
                        it = sim.spec.erase(it);
                    } else ++it;
                }
            }
        }
        // SESSION END (review-1 ledger #4): a speculative entry still resident and NEVER hit at the end
        // of the run is a distinct waste CHANNEL (resident-unused), reported separately — never blended
        // into evicted_unused/waste_ratio. Count them across all owned layers and hand the tally to the
        // executor via note_session_end (the packet's obligation; the prior sim never called it).
        if (ex) {
            int resident_unused = 0;
            for (auto & kv : sim.spec) {
                if (!kv.second) continue;
                if (!sim.used[kv.first]) resident_unused++;
            }
            ex->note_session_end(resident_unused);
        }
        // Fold the executor's aggregate accounting into the first owned layer's cell (the Python harness
        // sums per-cell). TRANSFERS (ledger #4) = demand promotions + speculative issues: the speculative
        // issues are REAL I/O and the headline transfers must include them (the packet's definition), so
        // we add issued_vram into transfers here rather than hiding it in a note.
        if (ex) {
            const PrefetchStats ps = ex->stats();   // pass-2 (i) B2: stats() now returns a SNAPSHOT (by value)
            res[layers[0]].issued += ps.issued_vram;
            res[layers[0]].evicted_unused += ps.evicted_unused;
            res[layers[0]].resident_unused += ps.resident_unused;
            res[layers[0]].transfers += ps.issued_vram;   // promotions + speculative issues (honest)
        }
        return res;
    };

    const int caps[] = {8, 16, 24};
    std::fprintf(stdout, "E2E30_CELLS_BEGIN\n");
    int cells = 0;
    double sum_dB = 0, sum_dC = 0;
    long tot_issued_B = 0, tot_issued_C = 0, tot_evun_B = 0, tot_evun_C = 0;
    for (int cap : caps) {
        auto A = run_arm(0, cap), B = run_arm(1, cap), C = run_arm(2, cap);
        for (int L : layers) {
            double ha = A[L].total ? (double)A[L].hits/A[L].total : 0;
            double hb = B[L].total ? (double)B[L].hits/B[L].total : 0;
            double hc = C[L].total ? (double)C[L].hits/C[L].total : 0;
            long issuedB = B[L].issued, issuedC = C[L].issued, evunB = B[L].evicted_unused, evunC = C[L].evicted_unused;
            long runB = B[L].resident_unused, runC = C[L].resident_unused;
            std::fprintf(stdout, "{\"layer\":%d,\"capacity\":%d,\"total\":%ld,"
                         "\"hitrate_A\":%.6f,\"hitrate_B\":%.6f,\"hitrate_C\":%.6f,"
                         "\"transfers_A\":%ld,\"transfers_B\":%ld,\"transfers_C\":%ld,"
                         "\"issued_B\":%ld,\"issued_C\":%ld,"
                         "\"evicted_unused_B\":%ld,\"evicted_unused_C\":%ld,"
                         "\"resident_unused_B\":%ld,\"resident_unused_C\":%ld}\n",
                         L, cap, A[L].total, ha, hb, hc,
                         A[L].transfers, B[L].transfers, C[L].transfers,
                         issuedB, issuedC, evunB, evunC,
                         runB, runC);
            sum_dB += (hb - ha); sum_dC += (hc - ha); ++cells;
            tot_issued_B += issuedB; tot_issued_C += issuedC; tot_evun_B += evunB; tot_evun_C += evunC;
        }
    }
    std::fprintf(stdout, "E2E30_CELLS_END\n");
    CHECK(cells >= 12, "R-PREFETCH-E2E: n>=12 cells (>=4 layers x 3 capacities) for the bootstrap-CI stats");
    double wrB = tot_issued_B ? (double)tot_evun_B*288.0/((double)tot_issued_B*288.0) : 0.0;
    double wrC = tot_issued_C ? (double)tot_evun_C*288.0/((double)tot_issued_C*288.0) : 0.0;
    std::fprintf(stdout, "  [E2E30 cells=%d  mean hit-rate delta B(heatmap)=%+.4f  C(chain)=%+.4f]\n", cells, sum_dB/cells, sum_dC/cells);
    std::fprintf(stdout, "  [E2E30 WASTE: B issued=%ld evicted_unused=%ld waste_ratio=%.4f | C issued=%ld evicted_unused=%ld waste_ratio=%.4f]\n",
                 tot_issued_B, tot_evun_B, wrB, tot_issued_C, tot_evun_C, wrC);
}

int main(int argc, char ** argv) {
    std::string sub = argc > 1 ? argv[1] : "";
    if (sub == "e2e") { sub_e2e(argc > 2 ? argv[2] : "tests/evidence/todo-2-29/traces/gate21-decode.jsonl");
        if (g_skip && g_fail == 0) { std::fprintf(stdout, "test-ff-roster-policy-e2e: SKIP\n"); return 77; }
        std::fprintf(stdout, "test-ff-roster-policy-e2e: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
        return g_fail == 0 ? 0 : 1; }
    if (sub == "e2e30") { sub_e2e30(argc > 2 ? argv[2] : "tests/evidence/todo-2-30/traces/gate21-4layer-decode.jsonl");
        if (g_skip && g_fail == 0) { std::fprintf(stdout, "test-ff-roster-policy-e2e30: SKIP\n"); return 77; }
        std::fprintf(stdout, "test-ff-roster-policy-e2e30: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
        return g_fail == 0 ? 0 : 1; }
    if      (sub == "ring")       sub_ring();
    else if (sub == "admit")      sub_admit();
    else if (sub == "hysteresis") sub_hysteresis();
    else if (sub == "burst2")     sub_burst2();      // G3: 2-layer burst, layer-consistent + inclusive
    else if (sub == "burst_partial") sub_burst_partial();  // R1: partial ownership, ref-layer-empty tokens still advance
    else if (sub == "costfloor")  sub_costfloor();   // G5: never-admit-all + trailing-input parity
    else if (sub == "tiebreak")   sub_tiebreak();    // G7: LRU tie-break
    else if (sub == "persist")    sub_persist();
    else if (sub == "precedence") sub_precedence();
    else if (sub == "burst")      sub_burst();
    else { std::fprintf(stderr, "usage: %s <ring|admit|hysteresis|burst2|burst_partial|costfloor|tiebreak|persist|precedence|burst>\n", argv[0]); return 2; }
    std::fprintf(stdout, "test-ff-roster-policy-%s: %s (%d failures)\n", sub.c_str(), g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
