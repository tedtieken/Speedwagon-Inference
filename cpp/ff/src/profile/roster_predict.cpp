// SPDX-License-Identifier: MIT
// ff::kggml — todo-2-30: the PREDICTION + ROSTER-BUILDING implementation (roster_predict.h).
//
// The cross-layer correlation algorithm is a reimplementation of colibri's COUPLE method
// (JustVugg/colibri, Apache-2.0) — routing-statistics-driven, no logits. See roster_predict.h and
// D-246 (prediction architecture) for the router-lookahead feasibility verdict and the addendum-A chain framing.
#include "roster_predict.h"
#include "ff/kcache.h"   // parse_roster_json

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace ff {
namespace kggml {

// ============================ HeatmapPredictor ============================

bool HeatmapPredictor::beliefs(int layer, Belief * out) const {
    if (!policy_ || !out) return false;
    std::vector<uint16_t> counts = policy_->window_counts(layer);   // one mu_ hold; all-zero if cold/unowned
    bool any = false;
    for (uint16_t c : counts) if (c) { any = true; break; }
    if (!any) return false;   // no belief yet (cold start / unowned layer) — caller falls through
    out->layer = layer;
    out->score.assign(counts.size(), 0.0f);
    for (size_t e = 0; e < counts.size(); ++e) out->score[e] = (float) counts[e];   // hits per 256-window
    out->horizon_steps = 256;   // the A1 window
    out->seq = (uint64_t) policy_->observed_steps(layer);   // bumps per observed step of this layer
    return true;
}

// ============================ ChainPredictor ============================

ChainPredictor::ChainPredictor(int n_experts_total, std::vector<std::pair<int,int>> owned, const Config & cfg)
    : n_(n_experts_total), cfg_(cfg) {
    // Determine the OWNED consecutive-layer pairs (L, L+1 both owned) — the ones we correlate.
    std::vector<int> layers;
    for (const auto & p : owned) layers.push_back(p.first);
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    std::unordered_map<int,bool> owned_layer;
    for (int L : layers) owned_layer[L] = true;
    for (int L : layers) {
        if (owned_layer.count(L + 1)) {
            next_owned_[L] = L + 1;
            Pair pr;
            pr.Lp = L + 1;
            pr.cp.assign((size_t) n_ * n_, 0);
            pr.row_obs.assign((size_t) n_, 0);
            pairs_.emplace(L, std::move(pr));
        } else {
            next_owned_[L] = -1;
        }
    }
}

void ChainPredictor::on_selection(int layer, const uint32_t * expert_id, int n_assignments, int n_tokens) {
    // PREFILL (n_tokens>1) builds the table but does NOT advance horizons/seq (observed-steps ruling).
    // We fold each prefill token's frame into the pairing machinery the same way, but never bump seq_.
    auto fold_frame = [&](const uint32_t * ids, int len, bool decode) {
        // 1) Does THIS layer close a pending pair as the SUCCESSOR of some source layer L (== layer-1)?
        int srcL = layer - 1;
        auto pit = pending_.find(srcL);
        auto prit = pairs_.find(srcL);
        if (pit != pending_.end() && pit->second.armed && prit != pairs_.end() && prit->second.Lp == layer) {
            Pair & pr = prit->second;
            for (int se : pit->second.ids) {
                if (se < 0 || se >= n_) continue;
                pr.row_obs[se] += 1;
                uint32_t * row = pr.cp.data() + (size_t) se * n_;
                for (int t = 0; t < len; ++t) {
                    int de = (int) ids[t];
                    if (de >= 0 && de < n_) row[de] += 1;
                }
            }
            pit->second.armed = false;
            pit->second.ids.clear();
            if (decode) layer_seq_[layer] += 1;   // this successor layer's belief changed
        }
        // 2) If THIS layer is itself a source of an owned pair, (re)arm its pending frame. The pairing
        //    rule: a still-armed pending frame here means the successor was NOT observed before the
        //    source fired again (dispatch omitted the empty successor part) — drop + count it.
        auto srcit = next_owned_.find(layer);
        if (srcit != next_owned_.end() && srcit->second > 0) {
            Pending & pend = pending_[layer];
            if (pend.armed) unpaired_ += 1;   // superseded before its successor arrived
            pend.ids.assign(ids, ids + len);
            pend.armed = true;
        }
    };

    if (n_tokens <= 1) {
        fold_frame(expert_id, n_assignments, /*decode=*/true);
        seq_ += 1;   // decode observation advances the global supersession clock
    } else {
        int k = n_assignments / n_tokens;
        if (k > 0 && k * n_tokens == n_assignments) {
            for (int t = 0; t < n_tokens; ++t) fold_frame(expert_id + (size_t) t * k, k, /*decode=*/false);
        } else {
            fold_frame(expert_id, n_assignments, /*decode=*/false);
        }
    }
}

int64_t ChainPredictor::pair_obs(int src_layer, int src_expert) const {
    auto it = pairs_.find(src_layer);
    if (it == pairs_.end() || src_expert < 0 || src_expert >= n_) return 0;
    return (int64_t) it->second.row_obs[src_expert];
}

float ChainPredictor::conditional(int src_layer, int src_expert, int dst_expert) const {
    auto it = pairs_.find(src_layer);
    if (it == pairs_.end() || src_expert < 0 || src_expert >= n_ || dst_expert < 0 || dst_expert >= n_)
        return 0.0f;
    const Pair & pr = it->second;
    uint32_t ro = pr.row_obs[src_expert];
    if ((int) ro < cfg_.min_pair_obs) return 0.0f;   // cold-start: honest zero
    uint32_t c = pr.cp[(size_t) src_expert * n_ + dst_expert];
    return (float) c / (float) ro;
}

bool ChainPredictor::beliefs(int layer, Belief * out) const {
    // A belief ABOUT `layer` (the successor L') is formed from the LAST observed source frame at L-1.
    if (!out) return false;
    int srcL = layer - 1;
    auto prit = pairs_.find(srcL);
    if (prit == pairs_.end() || prit->second.Lp != layer) return false;   // not an owned pair terminating here
    const Pair & pr = prit->second;
    auto pit = pending_.find(srcL);
    if (pit == pending_.end() || pit->second.ids.empty()) return false;   // no source frame to predict from

    // Aggregate over the source frame's experts. For each source e_i with >= MIN_PAIR_OBS observations,
    // add its conditional distribution over L''s experts (in EXPECTED-HIT units for horizon 1).
    std::vector<float> score((size_t) n_, 0.0f);
    bool emitted = false;   // whether ANY link contributed a belief mass (chain-only: a >=threshold link)
    for (int se : pit->second.ids) {
        if (se < 0 || se >= n_) continue;
        uint32_t ro = pr.row_obs[se];
        if ((int) ro < cfg_.min_pair_obs) continue;   // cold-start for this source: no guessing
        const uint32_t * row = cp_row(pr, se);
        for (int de = 0; de < n_; ++de) {
            if (!row[de]) continue;
            float cond = (float) row[de] / (float) ro;   // P(de @ L' | se @ L)
            if (cfg_.chain_only && cond < cfg_.chain_threshold) continue;   // follow only deterministic links
            // Deterministic (near-100%) links are surfaced at FULL expected-hit weight (addendum A: the
            // ktwind chain discovery — follow the deterministic links first). Soft correlations enter
            // at their conditional weight (colibri COUPLE). max keeps a link's determinism from being
            // diluted by co-occurring soft mass on the same target.
            float w = (cond >= cfg_.chain_threshold) ? std::max(1.0f, cond) : cond;
            score[de] = std::max(score[de], w);
            emitted = true;
        }
    }
    // No belief when nothing contributed: every source cold (couple), OR — in chain-only mode — no
    // source had a link clearing the determinism threshold (a purely-split source yields no chain).
    if (!emitted) return false;

    out->layer = layer;
    out->score = std::move(score);
    out->horizon_steps = 1;   // a one-step lookahead belief (the PILOT-analog timing)
    auto lsit = layer_seq_.find(layer);
    out->seq = (lsit != layer_seq_.end()) ? lsit->second : 0;
    return true;
}

// ============================ GreedyBenefitBuilder ============================

namespace {
// Rank experts of ONE belief by benefit(e) = score(e)*saving_us, keep only those clearing the 2-29
// admission floor (benefit >= read_us + h2d_us when a floor applies), take up to `cap`. Tie-break:
// higher score, then lower id. Returns ids in benefit order.
std::vector<int> rank_layer(const Belief & b, double saving_us, double floor_cost, int cap, bool apply_floor) {
    struct Cand { int e; float score; double benefit; };
    std::vector<Cand> cs;
    cs.reserve(b.score.size());
    for (int e = 0; e < (int) b.score.size(); ++e) {
        if (b.score[e] <= 0) continue;
        double benefit = (double) b.score[e] * saving_us;
        if (apply_floor && benefit < floor_cost) continue;   // 2-29 predicate would decline it
        cs.push_back({e, b.score[e], benefit});
    }
    std::sort(cs.begin(), cs.end(), [](const Cand & a, const Cand & b2) {
        if (a.benefit != b2.benefit) return a.benefit > b2.benefit;
        if (a.score != b2.score) return a.score > b2.score;
        return a.e < b2.e;
    });
    std::vector<int> out;
    for (int i = 0; i < (int) cs.size() && (int) out.size() < cap; ++i) out.push_back(cs[i].e);
    return out;
}
} // namespace

TargetRoster GreedyBenefitBuilder::build(const std::vector<Belief> & beliefs, const Budgets & bud, const Costs & cost) {
    TargetRoster tr;
    double floor_cost = cost.read_us + cost.h2d_us;
    // review-1 pass-2 (v): the RAM budget is ONE GLOBAL allowance charged ACROSS ALL layer beliefs —
    // NOT reset per layer. ram_slots is the total number of non-anchor RAM experts this build may keep,
    // spent GLOBALLY: anchors first (per their layer, free of the budget), then the globally-highest-
    // benefit non-anchor candidates until the shared slot budget runs out. The prior code gave EACH
    // belief the full ram_slots, over-allocating the global RAM budget by a factor of #layers (the
    // global-RAM over-allocation the review reproduced).
    int ram_slots = (cost.bytes_per_expert > 0) ? (int) (bud.ram_budget_bytes / cost.bytes_per_expert) : 0;
    // VRAM is per-layer (an independent slab per layer), so the VRAM loop stays per-belief. The RAM set
    // is assembled globally after; anchors are placed first (per layer) so they never consume a slot.
    struct RamCand { int layer; int e; float score; double benefit; };
    std::vector<RamCand> ram_pool;
    for (const Belief & b : beliefs) {
        int L = b.layer;
        uint64_t s = std::max(tr.seq, b.seq);
        tr.seq = s;
        // VRAM: top-capacity by benefit. REVIEW-1 LEDGER #3: the economic floor (benefit >= read+h2d)
        // applies at EVERY horizon — NOT only to window-stable (horizon>=256) beliefs. The belief's
        // `score` is EXPECTED DEMAND HITS OVER ITS OWN HORIZON, so `benefit = score * saving` is the
        // total expected saving over that horizon, and the one-time admission cost (read+h2d) is
        // horizon-independent; comparing them is the SAME honest test at horizon 1 and horizon 256. The
        // prior code disabled the floor for short horizons (deferring to the executor's projected-up
        // hint) — that was the economics bypass that manufactured arm C's upside. A horizon-1 ~1-hit
        // belief now correctly fails the floor (one hit does not amortize one H2D) and is not targeted,
        // exactly as the honest predicate would decline it. (Batch-aware amortization, addendum C, lives
        // in the predicate's benefit term, not here — the builder targets on the belief's own economics.)
        auto capit = bud.vram_capacity.find(L);
        int cap = (capit != bud.vram_capacity.end()) ? capit->second : 0;
        if (cap > 0) {
            tr.vram[L] = rank_layer(b, cost.saving_us, floor_cost, cap, /*apply_floor=*/true);
            // Carry the faithful per-entry economics (belief hits over ITS horizon) so the executor's
            // periodic-reconcile hint stays in honest units (review-1 ledger #3 — no projection).
            for (int e : tr.vram[L]) {
                long long k = (long long) L * 1000000 + e;
                tr.econ[k] = TargetRoster::EntryEcon{ b.score[e], b.horizon_steps };
            }
        }
        // RAM: anchors first (always, per layer, FREE of the global budget). The non-anchor candidates
        // are collected into a GLOBAL pool and ranked across ALL layers after the loop — the RAM budget
        // is one shared allowance (v). The RAM boundary is plain-LRU (no cost floor) — score order ranks.
        auto anit = bud.ram_anchors.find(L);
        if (anit != bud.ram_anchors.end()) {
            std::unordered_map<int,bool> in;
            for (int a : anit->second) { if (!in.count(a)) { tr.ram[L].push_back(a); in[a] = true; } }
        }
        auto ranked = rank_layer(b, cost.saving_us, floor_cost, (int) b.score.size(), /*apply_floor=*/false);
        for (int e : ranked) ram_pool.push_back(RamCand{L, e, b.score[e], (double) b.score[e] * cost.saving_us});
    }
    // GLOBAL RAM fill: rank the pooled non-anchor candidates by benefit (tie: higher score, lower id,
    // lower layer) and admit up to ram_slots total, skipping any expert already an anchor in its layer.
    std::sort(ram_pool.begin(), ram_pool.end(), [](const RamCand & a, const RamCand & b2) {
        if (a.benefit != b2.benefit) return a.benefit > b2.benefit;
        if (a.score  != b2.score)  return a.score  > b2.score;
        if (a.layer  != b2.layer)  return a.layer  < b2.layer;
        return a.e < b2.e;
    });
    std::unordered_map<int, std::unordered_set<int>> ram_have;   // per-layer already-placed (anchors)
    for (const auto & kv : tr.ram) for (int e : kv.second) ram_have[kv.first].insert(e);
    int budget_left = ram_slots;
    for (const RamCand & c : ram_pool) {
        if (budget_left <= 0) break;
        if (ram_have[c.layer].count(c.e)) continue;   // anchor / already placed
        tr.ram[c.layer].push_back(c.e); ram_have[c.layer].insert(c.e); --budget_left;
    }
    return tr;
}

// ============================ CompositeBuilder ============================

TargetRoster CompositeBuilder::build(const std::vector<Belief> & beliefs, const Budgets & bud, const Costs & cost) {
    TargetRoster tr;
    ok_ = true; error_.clear();
    // review-1 ledger #7: the CUMULATIVE-100% cap. Sum the declared fractions per tier and REJECT
    // loudly if either exceeds 1.0 (over-allocation). Under-subscription (sum<1) is allowed.
    double vram_frac_sum = 0.0, ram_frac_sum = 0.0;
    for (const Slice & sl : slices_) {
        if (sl.vram_fraction < 0 || sl.ram_fraction < 0) {
            ok_ = false; error_ = "composite: negative slice fraction"; return TargetRoster{};
        }
        vram_frac_sum += sl.vram_fraction; ram_frac_sum += sl.ram_fraction;
    }
    const double EPS = 1e-9;
    if (vram_frac_sum > 1.0 + EPS) {
        ok_ = false;
        error_ = "composite: VRAM slice fractions sum to " + std::to_string(vram_frac_sum) +
                 " > 1.0 (over-allocation of the per-layer VRAM budget)";
        return TargetRoster{};
    }
    if (ram_frac_sum > 1.0 + EPS) {
        ok_ = false;
        error_ = "composite: RAM slice fractions sum to " + std::to_string(ram_frac_sum) +
                 " > 1.0 (over-allocation of the global RAM budget)";
        return TargetRoster{};
    }
    // review-1 ledger #7 (anchors charged correctly): anchors are ALWAYS-RESIDENT and must NOT be
    // charged against any slice's non-anchor budget. We strip anchors from the sub-builders (pass empty
    // ram_anchors) so each slice spends its fraction on NON-anchor experts only, then union the anchors
    // into the composed RAM set ONCE at the end. The RAM budget is GLOBAL (bytes), so each slice gets a
    // fraction of the GLOBAL bytes — never a per-layer multiplication of the global budget.
    // Track already-claimed (layer,expert,tier) so dedup credits the FIRST (highest-priority) slice.
    std::unordered_map<std::string,bool> claimed_v, claimed_r;
    for (const Slice & sl : slices_) {
        if (!sl.builder) continue;
        // Carve this slice's budget: VRAM is per-layer capacity => floor(fraction * layer_cap); RAM is
        // the GLOBAL byte budget => floor(fraction * global_ram_bytes) (NOT multiplied per layer).
        Budgets sub = bud;
        sub.vram_capacity.clear();
        for (const auto & kv : bud.vram_capacity) {
            int slice_cap = (int) std::floor(sl.vram_fraction * kv.second);
            if (slice_cap < 0) slice_cap = 0;
            sub.vram_capacity[kv.first] = slice_cap;
        }
        sub.ram_budget_bytes = (int64_t) std::floor(sl.ram_fraction * bud.ram_budget_bytes);
        if (sub.ram_budget_bytes < 0) sub.ram_budget_bytes = 0;
        sub.ram_anchors.clear();   // anchors are handled once at the composite level, never per-slice
        TargetRoster part = sl.builder->build(beliefs, sub, cost);
        if (part.seq > tr.seq) tr.seq = part.seq;
        // Merge with dedup + per-slice attribution. An expert wanted by two slices counts ONCE
        // (attributed to the first slice that claimed it); the second slice's pick is dropped, so a
        // tier's composed set never exceeds the sum of slice budgets (and dedup can leave it SMALLER —
        // that under-subscription is honest, the slices genuinely wanted overlapping experts).
        for (const auto & kv : part.vram) {
            int L = kv.first;
            for (int e : kv.second) {
                std::string key = std::to_string(L) + ":" + std::to_string(e) + ":v";
                if (claimed_v.count(key)) continue;
                claimed_v[key] = true;
                tr.vram[L].push_back(e);
                tr.attribution[key] = sl.name;
                // carry the sub-builder's faithful per-entry economics through (ledger #3)
                long long ek = (long long) L * 1000000 + e;
                auto eit = part.econ.find(ek);
                if (eit != part.econ.end()) tr.econ[ek] = eit->second;
            }
        }
        for (const auto & kv : part.ram) {
            int L = kv.first;
            for (int e : kv.second) {
                std::string key = std::to_string(L) + ":" + std::to_string(e) + ":r";
                if (claimed_r.count(key)) continue;
                claimed_r[key] = true;
                tr.ram[L].push_back(e);
                tr.attribution[key] = sl.name;
            }
        }
    }
    // Union the anchors into the composed RAM set ONCE (ledger #7): anchors are always-resident and
    // were stripped from the sub-builders, so they are added here free of any slice's budget, attributed
    // to the "anchor" pseudo-slice (so the measurement can see they were pinned, not strategy-chosen).
    for (const auto & kv : bud.ram_anchors) {
        int L = kv.first;
        for (int e : kv.second) {
            std::string key = std::to_string(L) + ":" + std::to_string(e) + ":r";
            if (claimed_r.count(key)) continue;
            claimed_r[key] = true;
            tr.ram[L].push_back(e);
            tr.attribution[key] = "anchor";
        }
    }
    return tr;
}

// ============================ StaticRosterSource ============================

StaticRosterSource::StaticRosterSource(const std::string & json_text, int n_experts_total,
                                       const std::vector<std::pair<int,int>> & owned,
                                       const std::unordered_map<int, std::vector<int>> & anchors,
                                       std::string * err) {
    std::vector<std::pair<int,int>> pairs;
    if (!parse_roster_json(json_text, n_experts_total, owned, &pairs, err)) { ok_ = false; return; }
    // VRAM target = the named set per layer; RAM target = the named set unioned with the layer's anchors
    // (a static roster pins its experts across both tiers — the pure planner-control on-ramp shape).
    for (const auto & p : pairs) roster_.vram[p.first].push_back(p.second);
    for (auto & kv : roster_.vram) {
        std::unordered_map<int,bool> seen;
        std::vector<int> ram;
        auto anit = anchors.find(kv.first);
        if (anit != anchors.end()) for (int a : anit->second) if (!seen.count(a)) { seen[a] = true; ram.push_back(a); }
        for (int e : kv.second) if (!seen.count(e)) { seen[e] = true; ram.push_back(e); }
        roster_.ram[kv.first] = std::move(ram);
    }
    roster_.seq = 1;   // a static source has a fixed roster; a reload would bump this
    ok_ = true;
}

bool StaticRosterSource::target_roster(TargetRoster * out) {
    if (!ok_ || !out) return false;
    *out = roster_;
    return true;
}

} // namespace kggml
} // namespace ff
