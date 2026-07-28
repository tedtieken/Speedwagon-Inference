// SPDX-License-Identifier: MIT
// ff::kggml::PrefetchExecutor — todo-2-30 (D-247 (waste accounting)). The speculative, cancellable, waste-accounted
// executor. See roster_prefetch.h for the cadence + the laws.
#include "roster_prefetch.h"

#include <algorithm>
#include <sstream>

namespace ff {
namespace kggml {

std::string PrefetchStats::to_json() const {
    std::ostringstream o;
    o << "{\"issued_ram\":" << issued_ram << ",\"issued_vram\":" << issued_vram
      << ",\"bytes_issued\":" << bytes_issued
      << ",\"declined\":" << declined << ",\"abandoned\":" << abandoned
      << ",\"deferred_busy\":" << deferred_busy << ",\"dedup\":" << dedup
      << ",\"inflight_demand_hits\":" << inflight_demand_hits
      << ",\"used\":" << used
      << ",\"evicted_unused\":" << evicted_unused
      << ",\"evicted_unused_bytes\":" << evicted_unused_bytes
      << ",\"resident_unused\":" << resident_unused
      << ",\"dropped_at_mover\":" << dropped_at_mover
      << ",\"couple_unpaired\":" << couple_unpaired
      << ",\"dropped_queue_full\":" << dropped_queue_full
      << ",\"dropped_burst\":" << dropped_burst;
    // review-1 ledger #7: per-slice attribution (composite arms only; empty object otherwise).
    o << ",\"per_slice\":{";
    bool first = true;
    for (const auto & kv : per_slice) {
        if (!first) o << ","; first = false;
        o << "\"" << kv.first << "\":{\"issued\":" << kv.second.issued
          << ",\"used\":" << kv.second.used << ",\"evicted_unused\":" << kv.second.evicted_unused << "}";
    }
    o << "}";
    // pass-2 (i) B1: the completeness witness — terminal outcomes + still-resident == issued. The rung
    // asserts complete_drainage (not merely issued>cap): the executor's inflight_ fully drains, so a
    // small queue cap can never permanently self-jam.
    o << ",\"terminal_outcomes\":" << terminal_outcomes()
      << ",\"issued_total\":" << issued()
      << ",\"complete_drainage\":" << (complete_drainage() ? "true" : "false");
    o.precision(6); o << std::fixed << ",\"waste_ratio\":" << waste_ratio() << "}";
    return o.str();
}

PrefetchExecutor::PrefetchExecutor(PrefetchTarget * target, Predictor * predictor, RosterBuilder * builder,
                                   RosterSource * source, std::vector<std::pair<int,int>> owned,
                                   const Budgets & budgets, const Costs & costs, const Config & cfg)
    : target_(target), predictor_(predictor), builder_(builder), source_(source),
      budgets_(budgets), costs_(costs), cfg_(cfg), owned_(std::move(owned)) {
    std::vector<int> layers;
    for (const auto & p : owned_) layers.push_back(p.first);
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    std::unordered_map<int,bool> owned_layer;
    for (int L : layers) owned_layer[L] = true;
    for (int L : layers) next_owned_[L] = owned_layer.count(L + 1) ? (L + 1) : -1;
}

int PrefetchExecutor::next_owned(int layer) const {
    auto it = next_owned_.find(layer);
    return it == next_owned_.end() ? -1 : it->second;
}

// review-1 ledger #6: ENQUEUE a decided intent (queued != inflight). Dedup + burst gate + queue cap
// apply here; the actual target-verb issue happens later in drain_queue(). Returns true if newly queued.
bool PrefetchExecutor::enqueue_intent(int layer, int expert, float hits, int horizon, bool to_vram,
                                      const TargetRoster * attr) {
    long long key = (long long) layer * 1000000 + expert;
    // (B2) OUT-CALLS FIRST, off mu_ (they take kcache's locks; mu_ is a leaf above them). Snapshot the
    // residency + burst state, then take mu_ ONLY for the decision + mutation (no out-call inside).
    bool resident = false;
    if (to_vram) { const auto rv = target_->resident_vram(layer); resident = std::find(rv.begin(), rv.end(), expert) != rv.end(); }
    else         { const auto rr = target_->resident_ram(layer);  resident = std::find(rr.begin(), rr.end(), expert) != rr.end(); }
    const bool bursting = target_->in_burst(layer);
    std::lock_guard<std::mutex> lk(mu_);
    // Dedup vs resident (either tier) + in-flight + already-queued.
    if (inflight_.count(key) || queued_keys_.count(key)) { stats_.dedup++; return false; }
    if (resident) { stats_.dedup++; return false; }
    // The 2-29 profiling burst: OFF for this layer (the burst is the cost calibration).
    if (bursting) { stats_.dropped_burst++; return false; }   // (i) diagnosable, not silent
    // Queue cap (§3.4): queued + in-flight together bound the outstanding speculative work.
    if ((int) (queued_.size() + inflight_.size()) >= cfg_.prefetch_queue) { stats_.dropped_queue_full++; return false; }
    queued_.push_back(Intent{layer, expert, hits, horizon, to_vram});
    queued_keys_.insert(key);
    if (attr) {
        std::string ak = std::to_string(layer) + ":" + std::to_string(expert) + (to_vram ? ":v" : ":r");
        auto ait = attr->attribution.find(ak);
        if (ait != attr->attribution.end()) queued_slice_[key] = ait->second;
    }
    return true;
}

// review-1 ledger #6: DRAIN the queue — issue queued intents to the target verbs (queued -> inflight),
// bounded by the per-event budget and, for VRAM, the DEMAND-FIRST STRUCTURAL bound. A VRAM intent is
// issued ONLY when the mover is idle AND the queue is empty => at most ONE speculative promotion ahead
// of any demand miss. In-flight reads, once issued, are never cancelled (D-247 (waste accounting)).
void PrefetchExecutor::drain_queue() {
    // (B2) mu_ is taken ONLY around the shared-state mutations; every target_-> out-call happens with mu_
    // RELEASED (the lock-order leaf rule). `queued_`/`pending_this_event_` are executor-thread-only, so
    // reading them between locked windows on this single thread is safe.
    for (;;) {
        Intent in;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (queued_.empty() || pending_this_event_ >= cfg_.prefetch_k) return;
            in = queued_.front();
        }
        long long key = (long long) in.layer * 1000000 + in.expert;
        if (in.to_vram) {
            // DEMAND-FIRST: only issue a speculative promotion when the mover is idle AND the move queue
            // is empty. If busy, STOP draining VRAM intents this pass (they stay QUEUED, not abandoned).
            if (!target_->mover_idle()) {   // OUT-CALL (off mu_)
                std::lock_guard<std::mutex> lk(mu_); stats_.deferred_busy++; return;
            }
            // Supply the belief to the 2-29 admission predicate (the SOLE VRAM gate). REVIEW-1 LEDGER #3
            // (the load-bearing fix): the belief's `hits` are EXPECTED DEMAND HITS OVER ITS OWN HORIZON
            // and stay in those units END TO END — NO projection to a 256-window before the predicate.
            // A near-deterministic chain belief (~1 hit over horizon 1) therefore DECLINES at the
            // measured costs (one hit does not amortize one H2D) unless batch-aware amortization applies
            // (addendum C). The hint EXPIRES after `horizon` observed steps. Prediction proposes; the
            // predicate disposes.
            target_->expected_hits_hint(in.layer, in.expert, in.hits, in.horizon);   // OUT-CALL (off mu_)
            // (B1 pass-4 fix) RECORD BEFORE ISSUE. The mover can fire note_prefetch_dropped for `key` the
            // instant prefetch_to_vram enqueues it — and note_prefetch_dropped only counts a key ALREADY in
            // inflight_. So we must INSERT inflight_ + record the issue counters UNDER mu_ FIRST (pop the
            // intent, insert inflight_, bump issued_vram/bytes/per_slice/pending), THEN release mu_ and make
            // the OUT-CALL. If the verb returns a SYNCHRONOUS decline, re-acquire mu_ and ROLL BACK the
            // record (erase inflight_ + decrement) — counting it as a synchronous-decline outcome so the
            // drainage identity still balances. The leaf lock order is preserved: mu_ is never held across
            // the out-call.
            std::string slice_tag; bool have_slice = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!queued_.empty()) { queued_.pop_front(); queued_keys_.erase(key); }
                inflight_.insert(key);
                stats_.issued_vram++;
                stats_.bytes_issued += cfg_.bytes_per_expert;
                auto sit = queued_slice_.find(key);
                if (sit != queued_slice_.end()) { slice_tag = sit->second; have_slice = true; slice_of_[key] = sit->second; stats_.per_slice[sit->second].issued++; queued_slice_.erase(key); }
                pending_this_event_++;
            }
            std::string err;
            bool ok = target_->prefetch_to_vram(in.layer, in.expert, &err);           // OUT-CALL (off mu_)
            if (!ok) {
                // SYNCHRONOUS decline: the verb returned false, so it NEVER enqueued a speculative PromoKey
                // onto the mover — the mover cannot (and did not) fire note_prefetch_dropped for this key.
                // Un-book the record entirely (erase inflight_ + decrement issued/bytes/per_slice/pending)
                // and count it as a synchronous DECLINE. The identity balances: the issue is rolled fully
                // back, no terminal was booked for it. Contrast the ok==true path, where the record stays
                // and inflight_ drains asynchronously via note_prefetch_dropped / note_eviction / hit.
                std::lock_guard<std::mutex> lk(mu_);
                inflight_.erase(key);
                stats_.issued_vram--;
                stats_.bytes_issued -= cfg_.bytes_per_expert;
                pending_this_event_--;
                if (have_slice) { stats_.per_slice[slice_tag].issued--; slice_of_.erase(key); }
                stats_.declined++;
                continue;
            }
        } else {
            // (B1 pass-4 fix) SAME record-before-issue ordering as the VRAM path, for a UNIFORM invariant.
            // prefetch_to_ram is synchronous on THIS thread (no async mover fires note_prefetch_dropped for
            // a RAM key), so the record-first is not strictly load-bearing here — but keeping one ordering
            // means "inflight_ carries every issued key before its verb runs" holds for both tiers, closing
            // any theoretical window and matching the VRAM rollback shape.
            std::string slice_tag; bool have_slice = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!queued_.empty()) { queued_.pop_front(); queued_keys_.erase(key); }
                inflight_.insert(key);
                stats_.issued_ram++;
                stats_.bytes_issued += cfg_.bytes_per_expert;
                auto sit = queued_slice_.find(key);
                if (sit != queued_slice_.end()) { slice_tag = sit->second; have_slice = true; slice_of_[key] = sit->second; stats_.per_slice[sit->second].issued++; queued_slice_.erase(key); }
                pending_this_event_++;
            }
            std::string err;
            bool ok = target_->prefetch_to_ram(in.layer, in.expert, &err);            // OUT-CALL (off mu_)
            if (!ok) {
                // SYNCHRONOUS dedup/decline — roll the record fully back (a RAM dedup is not a waste issue).
                std::lock_guard<std::mutex> lk(mu_);
                inflight_.erase(key);
                stats_.issued_ram--;
                stats_.bytes_issued -= cfg_.bytes_per_expert;
                pending_this_event_--;
                if (have_slice) { stats_.per_slice[slice_tag].issued--; slice_of_.erase(key); }
                stats_.dedup++;
                continue;
            }
        }
    }
}

void PrefetchExecutor::on_layer_observed(int layer) {
    int64_t obs = ++observed_[layer];
    pending_this_event_ = 0;

    // 1) EVENT-DRIVEN incremental (PILOT analog): reconcile the NEXT owned layer's belief delta.
    int Lp = next_owned(layer);
    if (Lp >= 0 && predictor_ && source_ == nullptr) {
        Belief b;
        if (predictor_->beliefs(Lp, &b)) {
            // Abandon-on-supersede (ledger #6): a new belief seq drops stale QUEUED-not-issued intents
            // for Lp no longer in the target. IN-FLIGHT reads are NOT touched — they complete and are
            // waste-accounted on eviction (D-247 (waste accounting)'s no-cancel rule).
            Budgets one;
            auto capit = budgets_.vram_capacity.find(Lp);
            if (capit != budgets_.vram_capacity.end()) one.vram_capacity[Lp] = capit->second;
            one.ram_budget_bytes = budgets_.ram_budget_bytes;
            one.ram_anchors = budgets_.ram_anchors;
            if (builder_) {
                TargetRoster tr = builder_->build({b}, one, costs_);
                // review-1 pass-2 (vii): supersession is keyed on the TARGET layer Lp. A new seq for Lp
                // abandons ONLY Lp's stale QUEUED intents; another owned pair's identical seq value never
                // suppresses this, and a bump here never gates another layer.
                auto lts = last_target_seq_.find(Lp);
                if (lts == last_target_seq_.end() || b.seq != lts->second) {
                    std::unordered_set<long long> wanted;
                    for (const auto & kv : tr.vram) for (int e : kv.second) wanted.insert((long long) kv.first * 1000000 + e);
                    for (const auto & kv : tr.ram)  for (int e : kv.second) wanted.insert((long long) kv.first * 1000000 + e);
                    std::lock_guard<std::mutex> lk(mu_);   // (B2) mutates queued_/stats_; no out-call inside
                    for (auto qit = queued_.begin(); qit != queued_.end(); ) {
                        long long qk = (long long) qit->layer * 1000000 + qit->expert;
                        if (qit->layer == Lp && !wanted.count(qk)) {
                            stats_.abandoned++; queued_keys_.erase(qk); queued_slice_.erase(qk); qit = queued_.erase(qit);
                        } else ++qit;
                    }
                    last_target_seq_[Lp] = b.seq;
                }
                // ENQUEUE VRAM first (latency-critical), then RAM, then DRAIN (bounded by prefetch_k +
                // the demand-first structural bound). Queue != inflight (ledger #6).
                auto vit = tr.vram.find(Lp);
                if (vit != tr.vram.end()) {
                    const auto & rv = target_->resident_vram(Lp);
                    std::unordered_set<int> res(rv.begin(), rv.end());
                    for (int e : vit->second) {
                        if (res.count(e)) continue;
                        enqueue_intent(Lp, e, b.score[e], b.horizon_steps, /*to_vram=*/true, &tr);
                    }
                }
                auto rit = tr.ram.find(Lp);
                if (rit != tr.ram.end()) {
                    const auto & rr = target_->resident_ram(Lp);
                    std::unordered_set<int> res(rr.begin(), rr.end());
                    for (int e : rit->second) {
                        if (res.count(e)) continue;
                        enqueue_intent(Lp, e, b.score[e], b.horizon_steps, /*to_vram=*/false, &tr);
                    }
                }
                drain_queue();
            }
        }
    }

    // 2) PERIODIC full reconcile (REPIN analog): every REPIN_STEPS observed steps for THIS layer.
    if (cfg_.repin_steps > 0) {
        int64_t last = 0; auto lrit = last_repin_.find(layer);
        if (lrit != last_repin_.end()) last = lrit->second;
        if (obs - last >= cfg_.repin_steps) {
            last_repin_[layer] = obs;
            TargetRoster tr;
            bool have = false;
            if (source_) { have = source_->target_roster(&tr); }             // static/planner source
            else if (predictor_ && builder_) {
                std::vector<Belief> bs;
                for (const auto & p : next_owned_) {
                    Belief b; if (predictor_->beliefs(p.first, &b)) bs.push_back(std::move(b));
                }
                tr = builder_->build(bs, budgets_, costs_);
                have = true;
            }
            if (have) reconcile(tr);
        }
    }
}

void PrefetchExecutor::reconcile(const TargetRoster & target) {
    // Abandon-on-supersede (ledger #6): a new seq drops stale QUEUED-not-issued intents no longer in the
    // target. IN-FLIGHT reads are NOT abandoned — they complete and are waste-accounted on eviction
    // (D-247 (waste accounting)'s no-cancel rule). The prior code erased IN-FLIGHT entries as "abandoned", which is
    // exactly the contradiction the review flagged.
    // review-1 pass-2 (vii): a periodic/source reconcile carries every owned layer. Supersession is
    // still per-target-layer: a layer's queued intents are re-evaluated iff THAT layer's recorded seq
    // differs from the roster's seq. (A full reconcile shares one target.seq across its layers; we stamp
    // each layer present so a later single-layer event on an untouched layer still supersedes correctly.)
    {
        std::unordered_set<int> touched;
        for (const auto & kv : target.vram) touched.insert(kv.first);
        for (const auto & kv : target.ram)  touched.insert(kv.first);
        std::unordered_set<long long> wanted;
        for (const auto & kv : target.vram) for (int e : kv.second) wanted.insert((long long) kv.first * 1000000 + e);
        for (const auto & kv : target.ram)  for (int e : kv.second) wanted.insert((long long) kv.first * 1000000 + e);
        std::lock_guard<std::mutex> lk(mu_);   // (B2) mutates queued_/stats_; no out-call inside this block
        for (int L : touched) {
            auto lts = last_target_seq_.find(L);
            if (lts != last_target_seq_.end() && lts->second == target.seq) continue;   // this layer unchanged
            for (auto it = queued_.begin(); it != queued_.end(); ) {
                long long qk = (long long) it->layer * 1000000 + it->expert;
                if (it->layer == L && !wanted.count(qk)) { stats_.abandoned++; queued_keys_.erase(qk); queued_slice_.erase(qk); it = queued_.erase(it); }
                else ++it;
            }
            last_target_seq_[L] = target.seq;
        }
    }
    // Is this a planner/static-source roster (authoritative, no per-entry belief) or a builder-derived
    // one (belief econ carried in target.econ)? A source roster has no econ entries — the planner
    // intends persistent residency, so we hand the predicate a window-stable authoritative hint; a
    // builder roster carries the FAITHFUL belief hits over its horizon (review-1 ledger #3 — no
    // projection). Either way the predicate remains the sole VRAM gate.
    bool source_driven = (source_ != nullptr) && target.econ.empty();
    pending_this_event_ = 0;   // the periodic path gets a fresh per-reconcile budget per layer
    for (const auto & kv : target.vram) {
        int L = kv.first;
        const auto & rv = target_->resident_vram(L);
        std::unordered_set<int> res(rv.begin(), rv.end());
        for (int e : kv.second) {
            if (res.count(e)) continue;
            float hits; int horizon;
            long long k = (long long) L * 1000000 + e;
            auto eit = target.econ.find(k);
            if (eit != target.econ.end()) { hits = eit->second.hits; horizon = eit->second.horizon; }
            else if (source_driven) { hits = 256.0f; horizon = 256; }   // authoritative pushed roster
            else { hits = 1.0f; horizon = 256; }   // conservative window-stable fallback
            enqueue_intent(L, e, hits, horizon, /*to_vram=*/true, &target);
        }
    }
    for (const auto & kv : target.ram) {
        int L = kv.first;
        const auto & rr = target_->resident_ram(L);
        std::unordered_set<int> res(rr.begin(), rr.end());
        for (int e : kv.second) {
            if (res.count(e)) continue;
            enqueue_intent(L, e, 1.0f, 256, /*to_vram=*/false, &target);
        }
    }
    drain_queue();
}

void PrefetchExecutor::note_demand_hit(int layer, int expert, bool was_speculative_resident, bool was_inflight) {
    std::lock_guard<std::mutex> lk(mu_);   // (B2) LEAF: no out-call under mu_
    long long key = (long long) layer * 1000000 + expert;
    if (was_inflight) { stats_.inflight_demand_hits++; }
    if (was_speculative_resident) {
        stats_.used++;   // a speculative entry served a demand hit (the flag clears)
        auto sit = slice_of_.find(key);
        if (sit != slice_of_.end()) stats_.per_slice[sit->second].used++;   // credit the slice (ledger #7)
    }
    inflight_.erase(key);   // the demand consumed it (resident now, or in-flight completing)
    slice_of_.erase(key);   // (B1) a used entry is terminal — release its slice attribution too
}

void PrefetchExecutor::note_eviction(int layer, int expert, bool was_speculative_unused) {
    std::lock_guard<std::mutex> lk(mu_);   // (B2) LEAF: no out-call under mu_
    long long key = (long long) layer * 1000000 + expert;
    if (was_speculative_unused) {
        stats_.evicted_unused++;
        stats_.evicted_unused_bytes += cfg_.bytes_per_expert;
        auto sit = slice_of_.find(key);
        if (sit != slice_of_.end()) stats_.per_slice[sit->second].evicted_unused++;   // charge the slice
    }
    inflight_.erase(key);
    slice_of_.erase(key);
}

// pass-2 (i) B1: an ISSUED VRAM speculative move the mover dropped before residency. Drain-only terminal
// (never used/evicted-unused/resident-unused). Idempotent per key; guarded (runs on the mover thread).
void PrefetchExecutor::note_prefetch_dropped(int layer, int expert) {
    std::lock_guard<std::mutex> lk(mu_);   // (B2) LEAF: no out-call under mu_
    long long key = (long long) layer * 1000000 + expert;
    if (inflight_.erase(key)) stats_.dropped_at_mover++;   // count ONLY a key we actually had in flight
    slice_of_.erase(key);
}

void PrefetchExecutor::note_session_end(int resident_unused_count) {
    std::lock_guard<std::mutex> lk(mu_);
    stats_.resident_unused = resident_unused_count;
}

// pass-2 (i) B2: a stats SNAPSHOT under mu_ (the note_* mutators run concurrently on the demand threads).
PrefetchStats PrefetchExecutor::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

} // namespace kggml
} // namespace ff
