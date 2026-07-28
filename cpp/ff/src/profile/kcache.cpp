// SPDX-License-Identifier: MIT
// ff::kggml::HotExpertCache — todo-2-23 per-layer hot-expert VRAM cache. See ff/kcache.h,
// _sahltt/todos/todo-2-23/spec-arch-hld.md, D-168 (HotExpertCache authority in C++)..D-173 (additive cache C ABI). Zmq-free (ggml public headers only).

#include "ff/kcache.h"
#include "roster_policy.h"   // todo-2-29: the placement policy (unique_ptr<RosterPolicy> needs the complete type here)
#include "roster_predict.h"  // todo-2-30: Predictor / RosterBuilder / RosterSource (complete types for the members)
#include "roster_prefetch.h" // todo-2-30: PrefetchExecutor / PrefetchTarget (the live wiring, ledger #1)

#include "gguf.h"
#include "tier_io.h"   // todo-2-28: the NVMe-tier batched reader (sibling in src/profile)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <fstream>

namespace ff {
namespace kggml {

// todo-2-30 live wiring: the PrefetchTarget adapter bridging the abstract seam (the executor drives it)
// to the live cache's private verbs + introspection. Constructed only when the prefetch stack is live
// (the inertness law). `friend struct CachePrefetchTarget` in the header grants the private access.
struct CachePrefetchTarget : public PrefetchTarget {
    HotExpertCache * c;
    explicit CachePrefetchTarget(HotExpertCache * c_) : c(c_) {}
    bool prefetch_to_ram(int layer, int expert, std::string * err) override { return c->prefetch_to_ram(layer, expert, err); }
    bool prefetch_to_vram(int layer, int expert, std::string * err) override { return c->prefetch_to_vram(layer, expert, err); }
    std::vector<int> resident_vram(int layer) const override {
        auto it = c->layers_.find(layer);
        return it == c->layers_.end() ? std::vector<int>{} : it->second.resident_experts();
    }
    std::vector<int> resident_ram(int layer) const override {
        std::vector<int> out;
        std::lock_guard<std::mutex> lk(c->ram_mu_);
        for (const auto & kv : c->ram_cache_) if ((int)(kv.first / 1000000LL) == layer) out.push_back((int)(kv.first % 1000000LL));
        std::sort(out.begin(), out.end());
        return out;
    }
    bool mover_idle() const override { return c->mover_idle_now(); }
    bool in_burst(int layer) const override { return c->policy_ ? c->policy_->in_burst(layer) : false; }
    void expected_hits_hint(int layer, int expert, float hits, int horizon_steps) override {
        if (c->policy_) c->policy_->expected_hits_hint(layer, expert, hits, horizon_steps);
    }
};

// ================================ LruLayer (pure) ================================

LruLayer::LruLayer(int layer, int capacity, int64_t slot_bytes, int64_t budget_bytes)
    : layer_(layer), capacity_(capacity), slot_bytes_(slot_bytes), budget_bytes_(budget_bytes),
      slots_(capacity) {
    st_.budget_bytes = budget_bytes;
    st_.slot_bytes = slot_bytes;
    st_.capacity = capacity;
    st_.allocated_bytes = (int64_t) capacity * slot_bytes;
}

void LruLayer::touch_locked(int expert) {
    lru_.remove(expert);
    lru_.push_front(expert);
}

int LruLayer::find_empty_locked() const {
    for (int i = 0; i < capacity_; ++i) { if (slots_[i].state == SlotState::Empty) return i; }
    return -1;
}

int LruLayer::find_lru_victim_locked() const {
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        auto rit = resident_.find(*it);
        if (rit == resident_.end()) continue;
        const Slot & s = slots_[rit->second];
        if (s.state == SlotState::Ready && s.leases == 0) return rit->second;
    }
    return -1;
}

// todo-2-29 (§2.4): the slot of `expert` iff it is currently Ready && unleased (the policy's
// coldest-by-heatmap choice can be evicted); -1 otherwise (leased/absent => the caller falls back
// to the LRU victim, correctness unaffected).
int LruLayer::find_victim_expert_locked(int expert) const {
    auto rit = resident_.find(expert);
    if (rit == resident_.end()) return -1;
    const Slot & s = slots_[rit->second];
    if (s.state == SlotState::Ready && s.leases == 0) return rit->second;
    return -1;
}

bool LruLayer::lookup(int expert, Lease * out) {
    std::lock_guard<std::mutex> lk(mu_);
    ++st_.lookups;
    auto it = resident_.find(expert);
    if (it != resident_.end() && slots_[it->second].state == SlotState::Ready) {
        Slot & s = slots_[it->second];
        ++st_.ready_hits;
        ++s.leases;
        touch_locked(expert);
        // todo-2-30 pass-2 (i) B1: a demand hit on a still-speculative slot is a prefetch WIN. Clear the
        // flag (it has now served demand) and report it so compute() fires note_demand_hit OFF this lock.
        bool was_spec = s.speculative;
        if (was_spec) s.speculative = false;
        if (out) { out->hit = true; out->slot = it->second; out->generation = s.generation; out->expert = expert; out->was_speculative = was_spec; }
        return true;
    }
    if (pending_.count(expert)) { ++st_.pending_misses; } else { ++st_.cold_misses; }
    return false;
}

void LruLayer::release(const Lease & lease) {
    if (!lease.hit || lease.slot < 0 || lease.slot >= capacity_) return;
    std::lock_guard<std::mutex> lk(mu_);
    Slot & s = slots_[lease.slot];
    if (s.generation == lease.generation && s.leases > 0) --s.leases;
}

LruLayer::Enq LruLayer::try_enqueue(int expert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (resident_.count(expert)) return Enq::AlreadyResident;
    if (pending_.count(expert)) { ++st_.promo_deduped; return Enq::Deduped; }
    pending_.insert(expert);
    ++st_.promo_queued;
    return Enq::Queued;
}

void LruLayer::cancel_pending(int expert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_.erase(expert)) ++st_.promo_dropped;
}

void LruLayer::drop_pending_pinned(int expert) {
    // todo-2-3 F1 (D-199 (pinned mover-drain guard)): a promotion queued BEFORE the cache was
    // pinned reaches the mover AFTER the toggle. Drop it (never admit → never evict); clear the
    // pending reservation and count it distinctly from promo_dropped (queue-full / no-slot).
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_.erase(expert)) ++st_.pinned_dropped;
}

LruLayer::Admit LruLayer::admit(int expert, int preferred_victim_expert, bool speculative) {
    std::lock_guard<std::mutex> lk(mu_);
    if (resident_.count(expert)) { pending_.erase(expert); return {Admit::AlreadyPresent, -1, 0, -1}; }
    int slot = find_empty_locked();
    // todo-2-29 (§2.4): a FREE slot is filled first (no eviction). Only when FULL does the policy's
    // preferred victim apply — evict the coldest-by-heatmap expert if it is Ready && unleased; else
    // fall back to the LRU victim. preferred_victim_expert == -1 (default) skips this => pure LRU =>
    // byte-identical to the pre-2-29 admit (PO-2).
    if (slot < 0 && preferred_victim_expert >= 0) slot = find_victim_expert_locked(preferred_victim_expert);
    if (slot < 0) slot = find_lru_victim_locked();
    if (slot < 0) { pending_.erase(expert); ++st_.promo_dropped; return {Admit::NoSlot, -1, 0, -1}; }
    Slot & s = slots_[slot];
    int evicted_spec = -1;   // (B1): the victim's expert IFF it was a speculative-unused slab
    if (s.state == SlotState::Ready) {   // evict the victim
        // (B1): a speculative-unused victim (its prefetch never served a demand hit) is a MISPREDICTION;
        // report it so the mover fires note_eviction OFF this lock. A non-speculative (demand-promoted or
        // already-hit-and-cleared) victim is an ordinary LRU eviction — not waste.
        if (s.speculative) evicted_spec = s.expert;
        resident_.erase(s.expert);
        lru_.remove(s.expert);
        ++st_.evictions;
        if (victims_ring_.size() < 256) victims_ring_.push_back(s.expert);
    }
    s.state = SlotState::Loading;
    s.expert = expert;
    ++s.generation;
    s.leases = 0;
    s.speculative = speculative;   // (B1): tag the reserved slot; publish() confirms it on success
    ++st_.promo_started;
    return {Admit::Reserved, slot, s.generation, evicted_spec};
}

void LruLayer::publish(int slot, uint64_t generation, int expert, bool success, bool speculative) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= capacity_) return;
    Slot & s = slots_[slot];
    pending_.erase(expert);
    if (s.state != SlotState::Loading || s.generation != generation) return;   // stale/superseded
    if (success) {
        s.state = SlotState::Ready;
        s.speculative = speculative;   // (B1): the published Ready slot is speculative until its first hit
        resident_[expert] = slot;
        lru_.push_front(expert);
        ++st_.promo_completed;
    } else {
        s.state = SlotState::Empty;
        s.expert = -1;
        s.speculative = false;
        ++st_.promo_failed;
    }
}

LayerStats LruLayer::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    LayerStats out = st_;
    out.residents = (int) resident_.size();
    return out;
}

std::vector<int> LruLayer::lru_order() const {
    std::lock_guard<std::mutex> lk(mu_);
    return std::vector<int>(lru_.begin(), lru_.end());
}

std::vector<int> LruLayer::resident_experts() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<int> v;
    for (const auto & kv : resident_) v.push_back(kv.first);
    std::sort(v.begin(), v.end());
    return v;
}

void LruLayer::set_mru_order(const std::vector<int> & mru_to_lru) {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    std::unordered_set<int> placed;
    // front = MRU (evicted last) = mru_to_lru[0] (the hottest). Rebuild lru_ MRU..LRU.
    for (int e : mru_to_lru) {
        if (resident_.count(e) && placed.insert(e).second) lru_.push_back(e);
    }
    // any resident expert not named goes to the LRU end (evicted before the named head)
    for (const auto & kv : resident_) {
        if (!placed.count(kv.first)) lru_.push_back(kv.first);
    }
}

bool LruLayer::is_ready(int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = resident_.find(expert);
    return it != resident_.end() && slots_[it->second].state == SlotState::Ready;
}

SlotState LruLayer::slot_state(int slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= capacity_) return SlotState::Empty;
    return slots_[slot].state;
}

std::vector<int> LruLayer::eviction_victims() const {
    std::lock_guard<std::mutex> lk(mu_);
    return victims_ring_;
}

// todo-2-30 pass-2 (i) B1: Ready slots still speculative (never served a demand hit) — the VRAM-tier
// resident-unused channel counted at session end.
int LruLayer::speculative_resident_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (const auto & kv : resident_) {
        const Slot & s = slots_[kv.second];
        if (s.state == SlotState::Ready && s.speculative) ++n;
    }
    return n;
}

// ============================== HotExpertCache ==============================

void HotExpertCache::Acc::add(double v) {
    if (n == 0) { min = max = v; } else { min = std::min(min, v); max = std::max(max, v); }
    ++n; sum += v; sumsq += v * v;
}

HotExpertCache::HotExpertCache() = default;

HotExpertCache::~HotExpertCache() {
    // todo-2-30 live wiring: stop the executor's own thread FIRST (it enqueues into the mover queue), so
    // no new speculative work arrives after the mover joins. A no-op when the prefetch stack is inert.
    prefetch_stopping_.store(true);
    prefetch_ev_cv_.notify_all();
    if (prefetch_thread_.joinable()) prefetch_thread_.join();
    stopping_.store(true);
    queue_cv_.notify_all();
    if (mover_.joinable()) mover_.join();
    // note the session end so the executor reports resident-unused-at-end as its own channel (ledger #4).
    // pass-2 (i) B1: BOTH tiers are now tagged — RAM-tier RamEntry.speculative AND VRAM-tier slab
    // Slot.speculative — so the resident-unused channel is COMPLETE (no more honest under-report of the
    // VRAM sub-channel). Counted AFTER the executor thread (no new speculative work) AND the mover
    // (no in-flight promotion can still publish) have joined, so the tally is quiescent and exact. This
    // is what makes the completeness identity hold: used + evicted_unused + dropped_at_mover +
    // resident_unused == issued (every issued speculative move reaches exactly one terminal bucket).
    if (executor_) {
        int resident_unused = 0;
        {
            std::lock_guard<std::mutex> lk(ram_mu_);
            for (const auto & kv : ram_cache_) if (kv.second.speculative) ++resident_unused;
        }
        for (const auto & kv : layers_) resident_unused += kv.second.speculative_resident_count();
        executor_->note_session_end(resident_unused);
    }
    // todo-2-29 (§9.4/D-239 (heatmap persistence)): the production save trigger — the mover has joined, so the policy's
    // heatmap is quiescent. Idempotent (a no-op if the operator already called on_session_end() or
    // if no policy is installed). MUST precede freeing the slabs (it only reads policy-private state).
    on_session_end();
    if (slab_buf_) ggml_backend_buffer_free(slab_buf_);
    if (slab_ctx_) ggml_free(slab_ctx_);
}

// todo-2-29 (§9.4/D-239 (heatmap persistence)): serialize the learned heatmap. No-op when no policy is installed (config 1
// / no FF_KCACHE_HEATMAP), so config 1 is byte-identical and the seam stays a callable no-op.
void HotExpertCache::on_session_end() {
    if (policy_) policy_->save();
}

// todo-2-29 (§2.1/D-238 (placement policy)): the measured-cost context the RosterPolicy predicate reads for
// per_hit_saving_us. per_hit_saving is a per-serve proxy: the hit/miss accumulators are
// per-subgraph-request (not per-assignment), so this is mean(cpu/nvme serve) - mean(gpu-slab serve),
// clamped >= 0 (honest wording, D-238 (placement policy); never a hardcoded constant — the burst supplies real ones).
HotExpertCache::CostMeans HotExpertCache::cost_means() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    CostMeans m;
    m.mean_read_us = read_us_.n ? read_us_.sum / (double) read_us_.n : 0.0;
    m.mean_h2d_us  = h2d_us_.n  ? h2d_us_.sum  / (double) h2d_us_.n  : 0.0;
    m.n_promos     = h2d_us_.n;
    double mmiss = miss_lat_us_.n ? miss_lat_us_.sum / (double) miss_lat_us_.n : 0.0;
    double mhit  = hit_lat_us_.n  ? hit_lat_us_.sum  / (double) hit_lat_us_.n  : 0.0;
    m.per_hit_saving_us = (mmiss > mhit) ? (mmiss - mhit) : 0.0;
    return m;
}

// todo-2-27: the promotion-source witness (the cost_means() additive-accessor precedent). Under
// stats_mu_ (same guard as the counters it reads).
HotExpertCache::PromoSourceStats HotExpertCache::promo_source_stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    PromoSourceStats s;
    s.ram = promo_src_ram_;
    s.nvme = promo_src_nvme_;
    s.ram_fallback = promo_ram_fallback_;
    return s;
}

HotExpertCache::PhaseTrace HotExpertCache::phase_trace_stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    PhaseTrace p;
    p.serves = pt_serves_; p.reload_loads = pt_reload_loads_; p.probe_count = pt_probe_count_;
    p.payload_read_bytes = pt_payload_read_bytes_; p.buffer_copy_bytes = pt_buffer_copy_bytes_;
    p.reload_us_sum = pt_reload_us_sum_; p.compute_us_sum = pt_compute_us_sum_;
    p.prefetch_loads = pt_prefetch_loads_; p.prefetch_read_bytes = pt_prefetch_read_bytes_;
    p.prefetch_copy_bytes = pt_prefetch_copy_bytes_; p.prefetch_us_sum = pt_prefetch_us_sum_;
    p.intercepts = pt_intercepts_; p.intercept_us_sum = pt_intercept_us_sum_;
    return p;
}

static int64_t read_mem_available_bytes();   // todo-2-31 (W2, D-265 (working-set budget)): defined below; used in init()

bool HotExpertCache::init(const std::string & root, const std::string & quant_tag,
                          const std::vector<std::pair<int, int>> & pairs,
                          const char * device, int num_threads, int64_t layer_budget_bytes,
                          const std::vector<std::pair<int, int>> & prewarm,
                          std::string * err,
                          int64_t ram_budget_bytes, bool o_direct) {
    root_ = root; quant_tag_ = quant_tag;
    device_ = (device && std::strcmp(device, "CPU") != 0) ? device : "CPU";
    num_threads_ = num_threads > 0 ? num_threads : 1;
    on_device_ = (device_ != "CPU");
    o_direct_ = o_direct;
    if (layer_budget_bytes <= 0) { *err = "kcache: layer_budget_bytes must be > 0"; return false; }

    // todo-2-31 (W2, D-265 (working-set budget)): resolve the RAM budget's AUTO sentinel + record the working-set
    // arithmetic BEFORE any tier binds. `auto` (kRamBudgetAuto) sizes the budget to the FULL owned
    // working set so a full-model-sweep access pattern never LRU-thrashes: holding the whole owned
    // set resident makes every RAM-tier serve a handle copy (G2), which is the entire steady-state
    // half of the SI-041 fix. Auto that FITS takes the exact config-1 full-resident path (byte-
    // identical); auto that would exceed host MemAvailable FAILS LOUD naming the working set, the
    // box's RAM, and the alternatives — never a silent over-commit / co-resident-head OOM.
    // todo-2-31 (W1, D-267 (phase-trace oracle)): the SI-041 phase-trace timers (byte/serve counters are always on).
    if (const char * pt = std::getenv("FF_KCACHE_PHASE_TRACE")) phase_trace_ = (pt[0] == '1');

    ram_budget_auto_ = (ram_budget_bytes == kRamBudgetAuto);
    host_mem_available_bytes_ = read_mem_available_bytes();
    if (ram_budget_auto_) {
        if (!probe_working_set(pairs, &working_set_full_bytes_, &working_set_anchor_bytes_, err)) return false;
        // A small fixed margin above the payload union (slab/staging headroom); the tier holds the
        // full set regardless, so the margin only matters for the MemAvailable check honesty.
        const int64_t margin = 64LL * 1024 * 1024;   // 64 MiB
        const int64_t want = working_set_full_bytes_ + margin;
        if (host_mem_available_bytes_ > 0 && want > host_mem_available_bytes_) {
            std::ostringstream m;
            m << "kcache: --kcache-ram-budget-bytes=auto needs " << working_set_full_bytes_
              << " bytes to hold the full owned working set (the resident floor), but host "
                 "MemAvailable is only " << host_mem_available_bytes_ << " bytes. This box cannot "
                 "hold the resident floor for this owned set. Alternatives: shrink the owned set "
                 "(fewer layers/experts on this lane), set an explicit smaller "
                 "--kcache-ram-budget-bytes (a DECLARED capacity_limited lane — legal, but it cannot "
                 "back a resident-floor performance claim), or add host RAM / move this owned set "
                 "to a box whose MemAvailable covers the working set. (todo-2-31 W2 / SI-041.)";
            *err = m.str();
            return false;
        }
        // Auto FITS: take the config-1 full-resident path (byte-identical, no partial machinery).
        ram_budget_bytes = 0;
    }

    // todo-2-27: the promotion-SOURCE override (env-only, the 2-29 FF_KCACHE_HEATMAP getenv precedent;
    // NO CLI flag — a diagnostic/measurement knob, not an operator surface). auto (default) = RAM-if-
    // resident-else-NVMe; nvme = force every promotion through the shard-file arm (the A/B BEFORE arm +
    // an emergency revert). Anything else is STRUCTURAL-FATAL naming the knob + the legal values (strict
    // env discipline — a typo must never silently pick a source).
    promo_source_override_ = PromoSourceOverride::Auto;
    if (const char * ps = std::getenv("FF_KCACHE_PROMO_SOURCE")) {
        if      (std::strcmp(ps, "auto") == 0) promo_source_override_ = PromoSourceOverride::Auto;
        else if (std::strcmp(ps, "nvme") == 0) promo_source_override_ = PromoSourceOverride::ForceNvme;
        else {
            *err = std::string("kcache: FF_KCACHE_PROMO_SOURCE=\"") + ps
                 + "\" is not a legal value — must be \"auto\" (RAM-if-resident-else-NVMe) or \"nvme\" "
                   "(force the shard-file arm)";
            return false;
        }
    }

    // todo-2-28 (D-237 (tier model)) + gap-fix-1 (G1/G2): the RAM-tier split. The roster (prewarm
    // order) drives the selection when supplied (roster > id-order — the 2-29 precedence seam).
    // ram_budget<=0 or >= full-set => config 1: cpu_experts_ = ALL pairs, the RAM tier inert,
    // byte-identical to pre-2-28. Otherwise config 2: cpu_experts_ = the per-layer ANCHORS only
    // (the G2 floor); the non-anchor hot set prewarms the DYNAMIC RAM tier below; the remainder
    // starts NVMe-cold and is admitted/evicted at serve time (the G1 live LRU boundary).
    std::vector<std::pair<int, int>> anchor_pairs, hot_nonanchor, cold_pairs;
    if (!select_hot_set(pairs, ram_budget_bytes, &prewarm, &anchor_pairs, &hot_nonanchor,
                        &cold_pairs, err)) return false;
    partial_mode_ = !anchor_pairs.empty();   // select_hot_set emits anchors ONLY when engaged

    // todo-2-31 (W2, D-265 (working-set budget)): record the working-set arithmetic + classify capacity_limited. When a
    // budget was explicitly set (not auto — auto already probed + resolved to 0), select_hot_set has
    // populated layer_expert_bytes_; recompute the totals for the witness. A partial-residency lane
    // (budget < full working set) is CAPACITY_LIMITED: legal, but declared, and it can never back a
    // resident-floor claim — the guard against silently re-shipping the SI-041 thrash config. A loud
    // init WARN carries the exact arithmetic + the number that would stop the thrash.
    configured_ram_budget_ = ram_budget_bytes;
    if (ram_budget_bytes > 0 && working_set_full_bytes_ == 0) {
        // Explicit positive budget path: totals not yet computed. Sum from the just-probed sizes.
        std::unordered_set<int> seen_layer;
        for (const auto & p : pairs) {
            int64_t b = layer_expert_bytes_.count(p.first) ? layer_expert_bytes_[p.first] : 0;
            working_set_full_bytes_ += b;
            if (seen_layer.insert(p.first).second) working_set_anchor_bytes_ += b;
        }
    }
    capacity_limited_ = (ram_budget_bytes > 0 && working_set_full_bytes_ > 0
                         && ram_budget_bytes < working_set_full_bytes_);
    if (capacity_limited_) {
        const int64_t nonanchor = working_set_full_bytes_ - working_set_anchor_bytes_;
        std::fprintf(stderr,
            "kcache WARN (todo-2-31 W2 / SI-041): --kcache-ram-budget-bytes %lld is BELOW the full "
            "owned working set %lld bytes (anchors %lld + non-anchor %lld). This lane is "
            "capacity_limited: a full-model-sweep access pattern will LRU-thrash the RAM tier, and "
            "this lane CANNOT back a resident-floor performance claim. To hold the resident floor set "
            "--kcache-ram-budget-bytes %lld (or =auto) on a box with enough RAM, or accept this "
            "DECLARED capacity_limited tier (it still runs — it just cannot back a resident-floor "
            "claim). host MemAvailable=%lld bytes.\n",
            (long long) ram_budget_bytes, (long long) working_set_full_bytes_,
            (long long) working_set_anchor_bytes_, (long long) nonanchor,
            (long long) working_set_full_bytes_, (long long) host_mem_available_bytes_);
    }

    owned_set_.clear(); anchor_set_.clear();
    if (partial_mode_) {
        for (const auto & p : pairs) owned_set_.insert((long long) p.first * 1000000LL + p.second);
        for (const auto & p : anchor_pairs) anchor_set_.insert((long long) p.first * 1000000LL + p.second);
    }
    // Per-layer owned count (from the FULL owned set) — the VRAM slab capacity cap, so the cold
    // remainder can still be PROMOTED into the slab cache (config 2's NVMe->VRAM path), not just the
    // hot subset. In config 1 owned==resident, so the cap is unchanged (byte-identical).
    std::unordered_map<int, int> owned_per_layer;
    for (const auto & p : pairs) ++owned_per_layer[p.first];

    // CPU miss engine: config 1 = the FULL owned set (exact pre-2-28); config 2 = the anchor floor
    // (Plain so the raw-shard move source + debug paths are robust). todo-2-3a §3c: the mover
    // RE-READS raw shards on every promotion — dropping the page cache after load would turn each
    // promotion into storage I/O. Force drop-after-load OFF here; the global mlock/prefault policy
    // still applies (witnessed via residency_report()).
    cpu_experts_.set_drop_after_load_allowed(false);
    if (!cpu_experts_.load(root, quant_tag, partial_mode_ ? anchor_pairs : pairs,
                           BufferMode::Plain, "CPU", err)) return false;

    // 2-20a: the GPU-slab hit path (compute_over_slabs) copies only per-expert WEIGHT slabs to
    // the device — it does not carry per-component expert biases. A bias-bearing set (gpt-oss /
    // swiglu_oai) would silently miscompute on a cache HIT, so refuse the cache path entirely at
    // init rather than compute wrong numbers on some assignments. The non-cache compute_request
    // path honors bias correctly; wiring bias into the device-slab cache is deferred (2-23 family).
    if (cpu_experts_.has_bias()) {
        *err = "kcache: per-component expert biases (gpt-oss/swiglu_oai) are not wired into the "
               "hot-expert GPU-slab cache path; use the non-cache compute path (2-20a). "
               "Bias in the device-slab cache is a deferred optimization.";
        return false;
    }

    // todo-2-20g gap-fix-2 (R1): ARCH admissibility on the CACHE path — the THIRD dispatch entry. The
    // GPU-slab hit path (compute_over_slabs) computes the neutral expert-FFN over the copied gate/up/down
    // slabs with NO source-arch guard. A prewarmed inadmissible-arch expert (llama4: routing weights
    // applied BEFORE the FFN, so w·FFN(x) != FFN(w·x); or an unknown/typo'd arch) would serve a SILENT
    // wrong compute on a cache HIT while the direct compute_request path correctly fatals (reviewer
    // reproduced rc=0 via a ctypes A/B). Cache mode serves ONLY what it can faithfully compute — reject
    // the inadmissible-arch ExpertSet at init, before any slab is built (same fatal content as the direct
    // path: names the arch + the allowlist + this todo). D-225 (cache is the third dispatch entry).
    {
        std::string awhy;
        if (!ff::kggml::arch_is_reuse_mappable(cpu_experts_.source_arch(), &awhy)) {
            *err = "kcache: source arch not admissible for the cache expert-FFN compute — " + awhy
                 + " (todo-2-20g gap-fix-2 R1: arch fail-loud on ALL THREE dispatch entries; cache mode "
                   "serves only the plain-tuple subset it can faithfully compute).";
            return false;
        }
    }

    // todo-2-20g gap-fix-2 (R2): the CACHE path does not honor the newly ADMITTED scale/clamp axes. The
    // slab hit graph (compute_over_slabs) carries only per-expert gate/up/down WEIGHT slabs — it applies
    // NO per-expert scale mul and NO SwiGLU clamp, so a scale-/clamp-bearing set would compute SILENTLY
    // WRONG on a cache HIT (reviewer reproduced clamp-0.5: cache-vs-direct max_abs_diff 7.9e-4). Extend the
    // fail-loud bias rejection above to these axes — cache mode does not support scale/clamp in v0 (an
    // honest boundary; the non-cache compute_request path serves them correctly). Slab clamp/scale is a
    // deferred optimization (2-23 family), NOT implemented here.
    if (cpu_experts_.has_scale()) {
        *err = "kcache: per-expert scale sidecars are not wired into the hot-expert GPU-slab cache path "
               "(the slab hit graph carries gate/up/down weights only) — cache mode does not support "
               "scale in v0; use the non-cache compute path (todo-2-20g gap-fix-2 R2).";
        return false;
    }
    if (cpu_experts_.has_clamp()) {
        *err = "kcache: SwiGLU clamp is not wired into the hot-expert GPU-slab cache path (the slab hit "
               "graph applies no clamp op) — cache mode does not support clamp in v0; use the non-cache "
               "compute path (todo-2-20g gap-fix-2 R2).";
        return false;
    }

    cpu_compute_ = Compute("CPU", num_threads_);
    if (!cpu_compute_.ok()) { *err = "kcache: CPU miss-compute init failed"; return false; }
    gpu_compute_ = Compute(device_.c_str(), on_device_ ? 0 : num_threads_);
    if (!gpu_compute_.ok()) { *err = "kcache: hit-compute init failed on device '" + device_ + "'"; return false; }
    copy_compute_ = Compute(device_.c_str(), 0);
    if (!copy_compute_.ok()) { *err = "kcache: mover copy-compute init failed on '" + device_ + "'"; return false; }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu_compute_.backend);

    // Pass 1: per-layer slot sizing + create the 3-D slab tensors (no_alloc).
    const std::vector<int> layer_ids = cpu_experts_.layers();
    ggml_init_params sp; sp.mem_buffer = nullptr; sp.no_alloc = true;
    sp.mem_size = ggml_tensor_overhead() * (layer_ids.size() * 3 + 8);
    slab_ctx_ = ggml_init(sp);
    if (!slab_ctx_) { *err = "kcache: slab ggml_init failed"; return false; }

    struct Plan { int layer; int capacity; int64_t slot_bytes; };
    std::vector<Plan> plans;
    for (int L : layer_ids) {
        const LayerTensors * lt = cpu_experts_.get(L);
        if (!lt || !lt->gate || !lt->up || !lt->down) { *err = "kcache: layer " + std::to_string(L) + " missing tensors"; return false; }
        // slot_bytes via allocator-real per-expert alloc size (rounding/alignment aware).
        ggml_init_params pp; pp.mem_buffer = nullptr; pp.no_alloc = true; pp.mem_size = ggml_tensor_overhead() * 4;
        ggml_context * pc = ggml_init(pp);
        ggml_tensor * g1 = ggml_new_tensor_2d(pc, lt->gate->type, lt->gate->ne[0], lt->gate->ne[1]);
        ggml_tensor * u1 = ggml_new_tensor_2d(pc, lt->up->type,   lt->up->ne[0],   lt->up->ne[1]);
        ggml_tensor * d1 = ggml_new_tensor_2d(pc, lt->down->type, lt->down->ne[0], lt->down->ne[1]);
        int64_t slot_bytes = (int64_t) ggml_backend_buft_get_alloc_size(buft, g1)
                           + (int64_t) ggml_backend_buft_get_alloc_size(buft, u1)
                           + (int64_t) ggml_backend_buft_get_alloc_size(buft, d1);
        ggml_free(pc);
        if (slot_bytes <= 0) { *err = "kcache: layer " + std::to_string(L) + " slot_bytes==0"; return false; }
        int capacity = (int) (layer_budget_bytes / slot_bytes);
        // Never allocate more slots than experts OWNED in the layer — a budget above the whole
        // layer's weight is the all-resident case (capacity == owned count), NOT capacity=budget/slot
        // (which would size the slab for a phantom expert count and OOM, e.g. the all-VRAM cell).
        // todo-2-28: cap on the FULL owned count (owned_per_layer), not the RAM-resident count, so a
        // partial-residency cold expert can still be promoted NVMe->VRAM. Config 1: owned==resident.
        int owned_here = owned_per_layer.count(L) ? owned_per_layer[L] : lt->n_present;
        if (capacity > owned_here) capacity = owned_here;
        if (capacity < 1) {
            *err = "kcache: layer " + std::to_string(L) + " budget " + std::to_string(layer_budget_bytes)
                 + " below one slot (" + std::to_string(slot_bytes) + " bytes) — structural";
            return false;
        }
        Slab slab;
        slab.gate = ggml_new_tensor_3d(slab_ctx_, lt->gate->type, lt->gate->ne[0], lt->gate->ne[1], capacity);
        slab.up   = ggml_new_tensor_3d(slab_ctx_, lt->up->type,   lt->up->ne[0],   lt->up->ne[1],   capacity);
        slab.down = ggml_new_tensor_3d(slab_ctx_, lt->down->type, lt->down->ne[0], lt->down->ne[1], capacity);
        char nm[48];
        std::snprintf(nm, sizeof(nm), "kc.L%d.g", L); ggml_set_name(slab.gate, nm);
        std::snprintf(nm, sizeof(nm), "kc.L%d.u", L); ggml_set_name(slab.up, nm);
        std::snprintf(nm, sizeof(nm), "kc.L%d.d", L); ggml_set_name(slab.down, nm);
        slabs_[L] = slab;
        plans.push_back({L, capacity, slot_bytes});
    }

    // Pass 2: allocate all slabs in one device buffer (whole-cache-or-fail, D-b3 semantics).
    slab_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(slab_ctx_, buft);
    if (!slab_buf_) {
        *err = "kcache: slab buffer alloc failed on device '" + device_ + "' (VRAM OOM? — structural, E-BUDGET-OOM)";
        return false;
    }
    // Zero the slabs: UNpopulated slots must decode to VALID quantized zero-blocks. CUDA MMQ
    // (mul_mat_id) tiles over the full ne[2]=capacity expert range and DECODES packed K-quant
    // scale/min indices for planes it may not ultimately use; uninitialized VRAM there yields
    // out-of-range scale indices -> an out-of-bounds shared-memory read -> illegal memory access
    // (observed on the 3090, cache cells only; all-VRAM full-population was unaffected). Zeroed
    // planes are valid and read as 0. (No-op cost paid once at init.)
    ggml_backend_buffer_clear(slab_buf_, 0);
    for (const Plan & p : plans) {
        int64_t allocated = (int64_t) ggml_nbytes(slabs_[p.layer].gate)
                          + (int64_t) ggml_nbytes(slabs_[p.layer].up)
                          + (int64_t) ggml_nbytes(slabs_[p.layer].down);
        layers_.try_emplace(p.layer, p.layer, p.capacity, p.slot_bytes, layer_budget_bytes);
        // Record the real allocated bytes (<= budget).
        (void) allocated;
    }

    // todo-2-28 (D-236 (colibri uring.h reader)/D-237 (tier model)): the NVMe-tier reader for Phase A of every promotion. o_direct_ is
    // off by default (Stage 3 wires the --kcache-o-direct knob). Probes io_uring once; on the WSL2
    // dev box it falls back to positioned pread (witnessed via stats_json "io_engine").
    tier_io_ = std::make_unique<ff::tier::TierIo>(ff::tier::Config{o_direct_, false, nullptr});

    // gap-fix-2 (R3) / gap-fix-4 (CLASS FIX 2): record the per-layer SPEC from the just-validated
    // anchor set — the anchors went through the FULL loader with every set-wide check. Every cold
    // shard loaded later is validated by validate_cold_shard (the loader's own probe + parity vs
    // this spec), so a same-byte-size incompatible cold shard can never reach an anchor-shaped
    // slab or compute under anchor metadata.
    if (partial_mode_) {
        layer_spec_.clear();
        for (int Lx : cpu_experts_.layers()) {
            const LayerTensors * lt = cpu_experts_.get(Lx);
            if (!lt || !lt->gate || !lt->up || !lt->down) { *err = "kcache: anchor layer " + std::to_string(Lx) + " missing tensors (spec)"; return false; }
            LayerSpec sp;
            sp.hidden = cpu_experts_.hidden(); sp.inter = cpu_experts_.inter();
            sp.act = cpu_experts_.activation(); sp.arch = cpu_experts_.source_arch();
            sp.gtype = (int) lt->gate->type; sp.utype = (int) lt->up->type; sp.dtype = (int) lt->down->type;
            sp.gne0 = lt->gate->ne[0]; sp.gne1 = lt->gate->ne[1];
            sp.une0 = lt->up->ne[0];   sp.une1 = lt->up->ne[1];
            sp.dne0 = lt->down->ne[0]; sp.dne1 = lt->down->ne[1];
            layer_spec_[Lx] = sp;
        }
    }

    // gap-fix-1 (G1): prewarm the DYNAMIC RAM tier with the non-anchor hot set, hottest-first
    // (roster order). Each member is a single-expert resident set loaded THROUGH tier_io (the
    // capacity-tier read path — O_DIRECT/engine honored) and R3-validated against the layer spec.
    // push_back in hottest-first order leaves the hottest at the LRU FRONT (MRU, evicted last).
    // Membership is live from here on: a cold serve admits, the coldest non-anchor evicts.
    if (partial_mode_) {
        std::lock_guard<std::mutex> rlk(ram_mu_);
        for (const auto & p : hot_nonanchor) {
            long long key = (long long) p.first * 1000000LL + p.second;
            RamEntry ent;
            int64_t b = layer_expert_bytes_.count(p.first) ? layer_expert_bytes_[p.first] : 0;
            // CLASS FIX 1: the resident charge is a TierCharge — constructed BEFORE the load (the
            // charge covers the impending materialization), credited automatically if the load
            // fails or when the entry is ever evicted. No manual bookkeeping.
            ent.charge = TierCharge(this, b, /*resident*/ true);
            if (!load_single_expert_set(p.first, p.second, &ent.set, err)) return false;
            ram_lru_.push_back(key);
            ent.lru_it = std::prev(ram_lru_.end());
            ram_cache_.emplace(key, std::move(ent));
        }
    }

    // todo-2-29 (§4.4/§4.6/D-238 (placement policy)/D-239 (heatmap persistence)): install the placement policy — ONLY in partial_mode_ with
    // FF_KCACHE_HEATMAP set. Config 1 (full residency) and the un-opted partial path never construct
    // a policy, so admit_predicate_ stays null (always-admit) and the path is byte-identical to 2-28.
    // The policy reads its env HERE (getenv, the FF_KCACHE_LAYER_BYTES / D-169 (cache MODE via env) discipline) — NOT
    // threaded through ffkggml_cache_new_ex, so no ABI-probe edit (gap-fix-1 G7 avoidance). Placement
    // precedence (CLI roster > disk heatmap > burst) is resolved Python-side into `prewarm`; the C++
    // policy owns only the RUNTIME warm-start (ring/cost seed) + the session-end save.
    if (partial_mode_) {
        const char * hm = std::getenv("FF_KCACHE_HEATMAP");
        // review-1 pass-2 (iv): make the prefetch flags SELF-SUFFICIENT — FF_KCACHE_PREFETCH /
        // FF_KCACHE_TARGET_ROSTER construct the placement policy THEMSELVES (the predicate is the sole
        // VRAM gate; the runtime ring is the heatmap predictor's source), so FF_KCACHE_HEATMAP is NO
        // LONGER a hidden prerequisite. Without a heatmap FILE the policy simply has nothing to
        // load/save (the ring still warms live). The heatmap-only path (2-29) is unchanged.
        const char * pf_env0 = std::getenv("FF_KCACHE_PREFETCH");      // off|heatmap|couple|chain
        const char * tr_env0 = std::getenv("FF_KCACHE_TARGET_ROSTER");
        const std::string pf0 = pf_env0 ? pf_env0 : "";
        const bool pf_on0 = (pf0 == "heatmap" || pf0 == "couple" || pf0 == "chain");
        const bool tr_on0 = tr_env0 && tr_env0[0];
        const bool have_hm = hm && hm[0];
        if (have_hm || pf_on0 || tr_on0) {
            int nexp = 0;
            for (const auto & p : pairs) nexp = std::max(nexp, p.second + 1);
            RosterPolicy::Config pcfg;
            if (const char * pt = std::getenv("FF_KCACHE_PROFILE_TOKENS")) {
                char * end = nullptr; long v = std::strtol(pt, &end, 10);
                if (end && *end == '\0' && v >= 0) pcfg.profile_tokens = (int) v;
            }
            // todo-2-30 addendum C (D-247 (waste accounting)): batch-aware admission benefit. OFF unless FF_KCACHE_BATCH_
            // AWARE_ADMIT=1 — byte-identical to 2-29 otherwise (the benefit branch stays disabled).
            if (const char * ba = std::getenv("FF_KCACHE_BATCH_AWARE_ADMIT"); ba && ba[0] == '1') {
                pcfg.batch_aware_admit = true;
                batch_aware_admit_ = true;   // ledger #8: gate the compute-path n_tokens write on this
            }
            std::string mid = std::filesystem::path(root_).filename().string();
            if (mid.empty()) mid = root_;
            policy_ = std::make_unique<RosterPolicy>(this, mid, quant_tag_, nexp, pairs, pcfg);
            // (iv): only bind the heatmap FILE (load/save) when FF_KCACHE_HEATMAP is set. A prefetch-only
            // or roster-only session has no file — the ring warms live, nothing is loaded or persisted.
            if (have_hm) {
                policy_->set_path(hm);
                // G4 (review-1): precedence CLI roster > disk heatmap > burst. When a CLI roster is
                // present (FF_KCACHE_ROSTER), it fully determines placement AND the admission ranking —
                // the C++ policy must NOT warm-start its counts from the disk heatmap (which would feed
                // the admission threshold a competing ranking the roster is meant to override). The policy
                // still SAVES at session end (set_path stays), and the profiling burst governs the VRAM
                // cold-start. So: skip load_file entirely under a roster; otherwise load + honor verdict.
                const char * roster_env = std::getenv("FF_KCACHE_ROSTER");
                const bool roster_present = roster_env && roster_env[0];
                if (!roster_present) {
                    std::string perr;
                    RosterPolicy::LoadVerdict lv = policy_->load_file(&perr);
                    if (lv == RosterPolicy::LoadVerdict::Malformed) {
                        // §4.3: a corrupt file the operator pointed at is an error (fail-fast, roster strictness).
                        *err = "kcache: FF_KCACHE_HEATMAP file malformed — " + perr;
                        policy_.reset();
                        return false;
                    }
                }
            }
            RosterPolicy * pol = policy_.get();
            set_promotion_cost_observer([pol](int L, int e, double r, double h) { pol->on_promotion_cost(L, e, r, h); });
            set_admit_predicate([pol](const AdmitCtx & c) { return pol->admit(c); });

            // ===== todo-2-30 LIVE WIRING (review-1 ledger #1): construct the predictive-prefetch stack
            // ONLY when FF_KCACHE_PREFETCH / FF_KCACHE_TARGET_ROSTER opted in. Otherwise NOTHING here runs
            // — no predictor, no executor, no thread, no own TierIo, and the observer tee below is not
            // installed (the policy keeps the raw observer slot). The inertness law (PO-2). =====
            const char * pf_env = std::getenv("FF_KCACHE_PREFETCH");         // off|heatmap|couple|chain
            const char * tr_env = std::getenv("FF_KCACHE_TARGET_ROSTER");    // static-source path
            const std::string pf = pf_env ? pf_env : "";
            const bool pf_on = (pf == "heatmap" || pf == "couple" || pf == "chain");
            const bool tr_on = tr_env && tr_env[0];
            if (pf_on || tr_on) {
                // Owned pairs + owned VRAM capacities + anchors, from the live config (introspection).
                std::vector<std::pair<int,int>> owned = pairs;
                Budgets budgets;
                for (const auto & kv : layers_) budgets.vram_capacity[kv.first] = kv.second.capacity();
                budgets.ram_budget_bytes = ram_budget_nonanchor_;
                for (const auto & p : anchor_pairs) budgets.ram_anchors[p.first].push_back(p.second);
                // Costs seed the executor's BUILDER floor + ranking only; the PREDICATE (the sole VRAM
                // gate) always uses the live measured §5 chain internally. At init the measured means are
                // 0, so we seed from the policy's structural ESTIMATE (the same conservative floor the
                // policy falls to). The builder floor is honest at every horizon (ledger #3).
                Costs costs;
                CostMeans cm = cost_means();
                costs.read_us   = cm.mean_read_us      > 0 ? cm.mean_read_us      : pcfg.estimate_read_us;
                costs.h2d_us    = cm.mean_h2d_us       > 0 ? cm.mean_h2d_us       : pcfg.estimate_h2d_us;
                costs.saving_us = cm.per_hit_saving_us > 0 ? cm.per_hit_saving_us : pcfg.estimate_saving_us;
                int64_t bpe = 0;
                for (const auto & kv : layer_expert_bytes_) { bpe = kv.second; break; }
                costs.bytes_per_expert = bpe;

                // The predictor (pf selects it; a pure roster source runs with no predictor).
                if (pf == "heatmap") {
                    predictor_.reset(new HeatmapPredictor(pol));
                } else if (pf == "couple" || pf == "chain") {
                    ChainPredictor::Config cc;
                    if (const char * mo = std::getenv("FF_KCACHE_PREFETCH_MIN_PAIR_OBS")) { int v = std::atoi(mo); if (v > 0) cc.min_pair_obs = v; }
                    cc.chain_only = (pf == "chain");
                    predictor_.reset(new ChainPredictor(nexp, owned, cc));
                }
                prefetch_builder_.reset(new GreedyBenefitBuilder());
                // The static roster source (FF_KCACHE_TARGET_ROSTER) — the planner-control on-ramp shape.
                if (tr_on) {
                    std::string rjson, rerr;
                    std::ifstream rf(tr_env);
                    if (rf) { std::ostringstream ss; ss << rf.rdbuf(); rjson = ss.str(); }
                    auto src = std::make_unique<StaticRosterSource>(rjson, nexp, owned, budgets.ram_anchors, &rerr);
                    if (!src->ok()) { *err = "kcache: FF_KCACHE_TARGET_ROSTER — " + rerr; policy_.reset(); return false; }
                    roster_source_.reset(src.release());
                }
                // Executor config from the env knobs. (ii) v1 shares the cache's tier_io_ for speculative
                // RAM reads — thread isolation, not a second ring; a dedicated speculative TierIo is OQ-3.
                PrefetchExecutor::Config ecfg;
                ecfg.bytes_per_expert = bpe;
                if (const char * k = std::getenv("FF_KCACHE_PREFETCH_K"))      { int v = std::atoi(k); if (v > 0) ecfg.prefetch_k = v; }
                if (const char * q = std::getenv("FF_KCACHE_PREFETCH_QUEUE"))  { int v = std::atoi(q); if (v > 0) ecfg.prefetch_queue = v; }
                if (const char * r = std::getenv("FF_KCACHE_REPIN_STEPS"))     { int v = std::atoi(r); if (v >= 0) ecfg.repin_steps = v; }
                prefetch_adapter_.reset(new CachePrefetchTarget(this));
                executor_.reset(new PrefetchExecutor(prefetch_adapter_.get(), predictor_.get(),
                                                     prefetch_builder_.get(), roster_source_.get(),
                                                     owned, budgets, costs, ecfg));
                // THE OBSERVER TEE: the policy observes FIRST, then each constructed predictor; then the
                // decode observation is posted to the executor's own thread (prefill never advances the
                // executor cadence — the observed-steps ruling). ADD-ONLY, predicate-sole-gate.
                Predictor * predp = predictor_.get();
                set_selection_observer([this, pol, predp](int L, const uint32_t * e, int na, int nt) {
                    pol->on_selection(L, e, na, nt);
                    if (predp) predp->on_selection(L, e, na, nt);
                    if (nt <= 1) {   // decode only drives the executor cadence
                        std::lock_guard<std::mutex> lk(prefetch_ev_mu_);
                        prefetch_events_.push_back(L);
                        prefetch_ev_cv_.notify_one();
                    }
                });
                prefetch_thread_ = std::thread([this] { prefetch_loop(); });
            } else {
                // no prefetch: the policy keeps the raw observer slot (byte-identical to 2-29).
                set_selection_observer([pol](int L, const uint32_t * e, int na, int nt) { pol->on_selection(L, e, na, nt); });
            }
        }
    }

    // Start the mover before prewarm so prewarm can go through the same admit/copy/publish path
    // (prewarm is synchronous here so the mover only handles miss-driven promotions).
    mover_ = std::thread([this] { mover_loop(); });

    // Synchronous prewarm, hottest-first. gap-fix-2 item 1: STOP admitting once a layer is full so
    // the HOTTEST `capacity` entries win. (The old code ran every roster entry through admit's LRU
    // path: when the roster exceeded capacity, the earliest/hottest slots were evicted by the
    // later/colder entries, leaving the TAIL resident — [0,1,2,3]@cap2 -> {2,3} not {0,1}.)
    std::unordered_map<int, std::vector<int>> admitted;   // layer -> experts admitted, hottest-first
    for (const auto & pr : prewarm) {
        int L = pr.first, E = pr.second;
        auto lit = layers_.find(L);
        if (lit == layers_.end()) continue;   // missing layer => cold
        LruLayer & lc = lit->second;
        if (lc.stats().residents >= lc.capacity()) continue;   // full: the hottest capacity are in
        if (lc.try_enqueue(E) != LruLayer::Enq::Queued) continue;
        LruLayer::Admit ad = lc.admit(E);
        if (ad.kind != LruLayer::Admit::Reserved) continue;
        std::string cerr;
        bool ok = do_promotion_copy(L, E, ad.slot, &cerr);
        lc.publish(ad.slot, ad.generation, E, ok);
        if (ok) admitted[L].push_back(E);
    }
    // gap-fix-3 item 3: `publish` push_fronts each admit, so processing the roster hottest-first
    // leaves the HOTTEST as LRU (evicted FIRST) — backwards. Re-establish MRU..LRU == hottest-first
    // so the hottest roster expert is MRU (evicted LAST) and the coldest retained is LRU (first).
    for (auto & kv : admitted) {
        auto lit = layers_.find(kv.first);
        if (lit != layers_.end()) lit->second.set_mru_order(kv.second);
    }

    return true;
}

// todo-2-28 (D-237 (tier model)): the promotion tier selector — the 2-27 landing zone. v0 returns Nvme for every
// expert (the status quo source, now read off-lock + batched). 2-27 adds the Ram arm (memcpy from
// resident cpu_experts_) and makes it the default-when-resident. 2-28 leaves the Ram arm stubbed.
HotExpertCache::PromotionSource HotExpertCache::select_promotion_tier(int layer, int expert) const {
    // todo-2-27: RAM-if-resident-else-NVMe. A promotion of a RAM-resident expert copies the resident
    // plane bytes (read_expert_planes_ram) instead of re-parsing + re-reading the shard file; a
    // genuinely cold expert takes the 2-28 NVMe arm.
    //   ForceNvme (FF_KCACHE_PROMO_SOURCE=nvme)   -> Nvme  (the A/B BEFORE arm + an emergency revert)
    //   cpu_experts_ resident (slot_of_expert>=0) -> Ram   (config 1: always; config 2: an anchor) — EXACT
    //   partial_mode_ && ram_cache_ has (L,E)      -> Ram   (a dynamic RAM-tier member) — ADVISORY
    //   else                                       -> Nvme  (genuinely cold: the 2-28 arm)
    // The cpu_experts_ check is EXACT (that set never shrinks). The ram_cache_ check is ADVISORY — the
    // atomic truth is the pin-or-fallback in read_expert_planes_ram/do_promotion_copy (an entry can be
    // evicted between this verdict and the read; the fallback handles it, counted, never wrong bytes).
    if (promo_source_override_ == PromoSourceOverride::ForceNvme) return PromotionSource::Nvme;
    const LayerTensors * lt = cpu_experts_.get(layer);
    if (lt && expert >= 0 && expert < (int) lt->slot_of_expert.size() && lt->slot_of_expert[expert] >= 0)
        return PromotionSource::Ram;
    if (partial_mode_) {
        const long long key = (long long) layer * 1000000LL + expert;
        std::lock_guard<std::mutex> lk(ram_mu_);   // ram_mu_ is mutable — usable from this const path
        if (ram_cache_.count(key)) return PromotionSource::Ram;
    }
    return PromotionSource::Nvme;
}

// todo-2-27: the RAM arm of Phase A. Fill `staging[3]` by COPYING the resident plane bytes instead
// of reading the shard file. NO filesystem I/O; the source bytes were validated at materialization.
// Runs OFF gpu_mu_ (the caller's Phase A). See the header for the full contract.
bool HotExpertCache::read_expert_planes_ram(int layer, int expert, std::vector<uint8_t> staging[3],
                                            bool * resident, std::string * err) {
    *resident = false;
    Slab & slab = slabs_[layer];
    ggml_tensor * dstT[3] = { slab.gate, slab.up, slab.down };
    const char * names[3] = { "ffn_gate", "ffn_up", "ffn_down" };

    // Copy the three planes at `slot` of a source LayerTensors into staging, running the SAME slab-plane
    // type/dims/nbytes guard the NVMe arm runs (kcache.cpp read_expert_planes_nvme) but evaluated on the
    // RESIDENT source tensor. Fires ram_read_probe_ between planes (R-OFFLOCK-RAM). `slot` indexes ne[2].
    auto copy_from = [&](const LayerTensors * lt, int slot) -> bool {
        ggml_tensor * srcT[3] = { lt->gate, lt->up, lt->down };
        for (int w = 0; w < 3; ++w) {
            ggml_tensor * s = srcT[w];
            if (!s) { *err = std::string("kcache move (ram): source plane ") + names[w] + " missing (L"
                         + std::to_string(layer) + " E" + std::to_string(expert) + ")"; return false; }
            size_t plane = (size_t) dstT[w]->nb[2];    // one expert plane == nb[2] for a contiguous 3-D tensor
            // Same guard as the NVMe arm: the source plane's byte length, type, and dims must match the
            // slab plane spec. Fail-loud naming layer/expert/component (structural).
            if ((size_t) s->nb[2] != plane) {
                *err = "kcache move (ram): component " + std::string(names[w]) + " plane " + std::to_string((size_t) s->nb[2])
                     + " != slot plane " + std::to_string(plane) + " (L" + std::to_string(layer) + " E" + std::to_string(expert) + ")";
                return false;
            }
            if (s->type != dstT[w]->type || s->ne[0] != dstT[w]->ne[0] || s->ne[1] != dstT[w]->ne[1]) {
                *err = std::string("kcache move (ram): component ") + names[w] + " type/dims do not match the slab plane spec"
                     + " (type " + std::to_string((int) s->type) + " vs " + std::to_string((int) dstT[w]->type)
                     + ", ne0 " + std::to_string((long long) s->ne[0]) + " vs " + std::to_string((long long) dstT[w]->ne[0])
                     + ", ne1 " + std::to_string((long long) s->ne[1]) + " vs " + std::to_string((long long) dstT[w]->ne[1])
                     + ") — L" + std::to_string(layer) + " E" + std::to_string(expert) + ", structural";
                return false;
            }
            staging[w].resize(plane);
            // Backend-correct plane extraction: the source is a Plain CPU buffer, so this is a memcpy.
            ggml_backend_tensor_get(s, staging[w].data(), (size_t) slot * (size_t) s->nb[2], plane);
            if (ram_read_probe_ && w + 1 < 3) ram_read_probe_();   // between-plane probe (R-OFFLOCK-RAM)
        }
        return true;
    };

    // Source 1 — cpu_experts_ (config 1: every owned expert; config 2: the per-layer anchors). EXACT.
    {
        const LayerTensors * lt = cpu_experts_.get(layer);
        if (lt && expert >= 0 && expert < (int) lt->slot_of_expert.size()) {
            int slot = lt->slot_of_expert[expert];
            if (slot >= 0) {
                if (!copy_from(lt, slot)) return false;
                *resident = true;
                return true;
            }
        }
    }

    // Source 2 — ram_cache_ (config 2 only, partial_mode_). Under ram_mu_: find the key, pin the entry
    // (a PinGuard so an eviction cannot strand it mid-copy), take a shared-state ExpertSet ref, release
    // ram_mu_, then read the three planes from the single-expert set's in-set slot. Do NOT touch the
    // RAM-tier MRU order — a promotion read is transport, not a serve (2-29's policy sees no new signal).
    if (partial_mode_) {
        const long long key = (long long) layer * 1000000LL + expert;
        PinGuard pin_guard;   // RAII: unpins on EVERY exit
        ExpertSet ref;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(ram_mu_);
            auto it = ram_cache_.find(key);
            if (it != ram_cache_.end()) {
                ++it->second.pins;              // PIN: never evicted mid-copy
                pin_guard.arm(this, key);
                ref = it->second.set;           // shared-state copy (one owner via the shared State)
                found = true;
            }
        }
        if (found) {
            const LayerTensors * lt = ref.get(layer);
            if (lt && expert >= 0 && expert < (int) lt->slot_of_expert.size()) {
                int slot = lt->slot_of_expert[expert];   // the in-SET slot
                if (slot >= 0) {
                    if (!copy_from(lt, slot)) return false;   // pin_guard unpins on the false-exit too
                    *resident = true;
                    return true;
                }
            }
        }
        // pin_guard unpins here on the not-found / no-slot path
    }

    // Neither source resident — not an error; the caller falls back to the NVMe arm.
    return true;
}

// todo-2-28 (D-236 (colibri uring.h reader)): Phase-A NVMe read. ONE gguf parse (offsets) + ONE batched tier_io submission
// for all three gate/up/down planes, replacing the old 3x (fopen + gguf_init + fread). Each
// component's byte count is validated against the slab plane (nb[2]) — the exact size guard the
// legacy path enforced. Runs OFF gpu_mu_ (positioned reads; no file-pointer lock).
bool HotExpertCache::read_expert_planes_nvme(int layer, int expert, std::vector<uint8_t> staging[3],
                                             std::string * err) {
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                  root_.c_str(), layer, expert, quant_tag_.c_str());
    ggml_context * meta = nullptr;
    gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
    gguf_context * gg = gguf_init_from_file(fn, ip);
    if (!gg) { *err = std::string("kcache move: cannot read shard ") + fn; return false; }
    const char * names[3] = { "ffn_gate", "ffn_up", "ffn_down" };
    Slab & slab = slabs_[layer];
    ggml_tensor * dstT[3] = { slab.gate, slab.up, slab.down };
    ff::tier::ReadRequest reqs[3];
    bool prepared = true;
    // gap-fix-2 (R3) / gap-fix-3 (pass-3 residue): in partial mode a COLD shard can reach this
    // read without ever passing through the full loader (a roster prewarm straight to VRAM — the
    // reviewer's vector, or a mover promotion). Validate the COMPLETE full-loader axis set against
    // the layer spec via the CLOSED-WORLD validator — including the exact tensor inventory that
    // kills every sidecar axis (the pass-3 escape: a scale-bearing cold shard promoted to Ready
    // because its gate/up/down matched the slab type/dims while the ffn_*_scale sidecars went
    // unchecked; the slab hit graph computes NO scale mul => silent wrong numbers on a hit).
    if (partial_mode_ && !validate_cold_shard(fn, layer, expert, err)) {
        gguf_free(gg);
        if (meta) ggml_free(meta);
        return false;
    }
    for (int w = 0; w < 3; ++w) {
        int64_t idx = gguf_find_tensor(gg, names[w]);
        if (idx < 0) { *err = std::string(fn) + ": missing " + names[w]; prepared = false; break; }
        ggml_tensor * t = ggml_get_tensor(meta, names[w]);
        if (!t) { *err = std::string(fn) + ": meta tensor missing"; prepared = false; break; }
        size_t nbytes = ggml_nbytes(t);
        size_t plane = (size_t) dstT[w]->nb[2];   // one expert plane == nb[2] for a contiguous 3-D tensor
        if (nbytes != plane) {
            *err = "kcache move: component " + std::to_string(w) + " size " + std::to_string(nbytes)
                 + " != slot plane " + std::to_string(plane);
            prepared = false; break;
        }
        // gap-fix-2 (R3): byte length alone admits a same-size incompatible shard into an
        // anchor-shaped slab — also require the component's TYPE and DIMS to match the slab plane
        // (the spec the validated set established). Fail-loud naming the shard + component.
        if (t->type != dstT[w]->type || t->ne[0] != dstT[w]->ne[0] || t->ne[1] != dstT[w]->ne[1]) {
            *err = std::string("kcache move: ") + fn + " component " + names[w]
                 + " type/dims do not match the slab plane spec (type " + std::to_string((int) t->type)
                 + " vs " + std::to_string((int) dstT[w]->type) + ", ne0 " + std::to_string((long long) t->ne[0])
                 + " vs " + std::to_string((long long) dstT[w]->ne[0]) + ", ne1 " + std::to_string((long long) t->ne[1])
                 + " vs " + std::to_string((long long) dstT[w]->ne[1]) + ") — gap-fix-2 R3, structural";
            prepared = false; break;
        }
        size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx);
        staging[w].resize(nbytes);
        reqs[w].offset = (int64_t) off; reqs[w].len = nbytes; reqs[w].dst = staging[w].data(); reqs[w].tag = (uint64_t) w;
    }
    bool ok = prepared && tier_io_ && tier_io_->read_batch(fn, reqs, 3, err);
    gguf_free(gg);
    if (meta) ggml_free(meta);
    return ok;
}

bool HotExpertCache::do_promotion_copy(int layer, int expert, int slot, std::string * err) {
    if (copy_hook_) return copy_hook_(layer, expert, slot);   // test seam

    // ---- Phase A — host read, OFF gpu_mu_ (D-237 (tier model)). Acquire the expert's gate/up/down bytes from
    //      the SELECTED tier into host staging. NO device lock is held across this filesystem I/O
    //      (the pre-2-28 defect's second half). For the NVMe arm this is the batched tier_io read.
    PromotionSource src = select_promotion_tier(layer, expert);

    // todo-2-27 (R-RAM-PIN fallback): a test-only probe fired AFTER the selector verdict, BEFORE the
    // read — R-RAM-PIN evicts the source ram_cache_ entry here to force the selector-to-read TOCTOU
    // window (verdict said Ram, then the entry vanished => read_expert_planes_ram reports resident=false
    // => the NVMe fallback, counted). Null on the deployed path.
    if (promo_pre_read_probe_) promo_pre_read_probe_(layer, expert);

    // CLASS FIX 1: the mover's Phase-A staging is a LIVE-memory actor — one TierCharge for the
    // lifetime of do_promotion_copy (charge on stage, credit on EVERY exit: publish or fail). The
    // peak tracker therefore observes the mover alongside the serve's transient (the pass-4 B3
    // composition), with no manual bookkeeping site.
    // DECLARATION ORDER IS LOAD-BEARING (pass-6): the charge precedes the staging buffers so
    // reverse destruction frees the staging FIRST and credits the charge LAST — the credit never
    // precedes the actual release (same rule as RamEntry / the serve's transient pair).
    TierCharge stage_charge;
    std::vector<uint8_t> staging[3];
    if (partial_mode_) {
        auto bit = layer_expert_bytes_.find(layer);
        if (bit != layer_expert_bytes_.end() && bit->second > 0)
            stage_charge = TierCharge(this, bit->second, /*resident*/ false);
    }

    // test-only: reproduce the pre-2-28 bug (gpu_mu_ held across the read) so R-OFFLOCK's negative
    // has a real failure mode to catch. Released BEFORE Phase B (gpu_mu_ is non-recursive).
    std::unique_lock<std::mutex> bug_lk;
    if (force_lock_across_read_) bug_lk = std::unique_lock<std::mutex>(gpu_mu_);

    auto ta0 = std::chrono::steady_clock::now();
    bool read_ok = false;
    // todo-2-27: which arm actually served the bytes (the verdict `src` is advisory for the Ram case —
    // an eviction between verdict and read degrades to the NVMe arm; `arm_used` is the atomic truth).
    PromotionSource arm_used = PromotionSource::Nvme;
    switch (src) {
        case PromotionSource::Ram: {
            // todo-2-27: promote from the resident tensors (memcpy the planes, no file read). If the
            // (layer,expert) is no longer resident (the selector-to-read TOCTOU window: a ram_cache_
            // entry got evicted between verdict and read), fall back to the NVMe arm — an accidental-
            // eviction race degrades to the old correct path, never fails, never wrong bytes (the same
            // stance as the 2-28 stub's fall-through comment).
            bool resident = false;
            read_ok = read_expert_planes_ram(layer, expert, staging, &resident, err);
            if (read_ok && resident) {
                arm_used = PromotionSource::Ram;
            } else if (read_ok && !resident) {
                // TOCTOU: verdict said Ram, the entry vanished — fall back to NVMe, count it.
                read_ok = read_expert_planes_nvme(layer, expert, staging, err);
                arm_used = PromotionSource::Nvme;
                { std::lock_guard<std::mutex> lk(stats_mu_); ++promo_ram_fallback_; }
            }
            break;
        }
        case PromotionSource::Nvme:
            read_ok = read_expert_planes_nvme(layer, expert, staging, err);
            arm_used = PromotionSource::Nvme;
            break;
    }
    auto ta1 = std::chrono::steady_clock::now();
    double read_us_this = std::chrono::duration<double, std::micro>(ta1 - ta0).count();
    if (read_ok) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        read_us_.add(read_us_this);   // the AGGREGATE (frozen 2-28/2-29 consumers) — blends both arms
        // todo-2-27: per-arm decomposition + the source counters.
        if (arm_used == PromotionSource::Ram) { read_ram_us_.add(read_us_this); ++promo_src_ram_; }
        else                                  { read_nvme_us_.add(read_us_this); ++promo_src_nvme_; }
    }
    if (bug_lk.owns_lock()) bug_lk.unlock();
    if (!read_ok) return false;

    // ---- Phase B — device upload, UNDER gpu_mu_ (D-237 (tier model)). The lock now covers device
    // work ONLY. gap-fix-1 (G6): the lock scope is an explicit BLOCK ending at the last tensor_set —
    // the stats-mutex update and the §9.2 observer CALLBACK run OUTSIDE gpu_mu_ (a slow/blocking
    // observer must never extend the device-lock hold; no nested-lock surface).
    double h2d_us_this = 0.0;
    {
        Slab & slab = slabs_[layer];
        ggml_tensor * dst[3] = { slab.gate, slab.up, slab.down };
        std::lock_guard<std::mutex> gpu_lk(gpu_mu_);   // serialize the H2D with foreground GPU compute
        auto tb0 = std::chrono::steady_clock::now();
        for (int w = 0; w < 3; ++w) {
            size_t plane = (size_t) dst[w]->nb[2];
            size_t offset = (size_t) slot * plane;
            // Buffer-level tensor_set: on CUDA this is cudaMemcpyAsync + cudaStreamSynchronize
            // (ggml-cuda.cu buffer set_tensor) — synchronous, so the copy completes before publish and
            // the hot COMPUTE thread never touches it. Posture: OFF-THREAD guaranteed, separate-stream
            // OVERLAP not claimed (E-MOVE-BLOCKS, spec §5). The bytes are the exact Phase-A staging, so
            // a hit computed after this promotion is bit-for-bit what the old fread promotion produced
            // (R-PROMO-SOURCE); the transport changed, the bytes did not.
            ggml_backend_tensor_set(dst[w], staging[w].data(), offset, plane);
        }
        auto tb1 = std::chrono::steady_clock::now();
        h2d_us_this = std::chrono::duration<double, std::micro>(tb1 - tb0).count();
    }   // gpu_mu_ released HERE (G6)
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        h2d_us_.add(h2d_us_this);
    }
    // §9.2: fire the per-promotion cost observer with the MEASURED read_us + h2d_us (2-29's cost
    // model consumes these). Null by default. OUTSIDE gpu_mu_ AND stats_mu_ (G6).
    if (promo_cost_observer_) promo_cost_observer_(layer, expert, read_us_this, h2d_us_this);
    return true;
}

// gap-fix-1 (G10): install an IN-READ probe by re-creating the tier reader with
// tier::Config::read_probe set — the probe fires DURING the I/O (uring: after submit, before
// reap; pread: before each pread), so R-OFFLOCK observes the lock state while bytes are actually
// in flight. Test-only; call after init(), before any compute (the mover must be idle).
void HotExpertCache::set_tierio_read_probe_for_test(std::function<void()> fn) {
    tier_io_ = std::make_unique<ff::tier::TierIo>(ff::tier::Config{o_direct_, false, std::move(fn)});
}

// todo-2-28 test seams (R-PROMO-SOURCE): the resident slot of an expert + a raw readback of one
// slab plane (device tensor_get) so byte-identity vs the shard file is directly assertable.
int HotExpertCache::debug_slot_of_for_test(int layer, int expert) const {
    auto it = layers_.find(layer);
    if (it == layers_.end()) return -1;
    Lease ls;
    // const_cast: lookup mutates LRU recency/lease bookkeeping (test-only introspection).
    // pass-5 F3 NAMED EXEMPTION (1) from the RAII lease rule: a paired lookup/release on two
    // adjacent lines with no branch between them — an exit cannot interpose (see kcache.h).
    if (const_cast<LruLayer &>(it->second).lookup(expert, &ls)) {
        int slot = ls.slot;
        const_cast<LruLayer &>(it->second).release(ls);
        return slot;
    }
    return -1;
}

bool HotExpertCache::debug_read_slab_plane_for_test(int layer, int slot, int which,
                                                    std::vector<uint8_t> * out, std::string * err) const {
    auto it = slabs_.find(layer);
    if (it == slabs_.end()) { *err = "no slab for layer"; return false; }
    const Slab & slab = it->second;
    ggml_tensor * t = which == 0 ? slab.gate : (which == 1 ? slab.up : slab.down);
    if (!t) { *err = "null slab tensor"; return false; }
    size_t plane = (size_t) t->nb[2];
    out->resize(plane);
    ggml_backend_tensor_get(t, out->data(), (size_t) slot * plane, plane);
    return true;
}

// ---------------- todo-2-28 Stage 2: partial residency (config 2) ----------------

bool HotExpertCache::layer_expert_bytes(int layer, int expert, int64_t * out_bytes, std::string * err) const {
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                  root_.c_str(), layer, expert, quant_tag_.c_str());
    ggml_context * meta = nullptr;
    gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
    gguf_context * gg = gguf_init_from_file(fn, ip);
    if (!gg) { *err = std::string("kcache: cannot read shard for hot-set sizing ") + fn; return false; }
    const char * names[3] = { "ffn_gate", "ffn_up", "ffn_down" };
    int64_t total = 0; bool ok = true;
    for (int w = 0; w < 3; ++w) {
        ggml_tensor * t = ggml_get_tensor(meta, names[w]);
        if (!t) { *err = std::string(fn) + ": missing " + names[w] + " (hot-set sizing)"; ok = false; break; }
        total += (int64_t) ggml_nbytes(t);
    }
    gguf_free(gg); if (meta) ggml_free(meta);
    if (ok) *out_bytes = total;
    return ok;
}

// todo-2-31 (W2, D-265 (working-set budget)): host MemAvailable in bytes (0 if /proc/meminfo is unreadable — the
// validation then declines to fail on it, never a false OOM). Linux-only, matching the v0 target.
static int64_t read_mem_available_bytes() {
    std::ifstream mi("/proc/meminfo");
    if (!mi) return 0;
    std::string line;
    while (std::getline(mi, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            long long kb = 0;
            if (std::sscanf(line.c_str(), "MemAvailable: %lld kB", &kb) == 1 && kb > 0)
                return (int64_t) kb * 1024;
            return 0;
        }
    }
    return 0;
}

// todo-2-31 (W2, D-265 (working-set budget)): the working-set arithmetic. `full` = Σ over every owned pair of its
// layer's per-expert byte size (probed once per owned layer, no payload read); `anchor` = Σ over
// the distinct owned layers of that layer's per-expert bytes (the one-anchor-per-layer floor).
// A UNION of every owned pair's payload footprint, NOT a representative multiplication — layers
// with different shard sizes are summed at their own size. Populates layer_expert_bytes_.
bool HotExpertCache::probe_working_set(const std::vector<std::pair<int, int>> & pairs,
                                       int64_t * full, int64_t * anchor, std::string * err) {
    *full = 0; *anchor = 0;
    if (pairs.empty()) { *err = "kcache: empty owned set (working-set probe)"; return false; }
    std::unordered_map<int, int> layer_rep;   // owned layer -> a representative expert id
    for (const auto & p : pairs) {
        auto it = layer_rep.find(p.first);
        if (it == layer_rep.end() || p.second < it->second) layer_rep[p.first] = p.second;
    }
    layer_expert_bytes_.clear();
    for (const auto & kv : layer_rep) {
        int64_t b = 0;
        if (!layer_expert_bytes(kv.first, kv.second, &b, err)) return false;
        layer_expert_bytes_[kv.first] = b;
        *anchor += b;   // one anchor per owned layer
    }
    for (const auto & p : pairs) *full += layer_expert_bytes_[p.first];
    return true;
}

bool HotExpertCache::select_hot_set(const std::vector<std::pair<int, int>> & pairs, int64_t ram_budget,
                                    const std::vector<std::pair<int, int>> * roster,
                                    std::vector<std::pair<int, int>> * anchors,
                                    std::vector<std::pair<int, int>> * hot_nonanchor,
                                    std::vector<std::pair<int, int>> * cold, std::string * err) {
    anchors->clear(); hot_nonanchor->clear(); cold->clear();
    if (pairs.empty()) { *err = "kcache: empty owned set"; return false; }
    if (ram_budget <= 0) return true;   // config 1: full-resident (no anchors emitted => not engaged)

    std::unordered_set<long long> owned;
    for (const auto & p : pairs) owned.insert((long long) p.first * 1000000LL + p.second);

    // Per-layer expert byte size (uniform within a layer) — probe the lowest owned expert per layer.
    std::unordered_map<int, int> layer_rep;   // layer -> a representative expert id
    for (const auto & p : pairs) {
        auto it = layer_rep.find(p.first);
        if (it == layer_rep.end() || p.second < it->second) layer_rep[p.first] = p.second;
    }
    layer_expert_bytes_.clear();
    int64_t full_total = 0;
    for (const auto & kv : layer_rep) {
        int64_t b = 0;
        if (!layer_expert_bytes(kv.first, kv.second, &b, err)) return false;
        layer_expert_bytes_[kv.first] = b;
    }
    for (const auto & p : pairs) full_total += layer_expert_bytes_[p.first];
    if (ram_budget >= full_total) return true;   // budget covers everything => config 1 (not engaged)

    // Ordered candidates: roster order first (owned pairs only), then the remainder ascending. A
    // layer's FIRST-seen pair is its mandatory anchor (>=1 resident per layer — shapes + miss path).
    std::vector<std::pair<int, int>> order;
    std::unordered_set<long long> placed;
    auto push = [&](int L, int E) {
        long long k = (long long) L * 1000000LL + E;
        if (owned.count(k) && placed.insert(k).second) order.push_back({L, E});
    };
    if (roster) for (const auto & p : *roster) push(p.first, p.second);
    std::vector<std::pair<int, int>> asc = pairs;
    std::sort(asc.begin(), asc.end());
    for (const auto & p : asc) push(p.first, p.second);

    // gap-fix-1 (G2): the anchor floor is BUDGETED, not free. Anchors (first-seen per layer) are
    // charged against ram_budget FIRST; if the anchors ALONE exceed it the load FAILS LOUD naming
    // the minimum viable budget (never a silent multi-layer overshoot — the OOM the knob prevents).
    std::unordered_set<int> anchored;
    int64_t anchor_bytes = 0;
    for (const auto & p : order) {
        if (anchored.insert(p.first).second) { anchors->push_back(p); anchor_bytes += layer_expert_bytes_[p.first]; }
    }
    if (ram_budget < anchor_bytes) {
        const auto & a0 = (*anchors)[0];
        *err = "kcache: --kcache-ram-budget-bytes " + std::to_string(ram_budget)
             + " is below one expert per owned layer (the anchor floor): e.g. layer "
             + std::to_string(a0.first) + " anchor expert " + std::to_string(a0.second) + " is "
             + std::to_string(layer_expert_bytes_[a0.first]) + " bytes; anchors across "
             + std::to_string(anchors->size()) + " layer(s) total " + std::to_string(anchor_bytes)
             + " bytes — minimum viable --kcache-ram-budget-bytes = " + std::to_string(anchor_bytes)
             + " (structural, todo-2-28 R-BUDGET-STRUCTURAL / G2 floor semantics)";
        return false;
    }

    // The NON-ANCHOR budget slice fills hot_nonanchor in order; the rest starts NVMe-cold.
    ram_budget_nonanchor_ = ram_budget - anchor_bytes;
    std::unordered_set<long long> anchor_keys;
    for (const auto & p : *anchors) anchor_keys.insert((long long) p.first * 1000000LL + p.second);
    int64_t used = 0;
    for (const auto & p : order) {
        long long k = (long long) p.first * 1000000LL + p.second;
        if (anchor_keys.count(k)) continue;
        int64_t b = layer_expert_bytes_[p.first];
        if (used + b <= ram_budget_nonanchor_) { hot_nonanchor->push_back(p); used += b; }
        else cold->push_back(p);
    }
    return true;
}

// gap-fix-1 (G1): the cold set is DYNAMIC — owned non-anchor experts not currently RAM-resident.
std::vector<int> HotExpertCache::layer_cold_experts(int layer) const {
    std::vector<int> v;
    if (!partial_mode_) return v;
    long long base = (long long) layer * 1000000LL;
    std::lock_guard<std::mutex> lk(ram_mu_);
    for (long long k : owned_set_) {
        if (k < base || k >= base + 1000000LL) continue;
        if (anchor_set_.count(k)) continue;
        if (ram_cache_.count(k)) continue;
        v.push_back((int) (k - base));
    }
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::pair<int, int>> HotExpertCache::ram_tier_order() const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    std::vector<std::pair<int, int>> v;
    for (long long k : ram_lru_) v.push_back({(int) (k / 1000000LL), (int) (k % 1000000LL)});
    return v;
}

bool HotExpertCache::ram_tier_resident(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    return ram_cache_.count((long long) layer * 1000000LL + expert) > 0;
}

int64_t HotExpertCache::ram_tier_used_bytes() const {
    std::lock_guard<std::mutex> lk(acc_mu_);
    return acc_resident_;
}

int64_t HotExpertCache::ram_tier_budget_bytes() const { return ram_budget_nonanchor_; }

int64_t HotExpertCache::ram_tier_peak_live_bytes() const {
    std::lock_guard<std::mutex> lk(acc_mu_);
    return acc_peak_;
}

int64_t HotExpertCache::ram_tier_transient_serves() const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    return ram_transient_serves_;
}

// gap-fix-1 G3: R-RAM-PIN drain witnesses. Σ pins over ram_cache_ (must drain to 0 once every
// in-flight serve/promotion PinGuard has retired) and acc_live_ (Σ all in-flight charges — must
// return to acc_resident_, the resident-only level, once the mover's staging actor credits back).
int64_t HotExpertCache::debug_ram_pins_total_for_test() const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    int64_t sum = 0;
    for (const auto & kv : ram_cache_) sum += kv.second.pins;
    return sum;
}

int64_t HotExpertCache::debug_acc_live_for_test() const {
    std::lock_guard<std::mutex> lk(acc_mu_);
    return acc_live_;
}

std::vector<int> HotExpertCache::layer_anchor_experts(int layer) const {
    std::vector<int> v;
    long long base = (long long) layer * 1000000LL;
    for (long long k : anchor_set_) if (k >= base && k < base + 1000000LL) v.push_back((int) (k - base));
    std::sort(v.begin(), v.end());
    return v;
}

// gap-fix-4 (CLASS FIX 2 — validator-by-reuse): the ONE cold-shard validator. Step 1 runs the
// LOADER'S OWN single-shard routine (probe_shard_spec -> read_shard_specs — the exact code
// config-1's full load runs per shard), so acceptance semantics match config-1 in BOTH directions
// BY CONSTRUCTION: schema {1,2}, the v1 omitted-layout -> gated_separate defaulting, the
// closed-world tensor inventory, clamp legality, sidecar admission, activation/layout agreement.
// There is NO second enumeration to drift (the 2-20f lesson: reuse the authority, never mirror
// it — pass-4 B1 was exactly such a drift, the re-enumerated validator rejecting valid v1 shards
// the loader accepts). Step 2 applies the CACHE's own two concerns on the parsed spec:
//   (a) cache-admissibility: no bias/scale/clamp/fused/ungated — the SAME axes config-1's cache
//       INIT rejects on a whole set (so config-2's cold boundary equals config-1's set boundary);
//   (b) spec-parity with the recorded layer spec: hidden/inter/activation/arch, per-component
//       type & dims. Identity keys (layer_idx/expert_id) are read-and-DISCARDED, matching the
//       loader exactly (the filename is the identity authority; gap-fix-5 F1 — parity, not more).
// Fail-loud naming the shard + the axis. Runs on BOTH tier arms.
bool HotExpertCache::validate_cold_shard(const std::string & path, int layer, int expert, std::string * err) const {
    auto spit = layer_spec_.find(layer);
    if (spit == layer_spec_.end()) { *err = "kcache tier: no layer spec recorded for layer " + std::to_string(layer); return false; }
    const LayerSpec & sp = spit->second;
    // Step 1 — the loader's OWN acceptance (verbatim error text on rejection).
    ShardSpecSummary ss;
    if (!probe_shard_spec(path, &ss, err)) {
        *err = "kcache tier: cold shard rejected by the loader's own shard validation — " + *err;
        return false;
    }
    auto fail = [&](const std::string & axis, const std::string & what) {
        *err = "kcache tier: cold shard " + path + " (layer " + std::to_string(layer)
             + ", expert " + std::to_string(expert) + ") fails the " + axis
             + " axis of the layer spec — " + what
             + " (gap-fix-4 CLASS FIX 2: loader-accepted but cache-inadmissible or spec-divergent; structural)";
        return false;
    };
    // Step 2a — cache admissibility (the axes config-1's cache init rejects on a whole set).
    if (ss.has_bias)  return fail("bias",  "per-component expert bias sidecars present (cache-inadmissible)");
    if (ss.has_scale) return fail("scale", "per-expert scale sidecars present (cache-inadmissible)");
    if (ss.clamp_limit != 0.0f) return fail("clamp", "SwiGLU clamp present (cache-inadmissible)");
    if (ss.is_fused)  return fail("ffn_layout", "gated_fused layout (the cache admits gated_separate only)");
    if (ss.is_ungated) return fail("ffn_layout", "ungated layout (the cache admits gated_separate only)");
    // Step 2b — spec-parity with the recorded (anchor-derived) layer spec.
    if ((int) ss.hidden != sp.hidden) return fail("hidden_size", std::to_string(ss.hidden) + " != " + std::to_string(sp.hidden));
    if ((int) ss.inter != sp.inter)   return fail("ffn_intermediate_size", std::to_string(ss.inter) + " != " + std::to_string(sp.inter));
    if (ss.act != sp.act)
        return fail("activation", std::string("'") + activation_name(ss.act) + "' != '" + activation_name(sp.act) + "'");
    if (ss.arch != sp.arch) return fail("arch", "'" + ss.arch + "' != '" + sp.arch + "'");
    if (ss.gtype != sp.gtype || ss.gne0 != sp.gne0 || ss.gne1 != sp.gne1) return fail("gate", "type/dims mismatch");
    if (ss.utype != sp.utype || ss.une0 != sp.une0 || ss.une1 != sp.une1) return fail("up", "type/dims mismatch");
    if (ss.dtype != sp.dtype || ss.dne0 != sp.dne0 || ss.dne1 != sp.dne1) return fail("down", "type/dims mismatch");
    // gap-fix-5 (pass-5 F1): NO layer_idx/expert_id identity check here. The loader READS these
    // keys and DISCARDS them (read_shard_specs kggml.cpp:250 — filename is the identity authority;
    // config-1 serves a filename-expert-3/metadata-expert-99 shard), so an identity rejection here
    // was the validator ADDING an axis the loader does not enforce — a parity violation in the
    // accept direction. Parity means EXACTLY what the loader enforces: nothing more, nothing less.
    // The loader's discarded-identity laxness is RECORDED in D-237 (tier model) round-5 as a candidate future
    // tightening for BOTH paths in lockstep (never unilaterally — config-1 compat).
    return true;
}

// gap-fix-1 (G1): one single-expert resident set, loaded THROUGH tier_io (the capacity-tier read
// path — O_DIRECT + io_engine witness honored; byte-identity is R-URING-BYTES). CLASS FIX 2: the
// ONE validator (loader-authority probe + cache parity) runs BEFORE the load, so an inadmissible
// or spec-divergent shard never reaches the loader; there is no post-load re-check to drift.
bool HotExpertCache::load_single_expert_set(int layer, int expert, ExpertSet * out, std::string * err) {
    {
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                      root_.c_str(), layer, expert, quant_tag_.c_str());
        if (!validate_cold_shard(fn, layer, expert, err)) return false;
    }
    out->set_drop_after_load_allowed(false);
    out->set_payload_reader([this](const std::string & path, size_t offset, void * dst, size_t nbytes,
                                   std::string * rerr) {
        ff::tier::ReadRequest rq; rq.offset = (int64_t) offset; rq.len = nbytes; rq.dst = dst; rq.tag = 0;
        return tier_io_ && tier_io_->read_batch(path, &rq, 1, rerr);
    });
    return out->load(root_, quant_tag_, {{layer, expert}}, BufferMode::Plain, "CPU", err);
}

// gap-fix-1 (G1): the RAM/NVMe-tier serve — the REAL NVMe->RAM boundary. Membership is a live
// plain-LRU: a RAM-tier hit touches MRU and serves from the cached resident set (no I/O); a miss
// loads the single-expert set through tier_io and ADMITS it, LRU-evicting the coldest non-anchor
// while over the non-anchor byte budget (the human's "NVMe->processor = LRU; recency alone
// decides" ruling; eviction = drop). Compute: per unique expert one k=1 compute_request over all
// tokens (weight 0 where unused => contributes exactly nothing), then a per-token accumulation in
// RANK order — the add chain matches the reference graph's rank-order adds, so a single-tier
// token is bit-identical to the full-resident compute of the same request.
bool HotExpertCache::compute_ram_tier(int layer_idx, const float * activation, int n_tokens, int hidden,
                                      const uint32_t * expert_id, const float * weight,
                                      const std::vector<std::vector<int>> & tok_ram,
                                      float * ram_partial, std::string * err) {
    // Unique experts in first-observed order.
    std::vector<int> uniq;
    std::unordered_set<int> seen;
    for (int t = 0; t < n_tokens; ++t)
        for (int idx : tok_ram[t]) { int e = (int) expert_id[idx]; if (seen.insert(e).second) uniq.push_back(e); }
    if (uniq.empty()) return true;

    // gap-fix-2 (R1): SEQUENTIAL serve — one expert in flight at a time, NO retained set container.
    // Per expert: pin-or-admit under ram_mu_ (evict-then-allocate; pinned entries never evicted;
    // charge at materialization, credit only at the erase = the actual release), compute its
    // contribution, unpin. If the unpinned victims cannot make room (or the budget has zero
    // non-anchor slots), serve TRANSIENTLY — a bounded one-expert staging set freed before the next
    // expert. Live tier memory <= ram_budget_nonanchor_ + ONE expert at all times (the R1 bound).
    std::unordered_map<int, std::vector<float>> contrib;
    std::vector<uint32_t> ctok((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) ctok[t] = (uint32_t) t;

    // CLASS FIX 1 RAII guards for the serve loop: a PinGuard (a pinned entry can never leak a pin
    // on ANY exit) and a per-iteration TierCharge for the transient staging (credit at scope end =
    // the actual release). The PinGuard is the ONE class-scope definition (kcache.h), shared with
    // read_expert_planes_ram (todo-2-27 hoist — no divergent local copy of a class-rule RAII).

    // todo-2-31 (W1, D-267 (phase-trace oracle)): SI-041 phase-trace — local accumulators flushed once under stats_mu_ at
    // the end (no per-expert lock churn). A MISS serve (admit or transient) re-materializes: +1 probe,
    // +b payload read, +b buffer copy. A HIT increments only serves. `payload_read_bytes` over a warm
    // steady serve set collapsing to ~0 is the oracle that the reload term is deleted (W2/W3).
    int64_t pt_serves = 0, pt_reloads = 0, pt_probes = 0, pt_read = 0, pt_copy = 0;
    double pt_reload_us = 0, pt_compute_us = 0;

    for (int e : uniq) {
        ++pt_serves;
        const long long key = (long long) layer_idx * 1000000LL + e;
        int64_t b = layer_expert_bytes_.count(layer_idx) ? layer_expert_bytes_[layer_idx] : 0;
        // Declaration order matters: the charge is declared BEFORE the set it covers, so it is
        // destroyed AFTER the set — the credit never precedes the actual memory release.
        PinGuard pin_guard;            // RAII: unpins on EVERY exit (success, failure, throw)
        TierCharge transient_charge;   // RAII: the transient staging actor's charge (if taken)
        ExpertSet use_set;             // the ONLY serve-path reference to the expert's weights
        bool transient = false;
        // review-1 pass-2 (i): the LIVE outcome-loop events collected UNDER ram_mu_ and fired to the
        // executor AFTER releasing it (the executor takes its own locks; never call it under ram_mu_).
        bool demand_hit_spec = false;                       // this serve hit a still-speculative entry
        std::vector<std::pair<int,int>> evicted_unused;     // (layer,expert) speculative-unused evictions
        {
            std::lock_guard<std::mutex> lk(ram_mu_);
            auto it = ram_cache_.find(key);
            if (it != ram_cache_.end()) {
                ram_lru_.erase(it->second.lru_it);              // touch MRU
                ram_lru_.push_front(key);
                it->second.lru_it = ram_lru_.begin();
                ++it->second.pins;                              // PIN: never evicted mid-compute
                pin_guard.arm(this, key);
                ++ram_tier_hits_;
                // (i): a demand hit on a speculative entry is a WIN — clear the flag, notify the executor.
                if (it->second.speculative) { it->second.speculative = false; demand_hit_spec = true; }
                use_set = it->second.set;
            } else {
                // EVICT-THEN-ALLOCATE: reclaim unpinned LRU victims until the incoming expert
                // fits. The erase destroys the RamEntry -> its TierCharge credits -> release and
                // credit coincide by construction (no manual bookkeeping).
                auto evict_one_unpinned = [&]() -> bool {
                    for (auto rit = ram_lru_.rbegin(); rit != ram_lru_.rend(); ++rit) {
                        auto vit = ram_cache_.find(*rit);
                        if (vit != ram_cache_.end() && vit->second.pins == 0) {
                            // (i): a speculative-unused victim is a MISPREDICTION — record it for the
                            // executor callback (fired after the lock drops).
                            if (vit->second.speculative) {
                                evicted_unused.push_back({(int)(vit->first / 1000000), (int)(vit->first % 1000000)});
                            }
                            ram_lru_.erase(std::next(rit).base());
                            ram_cache_.erase(vit);              // RamEntry dtor -> TierCharge credit
                            ++ram_evictions_;
                            return true;
                        }
                    }
                    return false;   // only pinned residents remain
                };
                auto resident_now = [&]() -> int64_t { std::lock_guard<std::mutex> alk(acc_mu_); return acc_resident_; };
                while (resident_now() + b > ram_budget_nonanchor_ && evict_one_unpinned()) {}
                if (b > 0 && resident_now() + b <= ram_budget_nonanchor_) {
                    RamEntry ent;
                    // Charge BEFORE the load (the charge covers the impending materialization;
                    // credits automatically if the load fails).
                    ent.charge = TierCharge(this, b, /*resident*/ true);
                    {   // todo-2-31 (W1): the reload term — probe + payload read + fresh-buffer copy.
                        auto t0 = std::chrono::steady_clock::now();
                        if (!load_single_expert_set(layer_idx, e, &ent.set, err)) return false;
                        if (phase_trace_) pt_reload_us += std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count();
                    }
                    ++pt_reloads; ++pt_probes; pt_read += b; pt_copy += b;
                    ++ram_tier_loads_;
                    ent.pins = 1;                               // pinned for THIS serve
                    pin_guard.arm(this, key);
                    use_set = ent.set;
                    ram_lru_.push_front(key);
                    ent.lru_it = ram_lru_.begin();
                    ram_cache_.emplace(key, std::move(ent));
                    ++ram_admits_;
                } else {
                    transient = true;   // budget exhausted by pins / zero-slot budget
                }
            }
        }
        // (i) LIVE OUTCOME LOOP: fire the executor callbacks OFF ram_mu_. This drains the executor's
        // inflight_ (a served/evicted speculative key), so it no longer self-jams at the queue cap.
        if (executor_) {
            if (demand_hit_spec) executor_->note_demand_hit(layer_idx, e, /*was_speculative_resident=*/true, /*was_inflight=*/false);
            for (const auto & le : evicted_unused) executor_->note_eviction(le.first, le.second, /*was_speculative_unused=*/true);
        }
        if (transient) {
            // Bounded ONE-expert staging (the TierCharge + the set die at the end of this
            // iteration, BEFORE the next expert loads) — the same transient actor class as the
            // mover's Phase-A staging. Charge BEFORE the load.
            transient_charge = TierCharge(this, b > 0 ? b : 1, /*resident*/ false);
            {   // todo-2-31 (W1): transient miss serve — the same reload term (no admission).
                auto t0 = std::chrono::steady_clock::now();
                if (!load_single_expert_set(layer_idx, e, &use_set, err)) return false;
                if (phase_trace_) pt_reload_us += std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count();
            }
            ++pt_reloads; ++pt_probes; pt_read += b; pt_copy += b;
            std::lock_guard<std::mutex> lk(ram_mu_);
            ++ram_tier_loads_; ++ram_transient_serves_;
        }

        // Compute this expert's contribution: one k=1 request over ALL tokens (weight where used,
        // else 0 => contributes exactly nothing).
        std::vector<uint32_t> ceid((size_t) n_tokens, (uint32_t) e);
        std::vector<float>    cw((size_t) n_tokens, 0.0f);
        for (int t = 0; t < n_tokens; ++t)
            for (int idx : tok_ram[t]) if ((int) expert_id[idx] == e) cw[t] = weight[idx];
        std::vector<float> v((size_t) hidden * n_tokens, 0.0f);
        {   // todo-2-31 (W1): the k=1 compute phase (exonerated as ~1-2ms; timed for phase-sum closure).
            auto t0 = std::chrono::steady_clock::now();
            if (!compute_request(use_set, cpu_compute_, layer_idx, activation, n_tokens, hidden,
                                 ctok.data(), ceid.data(), cw.data(), n_tokens, v.data(), err)) return false;
            if (phase_trace_) pt_compute_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
        }
        contrib.emplace(e, std::move(v));
        // Scope end: pin_guard unpins; transient_charge credits; use_set dies (the transient
        // staging memory is actually released NOW, before the next expert materializes).
    }

    // todo-2-31 (W1, D-267 (phase-trace oracle)): flush the phase-trace accumulators once (no per-expert lock churn).
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        pt_serves_ += pt_serves; pt_reload_loads_ += pt_reloads; pt_probe_count_ += pt_probes;
        pt_payload_read_bytes_ += pt_read; pt_buffer_copy_bytes_ += pt_copy;
        pt_reload_us_sum_ += pt_reload_us; pt_compute_us_sum_ += pt_compute_us;
    }

    // Per-token accumulation in RANK order (the reference graph's add-chain order).
    for (int t = 0; t < n_tokens; ++t)
        for (int idx : tok_ram[t]) {
            const std::vector<float> & v = contrib.at((int) expert_id[idx]);
            for (int i = 0; i < hidden; ++i)
                ram_partial[(size_t) t * hidden + i] += v[(size_t) t * hidden + i];
        }
    return true;
}

void HotExpertCache::mover_loop() {
    mover_tid_ = std::this_thread::get_id();
    for (;;) {
        PromoKey key;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [this] { return stopping_.load() || !queue_.empty(); });
            if (stopping_.load() && queue_.empty()) return;
            if (queue_.empty()) continue;
            key = queue_.front();
            queue_.pop_front();
            mover_busy_.store(true);
        }
        auto enqueued_at = std::chrono::steady_clock::now();
        // todo-2-30 pass-2 (i) B1: the executor outcome events for THIS dequeued promotion, collected here
        // and fired OFF every LruLayer/queue lock at the bottom of the loop (the RAM-tier outcome-loop
        // discipline: note_* takes the executor's own mu_ — never call it under a cache lock).
        bool spec_dropped = false;                 // an issued speculative promo the mover dropped pre-residency
        int  evicted_spec_expert = -1;             // a speculative-unused victim this admit evicted (waste)
        auto lit = layers_.find(key.layer);
        if (lit != layers_.end()) {
            LruLayer & lc = lit->second;
            if (pinned_.load(std::memory_order_relaxed)) {
                // todo-2-3 F1 (D-199 (pinned mover-drain guard)): the cache was pinned AFTER this
                // promotion was queued. Freeze residency from the toggle onward — DROP the dequeued
                // entry (never admit → never evict), counted as pinned_dropped. compute() already
                // stops enqueuing when pinned (see the miss-enqueue guard below at :~689); this
                // guards the DRAIN side for work queued BEFORE the toggle, so the live-toggle
                // contract ("frozen from the toggle onward") holds even with a warm queue. The
                // deployed path pins before any compute, so the queue is empty and this never fires
                // in production — it exists to make the live toggle honest.
                lc.drop_pending_pinned(key.expert);
                if (key.speculative) spec_dropped = true;   // (B1) drain the executor's inflight_
            } else if (admit_predicate_ && !admit_predicate_(AdmitCtx{
                           key.layer, key.expert,
                           [this]{ std::lock_guard<std::mutex> lk(stats_mu_); return read_us_.n ? read_us_.sum / (double) read_us_.n : 0.0; }(),
                           [this]{ std::lock_guard<std::mutex> lk(stats_mu_); return h2d_us_.n ? h2d_us_.sum / (double) h2d_us_.n : 0.0; }(),
                           lc.stats().residents, lc.capacity(),
                           // addendum C (D-247 (waste accounting)): the TRIGGERING request's batch size, carried WITH the
                           // promotion (ledger #8 — no stale per-layer read; default 1 => inert).
                           key.n_tokens})) {
                // §9.5: the pluggable admission predicate returned "don't admit". A clean skip BEFORE
                // admit() — no slot churn, no eviction. The expert stays CPU/NVMe-served (same
                // numbers); correctness is untouched. Clear the pending reservation so a later miss
                // re-queues cleanly. 2-28's default predicate is null (this branch never taken).
                lc.cancel_pending(key.expert);
                if (key.speculative) spec_dropped = true;   // (B1) drain the executor's inflight_
            } else {
                // todo-2-29 (§2.4): the policy decided admit in the predicate above; it stashed its
                // coldest-by-heatmap victim, which the mover passes here right before admit (single
                // mover thread, one-intercept-in-flight => sequential, no race). -1 when no policy or
                // a free slot exists => pure LRU. (B1): the speculative tag rides the promotion.
                LruLayer::Admit ad = lc.admit(key.expert, policy_ ? policy_->victim_for(key.layer) : -1, key.speculative);
                // (B1): admit may have evicted a speculative-UNUSED victim — a misprediction (fire off-lock).
                if (ad.evicted_speculative_expert >= 0) evicted_spec_expert = ad.evicted_speculative_expert;
                if (ad.kind == LruLayer::Admit::Reserved) {
                    {
                        std::lock_guard<std::mutex> lk(stats_mu_);
                        promo_delay_us_.add(std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - enqueued_at).count());
                    }
                    std::string cerr;
                    bool ok = do_promotion_copy(key.layer, key.expert, ad.slot, &cerr);
                    lc.publish(ad.slot, ad.generation, key.expert, ok, key.speculative);
                    // (B1): a speculative promotion whose copy FAILED never became resident — drain it.
                    if (key.speculative && !ok) spec_dropped = true;
                } else if (key.speculative) {
                    // NoSlot / AlreadyPresent for a speculative promo => it never became a NEW resident
                    // speculative slab this pass — drain the executor's inflight_ (drain-only terminal).
                    spec_dropped = true;
                }
            }
        }
        mover_busy_.store(false);
        queue_cv_.notify_all();
        // (B1) LIVE OUTCOME LOOP (VRAM tier): fire the executor callbacks OFF every cache lock, so its
        // inflight_ drains and a small queue cap never permanently self-jams. note_eviction(unused=true)
        // for a mispredicted speculative eviction (WASTE); note_prefetch_dropped for an issued speculative
        // promo the mover dropped before residency (drain-only). Both are terminal for that key.
        if (executor_) {
            if (evicted_spec_expert >= 0) executor_->note_eviction(key.layer, evicted_spec_expert, /*was_speculative_unused=*/true);
            if (spec_dropped)             executor_->note_prefetch_dropped(key.layer, key.expert);
        }
    }
}

void HotExpertCache::drain_for_test() {
    for (;;) {
        std::unique_lock<std::mutex> lk(queue_mu_);
        if (queue_.empty() && !mover_busy_.load()) return;
        queue_cv_.wait_for(lk, std::chrono::milliseconds(5));
    }
}

// ================= todo-2-30 LIVE WIRING (review-1 ledger #1) =================
// The additive PrefetchTarget verbs the live cache implements. ADD-ONLY (never an eviction from the
// executor's side): removal happens through the substrate's reactive eviction under budget pressure.

// The mover-idle demand-first gate: idle AND the move queue empty => at most ONE speculative promotion
// can ever sit ahead of a demand miss (the structural bound; no priority fields).
bool HotExpertCache::mover_idle_now() const {
    std::lock_guard<std::mutex> lk(queue_mu_);
    return queue_.empty() && !mover_busy_.load();
}

// Speculative VRAM promotion: enqueue into the EXISTING move queue, tagged speculative via the mover's
// own path. The 2-29 admission predicate on the mover is the SOLE VRAM gate (the executor already set
// the expected_hits_hint before calling this). Demand-first is enforced by the executor calling this
// ONLY when mover_idle(); we re-check under the lock to be safe. n_tokens=1 (a speculative promotion is
// not batch-triggered). Returns true if enqueued.
bool HotExpertCache::prefetch_to_vram(int layer, int expert, std::string * err) {
    auto lit = layers_.find(layer);
    if (lit == layers_.end()) { if (err) *err = "prefetch_to_vram: unowned layer"; return false; }
    LruLayer & lc = lit->second;
    // dedup vs resident + pending
    if (lc.try_enqueue(expert) != LruLayer::Enq::Queued) return false;   // already resident/pending
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (pinned_.load(std::memory_order_relaxed)) { lc.cancel_pending(expert); return false; }
    if (queue_.size() >= queue_bound_) { lc.cancel_pending(expert); return false; }
    // demand-first re-check under the lock: if a demand move slipped in, back off (the executor's bound
    // is structural, but the lock closes the tiny window). speculative promotions carry n_tokens=1.
    if (!queue_.empty() || mover_busy_.load()) { lc.cancel_pending(expert); return false; }
    // (B1): tag the promotion speculative so the mover flags the admitted slot + routes its outcome
    // (used/evicted-unused/drop) back to the executor. n_tokens=1 (not batch-triggered).
    queue_.push_back({layer, expert, 1, /*speculative=*/true});
    queue_cv_.notify_one();
    return true;   // the mover's predicate disposes; a decline is a clean skip (LruLayer stays clean)
}

// Speculative NVMe->RAM cold-insert: reuse the SAME evict-then-allocate RAM-tier admit discipline as
// the demand cold-serve (2-28 G1), inserting the entry at the LRU-COLD position (a mispredicted
// prefetch is the next victim). (ii) The read SHARES the cache's tier_io_ (through load_single_expert_
// set); isolation from the demand Phase-A reads is at the THREAD level (this runs on the executor
// thread), the per-instance ring lock serializing them safely — a dedicated speculative ring is OQ-3.
// NEVER evicts anchors/pinned. ADD-ONLY. Only active in partial_mode_ (config 2 — a live RAM tier);
// in config 1 the RAM tier is inert => false.
bool HotExpertCache::prefetch_to_ram(int layer, int expert, std::string * err) {
    if (!partial_mode_) return false;   // config 1: no dynamic RAM tier to prefetch into
    const long long key = (long long) layer * 1000000LL + expert;
    // dedup vs already RAM-resident / anchor
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        if (ram_cache_.count(key)) return false;   // already resident
    }
    if (anchor_set_.count(key)) return false;   // anchors are permanently resident; nothing to prefetch
    int64_t b = layer_expert_bytes_.count(layer) ? layer_expert_bytes_[layer] : 0;
    if (b <= 0) return false;
    // (ii) Load the expert set through load_single_expert_set — the shared cold-load verb (todo-2-27
    // hoist); we USE it, never modify it (additive-only). It reads via the cache's single tier_io_. The
    // speculative read SHARES that ring with the demand reads, but runs on the EXECUTOR thread while the
    // demand Phase-A reads run on the mover/compute threads, so no two reads issue on the same thread;
    // the per-instance ring lock inside tier_io_ serializes them safely (pread: no lock across the
    // syscall; uring: serialized submissions). A dedicated speculative ring is OQ-3. Cold-insert under
    // ram_mu_.
    ExpertSet set;
    {   // todo-2-31 (W1 fix / SI-041): the prefetch materialization — the SAME reload term (probe +
        // payload read + fresh-buffer copy), but paid SPECULATIVELY on the executor thread. Counted
        // SEPARATELY from the serve-path reload so the phase oracle sees work SHIFTED into prefetch,
        // not deleted (a serve-path reload_loads that dropped while prefetch_loads rose is a SHIFT,
        // not a deletion). Byte/load counters always on; the timer only when FF_KCACHE_PHASE_TRACE.
        auto pf0 = std::chrono::steady_clock::now();
        if (!load_single_expert_set(layer, expert, &set, err)) return false;
        std::lock_guard<std::mutex> slk(stats_mu_);
        ++pt_prefetch_loads_; pt_prefetch_read_bytes_ += b; pt_prefetch_copy_bytes_ += b;
        if (phase_trace_) pt_prefetch_us_sum_ += std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - pf0).count();
    }
    // (i): speculative-unused victims this cold-insert itself evicts, fired to the executor after the
    // lock drops (runs on the executor thread; note_eviction touches only inflight_/stats_, never
    // queued_, so it is safe re-entrant to the in-progress drain).
    std::vector<std::pair<int,int>> evicted_unused;
    // pass-2 (i) B2 (D-251 (the PASS-2 gap-fix)): the no-room bail must fire NO executor callback UNDER
    // ram_mu_ — the leaf-order rule (note_* takes the executor's mu_; never call it while holding a cache
    // lock). We record the outcome (raced / no-room) inside the locked scope and fire ALL note_eviction
    // calls AFTER the scope closes. Makes D-251 (the PASS-2 gap-fix)'s off-lock claim literally true.
    bool raced = false, no_room = false;
    {
    std::lock_guard<std::mutex> lk(ram_mu_);
    if (ram_cache_.count(key)) { raced = true; }   // raced a demand admit — drop the speculative load
    else {
    // evict-then-allocate: reclaim unpinned NON-ANCHOR LRU victims (coldest first) until it fits.
    auto resident_now = [&]() -> int64_t { std::lock_guard<std::mutex> alk(acc_mu_); return acc_resident_; };
    auto evict_one = [&]() -> bool {
        for (auto rit = ram_lru_.rbegin(); rit != ram_lru_.rend(); ++rit) {
            auto vit = ram_cache_.find(*rit);
            if (vit != ram_cache_.end() && vit->second.pins == 0) {
                if (vit->second.speculative)
                    evicted_unused.push_back({(int)(vit->first / 1000000), (int)(vit->first % 1000000)});
                ram_lru_.erase(std::next(rit).base());
                ram_cache_.erase(vit);
                ++ram_evictions_;
                return true;
            }
        }
        return false;
    };
    while (resident_now() + b > ram_budget_nonanchor_ && evict_one()) {}
    if (resident_now() + b > ram_budget_nonanchor_) {   // no room without evicting pinned
        no_room = true;
    } else {
    RamEntry ent;
    ent.charge = TierCharge(this, b, /*resident*/ true);
    ent.set = std::move(set);
    ent.speculative = true;   // (i): a prefetched entry is speculative until its first demand hit
    // COLD position: push to the BACK of the LRU (the next victim). A demand hit promotes it to MRU.
    ram_lru_.push_back(key);
    ent.lru_it = std::prev(ram_lru_.end());
    ram_cache_.emplace(key, std::move(ent));
    }   // end not-no_room
    }   // end not-raced
    }   // end ram_mu_ scope
    // (B2 / D-251 (the PASS-2 gap-fix)) OFF ram_mu_: fire every speculative-unused eviction we made (even on the no-room bail).
    if (executor_) for (const auto & le : evicted_unused) executor_->note_eviction(le.first, le.second, true);
    // A raced-or-no-room bail is NOT a successful cold-insert: the caller (drain_queue) treats false as
    // "declined" and never inserts this key into inflight_, so no drain is owed here.
    if (raced || no_room) return false;
    return true;
}

// The executor's OWN thread: it drains observed-layer decode events posted by the observer tee and runs
// the executor's event-driven + periodic reconcile. Runs OFF the compute/mover threads (PO-4: takes no
// lock the demand serve path holds — the verbs above take queue_mu_/ram_mu_ only briefly, per-request).
void HotExpertCache::prefetch_loop() {
    for (;;) {
        int layer;
        {
            std::unique_lock<std::mutex> lk(prefetch_ev_mu_);
            prefetch_ev_cv_.wait(lk, [this] { return prefetch_stopping_.load() || !prefetch_events_.empty(); });
            if (prefetch_stopping_.load() && prefetch_events_.empty()) return;
            if (prefetch_events_.empty()) continue;
            layer = prefetch_events_.front();
            prefetch_events_.pop_front();
        }
        if (executor_) executor_->on_layer_observed(layer);
    }
}

// Build + run the mirror graph over the layer's 3-D VRAM slabs (hit path). ids are CACHE SLOT
// ids (not ascending-resident ids). Mirrors compute_request's graph exactly.
bool HotExpertCache::compute_over_slabs(int layer, const float * activation, int n_tokens, int hidden,
                                        const int32_t * slot_ids, const float * wsel, int k,
                                        float * out, std::string * err) {
    Slab & slab = slabs_[layer];
    std::lock_guard<std::mutex> gpu_lk(gpu_mu_);   // serialize with the mover's H2D (same device)
    const int n_embd = hidden;
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * (size_t) (4 * k + 48) + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { *err = "kcache hit: ggml_init failed"; return false; }
    bool ok = false;
    do {
        ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens); ggml_set_input(cur);
        ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens); ggml_set_input(ids_t);
        ggml_tensor * wsel_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens); ggml_set_input(wsel_t);
        ggml_tensor * up   = ggml_mul_mat_id(ctx, slab.up,   cur, ids_t);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, slab.gate, cur, ids_t);
        ggml_tensor * act = nullptr;
        switch (cpu_experts_.activation()) {
            case Activation::Silu: act = ggml_swiglu_split(ctx, gate, up); break;
            case Activation::Gelu: act = ggml_geglu_split(ctx, gate, up); break;
            case Activation::Relu: act = ggml_reglu_split(ctx, gate, up); break;
        }
        if (!act) { *err = "kcache hit: unresolved activation"; break; }
        ggml_tensor * down = ggml_mul_mat_id(ctx, slab.down, act, ids_t);
        ggml_tensor * weighted = ggml_mul(ctx, down, wsel_t);
        ggml_tensor * moe = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], 0);
        for (int i = 1; i < k; ++i) {
            ggml_tensor * v = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], (size_t) i * weighted->nb[1]);
            moe = ggml_add(ctx, moe, v);
        }
        moe = ggml_cont(ctx, moe); ggml_set_output(moe);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe);
        if (!ggml_gallocr_alloc_graph(gpu_compute_.galloc, gf)) { *err = "kcache hit: gallocr failed"; break; }
        ggml_backend_tensor_set(cur,    activation, 0, (size_t) n_embd * n_tokens * sizeof(float));
        ggml_backend_tensor_set(ids_t,  slot_ids,   0, (size_t) k * n_tokens * sizeof(int32_t));
        ggml_backend_tensor_set(wsel_t, wsel,       0, (size_t) k * n_tokens * sizeof(float));
        if (ggml_backend_graph_compute(gpu_compute_.backend, gf) != GGML_STATUS_SUCCESS) {
            *err = "kcache hit: graph_compute failed"; break;
        }
        ggml_backend_tensor_get(moe, out, 0, (size_t) n_embd * n_tokens * sizeof(float));
        ok = true;
    } while (false);
    ggml_free(ctx);
    return ok;
}

bool HotExpertCache::compute(int layer_idx, const float * activation, int n_tokens, int hidden,
                             const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
                             int n_assignments, float * out, std::string * err) {
    // todo-2-31 (W1 fix / SI-041): the INTERCEPT-WALL timer — phase-sum closure. Accumulates the whole
    // compute() wall (serialize/classify + hit + miss + ram-tier + accumulate + enqueue) on EVERY exit,
    // so A1 can compute reload share = reload_us_sum / intercept_us_sum against the true intercept, not
    // just reload/(reload+compute). The captures below read privates in this (member) scope; the guard
    // only touches the passed pointers (a local class has no special access), so it stays lock-clean.
    struct InterceptWall {
        bool timed; std::mutex * mu; double * us_sum; int64_t * count;
        std::chrono::steady_clock::time_point t0;
        ~InterceptWall() {
            double us = timed ? std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count() : 0.0;
            std::lock_guard<std::mutex> lk(*mu);
            ++*count;                       // the intercept COUNT is always on (closure denominator)
            if (timed) *us_sum += us;       // the wall TIME only under FF_KCACHE_PHASE_TRACE (a timer)
        }
    } _iw{phase_trace_, &stats_mu_, &pt_intercept_us_sum_, &pt_intercepts_,
          std::chrono::steady_clock::now()};
    if (hidden != cpu_experts_.hidden()) {
        *err = "kcache compute: hidden " + std::to_string(hidden) + " != loaded " + std::to_string(cpu_experts_.hidden());
        return false;
    }
    const LayerTensors * lt = cpu_experts_.get(layer_idx);
    if (!lt) { *err = "kcache compute: no experts for layer " + std::to_string(layer_idx); return false; }
    // todo-2-20g gap-fix-2 (R1): belt-and-suspenders arch guard at the compute ENTRY. init() already
    // rejects an inadmissible-arch / scale / clamp set (so this is normally unreachable), but the slab
    // hit path (compute_over_slabs) bypasses compute_request's own arch guard, so re-assert here that the
    // resident set is admissible for the neutral slab compute before any hit/miss dispatch.
    {
        std::string awhy;
        if (!ff::kggml::arch_is_reuse_mappable(cpu_experts_.source_arch(), &awhy)) {
            *err = "kcache compute: source arch not admissible for the cache expert-FFN compute — " + awhy
                 + " (todo-2-20g gap-fix-2 R1: arch fail-loud on the cache dispatch entry).";
            return false;
        }
        if (cpu_experts_.has_scale() || cpu_experts_.has_clamp()) {
            *err = "kcache compute: resident set carries scale/clamp the GPU-slab hit path cannot honor "
                   "— cache mode does not support scale/clamp in v0 (todo-2-20g gap-fix-2 R2).";
            return false;
        }
    }
    auto lit = layers_.find(layer_idx);
    if (lit == layers_.end()) { *err = "kcache compute: no cache layer " + std::to_string(layer_idx); return false; }
    LruLayer & lc = lit->second;
    if (n_tokens <= 0 || n_assignments <= 0) {
        *err = "kcache compute: n_tokens=" + std::to_string(n_tokens)
             + " and n_assignments=" + std::to_string(n_assignments) + " must both be positive";
        return false;
    }
    // SI-055 / D-336 (ragged partial-kcache prefill): a PARTIAL-residency lane that owns an expert SUBSET receives a per-token
    // VARYING assignment count — a token's routed top-k splits across the lanes, so this lane sees
    // only the experts it owns, and n_assignments need NOT be a multiple of n_tokens. (T6:
    // 3612 assignments over a 512-token ubatch on a 468/512-owning lane.) The pre-SI-055 entry
    // asserted a uniform per-token count (n_assignments % n_tokens == 0) and indexed the classifier
    // at the fixed stride t*k+j — the exact hard-reject T6 pp512 hit. We instead derive per-token
    // OFFSETS from the nondecreasing token-major stream (the SAME contract kggml prepare_assignments
    // uses for its 2-39 / D-285 (receiver-local ragged) equal-k bucketing) and let the already-ragged-safe
    // downstream (tok_hit/tok_miss/tok_ram + per-partition max-k padding, and compute_request /
    // compute_ram_tier which each re-bucket) serve variable-k. `uniform_k` stays >0 ONLY for a truly
    // uniform request (every token the same nonzero count) so the uniform-stride fast paths — and
    // their committed byte-exact behavior — are untouched; ragged requests skip them.
    // test-only mutation hook (SI-055 red): restore the pre-fix uniform-count hard-reject.
    if (force_legacy_uniform_stride_for_test_ && (n_assignments % n_tokens) != 0) {
        *err = "kcache compute: n_assignments=" + std::to_string(n_assignments)
             + " not a positive multiple of n_tokens=" + std::to_string(n_tokens);
        return false;
    }
    std::vector<size_t> tok_off((size_t) n_tokens + 1, 0);
    {
        std::vector<size_t> counts((size_t) n_tokens, 0);
        uint32_t prev = 0; bool have_prev = false;
        for (int a = 0; a < n_assignments; ++a) {
            const uint32_t t = token_idx[a];
            if (t >= (uint32_t) n_tokens) {
                *err = "kcache compute: token_idx out of range at " + std::to_string(a)
                     + " (got " + std::to_string(t) + ", n_tokens=" + std::to_string(n_tokens) + ")";
                return false;
            }
            if (have_prev && t < prev) {
                *err = "kcache compute: token_idx not token-major (nondecreasing) at " + std::to_string(a);
                return false;
            }
            prev = t; have_prev = true;
            ++counts[(size_t) t];
        }
        size_t cursor = 0;
        for (int t = 0; t < n_tokens; ++t) { tok_off[(size_t) t] = cursor; cursor += counts[(size_t) t]; }
        tok_off[(size_t) n_tokens] = cursor;   // == n_assignments by construction
    }
    // uniform_k>0 iff every token carries the SAME nonzero count (the only case the uniform-stride
    // fast paths below may run). Ragged (subset-owning) requests leave it 0 -> bucketed/padded paths.
    int uniform_k = ((n_assignments % n_tokens) == 0) ? (n_assignments / n_tokens) : 0;
    if (uniform_k > 0) {
        for (int t = 0; t < n_tokens; ++t)
            if (tok_off[(size_t) t + 1] - tok_off[(size_t) t] != (size_t) uniform_k) { uniform_k = 0; break; }
    }
    const int k = uniform_k;   // valid ONLY on the uniform fast paths (all guarded by uniform_k>0)

    // Validate resident-in-CPU-set + token-major; partition into hit/miss preserving rank order.
    std::vector<char> is_hit(n_assignments, 0);
    std::vector<int>  hit_slot(n_assignments, -1);
    std::vector<Lease> leases; leases.reserve(n_assignments);
    // gap-fix-4 (pass-4 B2): leases MUST be released on EVERY exit. Classification interleaves
    // lookup()/lease acquisition with validation, and the structural early-returns below (token-
    // major violation, unowned expert) used to skip release_all — leaking the lease PERMANENTLY
    // (a leaked pin blocks eviction of that slot until cache destruction; the reviewer reproduced
    // promo_dropped=1/evictions=0 where a fresh cache shows evictions=1/promo_dropped=0). RAII
    // guard: releases whatever is held at scope exit; the explicit release_all() before the
    // miss-enqueue block clears the vector first (idempotent), preserving the pre-existing
    // release-BEFORE-enqueue ordering on the success path (the mover may race admit()).
    struct LeaseGuard {
        LruLayer & lc; std::vector<Lease> & ls;
        ~LeaseGuard() { for (const Lease & l : ls) lc.release(l); ls.clear(); }
    } lease_guard{lc, leases};
    // todo-2-28 + gap-fix-1 (G1): tok_ram is the THIRD partition — the RAM/NVMe-tier (non-anchor)
    // experts of config 2, served by compute_ram_tier (RAM-cached or freshly admitted from NVMe).
    // In config 1 (partial_mode_ == false) it stays empty and the classification below is
    // byte-for-byte the pre-2-28 hit/miss split.
    std::vector<std::vector<int>> tok_hit(n_tokens), tok_miss(n_tokens), tok_ram(n_tokens);
    int pad_hit_slot = -1, pad_miss_expert = -1;
    std::vector<int> unique_misses;   // first-observed order
    std::unordered_set<int> miss_seen;
    std::vector<int> unique_ram;
    std::unordered_set<int> ram_seen;
    int n_hit = 0, n_miss = 0, n_ram = 0;
    // todo-2-30 pass-2 (i) B1: VRAM-tier demand hits on still-speculative slabs (prefetch WINS). Collected
    // here (the lease reports was_speculative, cleared under the LruLayer lock) and fired to the executor
    // AFTER the compute, OFF every cache lock (the executor takes its own mu_). Deduped per expert.
    std::vector<int> spec_vram_hits;
    std::unordered_set<int> spec_vram_seen;

    for (int t = 0; t < n_tokens; ++t) {
        // SI-055 / D-336 (ragged partial-kcache prefill): iterate this token's OWNED assignments via the derived offsets (variable
        // per-token count on a subset-owning partial lane), not a fixed t*k+j stride. token_idx[a]==t
        // is guaranteed for a in [tok_off[t], tok_off[t+1]) by the nondecreasing-count construction
        // above; for a truly uniform request tok_off[t]==t*k so `a` runs 0..n_assignments-1 in the
        // identical order the pre-SI-055 loop used -> byte-identical hit/miss/ram partition + counts.
        for (size_t a = tok_off[(size_t) t]; a < tok_off[(size_t) t + 1]; ++a) {
            const uint32_t e = expert_id[a];
            const bool in_cpu = ((int) e < (int) lt->slot_of_expert.size() && lt->slot_of_expert[e] >= 0);
            // Config 2: any OWNED non-anchor expert is RAM/NVMe-tier-served (dynamically resident
            // or admitted on demand). Not owned (and not in cpu_experts_) stays fail-fast.
            const bool ram_tier = partial_mode_ && !in_cpu
                                && owned_set_.count((long long) layer_idx * 1000000LL + (int) e) > 0;
            if (!in_cpu && !ram_tier) {
                *err = "kcache compute: expert " + std::to_string(e) + " not resident in CPU set for layer "
                     + std::to_string(layer_idx);
                return false;
            }
            // pad_miss_expert pads the CPU miss subgraph (over cpu_experts_), so it must be an
            // expert cpu_experts_ actually holds (config 2: an anchor) — never a tier-served one.
            if (in_cpu && pad_miss_expert < 0) pad_miss_expert = (int) e;
            Lease ls;
            if (lc.lookup((int) e, &ls)) {
                // Slab HIT — serves an anchor OR a promoted tier expert identically (byte-exact).
                is_hit[a] = 1; hit_slot[a] = ls.slot; leases.push_back(ls);
                tok_hit[t].push_back((int) a);
                if (pad_hit_slot < 0) pad_hit_slot = ls.slot;
                // (B1): a hit on a still-speculative slab is a prefetch WIN (the flag just cleared under the
                // lock). Record the expert once; fire note_demand_hit off-lock after the compute.
                if (ls.was_speculative && spec_vram_seen.insert((int) e).second) spec_vram_hits.push_back((int) e);
                ++n_hit;
            } else if (in_cpu) {
                tok_miss[t].push_back((int) a);
                if (!miss_seen.count((int) e)) { miss_seen.insert((int) e); unique_misses.push_back((int) e); }
                ++n_miss;
            } else {
                // RAM/NVMe tier — served by compute_ram_tier (cached-or-admit, the live boundary).
                tok_ram[t].push_back((int) a);
                if (!ram_seen.count((int) e)) { ram_seen.insert((int) e); unique_ram.push_back((int) e); }
                ++n_ram;
            }
        }
    }

    // §9.1: fire the per-token selection observer with the RAW assignments (heatmap source). Once
    // per request, after the token-major partition is validated. Null by default (zero cost).
    if (selection_observer_) selection_observer_(layer_idx, expert_id, n_assignments, n_tokens);
    // review-1 ledger #8 (the inertness fix): the n_tokens for the mover's AdmitCtx now rides the
    // PromoKey at enqueue time (below), associated with the QUEUED promotion — NOT a per-layer slot
    // overwritten here on every compute(). This removes BOTH the stale batch-read at the compute->mover
    // boundary AND the unconditional queue_mu_ lock+write per compute (the flags-off path takes no such
    // lock now — byte-identical at the locking level to pre-2-30).

    // pass-5 F3 NAMED EXEMPTION (2) from the RAII lease rule: the SUCCESS-path early release,
    // preserving the pre-2-28 release-BEFORE-enqueue ordering; idempotent (clears the vector), so
    // the LeaseGuard above still backstops every exit as a no-op after it (see kcache.h).
    auto release_all = [&] { for (const Lease & l : leases) lc.release(l); leases.clear(); };

    // The SILENT-corruption guard for EVERY GPU-slab op (all-hit AND mixed). Every emitted plane
    // id must be: in [0,capacity); READY; and DISTINCT within its token. A repeat is a crash on
    // the Ampere MMQ path and silent garbage on the repeat-tolerant MMVQ path; a non-Ready plane
    // is a torn/stale slab read — all are wrong numbers, so reject fail-fast.
    // (D-174 (distinct-plane padding); gap-fix-3 item 2 adds the Ready check.)
    //   READY is checked against the LEASED-SLOT SNAPSHOT (`leased_ready`), NOT a separate unlocked
    //   LruLayer query: `leases` holds one lease per hit assignment, a lease is granted only on a
    //   Ready slot and pins it against eviction for this request, so a slot in the snapshot is
    //   provably Ready for the whole compute — race-free by construction. Every legit emitted id
    //   (real hits + distinct pads drawn from the hit pool) is a leased slot.
    const int cap = lc.capacity();
    std::unordered_set<int> leased_ready;
    for (const Lease & l : leases) leased_ready.insert(l.slot);
    auto check_plane_ids = [&](const int32_t * ids, int kk) -> bool {
        for (int t = 0; t < n_tokens; ++t) {
            std::unordered_set<int> chk;
            for (int j = 0; j < kk; ++j) {
                int id = ids[(size_t) t * kk + j];
                if (id < 0 || id >= cap) {
                    *err = "kcache hit: out-of-range plane id " + std::to_string(id)
                         + " in token " + std::to_string(t) + " (cap=" + std::to_string(cap) + ")";
                    return false;
                }
                if (!leased_ready.count(id)) {
                    *err = "kcache hit: plane id " + std::to_string(id) + " in token " + std::to_string(t)
                         + " is NOT a Ready (leased) plane";
                    return false;
                }
                if (!chk.insert(id).second) {
                    *err = "kcache hit: non-distinct plane id " + std::to_string(id)
                         + " in token " + std::to_string(t);
                    return false;
                }
            }
        }
        return true;
    };

    bool ok = false;
    auto tstart = std::chrono::steady_clock::now();

    if (partial_mode_ && n_ram > 0) {
        // todo-2-28 combined partial-residency path (gap-fix-1 G1): slab hit_partial + anchor-CPU
        // miss_partial + RAM/NVMe-tier ram_partial, summed. Reached ONLY in config 2 with
        // tier-served experts; config 1 (partial_mode_ == false) never enters here — the fast
        // paths / mixed branch below are byte-for-byte the pre-2-28 code. The hit/miss subgraphs
        // mirror the mixed branch exactly (same distinct-plane padding, same check_plane_ids);
        // ram_partial is the live-boundary serve (RAM-cached or admit-from-NVMe via tier_io).
        int k_hit = 0, k_miss = 0, k_ram = 0;
        for (int t = 0; t < n_tokens; ++t) {
            k_hit  = std::max(k_hit,  (int) tok_hit[t].size());
            k_miss = std::max(k_miss, (int) tok_miss[t].size());
            k_ram  = std::max(k_ram,  (int) tok_ram[t].size());
        }
        std::vector<float> hit_partial((size_t) hidden * n_tokens, 0.0f);
        std::vector<float> miss_partial((size_t) hidden * n_tokens, 0.0f);
        std::vector<float> ram_partial((size_t) hidden * n_tokens, 0.0f);
        bool ok_hit = true, ok_miss = true, ok_ram = true;
        if (k_hit > 0) {
            (void) pad_hit_slot;
            std::vector<int32_t> pool;
            { std::unordered_set<int> seen;
              for (int t = 0; t < n_tokens; ++t)
                  for (int idx : tok_hit[t]) { int s = hit_slot[idx]; if (seen.insert(s).second) pool.push_back(s); } }
            std::vector<int32_t> ids((size_t) k_hit * n_tokens, 0);
            std::vector<float>   ws((size_t) k_hit * n_tokens, 0.0f);
            for (int t = 0; t < n_tokens; ++t) {
                std::unordered_set<int> used; int col = 0;
                for (int idx : tok_hit[t]) { size_t dst = (size_t) t * k_hit + col; ids[dst] = hit_slot[idx]; ws[dst] = weight[idx]; used.insert(hit_slot[idx]); ++col; }
                size_t pi = 0;
                for (; col < k_hit; ++col) {
                    while (pi < pool.size() && used.count(pool[pi])) ++pi;
                    int pad = (pi < pool.size()) ? pool[pi++] : -1;
                    ids[(size_t) t * k_hit + col] = pad; ws[(size_t) t * k_hit + col] = 0.0f;
                    if (pad >= 0) used.insert(pad);
                }
            }
            ok_hit = check_plane_ids(ids.data(), k_hit);
            if (ok_hit) {
                auto h0 = std::chrono::steady_clock::now();
                ok_hit = compute_over_slabs(layer_idx, activation, n_tokens, hidden, ids.data(), ws.data(), k_hit, hit_partial.data(), err);
                if (ok_hit) { std::lock_guard<std::mutex> lk(stats_mu_);
                              hit_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count()); }
            }
        }
        if (ok_hit && k_miss > 0) {
            std::vector<uint32_t> mtok((size_t) k_miss * n_tokens);
            std::vector<uint32_t> meid((size_t) k_miss * n_tokens, (uint32_t) (pad_miss_expert < 0 ? 0 : pad_miss_expert));
            std::vector<float>    mw((size_t) k_miss * n_tokens, 0.0f);
            for (int t = 0; t < n_tokens; ++t)
                for (int j = 0; j < k_miss; ++j) {
                    size_t dst = (size_t) t * k_miss + j; mtok[dst] = (uint32_t) t;
                    if (j < (int) tok_miss[t].size()) { size_t src = tok_miss[t][j]; meid[dst] = expert_id[src]; mw[dst] = weight[src]; }
                }
            auto m0 = std::chrono::steady_clock::now();
            ok_miss = compute_request(cpu_experts_, cpu_compute_, layer_idx, activation, n_tokens, hidden,
                                      mtok.data(), meid.data(), mw.data(), (int) mtok.size(), miss_partial.data(), err);
            if (ok_miss) { std::lock_guard<std::mutex> lk(stats_mu_);
                           miss_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m0).count()); }
        }
        if (ok_hit && ok_miss && k_ram > 0) {
            auto c0 = std::chrono::steady_clock::now();
            ok_ram = compute_ram_tier(layer_idx, activation, n_tokens, hidden, expert_id, weight, tok_ram, ram_partial.data(), err);
            if (ok_ram) { std::lock_guard<std::mutex> lk(stats_mu_);
                          miss_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count()); }
        }
        ok = ok_hit && ok_miss && ok_ram;
        if (ok) for (size_t i = 0; i < (size_t) hidden * n_tokens; ++i) out[i] = hit_partial[i] + miss_partial[i] + ram_partial[i];
    } else if (n_miss == 0 && uniform_k > 0) {
        // all-hit fast path: one device graph over slabs with the original uniform k. SI-055
        // D-336 (ragged partial-kcache prefill): guarded on uniform_k>0 — a RAGGED all-hit request (subset lane, every owned
        // expert slab-resident, but a per-token-varying count) cannot use the fixed t*k+j stride,
        // so it falls through to the mixed branch below, whose tok_hit[t] + per-partition max-k
        // padding is already ragged-safe. Uniform requests are byte-identical to the committed path.
        std::vector<int32_t> ids((size_t) k * n_tokens);
        std::vector<float>   ws((size_t) k * n_tokens);
        for (int t = 0; t < n_tokens; ++t)
            for (int j = 0; j < k; ++j) { size_t a = (size_t) t * k + j; ids[a] = hit_slot[a]; ws[a] = weight[a]; }
        ok = check_plane_ids(ids.data(), k);   // gap-fix-2 item 6: symmetric distinctness guard
        if (ok)
        ok = compute_over_slabs(layer_idx, activation, n_tokens, hidden, ids.data(), ws.data(), k, out, err);
        if (ok) { std::lock_guard<std::mutex> lk(stats_mu_);
                  hit_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tstart).count()); }
    } else if (n_hit == 0) {
        // all-miss fast path: exact whole-set CPU graph.
        ok = compute_request(cpu_experts_, cpu_compute_, layer_idx, activation, n_tokens, hidden,
                             token_idx, expert_id, weight, n_assignments, out, err);
        if (ok) { std::lock_guard<std::mutex> lk(stats_mu_);
                  miss_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tstart).count()); }
    } else {
        // Mixed: padded uniform-k hit subgraph (slots) + padded uniform-k miss subgraph (compute_request), summed.
        int k_hit = 0, k_miss = 0;
        for (int t = 0; t < n_tokens; ++t) { k_hit = std::max(k_hit, (int) tok_hit[t].size()); k_miss = std::max(k_miss, (int) tok_miss[t].size()); }
        std::vector<float> hit_partial((size_t) hidden * n_tokens, 0.0f);
        std::vector<float> miss_partial((size_t) hidden * n_tokens, 0.0f);
        bool ok_hit = true, ok_miss = true;
        if (k_hit > 0) {
            // DISTINCT-PLANE PADDING (gap-fix-1 Step 2, D-174 (distinct-plane padding)). The Ampere (sm_86) MMQ
            // `mul_mat_id` kernel (Q4_K) illegal-accesses on a REPEATED plane id within a token
            // (root cause E1-E5 on the 3090; bs>=9 prefill rides MMQ, bs=1 decode rides the
            // repeat-tolerant MMVQ — a decode-only test hides it). The old pad filled every short
            // column with a single repeated `pad_hit_slot`. Instead pad each short token's columns
            // with DISTINCT Ready planes it does not already use (weight 0 => they contribute
            // exactly nothing and are discarded in the sum). Pool = the distinct Ready slots
            // referenced anywhere in this request; |pool| >= k_hit because the max-hit token
            // supplies k_hit distinct slots. (void) pad_hit_slot — retired.
            (void) pad_hit_slot;
            std::vector<int32_t> pool;
            { std::unordered_set<int> seen;
              for (int t = 0; t < n_tokens; ++t)
                  for (int idx : tok_hit[t]) { int s = hit_slot[idx]; if (seen.insert(s).second) pool.push_back(s); } }
            std::vector<int32_t> ids((size_t) k_hit * n_tokens, 0);
            std::vector<float>   ws((size_t) k_hit * n_tokens, 0.0f);
            for (int t = 0; t < n_tokens; ++t) {
                std::unordered_set<int> used;
                int col = 0;
                for (int idx : tok_hit[t]) {                       // real hits (distinct experts -> distinct slots)
                    size_t dst = (size_t) t * k_hit + col;
                    ids[dst] = hit_slot[idx]; ws[dst] = weight[idx]; used.insert(hit_slot[idx]); ++col;
                }
                size_t pi = 0;
                for (; col < k_hit; ++col) {                       // distinct-plane pad, weight 0
                    int pad;
                    if (force_pad_slot_ >= 0) {
                        pad = force_pad_slot_;                      // test-only: a range-valid NON-Ready pad (Ready guard must fire)
                    } else if (force_pad_repeat_ && !pool.empty()) {
                        pad = pool[0];                              // test-only: the pre-fix repeated pad (distinct guard must fire)
                    } else {
                        while (pi < pool.size() && used.count(pool[pi])) ++pi;
                        pad = (pi < pool.size()) ? pool[pi++] : -1; // -1 => the backstop assert fires
                    }
                    ids[(size_t) t * k_hit + col] = pad; ws[(size_t) t * k_hit + col] = 0.0f;
                    if (pad >= 0) used.insert(pad);
                }
            }
            // Backstop assert (D-174 (distinct-plane padding) / E-CACHE-NUM companion) — the same
            // symmetric guard as the all-hit path (gap-fix-2 item 6): every emitted plane id in
            // [0,capacity), Ready (pool + hits are Ready slots), DISTINCT per token.
            ok_hit = check_plane_ids(ids.data(), k_hit);
            if (ok_hit) {
                auto h0 = std::chrono::steady_clock::now();
                ok_hit = compute_over_slabs(layer_idx, activation, n_tokens, hidden, ids.data(), ws.data(), k_hit, hit_partial.data(), err);
                if (ok_hit) { std::lock_guard<std::mutex> lk(stats_mu_);
                              hit_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count()); }
            }
        }
        if (ok_hit && k_miss > 0) {
            std::vector<uint32_t> mtok((size_t) k_miss * n_tokens);
            std::vector<uint32_t> meid((size_t) k_miss * n_tokens, (uint32_t) (pad_miss_expert < 0 ? 0 : pad_miss_expert));
            std::vector<float>    mw((size_t) k_miss * n_tokens, 0.0f);
            for (int t = 0; t < n_tokens; ++t)
                for (int j = 0; j < k_miss; ++j) {
                    size_t dst = (size_t) t * k_miss + j; mtok[dst] = (uint32_t) t;
                    if (j < (int) tok_miss[t].size()) { size_t src = tok_miss[t][j]; meid[dst] = expert_id[src]; mw[dst] = weight[src]; }
                }
            auto m0 = std::chrono::steady_clock::now();
            ok_miss = compute_request(cpu_experts_, cpu_compute_, layer_idx, activation, n_tokens, hidden,
                                      mtok.data(), meid.data(), mw.data(), (int) mtok.size(), miss_partial.data(), err);
            if (ok_miss) { std::lock_guard<std::mutex> lk(stats_mu_);
                           miss_lat_us_.add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m0).count()); }
        }
        ok = ok_hit && ok_miss;
        if (ok) for (size_t i = 0; i < (size_t) hidden * n_tokens; ++i) out[i] = hit_partial[i] + miss_partial[i];
    }

    release_all();
    // (B1) LIVE OUTCOME LOOP (VRAM tier): fire the speculative-WIN callbacks OFF every cache lock. A
    // demand hit that landed on a speculatively-promoted slab drains the executor's inflight_ (used). Done
    // on BOTH the success and failure path — the hit genuinely occurred regardless of the aggregate ok.
    if (executor_) for (int e : spec_vram_hits) executor_->note_demand_hit(layer_idx, e, /*was_speculative_resident=*/true, /*was_inflight=*/false);
    if (!ok) return false;

    // Enqueue unique misses off the hot path (bounded queue; coalesced by pending).
    // todo-2-3 (D-197 (pinned static-residency mode)): in pinned/static-residency mode the
    // prewarmed roster is FROZEN — misses were already served on the CPU above; we simply never
    // feed the move queue, so no admission/eviction ever churns the resident set. (The named,
    // deployable form of the cache-static bench path's set_queue_bound_for_test(0).)
    if (!pinned_.load(std::memory_order_relaxed)) {
        // todo-2-28: unique_ram rides the SAME promotion queue as unique_misses. A tier expert
        // promotes NVMe->VRAM via the mover's Phase A (select_promotion_tier -> Nvme -> tier_io);
        // once slab-resident it serves from the hit path (byte-exact), and the transient NVMe serve
        // is only the cold-until-promoted fallback. The RAM set is NEVER a mandatory promotion
        // intermediary (do-not-preclude §9.6b: direct NVMe->staging->slab stays structurally intact).
        auto enqueue = [&](int e) {
            if (lc.try_enqueue(e) != LruLayer::Enq::Queued) return;
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (queue_.size() >= queue_bound_) { lc.cancel_pending(e); return; }
            // ledger #8: carry THIS request's n_tokens with the promotion (only when batch-aware is on;
            // else it stays the default 1 => byte-identical). No stale per-layer overwrite.
            queue_.push_back({layer_idx, e, batch_aware_admit_ ? n_tokens : 1});
            queue_cv_.notify_one();
        };
        for (int e : unique_misses) enqueue(e);
        for (int e : unique_ram) enqueue(e);
    }
    return true;
}

LayerStats HotExpertCache::layer_stats(int layer) const {
    auto it = layers_.find(layer);
    if (it == layers_.end()) return LayerStats{};
    return it->second.stats();
}

std::vector<int> HotExpertCache::layer_resident_experts(int layer) const {
    auto it = layers_.find(layer);
    if (it == layers_.end()) return {};
    return it->second.resident_experts();
}

std::vector<int> HotExpertCache::layer_lru_order(int layer) const {
    auto it = layers_.find(layer);
    if (it == layers_.end()) return {};
    return it->second.lru_order();
}

static void acc_json(std::ostringstream & o, const char * name, const HotExpertCache::Acc & a);

std::string HotExpertCache::stats_json() const {
    std::ostringstream o;
    o << "{\"device\":\"" << device_ << "\",\"layers\":[";
    bool first = true;
    // layers_ is unordered; emit ascending for deterministic evidence.
    std::vector<int> ls; ls.reserve(layers_.size());
    for (const auto & kv : layers_) ls.push_back(kv.first);
    std::sort(ls.begin(), ls.end());
    for (int L : ls) {
        LayerStats s = layers_.at(L).stats();
        double hr = s.lookups > 0 ? (double) s.ready_hits / (double) s.lookups : 0.0;
        if (!first) o << ",";
        first = false;
        o << "{\"layer\":" << L
          << ",\"budget_bytes\":" << s.budget_bytes
          << ",\"slot_bytes\":" << s.slot_bytes
          << ",\"allocated_bytes\":" << s.allocated_bytes
          << ",\"capacity\":" << s.capacity
          << ",\"residents\":" << s.residents
          << ",\"lookups\":" << s.lookups
          << ",\"ready_hits\":" << s.ready_hits
          << ",\"cold_misses\":" << s.cold_misses
          << ",\"pending_or_loading_misses\":" << s.pending_misses
          << ",\"hit_rate\":" << hr
          << ",\"evictions\":" << s.evictions
          << ",\"promo_queued\":" << s.promo_queued
          << ",\"promo_deduped\":" << s.promo_deduped
          << ",\"promo_dropped\":" << s.promo_dropped
          << ",\"pinned_dropped\":" << s.pinned_dropped
          << ",\"promo_started\":" << s.promo_started
          << ",\"promo_completed\":" << s.promo_completed
          << ",\"promo_failed\":" << s.promo_failed << "}";
    }
    o << "],\"latency_us\":{";
    std::lock_guard<std::mutex> lk(stats_mu_);
    acc_json(o, "cpu_miss", miss_lat_us_); o << ",";
    acc_json(o, "gpu_hit", hit_lat_us_); o << ",";
    acc_json(o, "promo_queue_delay", promo_delay_us_); o << ",";
    acc_json(o, "h2d", h2d_us_); o << ",";
    // todo-2-28 (D-237 (tier model)): Phase-A host-read wall-time (OFF gpu_mu_), separate from h2d (Phase-B,
    // UNDER gpu_mu_). The gpu_mu_ hold delta is read+H2D (pre-2-28) -> H2D-only (post-2-28).
    acc_json(o, "phase_a_read", read_us_);   // the AGGREGATE (2-28/2-29 consumers) — blends both arms
    // todo-2-27: the per-arm decomposition (additive; the aggregate above is unchanged).
    o << ","; acc_json(o, "phase_a_read_ram", read_ram_us_);
    o << ","; acc_json(o, "phase_a_read_nvme", read_nvme_us_);
    o << "}";
    // todo-2-27: the promotion-source witness — mode (auto|nvme) + the per-arm counters.
    o << ",\"promotion_source\":{\"mode\":\""
      << (promo_source_override_ == PromoSourceOverride::ForceNvme ? "nvme" : "auto") << "\""
      << ",\"ram\":" << promo_src_ram_
      << ",\"nvme\":" << promo_src_nvme_
      << ",\"ram_fallback\":" << promo_ram_fallback_ << "}";
    // todo-2-28 (D-236 (colibri uring.h reader)): the NVMe-tier I/O witness (never silent). io_engine is the engine the
    // reader PROBED at init (uring where the kernel allows, else the pread fallback — WSL2 5.15).
    o << ",\"tier_io\":{\"io_engine\":\"" << (tier_io_ ? tier_io_->engine_name() : "none")
      << "\",\"o_direct_requested\":" << (o_direct_ ? "true" : "false")
      << ",\"o_direct_effective\":" << ((tier_io_ && tier_io_->o_direct_effective()) ? "true" : "false") << "}";
    // gap-fix-1 (G1): the live NVMe<->RAM boundary witness — dynamic membership + LRU accounting.
    {
        std::lock_guard<std::mutex> rlk(ram_mu_);
        o << ",\"ram_tier\":{\"partial\":" << (partial_mode_ ? "true" : "false")
          << ",\"budget_nonanchor_bytes\":" << ram_budget_nonanchor_
          << ",\"used_bytes\":" << [this]{ std::lock_guard<std::mutex> alk(acc_mu_); return acc_resident_; }()
          << ",\"residents\":" << (int64_t) ram_cache_.size()
          << ",\"anchors\":" << (int64_t) anchor_set_.size()
          << ",\"admits\":" << ram_admits_
          << ",\"evictions\":" << ram_evictions_
          << ",\"hits\":" << ram_tier_hits_
          << ",\"loads\":" << ram_tier_loads_
          << ",\"transient_serves\":" << ram_transient_serves_
          << ",\"live_bytes\":" << [this]{ std::lock_guard<std::mutex> alk(acc_mu_); return acc_live_; }()
          << ",\"peak_live_bytes\":" << [this]{ std::lock_guard<std::mutex> alk(acc_mu_); return acc_peak_; }() << "}";
    }
    // todo-2-31 (W2, D-265 (working-set budget)): the working-set witness + the capacity-limited classification. `coverage`
    // = min(1, configured_budget / full_working_set) — the fraction of the owned working set the RAM
    // budget can hold resident; < 1 ⇒ capacity_limited (a full-sweep thrashes; never a resident-floor
    // claim). full_bytes==0 means the full-resident default path (budget unset) — no probe was run.
    {
        const int64_t full = working_set_full_bytes_;
        const int64_t cfg  = configured_ram_budget_;
        double coverage = full > 0 ? (cfg > 0 ? std::min(1.0, (double) cfg / (double) full) : 1.0) : 1.0;
        o << ",\"working_set\":{\"full_bytes\":" << full
          << ",\"anchor_bytes\":" << working_set_anchor_bytes_
          << ",\"nonanchor_bytes\":" << (full - working_set_anchor_bytes_)
          << ",\"configured_budget_bytes\":" << cfg
          << ",\"auto\":" << (ram_budget_auto_ ? "true" : "false")
          << ",\"capacity_limited\":" << (capacity_limited_ ? "true" : "false")
          << ",\"coverage_ratio\":" << coverage
          << ",\"host_mem_available_bytes\":" << host_mem_available_bytes_ << "}";
    }
    // todo-2-31 (W1, D-267 (phase-trace oracle)): the SI-041 phase-trace — the RELOAD term as a counted oracle. A miss
    // serve pays probe+read+copy; `payload_read_bytes`/`buffer_copy_bytes` per serve are the
    // deletion witness (W2 residency ⇒ hits ⇒ these collapse; W3 mmap ⇒ zero copy). Timers present
    // only when FF_KCACHE_PHASE_TRACE enabled them (else 0). serves = hits + misses; reload_loads
    // = misses.
    //
    // SCOPE (what this oracle DOES and does NOT cover — read before an A1/A2 claim):
    //  * serves/reload_loads/payload_read_bytes/buffer_copy_bytes cover the SERVE path (compute_ram_tier
    //    admit + transient). prefetch_* cover ONLY speculative NVMe->RAM materialization through
    //    prefetch_to_ram. A serve-path reload_loads that fell while prefetch_loads rose is work SHIFTED,
    //    not deleted; that pair is complete only inside this declared serve+NVMe->RAM scope.
    //  * EXCLUDED from phase_trace prefetch_*: speculative prefetch_to_vram enqueues the normal mover,
    //    whose do_promotion_copy materializes RAM/NVMe->VRAM without incrementing these counters. For an
    //    A1/A2 claim, inspect top-level promotion_source.{ram,nvme,ram_fallback} together with
    //    prefetch.issued_vram. Therefore phase_trace is NOT a total-materialization oracle when VRAM
    //    prefetch is enabled. The one-time init prewarm is also intentionally outside steady state.
    //  * intercepts/intercept_us_sum time the WHOLE compute() wall, so phase closure is
    //    reload_share = reload_us_sum / intercept_us_sum (NOT reload/(reload+compute)); the residual
    //    intercept_us_sum − reload_us_sum − compute_us_sum is the un-attributed LOCAL remainder
    //    (classify/accumulate/cache overhead) that a "deleted, not merely hidden" claim must also be
    //    small against. Network transport is outside HotExpertCache::compute() and is not in this wall.
    //  * NOT covered: a load ERROR fails fast (compute returns false, the run aborts) so its partial
    //    materialization is not flushed — irrelevant to a steady-state measurement; and bytes are the
    //    LOGICAL payload union `b`, not physical read-syscall bytes (a model-side accounting, by design).
    o << ",\"phase_trace\":{\"enabled\":" << (phase_trace_ ? "true" : "false")
      << ",\"scope\":{\"materializations\":\"serve+nvme_to_ram_prefetch\""
      << ",\"vram_prefetch_counted\":false"
      << ",\"vram_prefetch_audit\":\"promotion_source+prefetch.issued_vram\""
      << ",\"wall\":\"local_HotExpertCache.compute\"}"
      << ",\"serves\":" << pt_serves_
      << ",\"reload_loads\":" << pt_reload_loads_
      << ",\"probe_count\":" << pt_probe_count_
      << ",\"payload_read_bytes\":" << pt_payload_read_bytes_
      << ",\"buffer_copy_bytes\":" << pt_buffer_copy_bytes_
      << ",\"prefetch_loads\":" << pt_prefetch_loads_
      << ",\"prefetch_read_bytes\":" << pt_prefetch_read_bytes_
      << ",\"prefetch_copy_bytes\":" << pt_prefetch_copy_bytes_
      << ",\"intercepts\":" << pt_intercepts_
      << ",\"reload_us_sum\":" << pt_reload_us_sum_
      << ",\"compute_us_sum\":" << pt_compute_us_sum_
      << ",\"prefetch_us_sum\":" << pt_prefetch_us_sum_
      << ",\"intercept_us_sum\":" << pt_intercept_us_sum_ << "}";
    // todo-2-30 (review-1 ledger #1): the prefetch stats block — present ONLY when the executor exists
    // (the inertness law: config-1 / 2-29-only emit NO "prefetch" key, byte-identical stats shape). The
    // SAME counters feed the §7 measurement (the reported waste IS the shipped instrumentation).
    if (executor_) o << ",\"prefetch\":" << executor_->stats().to_json();
    // todo-2-3a (D-201 (kggml host-residency ABI)): CPU miss-engine residency witness + allocator-real resident footprint.
    o << ",\"residency\":" << ff::kggml::residency_report_json(cpu_experts_.residency_report());
    o << ",\"cpu_nbytes_resident\":" << (int64_t) cpu_experts_.nbytes_resident_alloc();
    o << "}";
    return o.str();
}

static void acc_json(std::ostringstream & o, const char * name, const HotExpertCache::Acc & a) {
    double mean = a.n > 0 ? a.sum / (double) a.n : 0.0;
    double var  = a.n > 1 ? (a.sumsq - a.sum * a.sum / (double) a.n) / (double) (a.n - 1) : 0.0;
    double sd   = var > 0 ? std::sqrt(var) : 0.0;
    o << "\"" << name << "\":{\"n\":" << a.n << ",\"min\":" << (a.n ? a.min : 0.0)
      << ",\"max\":" << (a.n ? a.max : 0.0) << ",\"mean\":" << mean << ",\"stdev\":" << sd << "}";
}

// ================================ roster parse ================================

namespace {
// Minimal, dependency-free JSON reader for the fixed roster v1 shape (object root, "version"
// int, "layers" object of decimal-string keys -> arrays of ints). Strict: any deviation fails.
struct JParse {
    const std::string & s; size_t i = 0; std::string err;
    explicit JParse(const std::string & t) : s(t) {}
    void ws() { while (i < s.size() && (s[i]==' '||s[i]=='\t'||s[i]=='\n'||s[i]=='\r')) ++i; }
    bool fail(const std::string & m) { if (err.empty()) err = m; return false; }
};
} // namespace

bool parse_roster_json(const std::string & json_text, int n_experts_total,
                       const std::vector<std::pair<int, int>> & owned,
                       std::vector<std::pair<int, int>> * out_pairs, std::string * err) {
    out_pairs->clear();
    std::unordered_set<long long> owned_set;
    for (const auto & p : owned) owned_set.insert((long long) p.first * 1000000LL + p.second);

    JParse P(json_text);
    P.ws();
    if (P.i >= P.s.size() || P.s[P.i] != '{') { *err = "roster: root must be a JSON object"; return false; }
    ++P.i;
    bool have_version = false, have_layers = false;
    // We only accept exactly the keys "version" and "layers".
    for (;;) {
        P.ws();
        if (P.i < P.s.size() && P.s[P.i] == '}') { ++P.i; break; }
        if (P.i >= P.s.size() || P.s[P.i] != '"') { *err = "roster: expected string key"; return false; }
        ++P.i;
        std::string key;
        while (P.i < P.s.size() && P.s[P.i] != '"') key += P.s[P.i++];
        if (P.i >= P.s.size()) { *err = "roster: unterminated key"; return false; }
        ++P.i;
        P.ws(); if (P.i >= P.s.size() || P.s[P.i] != ':') { *err = "roster: expected ':'"; return false; } ++P.i; P.ws();
        if (key == "version") {
            // exact integer 1
            size_t st = P.i; while (P.i < P.s.size() && (isdigit((unsigned char)P.s[P.i]) || P.s[P.i]=='-')) ++P.i;
            std::string v = P.s.substr(st, P.i - st);
            if (v != "1") { *err = "roster: version must be exactly 1 (got '" + v + "')"; return false; }
            have_version = true;
        } else if (key == "layers") {
            if (P.i >= P.s.size() || P.s[P.i] != '{') { *err = "roster: 'layers' must be an object"; return false; }
            ++P.i;
            for (;;) {
                P.ws();
                if (P.i < P.s.size() && P.s[P.i] == '}') { ++P.i; break; }
                if (P.i >= P.s.size() || P.s[P.i] != '"') { *err = "roster: layer key must be a string"; return false; }
                ++P.i; std::string lk; while (P.i < P.s.size() && P.s[P.i] != '"') lk += P.s[P.i++];
                if (P.i >= P.s.size()) { *err = "roster: unterminated layer key"; return false; } ++P.i;
                // canonical decimal (no leading zeros unless "0", digits only)
                if (lk.empty() || (lk.size() > 1 && lk[0] == '0')) { *err = "roster: non-canonical layer key '" + lk + "'"; return false; }
                for (char c : lk) if (!isdigit((unsigned char)c)) { *err = "roster: layer key not decimal '" + lk + "'"; return false; }
                int L = std::stoi(lk);
                P.ws(); if (P.i >= P.s.size() || P.s[P.i] != ':') { *err = "roster: expected ':' after layer key"; return false; } ++P.i; P.ws();
                if (P.i >= P.s.size() || P.s[P.i] != '[') { *err = "roster: layer value must be an array"; return false; } ++P.i;
                std::unordered_set<int> seen;
                for (;;) {
                    P.ws();
                    if (P.i < P.s.size() && P.s[P.i] == ']') { ++P.i; break; }
                    // integer
                    size_t st = P.i; bool neg = false;
                    if (P.i < P.s.size() && (P.s[P.i] == '-')) { neg = true; ++P.i; }
                    size_t ds = P.i; while (P.i < P.s.size() && isdigit((unsigned char)P.s[P.i])) ++P.i;
                    if (P.i == ds) { *err = "roster: expected integer expert id (no bool/float)"; return false; }
                    // reject float/bool by requiring next to be , ] or ws
                    std::string num = P.s.substr(st, P.i - st);
                    P.ws();
                    if (P.i < P.s.size() && P.s[P.i] != ',' && P.s[P.i] != ']') { *err = "roster: malformed expert id near '" + num + "'"; return false; }
                    if (neg) { *err = "roster: negative expert id"; return false; }
                    int e = std::stoi(num);
                    if (e < 0 || e >= n_experts_total) { *err = "roster: expert id " + num + " out of range [0," + std::to_string(n_experts_total) + ")"; return false; }
                    if (!seen.insert(e).second) { *err = "roster: duplicate expert id " + num + " in layer " + lk; return false; }
                    long long okey = (long long) L * 1000000LL + e;
                    if (!owned_set.empty() && !owned_set.count(okey)) { *err = "roster: (layer " + lk + ", expert " + num + ") not owned by this lane"; return false; }
                    out_pairs->emplace_back(L, e);
                    P.ws();
                    if (P.i < P.s.size() && P.s[P.i] == ',') { ++P.i; continue; }
                }
                // consume the comma between layer entries (before the next "L": key)
                P.ws();
                if (P.i < P.s.size() && P.s[P.i] == ',') { ++P.i; }
            }
            have_layers = true;
        } else {
            *err = "roster: unexpected key '" + key + "' (only version, layers)";
            return false;
        }
        P.ws();
        if (P.i < P.s.size() && P.s[P.i] == ',') { ++P.i; continue; }
    }
    if (!have_version) { *err = "roster: missing 'version'"; return false; }
    if (!have_layers) { *err = "roster: missing 'layers'"; return false; }
    return true;
}

} // namespace kggml
} // namespace ff
