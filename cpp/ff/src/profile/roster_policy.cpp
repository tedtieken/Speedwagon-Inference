// SPDX-License-Identifier: MIT
// ff::kggml::RosterPolicy — see roster_policy.h. todo-2-29 (D-238 (placement policy)/D-239 (heatmap persistence)/D-240 (placement measurement)).
#include "roster_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <unistd.h>   // getpid

namespace ff {
namespace kggml {

// ============================ a small strict JSON reader ============================
// The heatmap file is machine-written by serialize(); a corrupt file an operator pointed at is an
// error (fail-fast, the roster-parser strictness precedent), distinct from a stale-key soft miss.
namespace {

struct JVal {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;   // insertion order; small
    const JVal * find(const std::string & k) const {
        for (const auto & kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JR {
    const std::string & s;
    size_t i = 0;
    std::string err;
    explicit JR(const std::string & str) : s(str) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    bool fail(const char * m) { if (err.empty()) err = m; return false; }

    bool parse(JVal & v) {
        ws();
        if (i >= s.size()) return fail("unexpected end of input");
        char c = s[i];
        if (c == '{') return object(v);
        if (c == '[') return array(v);
        if (c == '"') { v.t = JVal::Str; return string(v.str); }
        if (c == 't' || c == 'f') return boolean(v);
        if (c == 'n') return null(v);
        return number(v);
    }
    bool string(std::string & out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        ++i;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return fail("unterminated escape");
                char e = s[i++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        if (i + 4 > s.size()) return fail("bad \\u escape");
                        int code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[i++]; int d;
                            if (h >= '0' && h <= '9') d = h - '0';
                            else if (h >= 'a' && h <= 'f') d = 10 + h - 'a';
                            else if (h >= 'A' && h <= 'F') d = 10 + h - 'A';
                            else return fail("bad \\u hex");
                            code = code * 16 + d;
                        }
                        // minimal UTF-8 encode (BMP; the fields we read are ascii identifiers)
                        if (code < 0x80) out += (char) code;
                        else if (code < 0x800) { out += (char) (0xC0 | (code >> 6)); out += (char) (0x80 | (code & 0x3F)); }
                        else { out += (char) (0xE0 | (code >> 12)); out += (char) (0x80 | ((code >> 6) & 0x3F)); out += (char) (0x80 | (code & 0x3F)); }
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else {
                out += c;
            }
        }
        return fail("unterminated string");
    }
    bool number(JVal & v) {
        size_t st = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        bool any = false;
        while (i < s.size() && (isdigit((unsigned char) s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E'
                                || s[i] == '+' || s[i] == '-')) { ++i; any = true; }
        if (!any) return fail("expected number");
        v.t = JVal::Num;
        try { v.num = std::stod(s.substr(st, i - st)); }
        catch (...) { return fail("malformed number"); }
        return true;
    }
    bool boolean(JVal & v) {
        if (s.compare(i, 4, "true") == 0) { v.t = JVal::Bool; v.b = true; i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { v.t = JVal::Bool; v.b = false; i += 5; return true; }
        return fail("expected bool");
    }
    bool null(JVal & v) {
        if (s.compare(i, 4, "null") == 0) { v.t = JVal::Null; i += 4; return true; }
        return fail("expected null");
    }
    bool array(JVal & v) {
        v.t = JVal::Arr; ++i;   // consume '['
        ws();
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        for (;;) {
            JVal e;
            if (!parse(e)) return false;
            v.arr.push_back(std::move(e));
            ws();
            if (i >= s.size()) return fail("unterminated array");
            if (s[i] == ',') { ++i; ws(); continue; }
            if (s[i] == ']') { ++i; return true; }
            return fail("expected ',' or ']'");
        }
    }
    bool object(JVal & v) {
        v.t = JVal::Obj; ++i;   // consume '{'
        ws();
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        for (;;) {
            ws();
            std::string key;
            if (!string(key)) return false;
            ws();
            if (i >= s.size() || s[i] != ':') return fail("expected ':'");
            ++i;
            JVal val;
            if (!parse(val)) return false;
            v.obj.emplace_back(std::move(key), std::move(val));
            ws();
            if (i >= s.size()) return fail("unterminated object");
            if (s[i] == ',') { ++i; continue; }
            if (s[i] == '}') { ++i; return true; }
            return fail("expected ',' or '}'");
        }
    }
};

void jstr(std::ostringstream & o, const std::string & s) {
    o << '"';
    for (char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\t': o << "\\t"; break;
            case '\r': o << "\\r"; break;
            default:
                if ((unsigned char) c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char) c); o << b; }
                else o << c;
        }
    }
    o << '"';
}

std::string owned_fp_of(std::vector<std::pair<int, int>> owned) {
    std::sort(owned.begin(), owned.end());
    // FNV-1a 64 over the sorted (layer,expert) list. An order-independent stable identity digest —
    // no crypto lib is available in the ff_kcache TU (adaptation of the packet's "sha256"; the
    // fingerprint's job is to distinguish shard-sets, not resist adversaries). D-239 (heatmap persistence).
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t val) {
        for (int b = 0; b < 8; ++b) { h ^= (val & 0xFF); h *= 1099511628211ULL; val >>= 8; }
    };
    for (const auto & p : owned) { mix((uint64_t) (uint32_t) p.first); mix((uint64_t) (uint32_t) p.second); }
    char buf[17]; std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return std::string(buf);
}

} // namespace

// ================================ RosterPolicy ================================

RosterPolicy::RosterPolicy(HotExpertCache * cache, std::string model_id, std::string quant_tag,
                           int n_experts_total, std::vector<std::pair<int, int>> owned, const Config & cfg)
    : cache_(cache), model_id_(std::move(model_id)), quant_tag_(std::move(quant_tag)),
      n_experts_(n_experts_total), owned_(std::move(owned)), cfg_(cfg) {
    owned_fp_ = owned_fp_of(owned_);
    device_ = cache_ ? cache_->device_name() : "CPU";
    // WORKER-OBSERVED-STEPS (human ruling 2026-07-18): the burst is keyed PER-LAYER on each layer's own
    // observed-step clock (LayerRing::decode_calls) — see on_selection + the header note. ref_layer_
    // (the lowest owned layer) is retained only as a diagnostic anchor; it gates NOTHING (the global
    // max-over-layers "token" clock is gone). Each layer exits its burst at its own N observed steps.
    ref_layer_ = -1;
    for (const auto & p : owned_) ref_layer_ = (ref_layer_ < 0) ? p.first : std::min(ref_layer_, p.first);
}

RosterPolicy::LayerRing & RosterPolicy::ring_for(int layer) {
    auto it = rings_.find(layer);
    if (it != rings_.end()) return it->second;
    LayerRing lr;
    lr.ring.assign((size_t) cfg_.window, Frame{});
    lr.counts.assign((size_t) n_experts_, 0);
    lr.cumulative.assign((size_t) n_experts_, 0);
    lr.warm_prior.assign((size_t) n_experts_, 0);
    return rings_.emplace(layer, std::move(lr)).first->second;
}

void RosterPolicy::push_frame(LayerRing & lr, const uint32_t * ids, int len) {
    // §1 the slide: subtract the expiring frame (if the ring is full), overwrite, add the new one.
    if (lr.filled == cfg_.window) {
        Frame & old = lr.ring[lr.head];
        for (int j = 0; j < old.len; ++j) {
            uint16_t e = old.ids[j];
            if (e < n_experts_ && lr.counts[e] > 0) --lr.counts[e];
        }
    }
    Frame & dst = lr.ring[lr.head];
    int cl = 0;
    for (int a = 0; a < len; ++a) {
        uint32_t e = ids[a];
        if (e >= (uint32_t) n_experts_) continue;   // defensive: compute() already range-checked
        if (cl < cfg_.k_max) {                        // the window frame stores up to k_max ids
            dst.ids[cl++] = (uint16_t) e;
            if (lr.counts[e] < 0xFFFF) ++lr.counts[e];
        }
        if (lr.cumulative[e] < 0xFFFFFFFFu) ++lr.cumulative[e];   // cumulative counts every selection
    }
    dst.len = (uint8_t) cl;
    lr.head = (lr.head + 1) % cfg_.window;
    if (lr.filled < cfg_.window) ++lr.filled;
}

void RosterPolicy::on_selection(int layer, const uint32_t * expert_id, int n_assignments, int n_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    LayerRing & lr = ring_for(layer);
    if (n_tokens <= 1) {
        // decode (n_tokens==1, the real one-intercept-in-flight regime): the whole array is one
        // token's selections. EXACT. WORKER-OBSERVED-STEPS (ruled): advance THIS layer's OWN observed-
        // step clock — one tick per decode compute() in which this layer fired an owned selection. The
        // burst and window both slide on this layer's own observations; a token this layer sits out
        // (dispatch omits empty receiver parts / receivers skip unowned lanes) simply does not tick
        // here, and carries no signal for this layer's heatmap. No cross-layer coupling: each layer's
        // burst ends at its own N observed steps (in_burst(layer)/admit gate per-layer). Prefill never
        // advances it (§6).
        push_frame(lr, expert_id, n_assignments);
        if (ref_layer_ < 0) ref_layer_ = layer;   // diagnostic anchor only (no owned set known)
        lr.decode_calls += 1;
    } else {
        int k = n_assignments / n_tokens;
        if (k > 0 && k * n_tokens == n_assignments) {
            // prefill (--prefill-local first pass): token-major contiguous slices (§1). Builds the
            // heatmap; does NOT advance the decode burst counter.
            for (int t = 0; t < n_tokens; ++t) push_frame(lr, expert_id + (size_t) t * k, k);
        } else {
            // non-uniform top-k: a single aggregate frame (bounded approx, §1; OQ-1 if ever exact).
            push_frame(lr, expert_id, n_assignments);
        }
    }
}

int RosterPolicy::window_count(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(layer);
    if (it == rings_.end() || expert < 0 || expert >= n_experts_) return 0;
    return (int) it->second.counts[expert];
}

// todo-2-30 (D-246 (prediction architecture)): the whole live-window count vector for a layer in ONE mu_ hold. All-zero for an
// unobserved/unowned layer (the HeatmapPredictor treats all-zero as "no belief yet"). Additive.
std::vector<uint16_t> RosterPolicy::window_counts(int layer) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(layer);
    if (it == rings_.end()) return std::vector<uint16_t>((size_t) std::max(0, n_experts_), 0);
    return it->second.counts;   // copy under the lock (length n_experts_)
}

// todo-2-30 (D-247 (waste accounting)): record the executor's belief. The hint expires after `horizon_steps` of THIS
// layer's observed steps (measured from the layer's current decode_calls clock). A hint for an
// out-of-range expert / horizon<=0 is ignored (no masquerade as permanent heat).
void RosterPolicy::expected_hits_hint(int layer, int expert, float hits, int horizon_steps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (expert < 0 || expert >= n_experts_ || horizon_steps <= 0 || hits <= 0) return;
    LayerRing & lr = ring_for(layer);
    long long key = (long long) layer * 1000000 + expert;
    Hint h; h.hits = hits; h.expires_at = lr.decode_calls + horizon_steps;
    hints_[key] = h;
}
// Live (unexpired) hint for (layer,expert); 0 if none/expired. Holds mu_. An expired hint is lazily
// dropped so the map never grows unbounded under a long session.
float RosterPolicy::active_hint_locked(int layer, int expert) const {
    long long key = (long long) layer * 1000000 + expert;
    auto hit = hints_.find(key);
    if (hit == hints_.end()) return 0.0f;
    int64_t obs = 0;
    auto lit = rings_.find(layer);
    if (lit != rings_.end()) obs = lit->second.decode_calls;
    if (obs > hit->second.expires_at) { const_cast<RosterPolicy*>(this)->hints_.erase(hit); return 0.0f; }
    return hit->second.hits;
}

uint32_t RosterPolicy::cumulative(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(layer);
    if (it == rings_.end() || expert < 0 || expert >= n_experts_) return 0;
    return it->second.cumulative[expert];
}

// The predicate's hotness view: the pure live 256-window once it fills; during warm-up on a
// warm-started session, the file-derived ranking prior FLOORS it (so a just-loaded hot expert is
// not seen cold before the fresh window fills). Cold start => pure live from token 1 (R-HEATMAP-RING).
static int hotness_impl(const RosterPolicy::Config & cfg, bool warm_started,
                        const std::vector<uint16_t> & counts, const std::vector<uint32_t> & warm_prior,
                        int filled, int expert) {
    int live = (int) counts[expert];
    if (warm_started && filled < cfg.window) return std::max(live, (int) warm_prior[expert]);
    return live;
}

int RosterPolicy::hotness(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(layer);
    if (it == rings_.end() || expert < 0 || expert >= n_experts_) return 0;
    const LayerRing & lr = it->second;
    return hotness_impl(cfg_, warm_started_, lr.counts, lr.warm_prior, lr.filled, expert);
}

int64_t RosterPolicy::observed_steps(int layer) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(layer);
    return it == rings_.end() ? 0 : it->second.decode_calls;
}
// Worker-level SUMMARY = max over owned layers of each layer's observed-step clock. Well-defined as a
// summary (NOT a global wall-clock token count — unrecoverable under partial ownership; see the header).
int64_t RosterPolicy::tokens_seen() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t m = 0;
    for (const auto & kv : rings_) if (kv.second.decode_calls > m) m = kv.second.decode_calls;
    return m;
}
// The burst is INCLUSIVE of the Nth observed step FOR THAT LAYER (ruled per-layer semantics).
// on_selection advances the layer's observed-step clock at compute time BEFORE the mover consults
// admit() for that step's misses, so when admit runs for the layer's step T its clock already reads T.
// `<=` keeps step N=profile_tokens itself in the burst (admit-on-miss) — exactly N burst steps per
// layer, fixing the check-after-increment off-by-one. Each layer exits its OWN burst independently.
bool RosterPolicy::in_burst(int layer) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.profile_tokens <= 0) return false;
    auto it = rings_.find(layer);
    int64_t obs = it == rings_.end() ? 0 : it->second.decode_calls;
    return obs <= cfg_.profile_tokens;
}
// No-arg: ANY owned layer still in its burst (introspection only — admit() gates per-layer on ctx.layer).
// Iterates the OWNED layer set, not just instantiated rings: an owned layer with zero observations
// has an UNSTARTED burst (obs=0 <= N) and must read true (pass-4: rings_-only iteration wrongly
// returned false once every observed layer had exited while an unobserved owned layer remained).
bool RosterPolicy::in_burst() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.profile_tokens <= 0) return false;
    for (const auto & p : owned_) {
        auto it = rings_.find(p.first);
        int64_t obs = it == rings_.end() ? 0 : it->second.decode_calls;
        if (obs <= cfg_.profile_tokens) return true;
    }
    return false;
}

std::vector<int> RosterPolicy::residents_of(int layer) const {
    if (resident_provider_) return resident_provider_(layer);
    if (cache_) return cache_->layer_resident_experts(layer);
    return {};
}

std::vector<int> RosterPolicy::lru_order_of(int layer) const {
    if (lru_order_provider_) return lru_order_provider_(layer);
    if (cache_) return cache_->layer_lru_order(layer);
    return {};
}

double RosterPolicy::current_saving() const {
    // §5 the cost source chain: measured-history first (never a constant).
    if (test_costs_) return test_saving_us_;
    if (cache_) {
        HotExpertCache::CostMeans m = cache_->cost_means();
        if (m.per_hit_saving_us > 0) return m.per_hit_saving_us;   // live-measured (post-burst)
    }
    return file_saving_us_;   // warm from the file's system_info (0 if none — the burst supplies it)
}

bool RosterPolicy::admit(const HotExpertCache::AdmitCtx & ctx) {
    std::lock_guard<std::mutex> lk(mu_);
    // WORKER-OBSERVED-STEPS (ruled): the burst is PER-LAYER — gated on THIS layer's own observed-step
    // clock (ctx.layer's LayerRing::decode_calls). Layers exit their bursts INDEPENDENTLY at their own
    // N observed steps; a layer that has observed fewer steps stays in its burst longer. A layer with
    // no ring yet has observed 0 steps -> in burst (if N>0).
    LayerRing * lctx = nullptr;
    { auto lit = rings_.find(ctx.layer); if (lit != rings_.end()) lctx = &lit->second; }
    int64_t layer_steps = lctx ? lctx->decode_calls : 0;
    // §6 the profiling burst: admit-on-miss unconditionally for THIS layer's first N observed steps.
    // Every cold expert selected is promoted, so the burst POPULATES the heatmap AND generates the
    // promotions that measure read_us/h2d_us/per_hit_saving (the burst IS the cost calibration, §5.2).
    if (cfg_.profile_tokens > 0 && layer_steps <= cfg_.profile_tokens) { pending_victim_[ctx.layer] = -1; return true; }   // inclusive of the Nth step; 0 => no burst

    // §2.1 the threshold: benefit over one 256-observed-step window vs the one-time admission cost.
    auto rit = rings_.find(ctx.layer);
    int Hc = 0;
    if (rit != rings_.end() && ctx.expert >= 0 && ctx.expert < n_experts_)
        Hc = hotness_impl(cfg_, warm_started_, rit->second.counts, rit->second.warm_prior,
                          rit->second.filled, ctx.expert);
    // todo-2-30 (D-247 (waste accounting)): the prediction bridge — hotness' = max(window_count, live hint). A speculative
    // expert with no observed heat yet is admitted on the belief; the hint expires after its horizon so
    // a one-step couple belief cannot masquerade as window-stable heat. Prediction PROPOSES here; the
    // benefit>=cost gate + hysteresis below still DISPOSE (retention authority unchanged). Empty hints_
    // (config-1 / 2-29-only) => Hc unchanged => byte-identical to 2-29.
    {
        float hint = active_hint_locked(ctx.layer, ctx.expert);
        if (hint > (float) Hc) Hc = (int) std::ceil(hint);
    }
    // §5 cost source chain: measured-history first (cache means, then file system_info). G5: if BOTH
    // yield 0 the cost is DEGENERATE — a benefit>=cost gate against cost==0 would admit EVERYTHING
    // (measured-else-estimated violation). Never do that: RE-MEASURE (a bounded mini-burst of
    // admit-on-miss that drives real promotions) once, then ESTIMATE (structural conservative floor).
    double saving = current_saving();
    double cost;
    if (test_costs_) {
        cost = test_read_us_ + test_h2d_us_;
    } else {
        cost = ctx.est_read_us + ctx.est_h2d_us;                 // the cache's running means (§2.1)
        if (cost <= 0 && warm_costs_) cost = file_read_us_ + file_h2d_us_;   // warm-start before the cache measures
        if (cost <= 0 || saving <= 0) {
            // measurement is still degenerate. Arm a ONE-TIME mini-burst re-measurement (never
            // admit-all): admit-on-miss for the next mini_burst_tokens observed steps to generate
            // promotions. PER-LAYER (ruled): the window is keyed to THIS layer's observed-step clock,
            // and armed/elapsed independently per layer (LayerRing::remeasure_*). A null ctx.layer ring
            // (hermetic-null) is treated as never-armed -> falls straight to the estimate floor.
            if (lctx && !lctx->remeasure_done) {
                if (lctx->remeasure_until < 0) lctx->remeasure_until = layer_steps + cfg_.mini_burst_tokens;
                if (layer_steps <= lctx->remeasure_until) { pending_victim_[ctx.layer] = -1; return true; }
                lctx->remeasure_done = true;   // this layer's re-measure window elapsed; fall to estimate
            }
            // still 0 after re-measuring => the ESTIMATE fallback (design §4: estimate, never a
            // degenerate admit-all). Structural conservative order-of-magnitude, not the primary cost.
            if (cost   <= 0) cost   = cfg_.estimate_read_us + cfg_.estimate_h2d_us;
            if (saving <= 0) saving = cfg_.estimate_saving_us;
        }
    }
    double benefit = (double) Hc * saving;
    // todo-2-30 addendum C (D-247 (waste accounting)): batch-aware benefit. The 2-27 A/B measured why bs=1 decode
    // promotion barely pays — H2D (~333µs) is a per-promotion constant, one row served per token. In
    // PREFILL one request carries the whole prompt, so a promoted expert serves n_tokens rows in ONE
    // compute and the same H2D amortizes across the batch. When opted in, the triggering request's own
    // hits count at batch size: a prefill-sized request (ctx.n_tokens>>1) justifies its promotion
    // within itself. OFF by default => byte-identical (the branch is skipped, benefit unchanged).
    if (cfg_.batch_aware_admit && ctx.n_tokens > 1) benefit += (double) ctx.n_tokens * saving;
    if (benefit < cost) { pending_victim_[ctx.layer] = -1; return false; }   // clean skip (same numbers)

    // §2.2 the 25% hysteresis: a FULL slab is a swap, not a fill — swap only if the challenger is
    // strictly >1.25x the coldest-by-heatmap resident (kills borderline thrash). A free slot => the
    // base threshold alone decides (nothing to evict).
    if (ctx.capacity > 0 && ctx.current_residents >= ctx.capacity) {
        std::vector<int> res = residents_of(ctx.layer);
        auto hot_of = [&](int e) {
            return (rit != rings_.end() && e >= 0 && e < n_experts_)
                       ? hotness_impl(cfg_, warm_started_, rit->second.counts, rit->second.warm_prior,
                                      rit->second.filled, e)
                       : 0;
        };
        int Hr = -1;
        for (int e : res) { int he = hot_of(e); if (Hr < 0 || he < Hr) Hr = he; }   // the coldest HOTNESS
        if (Hr < 0) { pending_victim_[ctx.layer] = -1; return true; }   // no residents visible => fill
        // G7 (review-1): eviction victim = coldest-by-heatmap, ties broken by the RULED LRU order
        // (design §2 — "the LRU-coldest is the nominal victim"), NOT first-min over ascending ids.
        // Among the residents at the minimal hotness Hr, pick the one appearing LATEST in MRU..LRU
        // (== the LRU-coldest). No LRU order visible (hermetic single-provider red) => lowest id.
        std::vector<int> lru = lru_order_of(ctx.layer);   // MRU..LRU
        int victim = -1, best_lru_rank = -1;
        for (int e : res) {
            if (hot_of(e) != Hr) continue;
            int rank = -1;
            for (int i = 0; i < (int) lru.size(); ++i) if (lru[i] == e) { rank = i; break; }
            // later in MRU..LRU (higher rank) is colder-by-recency; -1 (not found) sorts BEFORE any
            // ranked entry so a resident with a real LRU rank always wins the tie when one exists.
            if (victim < 0 || rank > best_lru_rank || (rank == best_lru_rank && e < victim)) {
                victim = e; best_lru_rank = rank;
            }
        }
        // strictly > 1.25 * Hr  ==  Hc > Hr + (Hr >> HYSTERESIS_SHIFT)
        if (!(Hc > Hr + (Hr >> cfg_.hysteresis_shift))) { pending_victim_[ctx.layer] = -1; return false; }
        pending_victim_[ctx.layer] = victim;   // §2.3 eviction = coldest-by-heatmap (the mover reads victim_for)
    } else {
        pending_victim_[ctx.layer] = -1;
    }
    return true;
}

int RosterPolicy::victim_for(int layer) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pending_victim_.find(layer);
    return it == pending_victim_.end() ? -1 : it->second;
}

void RosterPolicy::on_promotion_cost(int /*layer*/, int /*expert*/, double /*read_us*/, double /*h2d_us*/) {
    // Informational: the running means the predicate uses come via the cache's AdmitCtx + cost_means()
    // accessor (§2.1). Kept as an installable seam so a future per-(layer,expert) cost model can hook
    // here without a signature change (OQ-2). No-op in v0.1.
}

void RosterPolicy::set_costs_for_test(double read_us, double h2d_us, double saving_us) {
    std::lock_guard<std::mutex> lk(mu_);
    test_costs_ = true; test_read_us_ = read_us; test_h2d_us_ = h2d_us; test_saving_us_ = saving_us;
}

// ============================ persistence (§4) ============================

std::string RosterPolicy::serialize() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream o;
    // measured costs: live-measured if the cache has promotions, else the warm file values (§5).
    double mr = file_read_us_, mh = file_h2d_us_, ms = file_saving_us_;
    int64_t nprom = 0;
    if (cache_) {
        HotExpertCache::CostMeans m = cache_->cost_means();
        if (m.n_promos > 0) { mr = m.mean_read_us; mh = m.mean_h2d_us; nprom = m.n_promos; }
        if (m.per_hit_saving_us > 0) ms = m.per_hit_saving_us;
    }
    o << "{\n  \"version\": 1,\n  \"key\": { \"model_id\": ";
    jstr(o, model_id_);
    o << ", \"quant_tag\": ";
    jstr(o, quant_tag_);
    o << ", \"n_experts_total\": " << n_experts_ << ", \"owned_fingerprint\": ";
    jstr(o, owned_fp_);
    o << " },\n  \"system_info\": { \"device\": ";
    jstr(o, device_);
    o << ", \"bytes_per_expert\": 0"
      << ", \"mean_read_us\": " << mr
      << ", \"mean_h2d_us\": " << mh
      << ", \"per_hit_saving_us\": " << ms
      << ", \"n_promotions_measured\": " << nprom
      << " },\n  \"counts\": {";
    // per-layer per-expert CUMULATIVE tallies (the whole-session hotness; §4.1). Layers ascending,
    // experts ascending, nonzero only.
    std::vector<int> layers;
    for (const auto & kv : rings_) layers.push_back(kv.first);
    std::sort(layers.begin(), layers.end());
    bool first_layer = true;
    for (int L : layers) {
        const LayerRing & lr = rings_.at(L);
        std::ostringstream inner;
        bool first_e = true;
        for (int e = 0; e < n_experts_; ++e) {
            if (lr.cumulative[e] == 0) continue;
            if (!first_e) inner << ", ";
            inner << '"' << e << "\": " << lr.cumulative[e];
            first_e = false;
        }
        if (first_e) continue;   // no nonzero counts in this layer — omit
        if (!first_layer) o << ",";
        o << "\n    \"" << L << "\": { " << inner.str() << " }";
        first_layer = false;
    }
    o << "\n  }\n}\n";
    return o.str();
}

RosterPolicy::LoadVerdict RosterPolicy::load_from_string(const std::string & text, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    JR P(text);
    JVal root;
    if (!P.parse(root) || root.t != JVal::Obj) {
        *err = "heatmap: " + (P.err.empty() ? std::string("root must be a JSON object") : P.err);
        return LoadVerdict::Malformed;
    }
    // G5 (review-1): STRICT trailing-input check — parser parity with Python's json.load, which
    // rejects any non-whitespace after the JSON root. Without this the C++ reader silently accepts
    // trailing junk (a corrupt/appended file an operator pointed at) the Python side would reject —
    // a dual-parser asymmetry (F3). Fail-fast Malformed, naming the trailing offset.
    P.ws();
    if (P.i != text.size()) {
        *err = "heatmap: trailing content after the JSON root at offset " + std::to_string(P.i)
             + " (strict parse — parity with Python json.load)";
        return LoadVerdict::Malformed;
    }
    const JVal * ver = root.find("version");
    if (!ver || ver->t != JVal::Num || (int) ver->num != 1) { *err = "heatmap: 'version' must be exactly 1"; return LoadVerdict::Malformed; }
    const JVal * key = root.find("key");
    if (!key || key->t != JVal::Obj) { *err = "heatmap: missing 'key' object"; return LoadVerdict::Malformed; }
    const JVal * km = key->find("model_id"), * kq = key->find("quant_tag"),
               * kn = key->find("n_experts_total"), * kfp = key->find("owned_fingerprint");
    if (!km || km->t != JVal::Str || !kq || kq->t != JVal::Str ||
        !kn || kn->t != JVal::Num || !kfp || kfp->t != JVal::Str) { *err = "heatmap: malformed 'key' fields"; return LoadVerdict::Malformed; }
    const JVal * si = root.find("system_info");
    const JVal * counts = root.find("counts");
    if (!si || si->t != JVal::Obj || !counts || counts->t != JVal::Obj) { *err = "heatmap: missing 'system_info'/'counts'"; return LoadVerdict::Malformed; }

    // §4.3 staleness key: model/quant/n_experts/owned mismatch => whole-file reject (soft miss).
    if (km->str != model_id_ || kq->str != quant_tag_ || (int) kn->num != n_experts_ || kfp->str != owned_fp_) {
        *err = "heatmap: stale key (model/quant/n_experts/owned-fingerprint mismatch) — soft miss, falling to the burst";
        return LoadVerdict::StaleKey;
    }

    // restore counts -> cumulative_ (the warm-start ranking). Layer keys are canonical decimal.
    for (const auto & lkv : counts->obj) {
        const std::string & lkey = lkv.first;
        if (lkey.empty() || (lkey.size() > 1 && lkey[0] == '0')) { *err = "heatmap: non-canonical layer key '" + lkey + "'"; return LoadVerdict::Malformed; }
        for (char c : lkey) if (!isdigit((unsigned char) c)) { *err = "heatmap: layer key not decimal '" + lkey + "'"; return LoadVerdict::Malformed; }
        if (lkv.second.t != JVal::Obj) { *err = "heatmap: layer '" + lkey + "' must be an object"; return LoadVerdict::Malformed; }
        int L = std::stoi(lkey);
        LayerRing & lr = ring_for(L);
        for (const auto & ekv : lkv.second.obj) {
            if (ekv.second.t != JVal::Num) { *err = "heatmap: count for expert '" + ekv.first + "' not a number"; return LoadVerdict::Malformed; }
            int e = -1;
            try { e = std::stoi(ekv.first); } catch (...) { *err = "heatmap: bad expert key '" + ekv.first + "'"; return LoadVerdict::Malformed; }
            if (e < 0 || e >= n_experts_) { *err = "heatmap: expert id " + ekv.first + " out of range"; return LoadVerdict::Malformed; }
            double cnt = ekv.second.num;
            if (cnt < 0) { *err = "heatmap: negative count for expert " + ekv.first; return LoadVerdict::Malformed; }
            lr.cumulative[e] = (uint32_t) (cnt > 4294967295.0 ? 4294967295.0 : cnt);
        }
    }
    warm_started_ = true;
    // rebuild the ranking prior (ratio-scaled to [0,window]) per layer.
    for (auto & kv : rings_) {
        LayerRing & lr = kv.second;
        uint32_t maxc = 0;
        for (int e = 0; e < n_experts_; ++e) maxc = std::max(maxc, lr.cumulative[e]);
        for (int e = 0; e < n_experts_; ++e) {
            lr.warm_prior[e] = maxc ? (uint32_t) std::lround((double) cfg_.window * lr.cumulative[e] / maxc) : 0;
            if (lr.warm_prior[e] > (uint32_t) cfg_.window) lr.warm_prior[e] = (uint32_t) cfg_.window;
        }
    }

    // §4.3 device split: costs are hardware-keyed. Device match => keep system_info costs (warm).
    // Device mismatch => keep counts, DISCARD system_info + re-measure (a cost-only mini-burst).
    const JVal * dev = si->find("device");
    std::string file_dev = (dev && dev->t == JVal::Str) ? dev->str : "";
    auto num = [&](const char * k, double def) { const JVal * v = si->find(k); return (v && v->t == JVal::Num) ? v->num : def; };
    if (file_dev == device_) {
        warm_costs_ = true;
        file_read_us_   = std::max(0.0, num("mean_read_us", 0));
        file_h2d_us_    = std::max(0.0, num("mean_h2d_us", 0));
        file_saving_us_ = std::max(0.0, num("per_hit_saving_us", 0));
        return LoadVerdict::Ok;
    }
    warm_costs_ = false;
    return LoadVerdict::DeviceMismatch;
}

void RosterPolicy::set_path(const std::string & path) {
    if (path.empty()) { path_.clear(); return; }
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        std::string fp12 = owned_fp_.substr(0, std::min<size_t>(12, owned_fp_.size()));
        path_ = (std::filesystem::path(path) / (".ff_heatmap." + quant_tag_ + "." + fp12 + ".json")).string();
    } else {
        path_ = path;
    }
}

RosterPolicy::LoadVerdict RosterPolicy::load_file(std::string * err) {
    if (path_.empty()) return LoadVerdict::Absent;
    std::ifstream f(path_, std::ios::binary);
    if (!f) return LoadVerdict::Absent;   // no file => cold start => the full burst (§4.5 #3)
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    LoadVerdict v = load_from_string(text, err);
    std::lock_guard<std::mutex> lk(mu_);
    switch (v) {
        case LoadVerdict::Ok:             cfg_.profile_tokens = 0; break;                                  // warm: threshold immediate (§5.1)
        case LoadVerdict::DeviceMismatch: cfg_.profile_tokens = std::min(cfg_.profile_tokens, cfg_.mini_burst_tokens); break;   // cost-only mini-burst (§6)
        case LoadVerdict::StaleKey:       break;   // soft miss => keep the full burst
        case LoadVerdict::Malformed:      break;   // caller fatals (fail-fast, §4.3)
        case LoadVerdict::Absent:         break;
    }
    return v;
}

void RosterPolicy::save() {
    std::string text;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (saved_ || path_.empty()) { saved_ = true; return; }
        saved_ = true;
    }
    text = serialize();   // takes mu_ itself
    // atomic write: temp + rename so a crash mid-write never corrupts the file (§4.4).
    std::string tmp = path_ + ".tmp." + std::to_string((long) getpid());
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        if (!o) return;
        o << text;
        if (!o) { std::error_code ec; std::filesystem::remove(tmp, ec); return; }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path_, ec);
    if (ec) std::filesystem::remove(tmp, ec);
}

} // namespace kggml
} // namespace ff
