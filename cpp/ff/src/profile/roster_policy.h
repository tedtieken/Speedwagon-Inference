// SPDX-License-Identifier: MIT
// ff::kggml::RosterPolicy — todo-2-29: roster placement under partial residency.
//
// The placement/eviction POLICY for the partial-residency regime todo-2-28 built. When the full
// expert set does not fit RAM+VRAM, this decides WHICH non-anchor experts hold a VRAM slab (hot,
// GPU-served) — the RAM<->VRAM boundary. The NVMe<->RAM boundary is 2-28's plain-LRU verb, consumed
// AS-IS (2-29 adds nothing there — design-ruling.md §1: "there's no processor on the NVMe").
//
// The one law (PO-1): placement changes WHERE compute happens, never WHAT. A declined admission is
// a clean skip — the expert stays CPU/NVMe-served, same numbers. All state is policy-private; the
// policy plugs into 2-28's five §9 seams and NEVER mutates residency, leases, or `out`.
//
// Design authority: _sahltt/todos/todo-2-29/{execution-packet.md,design-ruling.md} + D-238 (placement policy)..D-240 (placement measurement).
//   §1  the literal 256-OBSERVED-STEP ring (A1 ruled; the window slides on each layer's OWN observed
//       decode steps, not wall-clock tokens — human ruling 2026-07-18) — per-layer per-expert frequency
//   §2  the cost-aware CPU->GPU admission rule: hotness*per_hit_saving >= est_read+est_h2d,
//       +25% hysteresis on a slab-full swap (A2 ruled), eviction = coldest-by-heatmap
//   §4  the versioned JSON heatmap file (counts + hardware-keyed cost system_info)
//   §5  the cost source chain: file system_info -> burst-measured, never a constant
//   §6  the profiling burst (A3 ruled): admit-on-miss for N tokens IS the cost calibration
//
// This is 2-29's OWN worker-side code (compiled into ff_kcache, the tier_io.{h,cpp} precedent);
// it is NOT the fork and NOT a 2-28 seam it consumes. Config 1 (full residency) never constructs a
// RosterPolicy — the policy is gated behind partial_mode_ + FF_KCACHE_HEATMAP (null by default).
#pragma once

#include "ff/kcache.h"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ff {
namespace kggml {

class RosterPolicy {
public:
    // §4.3 load verdict (declared early — load_file returns it). Ok = counts + costs warm (device
    // match); DeviceMismatch = counts kept, costs re-measured (mini-burst); StaleKey = whole-file
    // reject (soft miss -> full burst); Malformed = corrupt file the operator pointed at (fail-fast);
    // Absent = no file (cold start -> full burst).
    enum class LoadVerdict { Ok, DeviceMismatch, StaleKey, Malformed, Absent };

    struct Config {
        int window           = 256;   // A1 ruled — the literal ring length
        int hysteresis_shift = 2;     // A2 ruled — >>2 == 25% swap margin
        int profile_tokens   = 512;   // A3: N_PROFILE = 2*window (burst = cost calibration)
        int k_max            = 16;    // per-frame id headroom (qwen35moe top-k<=8)
        // §6 device-mismatch mini-burst: ranking is warm from the file, only costs need measuring.
        int mini_burst_tokens = 64;
        // G5 (review-1): the NEVER-ADMIT-ALL estimate floor. §5/design §4 rule "measured-history
        // first, ESTIMATE fallback, never a hardcoded constant." A degenerate cost/saving (empty
        // system_info, a zero-promotion session, or a device that measured nothing) must NOT collapse
        // the threshold into admit-all (violating measured-else-estimated). When BOTH measurement
        // sources (cache means, file system_info) yield 0, the predicate first RE-MEASURES (a
        // mini-burst — bounded admit-on-miss that drives real promotions), and if STILL 0 it falls to
        // these structural conservative ESTIMATES so benefit>=cost stays a real gate. These are the
        // estimation-fallback the ruling permits — a last resort, never the primary cost, and never
        // silently degenerate. Representative NVMe-read + PCIe-H2D + hit-saving order of magnitude.
        double estimate_read_us   = 800.0;
        double estimate_h2d_us    = 190.0;
        double estimate_saving_us = 130.0;
        // todo-2-30 addendum C (D-247 (waste accounting)): batch-aware admission. When true, the benefit term adds the
        // triggering request's OWN hits at batch size (ctx.n_tokens): benefit += n_tokens*saving so a
        // prefill-sized request can justify its promotion within itself (H2D amortizes across the
        // batch). OFF by default (byte-identical to 2-29 — decode bs=1 adds exactly 1*saving, but the
        // gate stays disabled unless opted in, so the arithmetic is unchanged when off).
        bool   batch_aware_admit  = false;
    };

    // `cache` is borrowed (the cache owns the policy) and MAY be null for the hermetic policy-unit
    // reds (drive on_selection/admit directly + the test seams). `owned` is the (layer,expert) set
    // this worker serves — it fixes the persistence staleness fingerprint (§4.3). `model_id`/
    // `quant_tag` complete the staleness key. The cost hardware key (`device`) comes from the cache.
    RosterPolicy(HotExpertCache * cache, std::string model_id, std::string quant_tag,
                 int n_experts_total, std::vector<std::pair<int, int>> owned, const Config & cfg);

    // ---- the §9 seam targets (installed on the cache in HotExpertCache::init) ----
    // §9.1 selection observer: feeds the 256-observed-step ring (per layer). Runs on the compute thread.
    void on_selection(int layer, const uint32_t * expert_id, int n_assignments, int n_tokens);
    // §9.5 admission predicate: the threshold rule. Runs on the mover thread, BEFORE LruLayer::admit.
    bool admit(const HotExpertCache::AdmitCtx & ctx);
    // §9.2 promotion-cost observer: informational (the running means come via cache->cost_means()).
    void on_promotion_cost(int layer, int expert, double read_us, double h2d_us);
    // §2.4 the victim the mover passes to LruLayer::admit immediately after admit() returned true.
    // -1 => no policy victim => pure LRU (config-1-null-safe). Single mover thread => sequential.
    int victim_for(int layer);
    // §9.4 serialize the heatmap at session end (idempotent; atomic temp+rename). No-op if no path.
    void save();

    // todo-2-30 (D-247 (waste accounting)): the prediction->admission bridge. The PrefetchExecutor supplies a belief here;
    // the admission predicate then computes hotness' = max(window_count, hint) for the benefit term, so
    // a speculative expert can be ADMITTED on prediction alone — but STILL only through the one 2-29
    // gate (prediction proposes, the predicate disposes; retention authority is unchanged). The hint
    // EXPIRES after `horizon_steps` of THIS layer's observed steps (a one-step couple belief cannot
    // masquerade as window-stable heat). Hysteresis applies unchanged. Additive; under mu_.
    void expected_hits_hint(int layer, int expert, float hits, int horizon_steps);

    // ---- introspection / tests ----
    int      window_count(int layer, int expert) const;   // pure live 256-window frequency (R-HEATMAP-RING)
    // todo-2-30 (D-246 (prediction architecture)): additive const accessor — the WHOLE per-layer live-window count vector in one
    // lock (length n_experts_total; all-zero for an unobserved/unowned layer). The HeatmapPredictor
    // reads this ONCE per beliefs() call instead of n_experts window_count() calls (one mu_ hold, no
    // per-expert lock churn). Additive-only (does not touch 2-29's fields); the packet §1.2 accessor.
    std::vector<uint16_t> window_counts(int layer) const;
    uint32_t cumulative(int layer, int expert) const;      // monotonic session tally (persisted, warm-start)
    int      hotness(int layer, int expert) const;         // the predicate's view (warm prior until the ring fills)
    // OBSERVED-STEPS CLOCK (human ruling 2026-07-18, see the design-ruling addendum). Each layer owns
    // its OWN observed-step clock — the number of decode compute() calls in which THIS layer fired an
    // owned selection. tokens_seen(layer) reads that layer's clock; the no-arg tokens_seen() is the
    // WORKER-LEVEL max-over-owned-layers, a well-defined summary (NOT a global wall-clock-token count —
    // no worker-local counter can recover that under partial ownership). in_burst(layer) is the per-layer
    // burst gate; the no-arg in_burst() means "ANY owned layer still in its burst" (introspection only —
    // admit() gates per-layer on ctx.layer). Prefill never advances either.
    int64_t  observed_steps(int layer) const;              // this layer's observed-step clock
    int64_t  tokens_seen(int layer) const { return observed_steps(layer); }   // alias (per-layer)
    int64_t  tokens_seen() const;                          // worker-level MAX over owned layers (summary)
    bool     in_burst(int layer) const;                    // per-layer burst gate (the ruled semantics)
    bool     in_burst() const;                             // ANY owned layer still in burst (introspection)
    bool     warm_started() const { return warm_started_; }
    bool     warm_costs() const { return warm_costs_; }    // system_info kept (device matched)
    int      profile_tokens() const { std::lock_guard<std::mutex> lk(mu_); return cfg_.profile_tokens; }
    const std::string & path() const { return path_; }

    // Test seams (never used on the deployed path). All hermetic — no cache/CUDA needed.
    //  * seed the cost model directly so R-ADMIT-THRESHOLD asserts the pure predicate arithmetic.
    void set_costs_for_test(double read_us, double h2d_us, double saving_us);
    //  * override the resident-set query so R-HYSTERESIS injects residents without a live cache.
    void set_resident_provider_for_test(std::function<std::vector<int>(int)> f) { resident_provider_ = std::move(f); }
    //  * override the MRU..LRU order query so the G7 tie-break red injects an LRU order hermetically.
    void set_lru_order_provider_for_test(std::function<std::vector<int>(int)> f) { lru_order_provider_ = std::move(f); }
    //  * force the burst length (0 => threshold engages immediately) for deterministic reds.
    void set_profile_tokens_for_test(int n) { std::lock_guard<std::mutex> lk(mu_); cfg_.profile_tokens = n; }

    // ---- persistence wiring (HotExpertCache::init drives these; §4.2/§4.4/§4.5) ----
    // Resolve + remember the FF_KCACHE_HEATMAP path: a directory picks the §4.2 default name
    // (.ff_heatmap.<quant>.<fp[:12]>.json) inside it; a file is used verbatim. "" disables save/load.
    void set_path(const std::string & path);
    // Load-if-exists at init (after select_hot_set, before the mover starts). Validates the key
    // (§4.3), seeds the ranking (counts kept) + cost (system_info kept when the device matches), and
    // sets the burst length: 0 (warm, threshold immediate) / mini-burst (device mismatch) / full
    // N_PROFILE (cold or stale). Never fatal on a stale/absent file (soft miss -> burst); FAIL-FAST
    // (returns Malformed + *err) on a corrupt file the operator pointed at (the roster strictness).
    LoadVerdict load_file(std::string * err);

    // ---- persistence codec (public for the F3 golden-file cross-check + Stage-2 reds) ----
    // Serialize the current heatmap to a JSON v1 string (§4.1). `device` + measured costs go in
    // system_info; `counts` are the cumulative tallies.
    std::string serialize() const;
    // Load + validate a JSON v1 string against the live key (§4.3 split validity). Returns a verdict.
    LoadVerdict load_from_string(const std::string & json_text, std::string * err);
    // The owned-fingerprint (sha256-free: a stable order-independent digest of the sorted owned set).
    std::string owned_fingerprint() const { return owned_fp_; }

private:
    struct Frame { uint16_t ids[16]; uint8_t len = 0; };   // one token's selections (k_max<=16)
    struct LayerRing {
        std::vector<Frame> ring;          // window frames
        std::vector<uint16_t> counts;     // pure live-window frequency, length n_experts_total
        std::vector<uint32_t> cumulative; // monotonic session tally, length n_experts_total
        std::vector<uint32_t> warm_prior; // warm-start ranking (ratio-scaled to [0,window]); 0 if cold
        int head = 0;
        int filled = 0;                   // frames observed, capped at window
        // OBSERVED-STEPS CLOCK (human ruling 2026-07-18): decode observer calls for THIS layer — the
        // number of decode compute()s in which this layer fired an owned selection. This IS the layer's
        // well-defined worker-local clock: the burst and the window both slide on THIS layer's own
        // observations. It is NOT the global decode-token index (a partial-owner layer that sits out a
        // token simply does not tick — the omitted token carries no signal for this layer's heatmap).
        int64_t decode_calls = 0;
        // G5 (per-layer, ruled): the never-admit-all re-measure window, keyed to THIS layer's observed
        // steps. Armed once when the layer's cost is still degenerate after its burst; extends admit-on-
        // miss for mini_burst_tokens more of THIS layer's observed steps, then falls to the estimate.
        int64_t remeasure_until = -1;     // -1 => not armed; else the observed-step index the window ends at
        bool    remeasure_done  = false;
    };
    LayerRing & ring_for(int layer);      // lazily create (owned layers only); caller holds mu_
    void push_frame(LayerRing & lr, const uint32_t * ids, int len);   // the subtract/add slide; holds mu_
    double current_saving() const;        // §5 cost source chain: file/live/test; holds mu_
    std::vector<int> residents_of(int layer) const;   // resident_provider_ or cache_->layer_resident_experts
    std::vector<int> lru_order_of(int layer) const;    // lru_order_provider_ or cache_->layer_lru_order (MRU..LRU)

    HotExpertCache * cache_ = nullptr;
    std::string model_id_, quant_tag_;
    int n_experts_ = 0;
    std::vector<std::pair<int, int>> owned_;
    std::string owned_fp_;
    Config cfg_;

    mutable std::mutex mu_;               // guards the whole policy (per-request, never the hot loop)
    std::unordered_map<int, LayerRing> rings_;
    std::unordered_map<int, int> pending_victim_;   // layer -> coldest-by-heatmap victim (or -1)
    // todo-2-30 (D-247 (waste accounting)): the expected-hits hints (the PrefetchExecutor's belief bridge). Keyed
    // (layer*1000000 + expert). Each hint carries its hit weight + the layer-observed-step index it
    // expires at; admit() reads max(window_count, live hint) for the benefit term and drops an expired
    // hint. Additive — an empty map (config-1 / 2-29-only) is the byte-identical no-hint path.
    struct Hint { float hits = 0; int64_t expires_at = -1; };
    std::unordered_map<long long, Hint> hints_;
    float active_hint_locked(int layer, int expert) const;   // live (unexpired) hint, else 0; holds mu_

    // WORKER-OBSERVED-STEPS semantics (human ruling 2026-07-18; supersedes the gap-fix-2 max-over-
    // layers "global decode token" scheme). The pass-3 review PROVED no worker-local counter can track
    // GLOBAL decode tokens under partial ownership: dispatch omits empty receiver parts (planner.cpp)
    // and multi-lane receivers skip unowned lanes (receiver.py), so tokens that never touch this worker
    // are INVISIBLE to it — the MAX-over-layers undercounts exactly those silent tokens. The human ruled
    // the counters use the honest, well-defined WORKER-OBSERVED-STEPS clock instead: observed activity
    // IS the signal both the window and the burst exist to accumulate; a token that never touches a
    // layer carries no signal for that layer's heatmap.
    //
    // The chosen form is PER-LAYER (design-ruling addendum §per-layer): each layer's burst and window
    // slide on ITS OWN observations (LayerRing::decode_calls). A layer's burst ends at its own N
    // observed steps; layers exit the burst INDEPENDENTLY. This is fully well-defined and needs no
    // cross-layer inference (ascending-layer boundary inference is AMBIGUOUS under alternation — not
    // built on). admit() gates on ctx.layer's own clock; in_burst(layer) is per-layer. The old global
    // tokens_seen_ scalar and the ref_layer_ gate are GONE — replaced by per-layer LayerRing state.
    // ref_layer_ is retained ONLY as a diagnostic anchor (the lowest owned layer); it gates nothing.
    // The step-id-on-the-wire plumb (a true global clock) is a recorded FUTURE option, not now.
    int     ref_layer_ = -1;              // diagnostic anchor only (lowest owned layer); gates nothing

    // §5 cost model. warm_* seed from the file's system_info (device-matched); test_* override.
    bool   warm_started_ = false;         // a valid file (counts kept) seeded the ranking
    bool   warm_costs_   = false;         // system_info kept (device matched) => costs warm too
    double file_read_us_ = 0, file_h2d_us_ = 0, file_saving_us_ = 0;
    bool   test_costs_   = false;
    double test_read_us_ = 0, test_h2d_us_ = 0, test_saving_us_ = 0;

    std::string path_;                    // FF_KCACHE_HEATMAP resolved file path ("" => no save/load)
    std::string device_;                  // live device name (from the cache) — the cost hardware key
    bool saved_ = false;                  // on_session_end idempotency

    std::function<std::vector<int>(int)> resident_provider_;
    std::function<std::vector<int>(int)> lru_order_provider_;   // G7: MRU..LRU tie-break source
};

} // namespace kggml
} // namespace ff
