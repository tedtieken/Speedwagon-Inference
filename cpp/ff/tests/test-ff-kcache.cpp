// SPDX-License-Identifier: MIT
// todo-2-23 — HotExpertCache unit tier (test-plan §1, T-1..T-5). HERMETIC: writes tiny synthetic
// F32 .gguf_ff shard sets (gguf C API, the test-ff-kggml-topology precedent) + drives:
//   lru    (T-1)  pure per-layer LruLayer state machine + eviction + byte budget
//   async  (T-2)  fake-mover async policy: miss-returns-before-promotion, failed promotion,
//                 queue bound (drop), shutdown-join
//   split  (T-3)  the mixed hit/miss partition helper vs whole-set compute_request (fp envelope)
//                 + all-hit / all-miss fast paths + bs>1
//   capi   (T-4)  the ffkggml_cache_* C ABI + null/range guards + stats size-query + AC-9
//   roster (T-5)  parse_roster_json valid + the malformed matrix + truncate-to-capacity
// No staged model, no GPU (device="CPU") — so it ALWAYS runs and auto-joins `ctest -L ff`.

#include "ff/kcache.h"
#include "ff/kggml.h"
#include "ff/ffkggml_capi.h"
#include "tier_io.h"   // todo-2-28: the NVMe-tier batched reader (src/profile on the test include path)

#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>   // setrlimit (RLIMIT_MEMLOCK forced-fail child)
#include <sys/wait.h>       // waitpid
#include <sys/mman.h>       // mincore / madvise (A-F1 prefault full-coverage check)
#include <unistd.h>         // fork, _exit, dup/dup2, read, lseek
#include <fcntl.h>          // open, O_RDONLY (todo-2-28 tier_io ref reader)
#include <cstdlib>          // posix_memalign, free, mkstemp, strtol

using ff::kggml::ExpertSet;
using ff::kggml::BufferMode;
using ff::kggml::Compute;
using ff::kggml::HotExpertCache;
using ff::kggml::LruLayer;
using ff::kggml::Lease;
using ff::kggml::SlotState;
using ff::kggml::LayerStats;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static const int HID = 4, NFF = 6;

static void ensure_dir(const std::string & d) { std::filesystem::create_directories(d); }

// todo-2-20g gap-fix-2 (R1/R2/R5): the cache-tier synthetic shard writer, parametrized on the axes the
// cache path guards. Defaults reproduce the canonical qwen3moe gated_separate v2 shard (all existing
// callers unchanged). `arch` sets general.architecture (an inadmissible arch must fatal at cache init);
// `clamp`>0 emits the paired SwiGLU-clamp keys and `scale` emits per-expert scale sidecars (both are
// cache-unsupported axes -> cache init must fatal).
static void write_shard(const std::string & root, int L, int E, uint32_t seed,
                        const char * arch = "qwen3moe", float clamp = 0.0f, bool scale = false,
                        int nff = NFF) {
    // `nff` (default NFF) parametrizes the expert's intermediate size — R-WORKING-SET writes layers
    // at DIFFERENT nff to produce genuinely uneven shard byte sizes (so the working-set probe's
    // per-layer UNION is distinguishable from a single-representative multiplication).
    ggml_init_params ip; ip.mem_size = (size_t) 4 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, nff);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, nff);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nff, HID);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    for (ggml_tensor * t : { gate, up, down }) {
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng);
    }
    ggml_tensor * gs = nullptr, * us = nullptr, * ds = nullptr;
    if (scale) {
        gs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1); ggml_set_name(gs, "ffn_gate_scale"); ((float*)gs->data)[0] = 1.5f;
        us = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1); ggml_set_name(us, "ffn_up_scale");   ((float*)us->data)[0] = 0.7f;
        ds = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1); ggml_set_name(ds, "ffn_down_scale"); ((float*)ds->data)[0] = 1.2f;
    }
    gguf_context * gg = gguf_init_empty();
    // gap-fix-1 (F2): the reader now requires the schema key (+ ffn_layout at v2) — emit
    // a conformant gated_separate v2 shard so the hermetic cache tier stays valid.
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
    // 2-20g gap-fix-1 (G1): compute_request fatals an absent/inadmissible source arch on BOTH legs;
    // real ff-split shards carry general.architecture (qwen3moe -> neutral expert-FFN tuple).
    gguf_set_val_str(gg, "general.architecture", arch);
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) nff);
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t) L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t) E);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    if (clamp > 0.0f) {
        gguf_set_val_f32(gg, "speedwagon.swiglu_clamp", clamp);
        gguf_set_val_str(gg, "speedwagon.swiglu_clamp_mode", "activated_gate_upper");
    }
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    if (scale) { gguf_add_tensor(gg, gs); gguf_add_tensor(gg, us); gguf_add_tensor(gg, ds); }
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.f32.gguf_ff", root.c_str(), L, E);
    gguf_write_to_file(gg, fn, false);
    gguf_free(gg); ggml_free(ctx);
}

static std::string write_set(const std::string & base, const char * sub, int layer, int nexp) {
    std::string dir = base + "/" + sub; ensure_dir(dir);
    for (int e = 0; e < nexp; ++e) write_shard(dir, layer, e, 7000u + (uint32_t) (layer * 97 + e));
    return dir;
}

static std::vector<std::pair<int,int>> pairs_layer(int L, int n) {
    std::vector<std::pair<int,int>> v; for (int e = 0; e < n; ++e) v.push_back({L, e}); return v;
}
static std::vector<float> make_act(int hidden, int n_tokens, uint32_t seed) {
    std::mt19937 rng(seed); std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> a((size_t) hidden * n_tokens); for (auto & x : a) x = u(rng); return a;
}
static void make_ready(LruLayer & lc, int e) {
    if (lc.try_enqueue(e) != LruLayer::Enq::Queued) return;
    auto ad = lc.admit(e);
    if (ad.kind == LruLayer::Admit::Reserved) lc.publish(ad.slot, ad.generation, e, true);
}
static float maxabs(const std::vector<float>&a, const std::vector<float>&b){ float m=0; for(size_t i=0;i<a.size();++i) m=std::max(m,std::fabs(a[i]-b[i])); return m; }

// ================================ T-1: pure LruLayer ================================
static void sub_lru(const std::string & base) {
    // LRU_LAYER_ISOLATION: same expert id in two layers = independent state.
    {
        LruLayer l0(0, 2, 100, 200), l1(1, 2, 100, 200);
        make_ready(l0, 5); make_ready(l1, 5);
        // Pressure L0: insert 6,7 -> evicts within L0 only.
        make_ready(l0, 6); make_ready(l0, 7);   // cap 2 -> 5 then 6 evicted
        CHECK(!l0.is_ready(5), "LRU_LAYER_ISOLATION: L0 evicted 5 under pressure");
        CHECK(l1.is_ready(5), "LRU_LAYER_ISOLATION: L1 kept 5 (independent per-layer LRU)");
        CHECK(l1.stats().evictions == 0, "LRU_LAYER_ISOLATION: L1 saw no eviction from L0 pressure");
    }
    // LRU_TOUCH_MRU_AND_EVICT: cap 2, access A/B/A/C -> B is the victim (LRU not FIFO).
    {
        LruLayer lc(0, 2, 100, 200);
        make_ready(lc, 10); make_ready(lc, 11);         // A=10, B=11
        Lease ls; CHECK(lc.lookup(10, &ls), "LRU_TOUCH: A hit"); lc.release(ls);   // touch A -> MRU
        make_ready(lc, 12);                              // C=12 -> evict LRU = B(11)
        CHECK(lc.is_ready(10) && lc.is_ready(12), "LRU_TOUCH: A,C resident");
        CHECK(!lc.is_ready(11), "LRU_TOUCH_MRU_AND_EVICT: B is the victim (proves LRU, not FIFO)");
        auto vic = lc.eviction_victims();
        CHECK(!vic.empty() && vic.back() == 11, "LRU_TOUCH: victim ring records B");
    }
    // LRU_PENDING_DEDUP: repeated enqueue while pending queues once, stays a miss.
    {
        LruLayer lc(0, 2, 100, 200);
        CHECK(lc.try_enqueue(3) == LruLayer::Enq::Queued, "LRU_PENDING_DEDUP: first enqueue Queued");
        CHECK(lc.try_enqueue(3) == LruLayer::Enq::Deduped, "LRU_PENDING_DEDUP: second enqueue Deduped");
        Lease ls; CHECK(!lc.lookup(3, &ls), "LRU_PENDING_DEDUP: pending expert is a miss");
        CHECK(lc.stats().promo_deduped == 1 && lc.stats().promo_queued == 1, "LRU_PENDING_DEDUP: counters");
    }
    // LRU_SAFE_PUBLICATION: a Loading slot is never a hit; only a completed generation is.
    {
        LruLayer lc(0, 2, 100, 200);
        lc.try_enqueue(4); auto ad = lc.admit(4);   // slot now Loading
        Lease ls; CHECK(!lc.lookup(4, &ls), "LRU_SAFE_PUBLICATION: Loading slot is a miss");
        CHECK(lc.slot_state(ad.slot) == SlotState::Loading, "LRU_SAFE_PUBLICATION: slot is Loading");
        lc.publish(ad.slot, ad.generation, 4, true);
        CHECK(lc.lookup(4, &ls), "LRU_SAFE_PUBLICATION: hit only after publish"); lc.release(ls);
    }
    // LRU_LEASE_SAFETY: an in-use slot is never overwritten; no evictable slot -> NoSlot (drop).
    {
        LruLayer lc(0, 2, 100, 200);
        make_ready(lc, 20); make_ready(lc, 21);
        Lease la, lb; CHECK(lc.lookup(20,&la) && lc.lookup(21,&lb), "LRU_LEASE_SAFETY: both leased");
        lc.try_enqueue(22); auto ad = lc.admit(22);
        CHECK(ad.kind == LruLayer::Admit::NoSlot, "LRU_LEASE_SAFETY: all-leased -> NoSlot (no overwrite)");
        CHECK(lc.is_ready(20) && lc.is_ready(21), "LRU_LEASE_SAFETY: leased slots untouched");
        CHECK(lc.stats().promo_dropped == 1, "LRU_LEASE_SAFETY: NoSlot counted as drop");
        lc.release(la);                              // free a lease
        lc.try_enqueue(22); auto ad2 = lc.admit(22);
        CHECK(ad2.kind == LruLayer::Admit::Reserved, "LRU_LEASE_SAFETY: evicts once a lease frees");
        lc.publish(ad2.slot, ad2.generation, 22, true);
        CHECK(!lc.is_ready(20), "LRU_LEASE_SAFETY: unleased victim (20) evicted"); lc.release(lb);
    }
    // LRU_BYTE_BUDGET: capacity from allocator-real slot bytes; Σ alloc <= budget; below-one-slot fails.
    {
        std::string dir = write_set(base, "budget", 3, 4);
        // slot ~= 3 * ~96B F32 tensors (+ alignment). Budget 600 -> capacity ~2 (forces eviction).
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 600, {}, &err);
        CHECK(ok, "LRU_BYTE_BUDGET: init at a small budget");
        if (ok) {
            LayerStats s = c.layer_stats(3);
            CHECK(s.slot_bytes > 0 && s.capacity >= 1, "LRU_BYTE_BUDGET: slot_bytes>0, capacity>=1");
            CHECK(s.allocated_bytes <= s.budget_bytes || s.capacity == 4, "LRU_BYTE_BUDGET: Σ alloc <= budget");
            CHECK((int64_t) s.capacity * s.slot_bytes <= s.budget_bytes, "LRU_BYTE_BUDGET: capacity*slot<=budget");
        }
        HotExpertCache c2; std::string err2;
        bool bad = c2.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 10, {}, &err2);
        CHECK(!bad, "LRU_BYTE_BUDGET: budget below one slot fails structurally");
        CHECK(err2.find("layer 3") != std::string::npos, "LRU_BYTE_BUDGET: error names the layer");
    }
}

// ================================ T-2: async policy (fake mover) ================================
static void sub_async(const std::string & base) {
    std::string dir = write_set(base, "async", 3, 4);
    // MISS_RETURNS_BEFORE_PROMOTION + phase order + thread ids.
    {
        HotExpertCache c; std::string err;
        std::atomic<bool> hook_entered{false}, release{false}, hook_done{false};
        std::atomic<std::thread::id> hook_tid;
        std::atomic<long long> t_hook_complete{0};
        c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {}, &err);   // big budget -> cap 4
        c.set_copy_hook_for_test([&](int, int, int) {
            hook_entered = true; hook_tid = std::this_thread::get_id();
            while (!release.load() && !c.is_stopping()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            t_hook_complete = std::chrono::steady_clock::now().time_since_epoch().count();
            hook_done = true;
            return true;
        });
        auto a = make_act(HID, 1, 11);
        std::vector<uint32_t> tok{0,0}, eid{0,1}; std::vector<float> w{0.5f,0.5f};
        std::vector<float> out((size_t) HID);
        bool ok = c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 2, out.data(), &err);
        long long t_foreground_return = std::chrono::steady_clock::now().time_since_epoch().count();
        CHECK(ok, "T-2 MISS_RETURNS: compute (cold, CPU-served) returned");
        // Deterministically wait for the mover to ENTER the (blocked) promotion copy, then assert
        // the foreground already returned with the promotion still incomplete.
        for (int i = 0; i < 2000 && !hook_entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(hook_entered.load() && !hook_done.load(), "T-2 MISS_RETURNS: foreground returned before promotion completed");
        CHECK(hook_tid.load() != std::this_thread::get_id(), "T-2 MISS_RETURNS: mover thread id != foreground");
        // Re-issue the same expert -> a second CPU miss, no wait (promotion still blocked).
        std::vector<float> out2((size_t) HID);
        bool ok2 = c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 2, out2.data(), &err);
        CHECK(ok2 && out2 == out, "T-2 MISS_RETURNS: re-issue still a CPU miss (deterministic, no wait)");
        // Release -> publish -> next request is a hit.
        release = true; c.drain_for_test();
        CHECK(t_hook_complete.load() > t_foreground_return, "T-2 phase: foreground_return < promotion_complete");
        std::vector<float> out3((size_t) HID);
        bool ok3 = c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 2, out3.data(), &err);
        CHECK(ok3, "T-2 MISS_RETURNS: post-publish request served");
        CHECK(c.layer_stats(3).ready_hits >= 1, "T-2 MISS_RETURNS: promoted expert is now a hit");
    }
    // FAILED_PROMOTION: a failed copy returns the slot to non-resident; next access CPU-correct.
    {
        HotExpertCache c; std::string err;
        c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {}, &err);
        c.set_copy_hook_for_test([&](int, int, int){ return false; });   // always fail
        auto a = make_act(HID, 1, 12);
        std::vector<uint32_t> tok{0}, eid{2}; std::vector<float> w{0.7f};
        std::vector<float> out((size_t) HID);
        CHECK(c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &err), "T-2 FAILED_PROMOTION: miss served");
        c.drain_for_test();
        CHECK(c.layer_stats(3).promo_failed >= 1, "T-2 FAILED_PROMOTION: failure counted");
        std::vector<float> out2((size_t) HID);
        CHECK(c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out2.data(), &err) && out2==out,
              "T-2 FAILED_PROMOTION: retryable, still CPU-correct (not resident)");
    }
    // QUEUE_BOUND: a full queue drops performance work, correctness intact.
    {
        HotExpertCache c; std::string err;
        std::atomic<bool> release{false};
        c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {}, &err);
        c.set_queue_bound_for_test(2);
        c.set_copy_hook_for_test([&](int,int,int){ while(!release.load() && !c.is_stopping()) std::this_thread::sleep_for(std::chrono::milliseconds(1)); return true; });
        auto a = make_act(HID, 1, 13);
        bool all_ok = true;
        for (int e = 0; e < 4; ++e) {   // 4 distinct cold misses; mover pops 1 (blocks), queue bound 2 -> 1 drop
            std::vector<uint32_t> tok{0}, eid{(uint32_t)e}; std::vector<float> w{0.5f};
            std::vector<float> out((size_t) HID);
            all_ok &= c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &err);
        }
        CHECK(all_ok, "T-2 QUEUE_BOUND: every request correct despite a full queue");
        CHECK(c.layer_stats(3).promo_dropped >= 1, "T-2 QUEUE_BOUND: over-bound promotion dropped (perf only)");
        release = true; c.drain_for_test();
    }
    // SHUTDOWN_JOIN: shutdown during a blocked fake copy wakes + joins the mover (no deadlock/UAF).
    {
        bool reached = false;
        {
            HotExpertCache c; std::string err;
            c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {}, &err);
            c.set_copy_hook_for_test([&](int,int,int){ while(!c.is_stopping()) std::this_thread::sleep_for(std::chrono::milliseconds(1)); return true; });
            auto a = make_act(HID, 1, 14);
            std::vector<uint32_t> tok{0}, eid{0}; std::vector<float> w{1.0f};
            std::vector<float> out((size_t) HID);
            c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &err);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));  // let the mover enter the hook
        }   // destructor: stopping=true -> hook returns -> mover joins
        reached = true;
        CHECK(reached, "T-2 SHUTDOWN_JOIN: destructor joined the mover blocked in a copy (no deadlock)");
    }
}

// ================================ T-3: mixed partition helper ================================
static void sub_split(const std::string & base) {
    std::string dir = write_set(base, "split", 3, 4);
    ExpertSet es; std::string err;
    CHECK(es.load(dir, "f32", pairs_layer(3, 4), BufferMode::Plain, "CPU", &err), "T-3 whole-set load");
    Compute cmp("CPU", 1);

    auto a = make_act(HID, 2, 21);   // bs>1 (n_tokens=2)
    // A request with NON-UNIFORM per-token hit/miss once experts {0,1} are prewarmed:
    //   token0: experts 0,1,2  (2 hit, 1 miss)   token1: experts 2,3,0 (1 hit, 2 miss)
    std::vector<uint32_t> tok{0,0,0, 1,1,1};
    std::vector<uint32_t> eid{0,1,2, 2,3,0};
    std::vector<float>    w  {0.4f,0.3f,0.3f, 0.5f,0.2f,0.3f};
    std::vector<float> ref((size_t) HID * 2);
    CHECK(ff::kggml::compute_request(es, cmp, 3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, ref.data(), &err),
          "T-3 whole-set reference compute");

    // Mixed: prewarm {0,1} so the request straddles resident + cold with variable per-token k.
    HotExpertCache c; std::string cerr;
    CHECK(c.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {{3,0},{3,1}}, &cerr), "T-3 mixed cache init (prewarm 0,1)");
    std::vector<float> got((size_t) HID * 2);
    CHECK(c.compute(3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, got.data(), &cerr), "T-3 mixed compute");
    float d = maxabs(got, ref);
    CHECK(d < 1e-3f, "T-3 mixed hit+miss == whole-set within fp-reassociation envelope");
    std::fprintf(stdout, "  T-3 mixed maxabs=%g\n", d);

    // all-miss fast path: fresh cache, all-cold request -> byte-exact to compute_request.
    {
        HotExpertCache c2; std::string e2;
        c2.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {}, &e2);
        std::vector<float> got2((size_t) HID * 2);
        CHECK(c2.compute(3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, got2.data(), &e2), "T-3 all-miss compute");
        CHECK(got2 == ref, "T-3 all-miss fast path == whole-set (byte-exact, same CPU graph)");
        c2.drain_for_test();
    }
    // all-hit fast path: prewarm all 4 -> whole request hits over slabs; within envelope of ref.
    {
        HotExpertCache c3; std::string e3;
        c3.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {{3,0},{3,1},{3,2},{3,3}}, &e3);
        std::vector<float> got3((size_t) HID * 2);
        CHECK(c3.compute(3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, got3.data(), &e3), "T-3 all-hit compute");
        CHECK(maxabs(got3, ref) < 1e-3f, "T-3 all-hit fast path over slabs == whole-set within envelope");
    }

    // --- gap-fix-1 D-174 (distinct-plane padding): the mixed hit subgraph must pad with DISTINCT planes (never a repeat
    //     within a token — the Ampere MMQ illegal-access root cause). ---
    // D-174 (distinct-plane padding) repeats-guard: forcing the pre-fix repeated pad id must trip the distinctness backstop.
    {
        HotExpertCache cg; std::string eg;
        cg.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {{3,0},{3,1}}, &eg);   // mixed: 0,1 resident, 2,3 cold
        cg.set_force_pad_repeat_for_test(true);
        std::vector<float> gg((size_t) HID * 2);
        bool cok = cg.compute(3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, gg.data(), &eg);
        CHECK(!cok, "T-3 D-174 (distinct-plane padding) repeats-guard: forced repeated pad id -> compute fails (distinctness backstop fires)");
        CHECK(eg.find("non-distinct") != std::string::npos, "T-3 D-174 (distinct-plane padding): error names the non-distinct plane id");
    }
    // Both regimes (gap-fix-1 §Step2.3): bs=1 (decode / MMVQ) AND bs>=9 (prefill / MMQ). On CPU
    // both are numerically exact; the crash-avoidance is proven on the the-reference-workstation GPU. Here we assert
    // the distinct-pad mixed path stays within the fp-reassociation envelope in BOTH regimes.
    for (int BS : {1, 9}) {
        const int K = 3;
        auto ab = make_act(HID, BS, 300u + (uint32_t) BS);
        std::vector<uint32_t> tb, eb; std::vector<float> wb;
        std::mt19937 rng(9000u + BS);
        for (int t = 0; t < BS; ++t) {                       // K distinct experts per token over {0,1,2,3}
            std::vector<int> perm{0,1,2,3}; std::shuffle(perm.begin(), perm.end(), rng);
            for (int j = 0; j < K; ++j) { tb.push_back((uint32_t) t); eb.push_back((uint32_t) perm[j]); wb.push_back(0.2f + 0.1f * j); }
        }
        std::vector<float> refb((size_t) HID * BS), gotb((size_t) HID * BS);
        std::string eb2;
        ExpertSet esb; esb.load(dir, "f32", pairs_layer(3, 4), BufferMode::Plain, "CPU", &eb2);
        Compute cmpb("CPU", 1);
        CHECK(ff::kggml::compute_request(esb, cmpb, 3, ab.data(), BS, HID, tb.data(), eb.data(), wb.data(), (int) tb.size(), refb.data(), &eb2),
              (std::string("T-3 bs=") + std::to_string(BS) + " whole-set ref").c_str());
        HotExpertCache cb; std::string eb3;
        cb.init(dir, "f32", pairs_layer(3, 4), "CPU", 1, 100000, {{3,0},{3,1}}, &eb3);   // partial residency -> mixed
        CHECK(cb.compute(3, ab.data(), BS, HID, tb.data(), eb.data(), wb.data(), (int) tb.size(), gotb.data(), &eb3),
              (std::string("T-3 bs=") + std::to_string(BS) + " mixed compute (distinct pad)").c_str());
        CHECK(maxabs(gotb, refb) < 1e-3f,
              (std::string("T-3 bs=") + std::to_string(BS) + " mixed == whole-set within envelope").c_str());
    }
}

// gap-fix-1 F2 helpers -------------------------------------------------------------------------------
// A stats JSON is COMPLETE iff it ends with '}' and its brace/bracket depth balances to zero without
// ever going negative. The stats_json string values (device / residency-mode names) contain no
// braces/brackets, so a raw depth count is exact; a truncated capture ends mid-structure -> unbalanced.
static bool json_complete(const char * s) {
    if (!s || !*s) return false;
    int depth = 0; char last = 0;
    for (const char * p = s; *p; ++p) {
        char c = *p;
        if (c == '{' || c == '[') { ++depth; }
        else if (c == '}' || c == ']') { if (--depth < 0) { return false; } }
        if (c != ' ' && c != '\n' && c != '\t' && c != '\r') { last = c; }
    }
    return depth == 0 && (last == '}' || last == ']');
}
// The FIXED two-call stats protocol (mirrors the ggml_cpu wrapper's retry-on-outgrew, F2): the fill
// call returns the TRUE current length; if it outgrew the buffer (a live mover grew the JSON between
// the size query and the fill), resize to the reported length and refill, bounded — a complete,
// self-consistent snapshot. Returns "" only in the pathological grew-every-refill case (never a
// knowingly-truncated capture).
static std::string capi_stats_retry(ffkggml_cache * h) {
    int need = ffkggml_cache_stats_json(h, nullptr, 0);
    if (need <= 0) { return ""; }
    for (int i = 0; i < 8; ++i) {
        std::vector<char> buf((size_t) need + 1);
        int got = ffkggml_cache_stats_json(h, buf.data(), (int) buf.size());
        if (got <= 0) { return ""; }
        if (got <= (int) buf.size() - 1) { return std::string(buf.data()); }
        need = got;
    }
    return "";
}
// The NAIVE (pre-fix) protocol: a single fill sized from a (possibly stale) prior query — NO
// outgrew check. Truncates when the stats grew past the stale cap.
static std::string capi_stats_naive_with_cap(ffkggml_cache * h, int cap) {
    std::vector<char> buf((size_t) cap + 1);
    ffkggml_cache_stats_json(h, buf.data(), (int) buf.size());
    return std::string(buf.data());
}

// ================================ T-4: C ABI ================================
static void sub_capi(const std::string & base) {
    std::string dir = write_set(base, "capi", 3, 4);
    char eb[512];
    int32_t L[4] = {3,3,3,3}, E[4] = {0,1,2,3};
    // Happy path. PREWARM the two experts this cell computes (todo-2-25 issue-13 stats_json flake):
    // with a cold miss the compute below queues an ASYNC promotion whose mover thread mutates the
    // stat counters between the two ffkggml_cache_stats_json calls (size-query then fill), growing
    // the JSON so `got == need` intermittently fails (a TOCTOU against a live mover). Prewarm is
    // synchronous + before-serving, so compute is all-hit, NO mover fires, and the snapshot is
    // quiescent — the size-query/fill/layer-naming ABI contract is exercised identically, no
    // assertion weakened.
    int32_t PL[2] = {3,3}, PE[2] = {0,1};
    ffkggml_cache * h = ffkggml_cache_new(dir.c_str(), "f32", L, E, 4, "CPU", 1, 100000,
                                          PL, PE, 2, eb, sizeof(eb));
    CHECK(h != nullptr, "T-4 cache_new happy path");
    if (h) {
        auto a = make_act(HID, 1, 31);
        uint32_t tok[2] = {0,0}, eid[2] = {0,1}; float w[2] = {0.5f,0.5f};
        std::vector<float> out((size_t) HID);
        int rc = ffkggml_cache_compute(h, 3, a.data(), 1, HID, tok, eid, w, 2, out.data(), eb, sizeof(eb));
        CHECK(rc == 0, "T-4 cache_compute rc==0");
        int need = ffkggml_cache_stats_json(h, nullptr, 0);
        CHECK(need > 0, "T-4 stats_json size-query returns length");
        std::vector<char> buf((size_t) need + 1);
        int got = ffkggml_cache_stats_json(h, buf.data(), (int) buf.size());
        CHECK(got == need && std::strstr(buf.data(), "\"layer\":3"), "T-4 stats_json fills + names the layer");
        ffkggml_cache_free(h);
    }

    // --- gap-fix-1 F2: the stats_json two-call protocol is robust to a mover GROWING the JSON between
    //     the size query and the fill. The row's prewarm made the T-4 happy path quiescent (fine for
    //     the ABI-contract assertion above) but REMOVED all coverage of the real, reachable race —
    //     while the wrapper (ggml_cpu/__init__.py) and any live caller poll during mover activity. The
    //     LIBRARY fix is the retry-on-outgrew caller protocol (capi_stats_retry, mirroring the wrapper);
    //     here we verify it against a GROWN and a CONCURRENT snapshot, not a quiescent one.
    {
        // (A) DETERMINISTIC forced-race (no threads): grow the stats synchronously (all-hit computes
        //     record hit-latency floats + bump counters), then show the NAIVE stale-sized fill
        //     TRUNCATES to an INCOMPLETE JSON while retry-on-outgrew stays COMPLETE. This is the
        //     forced-FAIL negative — it fails on the pre-fix naive protocol (Codex: 8/100 truncated).
        std::string d2 = write_set(base, "capi_race", 5, 4);
        int32_t RL[4] = {5,5,5,5}, RE[4] = {0,1,2,3};
        int32_t RPL[2] = {5,5}, RPE[2] = {0,1};
        ffkggml_cache * hr = ffkggml_cache_new(d2.c_str(), "f32", RL, RE, 4, "CPU", 1, 100000,
                                               RPL, RPE, 2, eb, sizeof(eb));   // prewarm {0,1} -> all-hit, NO mover
        CHECK(hr != nullptr, "T-4 F2 race: cache_new (prewarmed, deterministic)");
        if (hr) {
            int needA = ffkggml_cache_stats_json(hr, nullptr, 0);   // pristine: lookups=0, latencies n=0 -> short
            CHECK(needA > 0, "T-4 F2 race: pristine size query");
            auto a = make_act(HID, 1, 41);
            uint32_t tok[2] = {0,0}, eid[2] = {0,1}; float w[2] = {0.5f,0.5f};
            std::vector<float> out((size_t) HID);
            for (int k = 0; k < 64; ++k)   // all-hit -> counters + hit-latency floats grow the JSON, no mover
                ffkggml_cache_compute(hr, 5, a.data(), 1, HID, tok, eid, w, 2, out.data(), eb, sizeof(eb));
            int needB = ffkggml_cache_stats_json(hr, nullptr, 0);
            CHECK(needB > needA, "T-4 F2 race: compute activity GREW the stats JSON (counters + latency floats lengthen)");
            std::string naive = capi_stats_naive_with_cap(hr, needA);   // stale cap -> truncated
            CHECK((int) naive.size() == needA && !json_complete(naive.c_str()),
                  "T-4 F2 race: NAIVE stale-sized fill TRUNCATES to an INCOMPLETE JSON (the pre-fix bug)");
            std::string fixed = capi_stats_retry(hr);
            CHECK(json_complete(fixed.c_str()) && (int) fixed.size() >= needB,
                  "T-4 F2 race: retry-on-outgrew yields a COMPLETE snapshot (the library fix)");
            ffkggml_cache_free(hr);
        }

        // (B) LIVE concurrent path: a background thread churns cold misses (rotating experts under a
        //     small budget -> continuous evict/promote, firing the async mover that mutates stats),
        //     while the main thread polls stats via the FIXED protocol. EVERY poll must be a complete
        //     JSON — the concurrent-snapshot property tested against the fixed library (restores the
        //     pre-change cold-path coverage the prewarm removed).
        std::string d3 = write_set(base, "capi_live", 6, 4);
        int32_t LL[4] = {6,6,6,6}, LE[4] = {0,1,2,3};
        ffkggml_cache * hl = ffkggml_cache_new(d3.c_str(), "f32", LL, LE, 4, "CPU", 1, 600,
                                               nullptr, nullptr, 0, eb, sizeof(eb));  // budget 600 -> cap 2 -> churn
        CHECK(hl != nullptr, "T-4 F2 live: cache_new (no prewarm -> mover fires on cold misses)");
        if (hl) {
            std::atomic<bool> stop{false};
            std::atomic<int> polls{0}, incomplete{0};
            std::thread churn([&]() {
                auto a = make_act(HID, 1, 42);
                std::vector<float> out((size_t) HID);
                for (int i = 0; i < 20000 && !stop.load(); ++i) {
                    uint32_t tok[1] = {0}, eid[1] = {(uint32_t) (i % 4)}; float w[1] = {1.0f};   // rotate -> churn
                    ffkggml_cache_compute(hl, 6, a.data(), 1, HID, tok, eid, w, 1, out.data(), eb, sizeof(eb));
                }
            });
            for (int i = 0; i < 400; ++i) {
                std::string js = capi_stats_retry(hl);
                polls.fetch_add(1);
                if (!json_complete(js.c_str())) { incomplete.fetch_add(1); }
            }
            stop.store(true);
            churn.join();
            CHECK(polls.load() > 0 && incomplete.load() == 0,
                  "T-4 F2 live: EVERY retry-protocol stats snapshot is COMPLETE under a live concurrent mover");
            std::fprintf(stdout, "  T-4 F2 live: %d concurrent polls, %d incomplete\n", polls.load(), incomplete.load());
            ffkggml_cache_free(hl);
        }
    }

    ffkggml_cache_free(nullptr);   // NULL-safe
    // Guards (day one, lesson-34).
    CHECK(ffkggml_cache_new(nullptr, "f32", L, E, 4, "CPU", 1, 100, nullptr,nullptr,0, eb, sizeof(eb)) == nullptr, "T-4 guard: null root");
    CHECK(ffkggml_cache_new(dir.c_str(), "f32", nullptr, nullptr, 4, "CPU", 1, 100, nullptr,nullptr,0, eb, sizeof(eb)) == nullptr, "T-4 guard: null arrays with n_pairs>0");
    CHECK(ffkggml_cache_new(dir.c_str(), "f32", L, E, 4, "CPU", 1, 0, nullptr,nullptr,0, eb, sizeof(eb)) == nullptr, "T-4 guard: budget<=0");
    CHECK(ffkggml_cache_compute(nullptr, 3, nullptr,1,HID,nullptr,nullptr,nullptr,1,nullptr,eb,sizeof(eb)) != 0, "T-4 guard: null cache compute");
    // AC-9: the legacy (non-cache) symbols still work unchanged.
    ffkggml_set * s = ffkggml_load(dir.c_str(), "f32", L, E, 4, 0, eb, sizeof(eb));
    CHECK(s != nullptr, "T-4 AC-9: ffkggml_load (absent-cache path) unchanged");
    if (s) {
        ffkggml_ctx * ctx = ffkggml_ctx_new(1);
        auto a = make_act(HID, 1, 32);
        uint32_t tok[2] = {0,0}, eid[2] = {0,1}; float w[2] = {0.5f,0.5f};
        std::vector<float> out((size_t) HID);
        CHECK(ffkggml_compute(s, ctx, 3, a.data(), 1, HID, tok, eid, w, 2, out.data(), eb, sizeof(eb)) == 0,
              "T-4 AC-9: ffkggml_compute unchanged");
        ffkggml_ctx_free(ctx); ffkggml_free(s);
    }
}

// ================================ T-5: roster ================================
static void sub_roster(const std::string & base) {
    using ff::kggml::parse_roster_json;
    std::vector<std::pair<int,int>> owned;   // empty = accept any in-range id (ownership off for parse-only cells)
    std::vector<std::pair<int,int>> out; std::string err;
    // valid: hottest-first order preserved.
    CHECK(parse_roster_json("{\"version\":1,\"layers\":{\"0\":[17,4,92],\"1\":[8,33]}}", 256, owned, &out, &err),
          "T-5 valid roster parses");
    CHECK(out.size()==5 && out[0]==std::make_pair(0,17) && out[1]==std::make_pair(0,4) && out[4]==std::make_pair(1,33),
          "T-5 hottest-first order preserved");
    // malformed matrix (each -> fail-fast).
    struct C { const char* json; const char* why; };
    C bad[] = {
        {"[1,2,3]", "root not an object"},
        {"{\"version\":2,\"layers\":{}}", "version != 1"},
        {"{\"layers\":{}}", "missing version"},
        {"{\"version\":1}", "missing layers"},
        {"{\"version\":1,\"layers\":{\"01\":[1]}}", "non-canonical layer key"},
        {"{\"version\":1,\"layers\":{\"0\":[-3]}}", "negative id"},
        {"{\"version\":1,\"layers\":{\"0\":[300]}}", "out-of-range id"},
        {"{\"version\":1,\"layers\":{\"0\":[5,5]}}", "duplicate id"},
        {"{\"version\":1,\"layers\":{\"0\":[true]}}", "bool-as-int"},
        {"{\"version\":1,\"layers\":{\"0\":[1.5]}}", "float id"},
        {"{\"version\":1,\"layers\":{\"0\":[1]},\"junk\":2}", "unexpected key"},
    };
    for (const C & c : bad) {
        std::vector<std::pair<int,int>> o; std::string e;
        bool ok = parse_roster_json(c.json, 256, owned, &o, &e);
        CHECK(!ok, (std::string("T-5 malformed rejected: ") + c.why).c_str());
    }
    // ownership: an unowned pair is rejected.
    {
        std::vector<std::pair<int,int>> own2 = {{0,17},{0,4}};   // does NOT own (0,92)
        std::vector<std::pair<int,int>> o; std::string e;
        CHECK(!parse_roster_json("{\"version\":1,\"layers\":{\"0\":[17,4,92]}}", 256, own2, &o, &e),
              "T-5 unowned pair rejected");
    }
    // gap-fix-3 item 3 (was item 1): an over-capacity HOTTEST-FIRST roster must keep the HOTTEST
    // `capacity` entries (the HEAD) AND order them hottest=MRU (evicted LAST). Non-monotone roster
    // [2,0,3,1]@cap2 so "head wins" and "hottest is MRU" are both distinguishable from "lowest id".
    //   -> residents {0,2}; lru_order MRU..LRU == [2,0] (2 hottest -> MRU); coldest retained (0)
    //      evicts first when a cold miss forces a promotion.
    {
        std::string dir = write_set(base, "roster", 3, 4);
        HotExpertCache c; std::string e;
        CHECK(c.init(dir, "f32", pairs_layer(3,4), "CPU", 1, 600, {{3,2},{3,0},{3,3},{3,1}}, &e),
              "T-5 init with over-capacity hottest-first roster");
        LayerStats s = c.layer_stats(3);
        CHECK(s.residents == s.capacity && s.capacity == 2, "T-5 roster truncated to capacity (2)");
        std::vector<int> res = c.layer_resident_experts(3);
        CHECK(res == (std::vector<int>{0, 2}), "T-5 roster keeps the HOTTEST capacity (head {2,0}), not the tail {3,1}");
        // ORDER (gap-fix-3 item 3): lru_order MRU..LRU must be [2,0] — hottest(2)=MRU, coldest(0)=LRU.
        std::vector<int> lru = c.layer_lru_order(3);
        CHECK(lru == (std::vector<int>{2, 0}), "T-5 roster MRU..LRU == [2,0] (hottest=MRU, evicted LAST)");
        if (lru != (std::vector<int>{2,0})) { std::fprintf(stderr, "  lru_order="); for (int x : lru) std::fprintf(stderr, "%d ", x); std::fprintf(stderr, "\n"); }
        // The COLDEST retained (0) must evict FIRST: a cold miss (expert 1) promotes -> evict LRU=0,
        // hottest (2) survives. (Drain the mover after the miss so the promotion completes.)
        auto a = make_act(HID, 1, 71);
        std::vector<uint32_t> tok{0}, eid{1}; std::vector<float> w{1.0f};   // expert 1 is cold
        std::vector<float> out((size_t) HID);
        CHECK(c.compute(3, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &e), "T-5 cold miss served");
        c.drain_for_test();
        std::vector<int> after = c.layer_resident_experts(3);
        CHECK(after == (std::vector<int>{1, 2}), "T-5 coldest retained (0) evicts FIRST; hottest (2) survives -> {1,2}");
        if (after != (std::vector<int>{1,2})) { std::fprintf(stderr, "  after="); for (int x : after) std::fprintf(stderr, "%d ", x); std::fprintf(stderr, "\n"); }
    }

    // gap-fix-3 item 2: the Ready backstop. A range-valid, DISTINCT, but NON-Ready pad plane must
    // FAIL before compute (not just repeats/OOB). Force a non-Ready pad via the test seam.
    {
        std::string dir = write_set(base, "roster", 3, 4);
        HotExpertCache cg; std::string eg;
        // capacity 4 (big budget), prewarm only {0,1} -> slots 2,3 are Empty (non-Ready, in-range).
        cg.set_queue_bound_for_test(0);
        cg.init(dir, "f32", pairs_layer(3,4), "CPU", 1, 100000, {{3,0},{3,1}}, &eg);
        cg.set_force_pad_slot_for_test(3);   // pad the mixed hit subgraph with slot 3 (Empty, non-Ready)
        // a request that is MIXED (some hits on 0/1, a miss) so the pad path runs:
        auto a = make_act(HID, 2, 72);
        std::vector<uint32_t> tok{0,0,0, 1,1,1};
        std::vector<uint32_t> eid{0,1,2, 2,3,0};   // token1 has 1 hit -> pads 1 col with slot 3
        std::vector<float>    w  {0.4f,0.3f,0.3f, 0.5f,0.2f,0.3f};
        std::vector<float> got((size_t) HID * 2);
        bool cok = cg.compute(3, a.data(), 2, HID, tok.data(), eid.data(), w.data(), 6, got.data(), &eg);
        CHECK(!cok, "T-5 D-174 (distinct-plane padding)/item2 Ready-guard: a NON-Ready pad plane -> compute fails before the GPU op");
        CHECK(eg.find("NOT a Ready") != std::string::npos, "T-5 item2: error names the non-Ready plane");
        if (cok) std::fprintf(stderr, "  (compute unexpectedly succeeded)\n");
    }
}

// ======================= pinned / static-residency e2e (todo-2-3) =======================
// D-197 (pinned static-residency mode). THE rider e2e (task item 3): load a roster FILE -> prewarm -> freeze via set_pinned(true)
// -> drive a routing trace that requests ONLY non-roster experts. The pinned set must STAY
// resident (no eviction/promotion churn) while the misses still compute. This runs on the CPU
// scaffolding path (device="CPU", the hermetic tier), NOT a GPU — the residency state machine is
// device-agnostic; there is no GPU on this dev box (honest tier statement, kcache.h init contract).
//
// gap-fix-1 F4 (honest label): the roster is a STRICT SUBSET (2 of the 6 experts) and capacity is
// exactly 2, so the roster IS the resident set (roster == resident). The driven trace requests the
// four experts that are NEITHER in the roster NOR resident — a genuinely non-roster trace, not
// merely non-resident-roster-members. (The earlier version listed ALL six experts and let capacity
// truncate residency to two, which made the "non-roster" label overclaim — the driven experts were
// roster members that capacity had evicted.)
//
// PN-6 teeth (lesson-57): the SAME trace with pinned=false is a CONTROL leg that MUST churn
// (eviction happens). Defeating the mode breaks the invariant -> the assertion is load-bearing.
static void sub_pinned(const std::string & base) {
    const int L = 5, NEXP = 6;
    std::string dir = write_set(base, "pinned", L, NEXP);

    // A roster FILE (v1 shape), hottest-first, a STRICT SUBSET (2 of the 6 experts — F4). We
    // round-trip it through the real file read + parse_roster_json path the config surface
    // (FF_KCACHE_ROSTER / --kcache-roster) ultimately drives — "load a roster FILE", not a
    // hand-built pair vector. With capacity 2 (budget 600) the roster fits EXACTLY, so roster ==
    // resident set and the four remaining experts are genuinely non-roster.
    std::string roster_path = dir + "/roster.json";
    {
        std::string js = "{\"version\":1,\"layers\":{\"5\":[0,1]}}";
        std::FILE * f = std::fopen(roster_path.c_str(), "wb");
        CHECK(f != nullptr, "pinned: roster FILE opened for write");
        if (f) { std::fwrite(js.data(), 1, js.size(), f); std::fclose(f); }
    }
    std::string roster_text;
    {
        std::FILE * f = std::fopen(roster_path.c_str(), "rb");
        CHECK(f != nullptr, "pinned: roster FILE opened for read");
        if (f) { char buf[512]; size_t n; while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) roster_text.append(buf, n); std::fclose(f); }
    }
    std::vector<std::pair<int,int>> prewarm; std::string perr;
    CHECK(ff::kggml::parse_roster_json(roster_text, NEXP, pairs_layer(L, NEXP), &prewarm, &perr),
          "pinned: roster FILE parsed via parse_roster_json (the config-surface path)");

    // Run the roster prewarm, then a request PER non-resident expert, at a given pinned setting.
    auto run = [&](bool pinned, std::vector<int> * before, std::vector<int> * after, LayerStats * st) {
        HotExpertCache c; std::string e;
        // budget 600 -> capacity 2 for this 6-expert layer (same slot size as the T-5 roster case).
        // The roster is a 2-expert strict subset that fits EXACTLY (no truncation): roster ==
        // resident set {0,1}, leaving 4 genuine non-roster experts {2,3,4,5} to drive.
        CHECK(c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 600, prewarm, &e),
              pinned ? "pinned: cache init (pinned leg)" : "pinned: cache init (control leg)");
        c.set_pinned(pinned);
        *before = c.layer_resident_experts(L);
        // roster == resident set (strict-subset roster, exact capacity), so the non-resident experts
        // ARE the non-roster experts — a genuinely non-roster trace (F4).
        std::vector<int> nonres;
        for (int ex = 0; ex < NEXP; ++ex)
            if (std::find(before->begin(), before->end(), ex) == before->end()) nonres.push_back(ex);
        auto a = make_act(HID, 1, 99);
        for (int ex : nonres) {
            std::vector<uint32_t> tok{0}, eid{(uint32_t) ex}; std::vector<float> w{1.0f};
            std::vector<float> out((size_t) HID);
            CHECK(c.compute(L, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &e),
                  pinned ? "pinned: non-roster miss served on CPU (pinned leg)"
                         : "pinned: non-roster miss served on CPU (control leg)");
        }
        c.drain_for_test();
        *after = c.layer_resident_experts(L);
        *st = c.layer_stats(L);
    };

    std::vector<int> pin_before, pin_after, ctl_before, ctl_after; LayerStats pin_st, ctl_st;
    run(true,  &pin_before, &pin_after, &pin_st);
    run(false, &ctl_before, &ctl_after, &ctl_st);

    // The setup must leave BOTH a pinned set and real non-roster experts, else nothing is proven.
    CHECK(pin_before.size() >= 1 && pin_before.size() < (size_t) NEXP,
          "pinned: prewarm leaves a pinned set AND non-roster experts (test has teeth)");

    // PINNED invariant: residency is FROZEN — identical before/after, zero eviction, and NO
    // miss-driven promotion (promo_started counts only the synchronous prewarm admits == residents).
    CHECK(pin_after == pin_before,
          "pinned: the roster set STAYS resident under a non-roster-only trace (frozen)");
    CHECK(pin_st.evictions == 0, "pinned: zero evictions in pinned mode");
    CHECK(pin_st.promo_started == (int64_t) pin_before.size(),
          "pinned: only the prewarm admitted; NO miss-driven promotion (frozen, off the hot path)");

    // CONTROL (pinned OFF, same roster, same trace): the PN-6 teeth — residency MUST churn.
    CHECK(ctl_before == pin_before, "pinned: control leg starts from the same prewarmed roster set");
    CHECK(ctl_after != ctl_before,
          "pinned: defeating the mode (pinned=false) evicts the roster set under the SAME trace (teeth)");
    CHECK(ctl_st.evictions >= 1, "pinned: control leg records real evictions (the trace applies pressure)");
    CHECK(ctl_st.promo_started > (int64_t) ctl_before.size(),
          "pinned: control leg DID promote misses (the churn the pinned mode suppresses)");
}

// ============= pinned LIVE-TOGGLE: the mover-drain guard (todo-2-3 gap-fix-1 F1) =============
// D-199 (pinned mover-drain guard). Review-1 (Codex) found the live-toggle contract FALSE: the
// mover drain never checked pinned_, so promotions QUEUED while unpinned that reached the mover
// AFTER set_pinned(true) drained into admit()->eviction AFTER the pin (post-pin residency mutation).
// The fix guards the drain: a dequeued promotion is DROPPED (counted pinned_dropped) when pinned,
// never admitted. This reproduces Codex's exact scenario through the existing blocking-copy-hook
// seam and asserts the now-true semantics.
//
// Construction (deterministic, no GPU): capacity 2, prewarm {0} -> one empty slot. Block the mover
// in the copy hook on a first promotion (expert 1) that fills the empty slot (the single, legitimate
// ALREADY-ADMITTED in-flight promotion — pre-pin work). While it is blocked, queue FOUR more cold
// misses (2,3,4,5) BEHIND it, all still unpinned. THEN toggle, THEN release. Post-toggle the four
// queued-but-unadmitted promotions must be DROPPED (pinned_dropped==4) and cause ZERO eviction; only
// the in-flight settles, so residency is {0,1} and none of {2,3,4,5} become resident. The pinned=false
// CONTROL leg drains them -> real evictions (PN-6 teeth: the guard is load-bearing).
static void sub_pintoggle(const std::string & base) {
    const int L = 4, NEXP = 6;
    std::string dir = write_set(base, "pintoggle", L, NEXP);

    auto run = [&](bool pinned, std::vector<int> * after, LayerStats * st) {
        HotExpertCache c; std::string err;
        std::atomic<bool> hook_entered{false}, release{false};
        // budget 600 -> capacity 2 (same slot shape as the T-5 case). prewarm {0} leaves 1 empty slot
        // (prewarm is synchronous and runs BEFORE the copy hook is installed, so {0} lands normally).
        CHECK(c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 600, {{L,0}}, &err),
              pinned ? "pintoggle: init (pinned leg)" : "pintoggle: init (control leg)");
        CHECK(c.layer_stats(L).capacity == 2, "pintoggle: capacity 2 (one empty slot after prewarm {0})");
        c.set_copy_hook_for_test([&](int,int,int){
            hook_entered = true;
            while (!release.load() && !c.is_stopping()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return true;   // symmetric: the single in-flight promotion succeeds on BOTH legs
        });
        auto a = make_act(HID, 1, 81);
        // (1) enqueue the in-flight promotion (expert 1) and wait until the mover is BLOCKED in its copy.
        {
            std::vector<uint32_t> tok{0}, eid{1}; std::vector<float> w{1.0f};
            std::vector<float> out((size_t) HID);
            CHECK(c.compute(L, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &err),
                  "pintoggle: in-flight miss (expert 1) served on CPU");
        }
        for (int i = 0; i < 3000 && !hook_entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(hook_entered.load(), "pintoggle: mover reached (and is blocked in) the in-flight copy");
        // (2) queue FOUR more cold misses BEHIND the blocked mover — all enqueued while UNPINNED.
        for (int ex : {2,3,4,5}) {
            std::vector<uint32_t> tok{0}, eid{(uint32_t) ex}; std::vector<float> w{1.0f};
            std::vector<float> out((size_t) HID);
            CHECK(c.compute(L, a.data(), 1, HID, tok.data(), eid.data(), w.data(), 1, out.data(), &err),
                  "pintoggle: queued cold miss served on CPU (behind the blocked mover)");
        }
        // (3) flip the toggle (pinned leg only), THEN (4) release the mover to drain the queue.
        c.set_pinned(pinned);
        release = true;
        c.drain_for_test();
        *after = c.layer_resident_experts(L);
        *st = c.layer_stats(L);
    };

    std::vector<int> pin_after, ctl_after; LayerStats pin_st, ctl_st;
    run(true,  &pin_after, &pin_st);
    run(false, &ctl_after, &ctl_st);

    // PINNED leg — the four promotions queued-but-unadmitted at the toggle are DROPPED, never
    // admitted, and cause ZERO eviction; only the already-admitted in-flight (expert 1) settles, so
    // residency == {0,1} = prewarm ∪ in-flight and NONE of the queued experts {2,3,4,5} are resident.
    // (The honest form of "frozen from the toggle onward": the guard acts on the DRAIN side; the
    // mid-admit in-flight is legitimate pre-pin work. The deployed path pins before any compute, so
    // no in-flight ever exists there — see the kcache.h set_pinned contract.)
    CHECK(pin_st.pinned_dropped == 4,
          "pintoggle: the 4 queued-unadmitted promotions are DROPPED post-pin (pinned_dropped==4)");
    CHECK(pin_st.evictions == 0, "pintoggle: ZERO eviction post-pin (no residency churn under the warm queue)");
    CHECK(pin_after == (std::vector<int>{0,1}),
          "pintoggle: only prewarm{0}+in-flight{1} resident; no queued promotion admitted after the pin");
    for (int ex : {2,3,4,5})
        CHECK(std::find(pin_after.begin(), pin_after.end(), ex) == pin_after.end(),
              (std::string("pintoggle: queued expert ") + std::to_string(ex) + " NOT resident (dropped, not admitted)").c_str());

    // CONTROL leg (pinned=false, SAME sequence) — the PN-6 teeth: the queued promotions DRAIN into
    // admit()->eviction, churning residency. Defeating the guard makes the drop-count vanish and the
    // evictions/promotions appear, so the pinned-leg assertions above are load-bearing (not vacuous).
    CHECK(ctl_st.pinned_dropped == 0, "pintoggle: control leg drops nothing (drain guard idle when unpinned)");
    CHECK(ctl_st.evictions >= 1, "pintoggle: control leg evicts (the queued misses drain into admit)");
    CHECK(ctl_after != pin_after, "pintoggle: pinned vs control residency differ (the toggle changes behavior — teeth)");
    CHECK(ctl_st.promo_started >= 2,
          "pintoggle: control leg admitted queued misses (the churn the pinned drain-guard suppresses)");
}

// ======================= residency ABI (todo-2-3a / D-201 (kggml host-residency ABI)) =======================
// §3b residency modes + §3c drop-after-load (mode-aware) + §3d footprint honesty. HERMETIC CPU
// tier: tiny synthetic F32 shards, so the mlock/prefault/fadvise host-memory paths always run.
// The RLIMIT_MEMLOCK forced-fail cells fork a CHILD with RLIMIT_MEMLOCK=0 (dev ulimit -l is
// unlimited — the spec's WSL2 note), covering mlock-required FAILING and best-effort CONTINUING
// with a witnessed partial. Every mode ships a positive + a forced-FAIL negative (lesson-57).
using ff::kggml::Residency;
using ff::kggml::ResidencyReport;

// Run `body` in a forked child; return its exit code (-1 on abnormal exit). The child owns its own
// RLIMIT + residency policy — no state leaks back to the parent.
static int run_in_child(const std::function<int()> & body) {
    pid_t pid = fork();
    if (pid == 0) { _exit(body()); }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) { return -1; }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// Capture everything `body` writes to stderr (for witness-line assertions). Redirects the real fd
// so ff-kggml's fprintf(stderr, …) witness lands in the returned string.
static std::string capture_stderr(const std::function<void()> & body) {
    std::fflush(stderr);
    char tmpl[] = "/tmp/ffresXXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) { body(); return ""; }
    int saved = dup(fileno(stderr));
    dup2(fd, fileno(stderr));
    body();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    lseek(fd, 0, SEEK_SET);
    std::string out; char buf[8192]; ssize_t n;
    while ((n = read(fd, buf, sizeof(buf))) > 0) out.append(buf, (size_t) n);
    close(fd);
    unlink(tmpl);
    return out;
}

// Pull an integer field `"key":<int>` out of a compact residency JSON witness line.
static long json_int(const std::string & s, const std::string & key) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) { return -1; }
    return std::strtol(s.c_str() + p + pat.size(), nullptr, 10);
}

static void sub_residency(const std::string & base) {
    std::string dir = write_set(base, "residency", 3, 4);
    const auto owned = pairs_layer(3, 4);

    // ---- A-F1: prefault touches EVERY covered page (mincore), incl. the FINAL page when the buffer
    // base is NOT page-aligned. The ggml CPU buffer base is 64-byte-aligned (base%pg==64 in practice)
    // — a stride-from-base-by-pagesize loop misses the last page yet reports full coverage. Self-
    // contained: a 64-byte-offset multi-page region, dropped (MADV_DONTNEED -> non-resident) then
    // prefaulted. The OLD buggy stride is shown leaving the final covered page NON-resident (the
    // defeat leg); ff::kggml::prefault_range (fixed) makes every covered page resident.
    {
        const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
        const size_t N = 3;                          // [base, base+N*pg) spans N+1 absolute pages
        void * region = nullptr;
        int prc = posix_memalign(&region, pg, (N + 1) * pg);
        CHECK(prc == 0 && region != nullptr, "A-F1 prefault: multi-page region allocated");
        if (region) {
            uint8_t * pbase = (uint8_t *) region + 64;   // 64B-aligned, page-UNaligned (base%pg==64)
            const size_t size = N * pg;                  // covers absolute pages 0..N (N+1 pages)
            std::vector<unsigned char> vec(N + 1, 0);
            auto mincore_ok = [&]() { return mincore(region, (N + 1) * pg, vec.data()) == 0; };
            // OLD buggy stride (from base by pg; returned size unconditionally) — the defeat.
            madvise(region, (N + 1) * pg, MADV_DONTNEED);
            { const volatile uint8_t * p = (const volatile uint8_t *) pbase; volatile uint8_t sink = 0;
              for (size_t o = 0; o < size; o += pg) { sink = (uint8_t) (sink ^ p[o]); } (void) sink; }
            CHECK(mincore_ok() && (vec[N] & 1u) == 0,
                  "A-F1 prefault: OLD stride leaves the final covered page NON-resident (defeat leg)");
            // FIXED prefault_range — every covered page must be resident.
            madvise(region, (N + 1) * pg, MADV_DONTNEED);
            size_t touched = ff::kggml::prefault_range(pbase, size);
            CHECK(touched == size, "A-F1 prefault: reports the full covered byte range");
            bool all_res = mincore_ok();
            for (size_t i = 0; i <= N; ++i) { if (!(vec[i] & 1u)) { all_res = false; } }
            CHECK(all_res, "A-F1 prefault: EVERY covered page resident after the fix (mincore-verified)");
            free(region);
        }
    }

    // ---- A-F2(i): a structural load failure under a NON-legacy policy STILL emits a residency
    // witness (config-without-evidence is the lesson-5 hole). Missing shard for (99,0) -> the
    // read_shard_specs early-return fires BEFORE the residency-apply block; the guard witnesses.
    ff::kggml::set_global_residency_policy(Residency::MlockRequired, false);
    {
        ExpertSet es; std::string e; bool ok = true;
        std::string errout = capture_stderr([&]() {
            ok = es.load(dir, "f32", {{99, 0}}, BufferMode::Plain, "CPU", &e);
        });
        CHECK(!ok, "A-F2(i) structural: missing-shard load FAILS");
        CHECK(errout.find("residency") != std::string::npos &&
              errout.find("structural") != std::string::npos &&
              errout.find("mlock-required") != std::string::npos,
              "A-F2(i) structural: residency witness (requested mode) emitted before the early-return");
    }

    // ---- A-F2(iii): LEGACY enumerates buffers -> the witness carries real n_buffers/eligible with
    // NO residency op applied (locked/prefaulted 0). Residency-operation neutral, not vmlck=-1/0-bufs.
    ff::kggml::set_global_residency_policy(Residency::Legacy, false);
    {
        ExpertSet es; std::string e;
        CHECK(es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e), "A-F2(iii) legacy: load OK");
        const ResidencyReport & r = es.residency_report();
        CHECK(r.effective == Residency::Legacy && r.n_buffers > 0 && r.eligible_bytes > 0,
              "A-F2(iii) legacy: witness carries real n_buffers/eligible (enumerated, not 0)");
        CHECK(r.locked_bytes == 0 && r.prefaulted_bytes == 0,
              "A-F2(iii) legacy: residency-operation neutral (nothing locked/prefaulted)");
    }

    // ---- A-F2(ii): ISA-neutral two-buffer accounting. The production primitive is driven with two
    // independent anonymous ranges, so portable AVX2-off CI continuously defeats the original bug:
    // after the first required-mode mlock failure, lock attempts stop but BOTH buffers remain counted.
    {
        int rc = run_in_child([&]() -> int {
            struct rlimit rl; rl.rlim_cur = 0; rl.rlim_max = 0;
            if (setrlimit(RLIMIT_MEMLOCK, &rl) != 0) { return 9; }
            const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
            void * a = mmap(nullptr, pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            void * b = mmap(nullptr, pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (a == MAP_FAILED || b == MAP_FAILED) { return 8; }
            std::vector<std::pair<void *, size_t>> ranges = {{ a, pg }, { b, pg }};
            std::vector<std::pair<void *, size_t>> be_locked;
            ResidencyReport be;
            bool be_ok = ff::kggml::apply_residency_ranges(
                Residency::MlockBestEffort, ranges, &be, &be_locked);
            if (!be_ok || be.n_buffers != 2 || be.eligible_bytes != 2 * pg || !be.partial) { return 2; }

            std::vector<std::pair<void *, size_t>> req_locked;
            ResidencyReport req;
            bool req_ok = ff::kggml::apply_residency_ranges(
                Residency::MlockRequired, ranges, &req, &req_locked);
            bool good = !req_ok && req.n_buffers == be.n_buffers &&
                        req.eligible_bytes == be.eligible_bytes && req.err_errno != 0;
            munmap(a, pg); munmap(b, pg);
            return good ? 0 : 3;
        });
        CHECK(rc == 0, "A-F2(ii) required: two ISA-neutral buffers fully accounted after first mlock failure");
    }

    // ---- prefault: explicit fault-in, no lock (positive) ----
    ff::kggml::set_global_residency_policy(Residency::Prefault, false);
    {
        ExpertSet es; std::string e;
        CHECK(es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e), "residency prefault: load OK");
        const ResidencyReport & r = es.residency_report();
        CHECK(r.requested == Residency::Prefault && r.effective == Residency::Prefault,
              "residency prefault: requested==effective==prefault");
        CHECK(r.eligible_bytes > 0 && r.prefaulted_bytes == r.eligible_bytes,
              "residency prefault: every eligible byte prefaulted, zero locked");
        CHECK(r.locked_bytes == 0, "residency prefault: no mlock");
    }

    // ---- mlock-best-effort (positive; dev ulimit -l unlimited -> full lock, not partial) ----
    ff::kggml::set_global_residency_policy(Residency::MlockBestEffort, false);
    {
        ExpertSet es; std::string e;
        CHECK(es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e), "residency best-effort: load OK");
        const ResidencyReport & r = es.residency_report();
        CHECK(r.effective == Residency::MlockBestEffort && r.locked_bytes == r.eligible_bytes && !r.partial,
              "residency best-effort: fully locked, not partial (unlimited RLIMIT)");
        CHECK(r.vmlck_kb >= 0, "residency best-effort: VmLck sampled (kernel-attested witness)");
    }

    // ---- mlock-required (positive; unlimited RLIMIT -> succeeds) ----
    ff::kggml::set_global_residency_policy(Residency::MlockRequired, false);
    {
        ExpertSet es; std::string e;
        CHECK(es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e), "residency required: load OK (unlimited)");
        const ResidencyReport & r = es.residency_report();
        CHECK(r.effective == Residency::MlockRequired && r.locked_bytes == r.eligible_bytes && r.err_errno == 0,
              "residency required: fully locked, no errno");
    }

    // ---- mlock-required NEGATIVE under RLIMIT_MEMLOCK=0 (forced FAIL, lesson-57) ----
    {
        int rc = run_in_child([&]() -> int {
            struct rlimit rl; rl.rlim_cur = 0; rl.rlim_max = 0;
            if (setrlimit(RLIMIT_MEMLOCK, &rl) != 0) { return 9; }
            ff::kggml::set_global_residency_policy(Residency::MlockRequired, false);
            ExpertSet es; std::string e;
            bool ok = es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e);
            return ok ? 1 : 0;   // 0 == load correctly FAILED
        });
        CHECK(rc == 0, "residency required: load FAILS under RLIMIT_MEMLOCK=0 (fail-fast BEFORE publish)");
    }

    // ---- mlock-best-effort CONTINUES with a witnessed partial under RLIMIT_MEMLOCK=0 ----
    {
        int rc = run_in_child([&]() -> int {
            struct rlimit rl; rl.rlim_cur = 0; rl.rlim_max = 0;
            if (setrlimit(RLIMIT_MEMLOCK, &rl) != 0) { return 9; }
            ff::kggml::set_global_residency_policy(Residency::MlockBestEffort, false);
            ExpertSet es; std::string e;
            if (!es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e)) { return 2; }  // must NOT fail
            const ResidencyReport & r = es.residency_report();
            bool good = r.effective == Residency::MlockBestEffort && r.eligible_bytes > 0
                     && r.locked_bytes < r.eligible_bytes && r.partial && r.err_errno != 0;
            return good ? 0 : 3;
        });
        CHECK(rc == 0, "residency best-effort: CONTINUES with a witnessed PARTIAL under RLIMIT_MEMLOCK=0");
    }

    // ---- drop-after-load: whole-set path (allowed) -> effective true, bytes advised ----
    ff::kggml::set_global_residency_policy(Residency::Legacy, /*drop=*/true);
    {
        ExpertSet es; std::string e;
        CHECK(es.load(dir, "f32", owned, BufferMode::Plain, "CPU", &e), "residency drop: whole-set load OK");
        const ResidencyReport & r = es.residency_report();
        CHECK(r.drop_after_load_requested && r.drop_after_load_effective,
              "residency drop: whole-set drop-after-load effective when allowed");
        CHECK(r.drop_bytes > 0, "residency drop: shard bytes advised out of the page cache");
    }

    // ---- §3c mode-awareness PROOF: the 2-23 dynamic cache OVERRIDES drop-after-load OFF ----
    // (the mover re-reads raw shards on every promotion — dropping would turn promotions into I/O).
    ff::kggml::set_global_residency_policy(Residency::MlockBestEffort, /*drop=*/true);
    {
        HotExpertCache c; std::string e;
        CHECK(c.init(dir, "f32", owned, "CPU", 1, 100000, {}, &e),
              "residency cache: init under drop-after-load policy");
        const ResidencyReport & cr = c.residency_report();
        CHECK(cr.drop_after_load_requested, "residency cache: SEES the drop-after-load request");
        CHECK(!cr.drop_after_load_effective,
              "residency cache: 2-23 mover-cache OVERRIDES drop-after-load OFF (re-reads shards)");
        CHECK(cr.drop_bytes == 0, "residency cache: ZERO bytes dropped (override honored, not silent)");
        // The mlock policy STILL threads into the CPU miss engine (same lock path, no second impl).
        CHECK(cr.effective == Residency::MlockBestEffort && cr.locked_bytes == cr.eligible_bytes,
              "residency cache: the SAME mlock policy applies to cpu_experts_ (threaded, not re-impl)");
        // §3d footprint honesty: allocator-real resident bytes, not 0.
        CHECK(c.cpu_nbytes_resident() > 0, "residency cache: cpu_nbytes_resident > 0 (footprint honesty)");
    }

    // ---- facade round-trip: ffkggml_set_residency + ffkggml_residency_json + invalid-mode guard ----
    ff::kggml::set_global_residency_policy(Residency::Legacy, false);
    {
        char eb[512];
        int32_t L[4] = {3,3,3,3}, E[4] = {0,1,2,3};
        CHECK(ffkggml_set_residency(FFKGGML_RESIDENCY_MLOCK_BEST_EFFORT, 0, eb, sizeof(eb)) == 0,
              "residency facade: set best-effort OK");
        CHECK(ffkggml_set_residency(99, 0, eb, sizeof(eb)) != 0, "residency facade: invalid mode rejected");
        ffkggml_set * s = ffkggml_load(dir.c_str(), "f32", L, E, 4, 0, eb, sizeof(eb));
        CHECK(s != nullptr, "residency facade: load under the policy");
        if (s) {
            int need = ffkggml_residency_json(s, nullptr, 0);
            CHECK(need > 0, "residency facade: residency_json size-query");
            std::vector<char> buf((size_t) need + 1);
            ffkggml_residency_json(s, buf.data(), (int) buf.size());
            CHECK(std::strstr(buf.data(), "\"effective\":\"mlock-best-effort\"") != nullptr,
                  "residency facade: json witnesses the effective mode");
            ffkggml_free(s);
        }
        CHECK(ffkggml_residency_json(nullptr, nullptr, 0) == 0, "residency facade: NULL set -> 0");
        // cache footprint ABI (§3d).
        ffkggml_cache * h = ffkggml_cache_new(dir.c_str(), "f32", L, E, 4, "CPU", 1, 100000,
                                              nullptr, nullptr, 0, eb, sizeof(eb));
        CHECK(h != nullptr, "residency facade: cache_new OK");
        if (h) {
            CHECK(ffkggml_cache_cpu_nbytes_resident(h) > 0,
                  "residency facade: ffkggml_cache_cpu_nbytes_resident > 0 (was footprint=0)");
            int need = ffkggml_cache_residency_json(h, nullptr, 0);
            CHECK(need > 0, "residency facade: cache_residency_json size-query");
            ffkggml_cache_free(h);
        }
        CHECK(ffkggml_cache_cpu_nbytes_resident(nullptr) == 0, "residency facade: NULL cache -> 0");
        ffkggml_set_residency(FFKGGML_RESIDENCY_LEGACY, 0, eb, sizeof(eb));   // reset
    }
}

// ================= ARCH/AXIS admissibility on the CACHE path (gap-fix-2 R1/R2/R5) =================
// The HotExpertCache is the THIRD dispatch entry (alongside the direct mirror + reuse legs). Its GPU-slab
// hit path (compute_over_slabs) computes the neutral expert-FFN over gate/up/down slabs with NO source-arch
// guard and NO scale/clamp op — so a prewarmed inadmissible-arch expert (R1) or a scale-/clamp-bearing set
// (R2) would serve a SILENT wrong compute on a cache HIT while the direct compute_request path fatals. The
// cache now rejects such a set at init (before any slab is built). This fixture is the R1 regression THROUGH
// the cache C API (the reviewer's ctypes A/B pattern: prewarmed inadmissible arch -> fatal, not rc=0), plus
// the R2 scale/clamp negatives and the R5 inadmissible-arch cache fixture that the G1-fallout
// unconditional-qwen3moe writer had hidden from the suite.
static std::string write_axis_set(const std::string & base, const char * sub, int layer, int nexp,
                                  const char * arch, float clamp, bool scale) {
    std::string dir = base + "/" + sub; ensure_dir(dir);
    for (int e = 0; e < nexp; ++e)
        write_shard(dir, layer, e, 7000u + (uint32_t) (layer * 97 + e), arch, clamp, scale);
    return dir;
}
static void sub_arch(const std::string & base) {
    const int L = 3, NEXP = 4;
    // --- R1: an INADMISSIBLE arch (llama4: weight-before-ffn, S1 hazard) is mirror-covered plain silu,
    //     so pre-fix it would prewarm + serve rc=0 on a cache HIT. init() must fatal, naming the arch. ---
    {
        std::string dir = write_axis_set(base, "arch-llama4", L, NEXP, "llama4", 0.0f, false);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L,0},{L,1}}, &err);
        CHECK(!ok, "R1 cache init REJECTS an inadmissible arch (llama4) — no silent cache-hit miscompute");
        CHECK(!ok && err.find("llama4") != std::string::npos && err.find("arch") != std::string::npos,
              "R1 the cache fatal names the arch (llama4)");
    }
    // --- R1 through the C API (the ctypes-A/B equivalent): ffkggml_cache_new must return nullptr +
    //     the arch error for a prewarmed inadmissible-arch set (the reviewer reproduced rc=0 here). ---
    {
        std::string dir = write_axis_set(base, "arch-llama4-capi", L, NEXP, "llama4", 0.0f, false);
        char eb[512] = {0};
        int32_t Lp[4] = {L,L,L,L}, Ep[4] = {0,1,2,3};
        int32_t PL[2] = {L,L}, PE[2] = {0,1};   // prewarm {0,1}: the reviewer's prewarmed inadmissible arch
        ffkggml_cache * h = ffkggml_cache_new(dir.c_str(), "f32", Lp, Ep, 4, "CPU", 1, 100000,
                                              PL, PE, 2, eb, sizeof(eb));
        CHECK(h == nullptr, "R1 (C API) ffkggml_cache_new REJECTS a prewarmed inadmissible arch (nullptr, not a served handle)");
        CHECK(h == nullptr && std::strstr(eb, "llama4"), "R1 (C API) the errbuf names the arch (llama4)");
        if (h) ffkggml_cache_free(h);
    }
    // --- R1 also rejects an UNKNOWN/typo arch (never assume neutral). ---
    {
        std::string dir = write_axis_set(base, "arch-unknown", L, NEXP, "future_moe_arch_v9", 0.0f, false);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L,0}}, &err);
        CHECK(!ok, "R1 cache init REJECTS an unknown/typo arch (allowlist, never assume neutral)");
        CHECK(!ok && err.find("future_moe_arch_v9") != std::string::npos, "R1 the cache fatal names the unknown arch string");
    }
    // --- R2: a CLAMP-bearing set (clamp 0.5) — the slab hit graph applies no clamp -> silent wrong on a
    //     HIT (reviewer: cache-vs-direct 7.9e-4). init() must fatal, naming clamp. ---
    {
        std::string dir = write_axis_set(base, "axis-clamp", L, NEXP, "qwen3moe", 0.5f, false);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L,0}}, &err);
        CHECK(!ok, "R2 cache init REJECTS a SwiGLU-clamp set (cache slab path applies no clamp op)");
        CHECK(!ok && err.find("clamp") != std::string::npos, "R2 the clamp fatal names 'clamp'");
    }
    // --- R2: a SCALE-bearing set — the slab hit graph applies no per-expert scale mul -> silent wrong. ---
    {
        std::string dir = write_axis_set(base, "axis-scale", L, NEXP, "qwen3moe", 0.0f, true);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L,0}}, &err);
        CHECK(!ok, "R2 cache init REJECTS a per-expert-scale set (cache slab path applies no scale mul)");
        CHECK(!ok && err.find("scale") != std::string::npos, "R2 the scale fatal names 'scale'");
    }
    // --- Positive control: the ADMISSIBLE plain qwen3moe set still inits + serves (the guards are not
    //     over-broad — the direct-path family the cache DOES support). ---
    {
        std::string dir = write_axis_set(base, "arch-ok", L, NEXP, "qwen3moe", 0.0f, false);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L,0},{L,1}}, &err);
        CHECK(ok, "R1/R2 positive control: an admissible plain qwen3moe set still inits");
        if (!ok) std::fprintf(stderr, "  init err: %s\n", err.c_str());
    }
}

// ============================ todo-2-28 Stage 0: tier_io reds ============================
// R-URING-BYTES + R-ODIRECT-ALIGN. tier_io is gguf-agnostic (positioned reads only), so the
// "shard" here is a raw deterministic byte file; the reference is a plain pread of the same
// offsets. The byte-exact oracle lives at the I/O layer: tier_io bytes == fread bytes on EVERY
// engine (uring or the pread fallback) and with O_DIRECT on or off.
static void write_raw_file(const std::string & path, size_t n, uint32_t seed) {
    std::vector<uint8_t> buf(n);
    std::mt19937 rng(seed);
    for (auto & b : buf) b = (uint8_t) (rng() & 0xff);
    FILE * f = std::fopen(path.c_str(), "wb");
    std::fwrite(buf.data(), 1, n, f);
    std::fclose(f);
}
static std::vector<uint8_t> ref_pread(const std::string & path, int64_t off, size_t len) {
    std::vector<uint8_t> out(len);
    int fd = ::open(path.c_str(), O_RDONLY);
    size_t got = 0;
    while (got < len) { ssize_t r = ::pread(fd, out.data() + got, len - got, off + (int64_t) got); if (r <= 0) break; got += (size_t) r; }
    ::close(fd);
    out.resize(got);
    return out;
}
static void sub_tierio(const std::string & base) {
    namespace tier = ff::tier;
    std::string dir = base + "/tierio"; ensure_dir(dir);
    std::string path = dir + "/synthetic.shard";
    const size_t N = 40000;
    write_raw_file(path, N, 0xC0DEu);
    // Three non-block-aligned component planes (gate/up/down analogue) — deliberately unaligned
    // offsets AND lengths so the O_DIRECT aligned-staging path is exercised for real.
    struct Plane { int64_t off; size_t len; };
    Plane planes[3] = { {100, 2000}, {2100, 3000}, {5100, 1500} };
    std::vector<std::vector<uint8_t>> refs(3);
    for (int i = 0; i < 3; ++i) refs[i] = ref_pread(path, planes[i].off, planes[i].len);

    auto run_batch = [&](tier::TierIo & io, std::vector<std::vector<uint8_t>> & dst, std::string & err) -> bool {
        tier::ReadRequest reqs[3];
        for (int i = 0; i < 3; ++i) { dst[i].assign(planes[i].len, 0); reqs[i].offset = planes[i].off; reqs[i].len = planes[i].len; reqs[i].dst = dst[i].data(); reqs[i].tag = (uint64_t) i; }
        return io.read_batch(path, reqs, 3, &err);
    };

    // --- R-URING-BYTES (a): the default engine (uring where the kernel allows, else pread). ---
    {
        tier::TierIo io{};
        std::vector<std::vector<uint8_t>> dst(3); std::string err;
        bool ok = run_batch(io, dst, err);
        CHECK(ok, "R-URING-BYTES default-engine read_batch succeeds");
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
        bool ident = ok && dst[0]==refs[0] && dst[1]==refs[1] && dst[2]==refs[2];
        CHECK(ident, "R-URING-BYTES default-engine bytes == pread reference (byte-for-byte, all 3 planes)");
        std::fprintf(stdout, "  [witness] default io_engine = %s\n", io.engine_name());
        CHECK(io.engine()==tier::IoEngine::Uring || io.engine()==tier::IoEngine::Pread, "R-URING-BYTES io_engine witness is a known engine");
    }
    // --- R-URING-BYTES (b): the FORCED pread fallback (probe stubbed unavailable). ---
    {
        tier::Config cfg; cfg.force_pread = true;
        tier::TierIo io{cfg};
        CHECK(io.engine()==tier::IoEngine::Pread, "R-URING-BYTES force_pread selects the pread engine");
        std::vector<std::vector<uint8_t>> dst(3); std::string err;
        bool ok = run_batch(io, dst, err);
        bool ident = ok && dst[0]==refs[0] && dst[1]==refs[1] && dst[2]==refs[2];
        CHECK(ident, "R-URING-BYTES forced-pread bytes == pread reference (fallback returns identical bytes)");
    }
    // --- R-ODIRECT-ALIGN: O_DIRECT on. Misaligned offsets/lens must be HANDLED (aligned staging)
    //     and match the buffered reference; the fs-rejects-O_DIRECT case falls back with a witness. ---
    {
        tier::Config cfg; cfg.o_direct = true;
        tier::TierIo io{cfg};
        std::vector<std::vector<uint8_t>> dst(3); std::string err;
        bool ok = run_batch(io, dst, err);
        CHECK(ok, "R-ODIRECT-ALIGN O_DIRECT read of misaligned planes succeeds (aligned staging or witnessed buffered fallback)");
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
        bool ident = ok && dst[0]==refs[0] && dst[1]==refs[1] && dst[2]==refs[2];
        CHECK(ident, "R-ODIRECT-ALIGN O_DIRECT bytes == buffered reference (never wrong/short bytes)");
        std::fprintf(stdout, "  [witness] o_direct requested=%d effective=%d\n", (int) io.o_direct_requested(), (int) io.o_direct_effective());
    }
    // --- R-ODIRECT-ALIGN: an ALIGNED request under O_DIRECT also matches (positive control). ---
    {
        tier::Config cfg; cfg.o_direct = true;
        tier::TierIo io{cfg};
        std::vector<uint8_t> ref = ref_pread(path, 4096, 8192);
        std::vector<uint8_t> d(8192, 0); std::string err;
        tier::ReadRequest rq; rq.offset = 4096; rq.len = 8192; rq.dst = d.data();
        bool ok = io.read_batch(path, &rq, 1, &err);
        CHECK(ok && d == ref, "R-ODIRECT-ALIGN block-aligned O_DIRECT read matches the buffered reference");
    }
}

// ============================ todo-2-28 Stage 1: off-lock promotion reds ============================
// R-PROMO-SOURCE (byte-identity of the new Phase-A transport vs the shard file bytes) +
// R-OFFLOCK (gpu_mu_ is NOT held during the Phase-A host read; the negative — a version holding
// the lock across the read — must fail the red). Hermetic, device="CPU".
static std::vector<uint8_t> file_component_bytes(const std::string & dir, int L, int E, int which) {
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.f32.gguf_ff", dir.c_str(), L, E);
    ggml_context * meta = nullptr; gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
    gguf_context * gg = gguf_init_from_file(fn, ip);
    const char * names[3] = { "ffn_gate", "ffn_up", "ffn_down" };
    std::vector<uint8_t> out;
    if (gg) {
        int64_t idx = gguf_find_tensor(gg, names[which]);
        ggml_tensor * t = ggml_get_tensor(meta, names[which]);
        if (idx >= 0 && t) {
            size_t nbytes = ggml_nbytes(t);
            size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx);
            out.resize(nbytes);
            FILE * f = std::fopen(fn, "rb");
            if (f) { std::fseek(f, (long) off, SEEK_SET); size_t r = std::fread(out.data(), 1, nbytes, f); (void) r; std::fclose(f); }
        }
        gguf_free(gg);
    }
    if (meta) ggml_free(meta);
    return out;
}
static void sub_offlock(const std::string & base) {
    const int L = 3, NEXP = 4;
    std::string dir = write_set(base, "offlock", L, NEXP);

    // --- R-PROMO-SOURCE: promote expert 0 (prewarm) then compare the slab plane bytes to the
    //     shard file component bytes, per component. The transport (Phase-A tier_io) must change
    //     nothing about the bytes that land in the slab. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {{L, 0}}, &err);
        CHECK(ok, "R-PROMO-SOURCE init + prewarm expert 0");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        int slot = c.debug_slot_of_for_test(L, 0);
        CHECK(slot >= 0, "R-PROMO-SOURCE expert 0 is resident (has a slot)");
        for (int w = 0; w < 3; ++w) {
            std::vector<uint8_t> slab_bytes, ferr_ok; std::string derr;
            bool rok = c.debug_read_slab_plane_for_test(L, slot, w, &slab_bytes, &derr);
            std::vector<uint8_t> file_bytes = file_component_bytes(dir, L, 0, w);
            CHECK(rok, "R-PROMO-SOURCE slab plane readback ok");
            CHECK(rok && !file_bytes.empty() && slab_bytes == file_bytes,
                  "R-PROMO-SOURCE slab plane == shard file bytes (bit-identical, per component)");
        }
    }

    // --- R-OFFLOCK positive: during Phase A, a SEPARATE thread can acquire gpu_mu_ ==> the lock is
    //     NOT held across the host read. Trigger a real mover promotion (miss + drain). ---
    // todo-2-27: force the NVMe arm — with the RAM arm live, a config-1 promotion is a resident
    //     memcpy (no tier_io read), so the tier_io read-probe would never fire; the NVMe-arm off-lock
    //     discipline (the 2-28 property this red owns) must still be witnessed. The RAM arm's own
    //     off-lock discipline is R-OFFLOCK-RAM (todo-2-27, its own between-plane probe).
    {
        setenv("FF_KCACHE_PROMO_SOURCE", "nvme", 1);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        CHECK(ok, "R-OFFLOCK init (no prewarm, forced NVMe arm)");
        std::atomic<int> tries{0}, acquired{0};
        c.set_tierio_read_probe_for_test([&] {
            std::thread th([&] { ++tries; if (c.gpu_try_lock_for_test()) { ++acquired; c.gpu_unlock_for_test(); } });
            th.join();
        });
        // one-token request routing expert 1 (a miss) enqueues a promotion; drain runs the mover.
        std::vector<float> act = make_act(HID, 1, 5u);
        std::vector<float> out((size_t) HID);
        uint32_t tok[1] = {0}, eid[1] = {1}; float wt[1] = {1.0f};
        std::string cerr;
        c.compute(L, act.data(), 1, HID, tok, eid, wt, 1, out.data(), &cerr);
        c.drain_for_test();
        CHECK(tries.load() > 0, "R-OFFLOCK bracketing probe fired (a promotion ran; G10/R5 entry+exit edges)");
        CHECK(acquired.load() > 0 && acquired.load() == tries.load(),
              "R-OFFLOCK gpu_mu_ was ACQUIRABLE at both edges of the tier read (off-lock; R5 scope)");
    }

    // --- R-OFFLOCK negative (PN-6 defeat): force the pre-2-28 bug (lock held across the read). The
    //     same probe must NOT be able to acquire gpu_mu_. ---
    {
        setenv("FF_KCACHE_PROMO_SOURCE", "nvme", 1);   // todo-2-27: exercise the NVMe arm's guard
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        CHECK(ok, "R-OFFLOCK(neg) init");
        c.set_force_lock_across_read_for_test(true);
        std::atomic<int> tries{0}, acquired{0};
        c.set_tierio_read_probe_for_test([&] {
            std::thread th([&] { ++tries; if (c.gpu_try_lock_for_test()) { ++acquired; c.gpu_unlock_for_test(); } });
            th.join();
        });
        std::vector<float> act = make_act(HID, 1, 5u);
        std::vector<float> out((size_t) HID);
        uint32_t tok[1] = {0}, eid[1] = {2}; float wt[1] = {1.0f};
        std::string cerr;
        c.compute(L, act.data(), 1, HID, tok, eid, wt, 1, out.data(), &cerr);
        c.drain_for_test();
        CHECK(tries.load() > 0, "R-OFFLOCK(neg) probe fired");
        CHECK(acquired.load() == 0,
              "R-OFFLOCK(neg) lock-held-across-read version FAILS the off-lock probe (guard is real)");
    }
}

// ============================ todo-2-28 Stage 2: partial-residency reds ============================
// R-PARTIAL-E2E (a partial load serves bit-identical to full-resident on the same requests) +
// R-BUDGET-STRUCTURAL (budget below one expert => structural-fatal naming the layer/expert).
// Bit-identity is asserted on requests whose every token routes to experts of a SINGLE tier
// (all-hot OR all-cold). Intra-token hot+cold mixing reorders the per-token float sum across the
// hit/miss/cold partials (the existing cache's mixed path is already ENVELOPE-equal, not bit-equal,
// to whole-set — the T-3 'split' contract); we assert bit-identity where it is genuinely achievable
// and an envelope elsewhere.
static bool bit_identical(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
static void sub_partial(const std::string & base) {
    const int L = 5, NEXP = 6;
    std::string dir = write_set(base, "partial", L, NEXP);
    // Each F32 expert shard = gate+up+down = 3 * (HID*NFF*4) = 3*96 = 288 bytes. 3 experts = 864.
    const int64_t EXP_BYTES = 3 * (int64_t) HID * NFF * (int64_t) sizeof(float);
    const int64_t RAM3 = 3 * EXP_BYTES;   // keep 3 hot {0,1,2}; cold {3,4,5}

    // The request: k=2, 4 tokens. Tokens 0,1 route to HOT experts; tokens 2,3 to COLD experts —
    // so every token is single-tier and bit-identity is well-defined.
    const int NT = 4, K = 2, NA = NT * K;
    uint32_t tok[NA] = {0,0, 1,1, 2,2, 3,3};
    uint32_t eid[NA] = {0,1, 1,2, 3,4, 4,5};
    float    wt [NA] = {0.6f,0.4f, 0.7f,0.3f, 0.55f,0.45f, 0.2f,0.8f};
    std::vector<float> act = make_act(HID, NT, 909u);

    // --- reference: FULL-resident (config 1), fresh cache, pre-promotion => all-miss compute_request. ---
    std::vector<float> ref_out((size_t) HID * NT, 0.0f);
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err);
        CHECK(ok, "R-PARTIAL-E2E full-resident init (config 1)");
        CHECK(ok && !c.partial_mode(), "R-PARTIAL-E2E config 1 is NOT partial_mode");
        std::string cerr;
        ok = ok && c.compute(L, act.data(), NT, HID, tok, eid, wt, NA, ref_out.data(), &cerr);
        CHECK(ok, "R-PARTIAL-E2E full-resident compute ok");
        if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
    }

    // --- PARTIAL (config 2): hot {0,1,2}, cold {3,4,5}. Same request must be BIT-IDENTICAL. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        CHECK(ok, "R-PARTIAL-E2E partial init (config 2, ram budget = 3 experts)");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        CHECK(c.partial_mode(), "R-PARTIAL-E2E partial_mode() is TRUE under a sub-full budget");
        std::vector<int> cold = c.layer_cold_experts(L);
        std::vector<int> expect_cold = {3,4,5};
        CHECK(cold == expect_cold, "R-PARTIAL-E2E cold remainder is the expected {3,4,5} (hot={0,1,2})");
        std::vector<int> res = c.layer_resident_experts(L);   // RAM-resident (via cpu_experts_) not asserted here; slabs empty
        (void) res;
        std::vector<float> part_out((size_t) HID * NT, 0.0f);
        std::string cerr;
        ok = c.compute(L, act.data(), NT, HID, tok, eid, wt, NA, part_out.data(), &cerr);
        CHECK(ok, "R-PARTIAL-E2E partial compute (hot from RAM + cold from NVMe) ok");
        if (!ok) std::fprintf(stderr, "  err: %s\n", cerr.c_str());
        CHECK(ok && bit_identical(part_out, ref_out),
              "R-PARTIAL-E2E partial output is BIT-IDENTICAL to full-resident (the flagship no-drift red)");

        // After promotion (cold + hot -> VRAM slabs), a re-run stays within a tight envelope of the
        // reference (the slab hit path is envelope-equal to compute_request — the T-3 contract).
        c.drain_for_test();
        std::vector<float> post_out((size_t) HID * NT, 0.0f);
        ok = c.compute(L, act.data(), NT, HID, tok, eid, wt, NA, post_out.data(), &cerr);
        CHECK(ok, "R-PARTIAL-E2E post-promotion re-run ok (cold experts now slab-resident)");
        float env = ok ? maxabs(post_out, ref_out) : 1e9f;
        CHECK(ok && env < 1e-3f, "R-PARTIAL-E2E post-promotion output within envelope of full-resident");
        std::fprintf(stdout, "  [witness] post-promotion max_abs_diff vs full-resident = %.3e\n", env);
    }

    // --- R-BUDGET-STRUCTURAL: budget below one expert (288 bytes) => structural-fatal naming it
    //     AND (gap-fix-1 G2) the minimum viable budget. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, EXP_BYTES - 1, false);
        CHECK(!ok, "R-BUDGET-STRUCTURAL a budget below one expert is structural-fatal");
        CHECK(!ok && err.find("below one expert") != std::string::npos
                  && err.find("layer " + std::to_string(L)) != std::string::npos,
              "R-BUDGET-STRUCTURAL the fatal names 'below one expert' + the layer");
        CHECK(!ok && err.find("minimum viable") != std::string::npos
                  && err.find(std::to_string(EXP_BYTES)) != std::string::npos,
              "R-BUDGET-STRUCTURAL (G2) the fatal names the MINIMUM VIABLE budget number");
    }
    // --- Positive control: budget >= full set => full-resident (config 1), NOT partial. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, 100 * EXP_BYTES, false);
        CHECK(ok && !c.partial_mode(), "R-BUDGET a budget >= full set is full-resident (config 1), not partial");
    }

    // --- todo-2-31 (W2, D-265 (working-set budget)): R-WORKING-SET — the working-set arithmetic + the capacity_limited
    //     classification + the `auto` sentinel. One owned layer, 6 experts => full = 6*EXP_BYTES,
    //     anchor floor = 1*EXP_BYTES. ---
    {
        const int64_t FULL = (int64_t) NEXP * EXP_BYTES;   // 6 owned experts, one layer
        // (a) sub-full budget => capacity_limited, and the arithmetic is exact.
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        CHECK(ok && c.partial_mode(), "R-WORKING-SET a sub-full explicit budget engages partial mode");
        CHECK(ok && c.capacity_limited(),
              "R-WORKING-SET a sub-full budget is classified capacity_limited (declared, never a floor claim)");
        CHECK(ok && c.working_set_full_bytes() == FULL,
              "R-WORKING-SET full working set = Σ all owned experts (union, not a multiplication)");
        CHECK(ok && c.working_set_anchor_bytes() == EXP_BYTES,
              "R-WORKING-SET anchor floor = one expert per owned layer");
        CHECK(ok && c.working_set_nonanchor_bytes() == FULL - EXP_BYTES,
              "R-WORKING-SET non-anchor working set = full - anchor");

        // (b) budget >= full working set => NOT capacity_limited (holds the resident floor).
        HotExpertCache c2; std::string e2;
        bool ok2 = c2.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &e2, 100 * EXP_BYTES, false);
        CHECK(ok2 && !c2.capacity_limited(),
              "R-WORKING-SET a budget >= full working set is NOT capacity_limited");

        // (c) the AUTO sentinel: sizes to hold the full owned set => config-1 full-resident, never
        //     capacity_limited, and the working-set witness is populated (probed). (Host MemAvailable
        //     dwarfs the ~1.7 KB synthetic set, so auto always fits here.)
        HotExpertCache c3; std::string e3;
        bool ok3 = c3.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &e3,
                           HotExpertCache::kRamBudgetAuto, false);
        CHECK(ok3, "R-WORKING-SET =auto initializes (fits: working set << host RAM)");
        if (!ok3) std::fprintf(stderr, "  auto err: %s\n", e3.c_str());
        CHECK(ok3 && !c3.partial_mode() && !c3.capacity_limited(),
              "R-WORKING-SET =auto that fits is full-resident (config 1), never capacity_limited");
        CHECK(ok3 && c3.working_set_full_bytes() == FULL,
              "R-WORKING-SET =auto still records the full working-set arithmetic (probed)");

        // (d) UNEVEN owned layers — the reviewer's "union, not multiplication" teeth, at the axis the
        //     loader actually admits. Per-expert SIZE is uniform WITHIN an owned set by loader invariant
        //     (heterogeneous intermediate is fail-loud — proven by rung (e) below), so the constructible
        //     unevenness is per-layer POPULATION: own layer L (NEXP experts) PLUS a second layer LB with
        //     a DIFFERENT count (NB). full must SUM per-pair across the two uneven layers, and the anchor
        //     floor must be ONE expert per DISTINCT owned layer (two layers => 2·EXP_BYTES, NOT one). A
        //     single-layer probe cannot distinguish anchor="one expert" from anchor="one per layer"; this
        //     mixed set does — the flagship union property (Σ over layers, one anchor each).
        const int LB = L + 3, NB = 3;
        std::string udir = write_set(base, "workingset-uneven", L, NEXP);   // layer L, NEXP experts
        for (int e = 0; e < NB; ++e) write_shard(udir, LB, e, 9100u + (uint32_t) e);   // layer LB, NB experts
        std::vector<std::pair<int,int>> upairs = pairs_layer(L, NEXP);
        for (int e = 0; e < NB; ++e) upairs.push_back({LB, e});
        const int64_t UFULL   = (int64_t) (NEXP + NB) * EXP_BYTES;   // Σ per-pair across uneven layers
        const int64_t UANCHOR = 2 * EXP_BYTES;                       // one anchor per DISTINCT owned layer
        HotExpertCache cu; std::string eu;
        bool oku = cu.init(udir, "f32", upairs, "CPU", 1, 1000000, {}, &eu, UFULL / 2, false);
        CHECK(oku, "R-WORKING-SET (uneven) two-layer uneven-population init");
        if (!oku) std::fprintf(stderr, "  uneven init err: %s\n", eu.c_str());
        CHECK(oku && cu.working_set_full_bytes() == UFULL,
              "R-WORKING-SET (uneven) full = Σ per-pair across uneven-population layers (union, not rep×count)");
        CHECK(oku && cu.working_set_anchor_bytes() == UANCHOR,
              "R-WORKING-SET (uneven) anchor floor = one expert per DISTINCT owned layer (2 layers => 2·EXP)");
        CHECK(oku && cu.working_set_nonanchor_bytes() == UFULL - UANCHOR,
              "R-WORKING-SET (uneven) non-anchor = full - anchor across uneven layers");

        // (e) The size-uniformity INVARIANT that makes the union well-defined: a shard whose
        //     intermediate size disagrees with the set is structurally rejected at init. This is WHY
        //     the per-layer sum is exact (no within-set size heterogeneity to page-round differently).
        std::string hdir = write_set(base, "workingset-hetero", L, NEXP);        // layer L @ NFF
        write_shard(hdir, LB, 0, 9200u, "qwen3moe", 0.0f, false, NFF + 4);       // ONE oversized expert
        std::vector<std::pair<int,int>> hpairs = pairs_layer(L, NEXP);
        hpairs.push_back({LB, 0});
        HotExpertCache ch; std::string eh;
        bool okh = ch.init(hdir, "f32", hpairs, "CPU", 1, 1000000, {}, &eh, 100 * EXP_BYTES, false);
        CHECK(!okh && eh.find("disagrees") != std::string::npos,
              "R-WORKING-SET (uniformity) a heterogeneous-intermediate shard is fail-loud (union is size-uniform by construction)");
    }

    // --- todo-2-31 (D-275 (cache auto parity relabelled real boundary), supersedes
    //     D-270 (R-SEAM-IDLE-PARITY)'s label): R-CACHE-AUTO-CONFIG1-PARITY.
    //     HONEST BOUNDARY: ref_out above came from one HotExpertCache::compute() under explicit
    //     config-1, and this arm is a SECOND HotExpertCache::compute() after `auto` resolves to
    //     config-1. Their byte comparison proves auto-selection does not perturb the cache result;
    //     it does NOT compare kcache to a native/vanilla head and does NOT prove seam-idle.
    //     Vanilla containment comes from the pre-existing byte-exact ff-4.3-zd oracle chain
    //     (test-ff-seam-zd.cpp) plus the separate a-second-box measured witness. Also prove auto is neither
    //     partial nor capacity_limited (a genuine resident cache floor). ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err,
                         HotExpertCache::kRamBudgetAuto, false);
        CHECK(ok, "R-CACHE-AUTO-CONFIG1-PARITY =auto init (config-1 full-resident)");
        if (!ok) std::fprintf(stderr, "  auto err: %s\n", err.c_str());
        CHECK(ok && !c.partial_mode() && !c.capacity_limited(),
              "R-CACHE-AUTO-CONFIG1-PARITY =auto is config-1 (not partial, not capacity_limited)");
        std::vector<float> auto_out((size_t) HID * NT, 0.0f);
        std::string cerr;
        ok = ok && c.compute(L, act.data(), NT, HID, tok, eid, wt, NA, auto_out.data(), &cerr);
        CHECK(ok, "R-CACHE-AUTO-CONFIG1-PARITY =auto HotExpertCache::compute ok");
        if (!ok) std::fprintf(stderr, "  err: %s\n", cerr.c_str());
        CHECK(ok && bit_identical(auto_out, ref_out),
              "R-CACHE-AUTO-CONFIG1-PARITY auto config-1 output is BYTE-IDENTICAL to explicit config-1 cache output");
    }

    // --- todo-2-31 (W1, D-267 (phase-trace oracle)): R-PHASE-TRACE — the SI-041 reload term is a COUNTED oracle. A
    //     partial config with zero non-anchor budget serves every non-anchor expert TRANSIENTLY
    //     (a full re-materialization: probe + payload read + fresh buffer copy). The counters must
    //     account it EXACTLY: reload_loads == #unique non-anchor serves, payload_read_bytes ==
    //     buffer_copy_bytes == reload_loads * EXP_BYTES, probe_count == reload_loads. This is the
    //     "deleted vs shifted" oracle the reviewer reads before/after W2/W3. ---
    {   // R-PHASE-TRACE: budget = one expert => anchor floor only, ram_tier_budget_bytes()==0 =>
        // every non-anchor serve is a transient reload (no admission), so the counters are exact.
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, EXP_BYTES, false);
        CHECK(ok && c.partial_mode() && c.ram_tier_budget_bytes() == 0,
              "R-PHASE-TRACE zero-non-anchor-budget partial init");
        if (ok) {
            c.set_queue_bound_for_test(0);
            const int PNT = 2, PK = 2, PNA = PNT * PK;
            uint32_t ptok[PNA] = {0,0, 1,1};
            uint32_t peid[PNA] = {1,2, 3,4};               // 4 unique non-anchor experts
            float    pwt [PNA] = {0.5f,0.5f, 0.5f,0.5f};
            std::vector<float> pact = make_act(HID, PNT, 5252u);
            std::vector<float> pout((size_t) HID * PNT, 0.0f);
            std::string cerr;
            bool cok = c.compute(L, pact.data(), PNT, HID, ptok, peid, pwt, PNA, pout.data(), &cerr);
            CHECK(cok, "R-PHASE-TRACE serve of 4 non-anchor experts ok");
            if (!cok) std::fprintf(stderr, "  err: %s\n", cerr.c_str());
            HotExpertCache::PhaseTrace pt = c.phase_trace_stats();
            CHECK(cok && pt.reload_loads == 4,
                  "R-PHASE-TRACE reload_loads counts each transient re-materialization (4)");
            CHECK(cok && pt.probe_count == 4,
                  "R-PHASE-TRACE probe_count == reload_loads (one gguf re-probe per miss)");
            CHECK(cok && pt.payload_read_bytes == 4 * EXP_BYTES,
                  "R-PHASE-TRACE payload_read_bytes == reload_loads * EXP_BYTES (the read term)");
            CHECK(cok && pt.buffer_copy_bytes == 4 * EXP_BYTES,
                  "R-PHASE-TRACE buffer_copy_bytes == reload_loads * EXP_BYTES (the copy term)");
            CHECK(cok && pt.serves == 4,
                  "R-PHASE-TRACE serves == 4 EXACTLY (4 unique non-anchor experts, one compute())");
            // TOTAL-deletion closure: with the promotion queue bound to 0 there is NO speculative
            // prefetch, so the reload term is NOT shifted — prefetch_* must be exactly zero. And the
            // intercept wall must have been counted (one compute() => intercepts == 1).
            CHECK(cok && pt.prefetch_loads == 0 && pt.prefetch_read_bytes == 0 && pt.prefetch_copy_bytes == 0,
                  "R-PHASE-TRACE no prefetch shift (queue bound 0): prefetch_* all zero");
            CHECK(cok && pt.intercepts == 1,
                  "R-PHASE-TRACE intercept wall counted exactly once (phase-sum closure denominator)");
            // D-276 (phase oracle declares VRAM prefetch gap): phase_trace is deliberately NOT
            // labelled a total oracle across the separate
            // prefetch_to_vram -> mover -> do_promotion_copy channel. Keep the scope machine-readable
            // so an A1/A2 consumer is forced toward the promotion-source + executor evidence.
            std::string phase_json = c.stats_json();
            CHECK(phase_json.find("\"materializations\":\"serve+nvme_to_ram_prefetch\"") != std::string::npos
                  && phase_json.find("\"vram_prefetch_counted\":false") != std::string::npos,
                  "R-PHASE-SCOPE-VRAM phase totals explicitly exclude the VRAM-prefetch materialization channel");
            CHECK(phase_json.find("\"vram_prefetch_audit\":\"promotion_source+prefetch.issued_vram\"") != std::string::npos
                  && phase_json.find("\"promotion_source\":") != std::string::npos,
                  "R-PHASE-SCOPE-VRAM A1/A2 audit points to promotion_source + prefetch.issued_vram");
            CHECK(phase_json.find("\"wall\":\"local_HotExpertCache.compute\"") != std::string::npos,
                  "R-PHASE-SCOPE-VRAM intercept wall is local cache compute, not network transport");
            std::fprintf(stdout, "  [witness] phase_trace: serves=%lld reloads=%lld read=%lld copy=%lld "
                         "prefetch_loads=%lld intercepts=%lld\n",
                         (long long) pt.serves, (long long) pt.reload_loads,
                         (long long) pt.payload_read_bytes, (long long) pt.buffer_copy_bytes,
                         (long long) pt.prefetch_loads, (long long) pt.intercepts);
        }
    }

    // --- todo-2-31 (W1 fix, D-267 (phase-trace oracle)): R-PHASE-TRACE-TOGGLE — FF_KCACHE_PHASE_TRACE
    //     on/off is a TIMER gate, never a counter gate. The byte/serve COUNTERS (the deletion oracle)
    //     must be BYTE-FOR-BYTE invariant to the env; only the phase TIMERS appear when it is on. This
    //     is what lets the reviewer compare a trace-on run against a trace-off run and trust the counts. ---
    {
        auto run_phase = [&](bool trace_on) -> HotExpertCache::PhaseTrace {
            if (trace_on) setenv("FF_KCACHE_PHASE_TRACE", "1", 1);
            else          unsetenv("FF_KCACHE_PHASE_TRACE");
            HotExpertCache c; std::string err;
            bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, EXP_BYTES, false);
            CHECK(ok && c.partial_mode() && c.ram_tier_budget_bytes() == 0,
                  "R-PHASE-TRACE-TOGGLE zero-non-anchor-budget partial init");
            if (ok) {
                c.set_queue_bound_for_test(0);
                const int TNT = 2, TK = 2, TNA = TNT * TK;
                uint32_t ttok[TNA] = {0,0, 1,1};
                uint32_t teid[TNA] = {1,2, 3,4};
                float    twt [TNA] = {0.5f,0.5f, 0.5f,0.5f};
                std::vector<float> tact = make_act(HID, TNT, 6363u);
                std::vector<float> tout((size_t) HID * TNT, 0.0f);
                std::string cerr;
                bool cok = c.compute(L, tact.data(), TNT, HID, ttok, teid, twt, TNA, tout.data(), &cerr);
                CHECK(cok, "R-PHASE-TRACE-TOGGLE serve ok");
            }
            HotExpertCache::PhaseTrace pt = c.phase_trace_stats();
            unsetenv("FF_KCACHE_PHASE_TRACE");
            return pt;
        };
        HotExpertCache::PhaseTrace off = run_phase(false);
        HotExpertCache::PhaseTrace on  = run_phase(true);
        // (a) trace-INVARIANCE: the deletion-oracle counters are identical regardless of the env.
        CHECK(off.serves == on.serves && off.reload_loads == on.reload_loads
              && off.probe_count == on.probe_count && off.payload_read_bytes == on.payload_read_bytes
              && off.buffer_copy_bytes == on.buffer_copy_bytes && off.prefetch_loads == on.prefetch_loads,
              "R-PHASE-TRACE-TOGGLE byte/serve counters are INVARIANT to FF_KCACHE_PHASE_TRACE (timer gate, not counter gate)");
        // (b) fields-present: with the trace ON, the phase TIMERS are populated (a real reload happened,
        //     so reload_us_sum > 0) and the intercept wall was measured (> 0); with it OFF they stay 0.
        CHECK(on.reload_loads == 4 && on.reload_us_sum > 0.0 && on.intercept_us_sum > 0.0,
              "R-PHASE-TRACE-TOGGLE trace ON populates the phase timers (reload_us_sum, intercept_us_sum > 0)");
        CHECK(off.reload_us_sum == 0.0 && off.intercept_us_sum == 0.0,
              "R-PHASE-TRACE-TOGGLE trace OFF leaves the phase timers at 0 (counters still exact)");
        std::fprintf(stdout, "  [witness] toggle: off{reloads=%lld us=%.1f} on{reloads=%lld us=%.1f wall=%.1f}\n",
                     (long long) off.reload_loads, off.reload_us_sum,
                     (long long) on.reload_loads, on.reload_us_sum, on.intercept_us_sum);
    }

    // --- gap-fix-2 (R1): the WIDE-REQUEST live-budget red. ONE request referencing MORE unique
    //     tier experts (5) than the non-anchor budget holds (2 slots): the pre-fix design retained
    //     every set in a per-request container (live memory = 5 experts while ram_used_ reported
    //     within budget). The sequential pinned design must keep LIVE tier memory <= non-anchor
    //     budget + ONE transient expert, via evict-then-allocate — while staying bit-identical. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        CHECK(ok && c.partial_mode(), "R1 wide-request init (anchor + 2 non-anchor slots)");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        c.set_queue_bound_for_test(0);   // keep the serve on the RAM boundary (no VRAM promotion)
        const int WNT = 3, WK = 2, WNA = WNT * WK;
        uint32_t wtok[WNA] = {0,0, 1,1, 2,2};
        uint32_t weid[WNA] = {1,2, 3,4, 5,1};   // 5 unique non-anchor experts in ONE request
        float    wwt [WNA] = {0.6f,0.4f, 0.7f,0.3f, 0.55f,0.45f};
        std::vector<float> wact = make_act(HID, WNT, 4141u);
        std::vector<float> wout((size_t) HID * WNT, 0.0f);
        std::string cerr;
        ok = c.compute(L, wact.data(), WNT, HID, wtok, weid, wwt, WNA, wout.data(), &cerr);
        CHECK(ok, "R1 wide request computes");
        if (!ok) std::fprintf(stderr, "  err: %s\n", cerr.c_str());
        // The LIVE bound: peak (resident+pinned + current transient) <= budget + one expert.
        int64_t bound = c.ram_tier_budget_bytes() + EXP_BYTES;
        CHECK(c.ram_tier_peak_live_bytes() <= bound,
              "R1 LIVE tier memory bounded: peak <= non-anchor budget + ONE transient expert");
        CHECK(c.ram_tier_used_bytes() <= c.ram_tier_budget_bytes(),
              "R1 resident accounting never exceeds the budget");
        std::fprintf(stdout, "  [witness] R1 peak_live=%lld bound=%lld used=%lld budget=%lld\n",
                     (long long) c.ram_tier_peak_live_bytes(), (long long) bound,
                     (long long) c.ram_tier_used_bytes(), (long long) c.ram_tier_budget_bytes());
        // Reference: full-resident config 1, same request — BIT-IDENTICAL (all tokens single-tier).
        HotExpertCache ref; std::string rerr;
        CHECK(ref.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &rerr), "R1 reference init");
        std::vector<float> rout((size_t) HID * WNT, 0.0f);
        CHECK(ref.compute(L, wact.data(), WNT, HID, wtok, weid, wwt, WNA, rout.data(), &rerr),
              "R1 reference compute");
        CHECK(bit_identical(wout, rout), "R1 wide request output BIT-IDENTICAL to full-resident");
    }
    // --- gap-fix-2 (R1): the ZERO-SLOT budget cell — budget == anchors exactly => every non-anchor
    //     serve is TRANSIENT (bounded one-expert staging, never resident), still correct. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, EXP_BYTES, false);
        CHECK(ok && c.partial_mode() && c.ram_tier_budget_bytes() == 0,
              "R1 zero-slot init (budget == the anchor floor exactly; non-anchor slice 0)");
        if (ok) {
            c.set_queue_bound_for_test(0);
            std::vector<float> a = make_act(HID, 1, 88u), o((size_t) HID), ro((size_t) HID);
            uint32_t tk[1] = {0}, ei[1] = {3}; float w[1] = {1.0f}; std::string ce;
            CHECK(c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce), "R1 zero-slot transient serve computes");
            CHECK(c.ram_tier_transient_serves() >= 1 && c.ram_tier_order().empty(),
                  "R1 zero-slot serve was TRANSIENT (no resident admitted)");
            CHECK(c.ram_tier_peak_live_bytes() <= EXP_BYTES,
                  "R1 zero-slot LIVE memory bounded by ONE transient expert");
            HotExpertCache ref; std::string rerr;
            ref.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &rerr);
            CHECK(ref.compute(L, a.data(), 1, HID, tk, ei, w, 1, ro.data(), &rerr) && bit_identical(o, ro),
                  "R1 zero-slot transient output BIT-IDENTICAL to full-resident");
        }
    }

    // --- gap-fix-2 (R3): cold shards are validated against the init-recorded layer spec — a
    //     spec-mismatched cold shard FAILS LOUD naming the shard, on the serve AND the promotion
    //     path (a same-byte-size incompatible shard must never compute under anchor metadata). ---
    {
        std::string bdir = base + "/partial-badcold"; ensure_dir(bdir);
        for (int e = 0; e < 2; ++e) write_shard(bdir, L, e, 9300u + e);   // anchor/hot: good shards
        // expert 2: ACTIVATION-mismatched cold shard (gelu vs the anchor's silu; loads fine alone —
        // ONLY the R3 spec check can catch it).
        {
            ggml_init_params ip; ip.mem_size = (size_t) 4 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
            ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
            gguf_context * gg = gguf_init_empty();
            gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
            gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
            gguf_set_val_str(gg, "general.architecture", "qwen3moe");
            gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
            gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) NFF);
            gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t) L);
            gguf_set_val_u32(gg, "speedwagon.expert_id", 2u);
            gguf_set_val_str(gg, "speedwagon.activation_fn", "gelu");   // MISMATCH vs anchor silu
            gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
            char fn[512]; std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-2.f32.gguf_ff", bdir.c_str(), L);
            gguf_write_to_file(gg, fn, false);
            gguf_free(gg); ggml_free(ctx);
        }
        std::vector<std::pair<int,int>> bpairs = {{L,0},{L,1},{L,2}};
        HotExpertCache c; std::string err;
        bool ok = c.init(bdir, "f32", bpairs, "CPU", 1, 1000000, {}, &err, 2 * EXP_BYTES, false);
        CHECK(ok && c.partial_mode(), "R3 init (anchor 0 + hot 1; expert 2 cold, activation-mismatched)");
        if (ok) {
            c.set_queue_bound_for_test(0);
            // (a) the SERVE path: a cold serve of the mismatched shard fails LOUD naming it.
            std::vector<float> a = make_act(HID, 1, 66u), o((size_t) HID);
            uint32_t tk[1] = {0}, ei[1] = {2}; float w[1] = {1.0f}; std::string ce;
            bool sok = c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);
            CHECK(!sok, "R3 serve of an activation-mismatched cold shard FAILS (never computes under anchor metadata)");
            CHECK(!sok && ce.find("layer spec") != std::string::npos
                       && ce.find("activation") != std::string::npos
                       && ce.find("expert 2") != std::string::npos,
                  "R3 the fatal names the spec mismatch + the axis + the (layer,expert)");
            // (b) positive control: the GOOD cold-set member still serves.
            uint32_t ei1[1] = {1}; std::string ce1; std::vector<float> o1((size_t) HID);
            CHECK(c.compute(L, a.data(), 1, HID, tk, ei1, w, 1, o1.data(), &ce1),
                  "R3 positive control: a spec-conforming expert still serves");
        }
        // (c) the PROMOTION path: roster [(L,0),(L,2)] makes the GOOD shard the anchor (spec=silu)
        //     while the mismatched expert 2 stays COLD (budget = anchor only) and is VRAM-prewarmed
        //     STRAIGHT to the mover read — the promotion-arm metadata guard must fail the promotion
        //     (never a gelu-trained expert Ready in a slab the hit graph computes with silu).
        {
            HotExpertCache c2; std::string err2;
            bool ok2 = c2.init(bdir, "f32", bpairs, "CPU", 1, 1000000, {{L,0},{L,2}}, &err2, EXP_BYTES, false);
            CHECK(ok2 && c2.partial_mode(), "R3 promotion-arm init (good anchor via roster; expert 2 cold)");
            if (ok2) {
                std::vector<int> res = c2.layer_resident_experts(L);
                CHECK(std::find(res.begin(), res.end(), 2) == res.end(),
                      "R3 promotion arm: the metadata-mismatched cold expert is NOT slab-resident after prewarm");
                CHECK(c2.layer_stats(L).promo_failed >= 1,
                      "R3 promotion arm: the promotion FAILED (witnessed via promo_failed)");
            } else {
                std::fprintf(stderr, "  init err: %s\n", err2.c_str());
            }
        }
    }

    // --- gap-fix-3 (pass-3 residue): the FORBIDDEN-SIDECAR axis. The reviewer's exact probe: a
    //     VALID anchor + a cold shard carrying per-expert SCALE sidecars (which cache init rejects
    //     for a whole set) reached Ready through synchronous prewarm with promo_failed=0 — the
    //     dims/type/activation/arch spec missed the sidecar axes. The CLOSED-WORLD tensor-inventory
    //     validator must fail BOTH arms loud. Class test: a CLAMP-bearing cold shard (key axis). ---
    {
        std::string sdir = base + "/partial-sidecar"; ensure_dir(sdir);
        write_shard(sdir, L, 0, 9400u);                                       // valid anchor
        write_shard(sdir, L, 1, 9401u, "qwen3moe", 0.0f, /*scale=*/true);     // SCALE sidecars (the probe)
        write_shard(sdir, L, 2, 9402u, "qwen3moe", /*clamp=*/0.5f, false);    // CLAMP keys (the class)
        std::vector<std::pair<int,int>> spairs = {{L,0},{L,1},{L,2}};
        // (a) THE REVIEWER'S PROBE: roster [(L,0),(L,1)], budget = anchor only => expert 1 cold,
        //     prewarmed straight to VRAM. The promotion MUST fail loud; never Ready.
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(sdir, "f32", spairs, "CPU", 1, 1000000, {{L,0},{L,1}}, &err, EXP_BYTES, false);
            CHECK(ok && c.partial_mode(), "P3 scale-probe init (valid anchor; scale-bearing expert 1 cold)");
            if (ok) {
                std::vector<int> res = c.layer_resident_experts(L);
                CHECK(std::find(res.begin(), res.end(), 1) == res.end(),
                      "P3 scale-probe: the scale-bearing cold expert is NEVER Ready (the pass-3 escape closed)");
                CHECK(c.layer_stats(L).promo_failed >= 1,
                      "P3 scale-probe: promo_failed witnessed (the promotion failed loud, not silently skipped)");
                // The SERVE arm must fail loud too, naming the sidecar tensor.
                c.set_queue_bound_for_test(0);
                std::vector<float> a = make_act(HID, 1, 55u), o((size_t) HID);
                uint32_t tk[1] = {0}, ei[1] = {1}; float w[1] = {1.0f}; std::string ce;
                bool sok = c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);
                CHECK(!sok && ce.find("scale") != std::string::npos
                           && ce.find("cache-inadmissible") != std::string::npos,
                      "P3 scale-probe: the SERVE arm fails loud naming the sidecar axis");
            } else {
                std::fprintf(stderr, "  init err: %s\n", err.c_str());
            }
        }
        // (a2) OTHER-ARMS AUDIT — the RAM-tier PREWARM arm: a budget that pulls the scale-bearing
        //      shard into hot_nonanchor routes it through load_single_expert_set at INIT — the
        //      closed-world validator must fail the init loud (no usable handle over a bad member).
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(sdir, "f32", spairs, "CPU", 1, 1000000, {{L,0},{L,1}}, &err, 2 * EXP_BYTES, false);
            CHECK(!ok, "P3 RAM-prewarm arm: a scale-bearing shard in the hot set FAILS init (no usable handle)");
            CHECK(!ok && err.find("scale") != std::string::npos
                      && err.find("cache-inadmissible") != std::string::npos,
                  "P3 RAM-prewarm arm: the init fatal names the sidecar axis (cache-inadmissible)");
        }
        // (b) the CLASS test: a CLAMP-bearing cold shard fails the same closed-world boundary
        //     (the clamp KEY axis, not a tensor) on both arms.
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(sdir, "f32", spairs, "CPU", 1, 1000000, {{L,0},{L,2}}, &err, EXP_BYTES, false);
            CHECK(ok && c.partial_mode(), "P3 clamp-class init (valid anchor; clamp-bearing expert 2 cold)");
            if (ok) {
                std::vector<int> res = c.layer_resident_experts(L);
                CHECK(std::find(res.begin(), res.end(), 2) == res.end(),
                      "P3 clamp-class: the clamp-bearing cold expert is NEVER Ready");
                CHECK(c.layer_stats(L).promo_failed >= 1,
                      "P3 clamp-class: promo_failed witnessed");
                c.set_queue_bound_for_test(0);
                std::vector<float> a = make_act(HID, 1, 56u), o((size_t) HID);
                uint32_t tk[1] = {0}, ei[1] = {2}; float w[1] = {1.0f}; std::string ce;
                bool sok = c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);
                CHECK(!sok && ce.find("clamp") != std::string::npos,
                      "P3 clamp-class: the SERVE arm fails loud naming the clamp axis");
            } else {
                std::fprintf(stderr, "  init err: %s\n", err.c_str());
            }
        }
    }

    // --- gap-fix-1 (G2): MULTI-LAYER floor semantics. The anchors are budgeted (one per owned
    //     layer, charged FIRST); anchors alone above the budget => FAIL-LOUD with the summed
    //     minimum; above the floor the non-anchor slice is enforced across layers (no overshoot). ---
    {
        const int L2 = 6;
        std::string mdir = base + "/partial-multi"; ensure_dir(mdir);
        for (int e = 0; e < 4; ++e) { write_shard(mdir, L, e, 9100u + e); write_shard(mdir, L2, e, 9200u + e); }
        std::vector<std::pair<int,int>> mpairs;
        for (int e = 0; e < 4; ++e) { mpairs.push_back({L, e}); mpairs.push_back({L2, e}); }
        const int64_t ANCHORS = 2 * EXP_BYTES;   // one anchor per layer
        // (a) anchors alone exceed the budget -> fatal naming minimum viable = ANCHORS.
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(mdir, "f32", mpairs, "CPU", 1, 1000000, {}, &err, ANCHORS - 1, false);
            CHECK(!ok, "G2 multi-layer: anchors alone above the budget is FAIL-LOUD");
            CHECK(!ok && err.find("minimum viable") != std::string::npos
                      && err.find(std::to_string(ANCHORS)) != std::string::npos,
                  "G2 multi-layer: the fatal names the summed anchor floor as the minimum viable budget");
        }
        // (b) budget = anchors + ONE dynamic slot: each layer gets its anchor; exactly one
        //     non-anchor is RAM-resident at a time; a cross-layer cold serve admits + evicts
        //     (the budget is enforced GLOBALLY over non-anchors — no per-layer overshoot).
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(mdir, "f32", mpairs, "CPU", 1, 1000000, {}, &err, ANCHORS + EXP_BYTES, false);
            CHECK(ok && c.partial_mode(), "G2 multi-layer: budget = anchors + 1 slot inits partial");
            if (ok) {
                CHECK(c.layer_anchor_experts(L)  == std::vector<int>{0}
                   && c.layer_anchor_experts(L2) == std::vector<int>{0},
                      "G2 multi-layer: every owned layer holds its anchor (the floor)");
                CHECK(c.ram_tier_budget_bytes() == EXP_BYTES && c.ram_tier_used_bytes() <= EXP_BYTES,
                      "G2 multi-layer: the non-anchor slice is budget-enforced (1 slot)");
                c.set_queue_bound_for_test(0);
                // Serve a cold non-anchor on L2 -> admits it, evicting the L-layer member (global LRU).
                std::vector<float> a = make_act(HID, 1, 77u), o((size_t) HID);
                uint32_t tk[1] = {0}, ei[1] = {2}; float w[1] = {1.0f}; std::string ce;
                CHECK(c.compute(L2, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce),
                      "G2 multi-layer: cross-layer cold serve computes");
                CHECK(c.ram_tier_resident(L2, 2) && c.ram_tier_used_bytes() <= EXP_BYTES,
                      "G2 multi-layer: admission stayed within the global non-anchor budget");
            }
        }
    }

    // --- gap-fix-4 PARITY SUITE (CLASS FIX 2): the cold validator IS the loader's own routine +
    //     cache parity — acceptance must match config-1 in BOTH directions. Accept side: the
    //     reviewer's schema-v1 probe (v1 omits ffn_layout; the loader defaults it gated_separate;
    //     the old re-enumerated validator wrongly rejected it). Reject side: the sidecar/clamp
    //     probes above (P3) — loader-accepted axes the cache rejects, same as config-1's INIT. ---
    {
        std::string vdir = base + "/partial-v1"; ensure_dir(vdir);
        for (int e = 0; e < 4; ++e) {   // schema v1, NO ffn_layout key (legacy default)
            ggml_init_params ip; ip.mem_size = (size_t) 4 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
            ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
            std::mt19937 rng(9500u + e); std::normal_distribution<float> nd(0.0f, 0.6f);
            for (ggml_tensor * t : { gate, up, down }) { float * d = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng); }
            gguf_context * gg = gguf_init_empty();
            gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 1u);   // v1: layout OMITTED
            gguf_set_val_str(gg, "general.architecture", "qwen3moe");
            gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
            gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) NFF);
            gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t) L);
            gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t) e);
            gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
            gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
            char fn[512]; std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.f32.gguf_ff", vdir.c_str(), L, e);
            gguf_write_to_file(gg, fn, false);
            gguf_free(gg); ggml_free(ctx);
        }
        std::vector<std::pair<int,int>> vpairs = pairs_layer(L, 4);
        std::vector<float> a = make_act(HID, 1, 91u), o1((size_t) HID), o2((size_t) HID);
        uint32_t tk[1] = {0}, ei[1] = {3}; float w[1] = {1.0f};   // expert 3 = COLD in config 2
        HotExpertCache c1; std::string e1s;                        // config-1 reference
        bool ok1 = c1.init(vdir, "f32", vpairs, "CPU", 1, 1000000, {}, &e1s);
        std::string ce1; ok1 = ok1 && c1.compute(L, a.data(), 1, HID, tk, ei, w, 1, o1.data(), &ce1);
        CHECK(ok1, "PARITY(v1) config-1 init + serve ok (the loader accepts schema v1)");
        HotExpertCache c2; std::string e2s;                        // config-2: the validator runs on the COLD shard
        bool ok2 = c2.init(vdir, "f32", vpairs, "CPU", 1, 1000000, {}, &e2s, 2 * EXP_BYTES, false);
        CHECK(ok2 && c2.partial_mode(), "PARITY(v1) config-2 init ok (v1 anchors + v1 hot set admitted)");
        if (ok2) {
            c2.set_queue_bound_for_test(0);
            std::string ce2;
            bool sok = c2.compute(L, a.data(), 1, HID, tk, ei, w, 1, o2.data(), &ce2);
            CHECK(sok, "PARITY(v1) the v1 COLD shard serves in config 2 (serve_rc 0 — the reviewer's probe)");
            if (!sok) std::fprintf(stderr, "  err: %s\n", ce2.c_str());
            CHECK(sok && ok1 && bit_identical(o1, o2), "PARITY(v1) config-2 serve BIT-IDENTICAL to config-1");
        } else {
            std::fprintf(stderr, "  init err: %s\n", e2s.c_str());
        }
    }

    // --- gap-fix-5 (pass-5 F1) PARITY probe: MISMATCHED IDENTITY metadata. The loader reads the
    //     layer_idx/expert_id keys and DISCARDS them (the filename is the identity authority) —
    //     config-1 SERVES a filename-expert-3 / metadata-expert-99 shard. Parity demands config-2
    //     accept it IDENTICALLY today (the validator enforces exactly what the loader enforces;
    //     the laxness is recorded in D-237 (tier model) as a candidate lockstep tightening, never unilateral). ---
    {
        std::string idir = base + "/partial-identity"; ensure_dir(idir);
        for (int e = 0; e < 3; ++e) write_shard(idir, L, e, 9600u + e);   // experts 0-2 normal
        {   // filename expert-3, METADATA expert_id=99 (and layer_idx=77): the reviewer's probe
            ggml_init_params ip; ip.mem_size = (size_t) 4 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
            ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
            std::mt19937 rng(9699u); std::normal_distribution<float> nd(0.0f, 0.6f);
            for (ggml_tensor * t : { gate, up, down }) { float * d = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng); }
            gguf_context * gg = gguf_init_empty();
            gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
            gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
            gguf_set_val_str(gg, "general.architecture", "qwen3moe");
            gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
            gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) NFF);
            gguf_set_val_u32(gg, "speedwagon.layer_idx", 77u);     // MISMATCH vs filename layer
            gguf_set_val_u32(gg, "speedwagon.expert_id", 99u);     // MISMATCH vs filename expert
            gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
            gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
            char fn[512]; std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-3.f32.gguf_ff", idir.c_str(), L);
            gguf_write_to_file(gg, fn, false);
            gguf_free(gg); ggml_free(ctx);
        }
        std::vector<std::pair<int,int>> ipairs = pairs_layer(L, 4);
        std::vector<float> a = make_act(HID, 1, 94u), o1((size_t) HID), o2((size_t) HID);
        uint32_t tk[1] = {0}, ei[1] = {3}; float w[1] = {1.0f};   // route to filename-expert 3
        HotExpertCache c1; std::string e1s;                        // config 1: the loader's behavior
        bool ok1 = c1.init(idir, "f32", ipairs, "CPU", 1, 1000000, {}, &e1s);
        std::string ce1; ok1 = ok1 && c1.compute(L, a.data(), 1, HID, tk, ei, w, 1, o1.data(), &ce1);
        CHECK(ok1, "PARITY(identity) config-1 SERVES the mismatched-identity shard (loader discards the keys)");
        HotExpertCache c2; std::string e2s;                        // config 2: expert 3 COLD -> validator runs
        bool ok2 = c2.init(idir, "f32", ipairs, "CPU", 1, 1000000, {}, &e2s, 2 * EXP_BYTES, false);
        CHECK(ok2 && c2.partial_mode(), "PARITY(identity) config-2 init ok");
        if (ok2) {
            c2.set_queue_bound_for_test(0);
            std::string ce2;
            bool sok = c2.compute(L, a.data(), 1, HID, tk, ei, w, 1, o2.data(), &ce2);
            CHECK(sok, "PARITY(identity) config-2 ACCEPTS it identically (no validator-added axis)");
            if (!sok) std::fprintf(stderr, "  err: %s\n", ce2.c_str());
            CHECK(sok && ok1 && bit_identical(o1, o2), "PARITY(identity) config-2 serve BIT-IDENTICAL to config-1");
        }
    }

    // --- gap-fix-4 (pass-4 B2, killed by the CLASS-FIX-1 LeaseGuard): structural-error exits must
    //     NOT leak VRAM leases. The reviewer's repro: capacity 1, expert 0 prewarmed; a malformed
    //     request leases expert 0 (assignment 0 hits) THEN fails token-major — the leaked lease
    //     permanently blocked eviction. The follow-up miss must match the FRESH control. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 300, {{L, 0}}, &err);
        CHECK(ok, "B2 init (capacity 1, expert 0 prewarmed)");
        if (ok) {
            CHECK(c.layer_stats(L).capacity == 1, "B2 capacity is exactly 1 (the repro shape)");
            std::vector<float> a = make_act(HID, 1, 92u), o((size_t) HID);
            uint32_t mtk[2] = {0, 1}, mei[2] = {0, 1}; float mw[2] = {0.5f, 0.5f}; std::string ce;
            bool mok = c.compute(L, a.data(), 1, HID, mtk, mei, mw, 2, o.data(), &ce);
            // SI-055 / D-336 (ragged partial-kcache prefill): the ragged-safe entry replaced the fixed-stride token_idx[a]==t check
            // with a nondecreasing + in-range validation. This malformed input (token_idx={0,1} with
            // n_tokens=1) is now diagnosed by the SHARPER out-of-range branch (token 1 >= n_tokens 1)
            // rather than the old "token-major" wording — it still fails-fast structurally AFTER
            // leasing expert 0, so the lease-leak teeth below (evictions=1 / promo_dropped=0) are
            // unchanged. Accept either structural diagnosis.
            CHECK(!mok && (ce.find("token-major") != std::string::npos
                        || ce.find("out of range") != std::string::npos),
                  "B2 the malformed request fails structurally (out-of-range/token-major) AFTER leasing expert 0");
            uint32_t tk[1] = {0}, ei[1] = {1}; float w[1] = {1.0f}; std::string ce2;
            CHECK(c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce2), "B2 follow-up miss computes");
            c.drain_for_test();
            LayerStats ls = c.layer_stats(L);
            CHECK(ls.evictions == 1 && ls.promo_dropped == 0 && ls.promo_started == 2,
                  "B2 the follow-up matches the FRESH control (evictions=1, promo_dropped=0, "
                  "promo_started=2) — the RAII LeaseGuard releases on every exit");
            std::fprintf(stdout, "  [witness] B2 evictions=%lld promo_dropped=%lld promo_started=%lld\n",
                         (long long) ls.evictions, (long long) ls.promo_dropped, (long long) ls.promo_started);
        }
    }

    // --- gap-fix-4 COMPOSITION red (CLASS FIX 1 — the bound proof): the mover parked MID-STAGE
    //     (its TierCharge live) + a structural-error request (leases then fails — LeaseGuard) + a
    //     wide two-cold-expert serve (transient TierCharges), all composed. The bound derived in
    //     kcache.h — live <= non-anchor budget + ONE expert PER CONCURRENT STAGING ACTOR (serve,
    //     mover — two in v0) — must hold AND the peak must OBSERVE both actors. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {{L, 0}}, &err, EXP_BYTES, false);
        CHECK(ok && c.partial_mode() && c.ram_tier_budget_bytes() == 0,
              "COMP init (zero-slot budget; anchor prewarmed)");
        if (ok) {
            std::mutex mu; std::condition_variable cv;
            bool stage_live = false, release_stage = false;
            std::atomic<bool> blocked_once{false};
            // The admit predicate (fires on the mover BEFORE its Phase-A read) installs a blocking
            // read probe: the mover parks MID-STAGE with its TierCharge held.
            c.set_admit_predicate([&](const HotExpertCache::AdmitCtx &) {
                c.set_tierio_read_probe_for_test([&] {
                    if (!blocked_once.exchange(true)) {
                        std::unique_lock<std::mutex> lk(mu);
                        stage_live = true; cv.notify_all();
                        cv.wait(lk, [&] { return release_stage; });
                    }
                });
                return true;
            });
            std::vector<float> a = make_act(HID, 1, 93u), o((size_t) HID);
            uint32_t tk1[1] = {0}, ei1[1] = {1}; float w1[1] = {1.0f}; std::string ce;
            CHECK(c.compute(L, a.data(), 1, HID, tk1, ei1, w1, 1, o.data(), &ce), "COMP prime serve ok");
            {   // wait until the mover is parked mid-stage
                std::unique_lock<std::mutex> lk(mu);
                bool reached = cv.wait_for(lk, std::chrono::seconds(30), [&] { return stage_live; });   // generous: parallel-ctest load
                CHECK(reached, "COMP the mover reached its staged read (parked mid-Phase-A, charge live)");
            }
            // compose a STRUCTURAL-ERROR request while the mover is parked (leases + fails).
            uint32_t btk[2] = {0, 1}, bei[2] = {0, 2}; float bw[2] = {0.5f, 0.5f}; std::string bce;
            bool bok = c.compute(L, a.data(), 1, HID, btk, bei, bw, 2, o.data(), &bce);
            CHECK(!bok, "COMP the composed structural-error request fails (leases released by RAII)");
            // compose the wide TWO-cold-expert serve while the mover's stage is live.
            uint32_t tk2[2] = {0, 0}, ei2[2] = {2, 3}; float w2[2] = {0.5f, 0.5f}; std::string ce2;
            std::vector<float> o2((size_t) HID);
            bool sok = c.compute(L, a.data(), 1, HID, tk2, ei2, w2, 2, o2.data(), &ce2);
            CHECK(sok, "COMP the concurrent wide cold serve computes (the mover holds no lock mid-stage)");
            int64_t peak = c.ram_tier_peak_live_bytes();
            int64_t bound_two_actors = c.ram_tier_budget_bytes() + 2 * EXP_BYTES;
            CHECK(peak >= 2 * EXP_BYTES,
                  "COMP the peak OBSERVES BOTH actors (mover stage + serve transient simultaneously)");
            CHECK(peak <= bound_two_actors,
                  "COMP the peak stays within the derived bound (budget + one expert PER ACTOR)");
            std::fprintf(stdout, "  [witness] COMP peak_live=%lld two_actor_bound=%lld (budget=%lld, expert=%lld)\n",
                         (long long) peak, (long long) bound_two_actors,
                         (long long) c.ram_tier_budget_bytes(), (long long) EXP_BYTES);
            {   // release the mover + drain; the follow-up still behaves like a fresh cache
                std::lock_guard<std::mutex> lk(mu);
                release_stage = true;
            }
            cv.notify_all();
            c.drain_for_test();
            CHECK(c.ram_tier_used_bytes() <= c.ram_tier_budget_bytes(),
                  "COMP after drain the resident accounting is back within budget (all charges credited)");
        }
    }
}

// ==================== SI-055 / D-336 (ragged partial-kcache prefill): partial subset lane serves a RAGGED batched prefill ====================
// T6 pp512 failed "n_assignments not a positive multiple of n_tokens": a partial-residency lane that owns
// an expert SUBSET receives a per-token-VARYING assignment count (a token's routed top-k splits across the
// lanes, so this lane sees only its owned share). The pre-SI-055 compute() entry hard-rejected any request
// where n_assignments % n_tokens != 0 and indexed the classifier at the fixed t*k+j stride; only decode
// (n_tokens=1) slipped through (any count is a multiple of 1), which is why smoke + tg32 passed and only
// pp512 (batched) failed. The fix derives per-token OFFSETS and routes ragged requests through the already-
// ragged-safe combined/mixed/compute_request machinery (the 2-39 / D-285 (receiver-local ragged) equal-k bucketing
// on the plain kggml path). Each token here is single-tier so partial-vs-full is BIT-defined (the T-3 /
// R-PARTIAL-E2E contract), and the request exercises BOTH the anchor-CPU miss partition and the NVMe-tier
// ram partition of the combined partial path.
static void sub_ragged(const std::string & base) {
    const int L = 5, NEXP = 6;
    std::string dir = write_set(base, "ragged", L, NEXP);
    const int64_t EXP_BYTES = 3 * (int64_t) HID * NFF * (int64_t) sizeof(float);
    const int64_t RAM3 = 3 * EXP_BYTES;   // hot/warm {0,1,2} RAM-resident; cold {3,4,5} NVMe-tier

    // RAGGED request: 4 tokens, per-token count {3,2,3,2} => NA=10, 10 % 4 = 2 != 0 (the SI-055 shape).
    // Token-major, nondecreasing. Single-tier per token: t0,t1 -> HOT {0,1,2}; t2,t3 -> COLD {3,4,5}.
    const int NT = 4;
    std::vector<uint32_t> tok = {0,0,0, 1,1, 2,2,2, 3,3};
    std::vector<uint32_t> eid = {0,1,2, 0,1, 3,4,5, 3,4};
    std::vector<float>    wt  = {0.5f,0.3f,0.2f, 0.6f,0.4f, 0.25f,0.35f,0.40f, 0.7f,0.3f};
    const int NA = (int) tok.size();   // 10
    CHECK(NA % NT != 0, "SI-055 the request is genuinely ragged (NA=10 is NOT a multiple of NT=4)");
    std::vector<float> act = make_act(HID, NT, 777u);

    // --- reference: FULL-resident (config 1), fresh cache -> all-miss compute_request (already ragged-safe). ---
    std::vector<float> ref_out((size_t) HID * NT, 0.0f);
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err);
        CHECK(ok, "SI-055 full-resident init (config 1)");
        std::string cerr;
        ok = ok && c.compute(L, act.data(), NT, HID, tok.data(), eid.data(), wt.data(), NA, ref_out.data(), &cerr);
        CHECK(ok, "SI-055 full-resident RAGGED compute ok (config-1 ragged-safe reference)");
        if (!ok) std::fprintf(stderr, "  ref err: %s\n", cerr.c_str());
    }

    // --- PARTIAL (config 2): hot {0,1,2} RAM, cold {3,4,5} NVMe-tier — the subset-owning lane. ---
    //     RED at parent (42312e16): compute() returns false, err = "not a positive multiple of n_tokens".
    //     GREEN after SI-055: serves the ragged prefill BIT-IDENTICAL to the full-resident reference.
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        CHECK(ok && c.partial_mode(), "SI-055 partial init (config 2, the subset-owning lane)");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        std::vector<float> part_out((size_t) HID * NT, 0.0f);
        std::string cerr;
        ok = c.compute(L, act.data(), NT, HID, tok.data(), eid.data(), wt.data(), NA, part_out.data(), &cerr);
        CHECK(ok, "SI-055 GREEN: partial subset lane serves the RAGGED batched prefill (pre-fix: named assert)");
        if (!ok) std::fprintf(stderr, "  ragged err: %s\n", cerr.c_str());
        // This request pads a REAL 2-expert token up to k_miss=3 in the miss subgraph (t0 has 3
        // owned, t1 has 2), so t1's per-token float reduction gains a weight-0 term and reorders —
        // ENVELOPE-equal, not bit-equal, exactly the established T-3 / mixed-path padded-subgraph
        // contract (the whole-set comparison in this file is documented as envelope for padded paths).
        float env = ok ? maxabs(part_out, ref_out) : 1e9f;
        CHECK(ok && env < 1e-5f,
              "SI-055 ragged partial output is within a TIGHT envelope of full-resident (padded subgraph)");
        std::fprintf(stdout, "  [witness] ragged (padded) max_abs_diff vs full-resident = %.3e\n", env);
    }

    // --- BIT-IDENTITY witness: a ragged request whose REAL tokens are NOT padded within their
    //     partition (hot tokens all count 2 => k_miss=2; cold tokens all count 3 => k_ram=3; the
    //     cross-partition pads land only on zero-contribution tokens). Still genuinely ragged overall
    //     (NA=10, NT=4). No real-token reduction reorders, so partial MUST be byte-exact to full. ---
    {
        std::vector<uint32_t> btok = {0,0, 1,1, 2,2,2, 3,3,3};
        std::vector<uint32_t> beid = {0,1, 0,2, 3,4,5, 3,4,5};
        std::vector<float>    bwt  = {0.5f,0.5f, 0.4f,0.6f, 0.2f,0.3f,0.5f, 0.25f,0.25f,0.5f};
        const int BNT = 4, BNA = (int) btok.size();   // 2+2+3+3 = 10, ragged (10 % 4 != 0)
        std::vector<float> bact = make_act(HID, BNT, 555u);
        std::vector<float> bref((size_t) HID * BNT, 0.0f);
        {
            HotExpertCache c; std::string err;
            bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err);
            std::string cerr;
            ok = ok && c.compute(L, bact.data(), BNT, HID, btok.data(), beid.data(), bwt.data(), BNA, bref.data(), &cerr);
            CHECK(ok, "SI-055 (no-pad ragged) full-resident reference ok");
        }
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        std::vector<float> bpart((size_t) HID * BNT, 0.0f); std::string ce;
        ok = ok && c.compute(L, bact.data(), BNT, HID, btok.data(), beid.data(), bwt.data(), BNA, bpart.data(), &ce);
        CHECK(ok, "SI-055 (no-pad ragged) partial subset compute ok");
        if (!ok) std::fprintf(stderr, "  no-pad err: %s\n", ce.c_str());
        CHECK(ok && bit_identical(bpart, bref),
              "SI-055 no-pad ragged partial output is BIT-IDENTICAL to full-resident (no real-token reorder)");
    }

    // --- MUTATION AUDIT: defeat the ragged fix (restore the uniform-count reject) => the exact named
    //     assert returns. Proves the green above is load-bearing, not vacuous. ---
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        CHECK(ok, "SI-055 mutation init");
        c.set_force_legacy_uniform_stride_for_test(true);
        std::vector<float> mo((size_t) HID * NT, 0.0f);
        std::string merr;
        bool mok = c.compute(L, act.data(), NT, HID, tok.data(), eid.data(), wt.data(), NA, mo.data(), &merr);
        CHECK(!mok && merr.find("not a positive multiple of n_tokens") != std::string::npos,
              "SI-055 MUTATION: defeating the ragged fix returns the EXACT pre-fix named assert");
        std::fprintf(stdout, "  [mutation] %s\n", merr.c_str());
    }

    // --- a token that owns NONE of its top-k on this lane (0 assignments — a genuine hole) must serve
    //     and contribute EXACTLY zero: the head sums partials across lanes, so the subset lane owes
    //     nothing for an unrepresented token. t0 -> {0,1} hot (2), t1 -> none owned (0), t2 -> {3} cold (1). ---
    {
        std::vector<uint32_t> ztok = {0,0, 2};
        std::vector<uint32_t> zeid = {0,1, 3};
        std::vector<float>    zwt  = {0.5f,0.5f, 1.0f};
        std::vector<float> zact = make_act(HID, 3, 888u);
        std::vector<float> zref((size_t) HID * 3, 0.0f);
        {
            HotExpertCache cr; std::string er;
            bool rok = cr.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &er);
            std::string cre;
            rok = rok && cr.compute(L, zact.data(), 3, HID, ztok.data(), zeid.data(), zwt.data(), 3, zref.data(), &cre);
            CHECK(rok, "SI-055 zero-token-hole full-resident reference ok");
        }
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 1000000, {}, &err, RAM3, false);
        std::vector<float> zpart((size_t) HID * 3, 0.0f); std::string ce;
        ok = ok && c.compute(L, zact.data(), 3, HID, ztok.data(), zeid.data(), zwt.data(), 3, zpart.data(), &ce);
        CHECK(ok, "SI-055 partial serves a request with a zero-assignment token (hole)");
        if (!ok) std::fprintf(stderr, "  hole err: %s\n", ce.c_str());
        CHECK(ok && bit_identical(zpart, zref), "SI-055 zero-assignment token contributes exactly zero (bit-identical)");
        bool mid_zero = true;
        for (int i = 0; i < HID; ++i) if (zpart[(size_t) 1 * HID + i] != 0.0f) mid_zero = false;
        CHECK(mid_zero, "SI-055 the unrepresented token's output block is exactly zero");
    }
    std::fprintf(stdout, "  [SI-055] ragged partial-residency prefill: green + mutation + hole covered\n");
}

// ============================ todo-2-28 Stage 3: the five 2-29 seams ============================
static void sub_seams(const std::string & base) {
    const int L = 7, NEXP = 4;
    std::string dir = write_set(base, "seams", L, NEXP);
    uint32_t tok[2] = {0, 0}; uint32_t eid[2] = {1, 2}; float wt[2] = {0.5f, 0.5f};
    std::vector<float> act = make_act(HID, 1, 31u);

    // --- §9.1 selection observer: fires once with the raw assignments; output unchanged. ---
    {
        HotExpertCache c; std::string err;
        c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        int fires = 0; int seen_layer = -1, seen_na = 0, seen_nt = 0; uint32_t seen_e0 = 99;
        c.set_selection_observer([&](int layer, const uint32_t * eids, int na, int nt) {
            ++fires; seen_layer = layer; seen_na = na; seen_nt = nt; seen_e0 = eids[0];
        });
        std::vector<float> obs_out((size_t) HID), base_out((size_t) HID); std::string cerr;
        c.compute(L, act.data(), 1, HID, tok, eid, wt, 2, obs_out.data(), &cerr);
        CHECK(fires == 1, "§9.1 selection observer fired exactly once per request");
        CHECK(seen_layer == L && seen_na == 2 && seen_nt == 1 && seen_e0 == 1,
              "§9.1 observer received the raw per-token assignments (layer, n_assign, n_tokens, expert_id[0])");
        // output with observer == output without (observer is side-effect-free on compute)
        HotExpertCache c2; c2.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        c2.compute(L, act.data(), 1, HID, tok, eid, wt, 2, base_out.data(), &cerr);
        CHECK(bit_identical(obs_out, base_out), "§9.1 observer does NOT change compute output");
    }

    // --- §9.2 promotion cost observer: fires per promotion with measured read_us/h2d_us. ---
    {
        HotExpertCache c; std::string err;
        c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        std::atomic<int> fires{0}; std::atomic<int> got_layer{-1};
        double last_read = -1, last_h2d = -1;
        c.set_promotion_cost_observer([&](int layer, int /*expert*/, double read_us, double h2d_us) {
            ++fires; got_layer = layer; last_read = read_us; last_h2d = h2d_us;
        });
        std::vector<float> out((size_t) HID); std::string cerr;
        c.compute(L, act.data(), 1, HID, tok, eid, wt, 2, out.data(), &cerr);   // misses -> enqueue
        c.drain_for_test();
        CHECK(fires.load() >= 1, "§9.2 promotion cost observer fired on promotion(s)");
        CHECK(got_layer.load() == L && last_read >= 0.0 && last_h2d >= 0.0,
              "§9.2 observer received measured read_us + h2d_us (>=0)");
    }

    // --- §9.5 admission predicate: a FALSE predicate suppresses promotion (no residents admitted)
    //     WITHOUT changing compute output. The single most important 2-29 seam. ---
    {
        HotExpertCache c; std::string err;
        c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        int consulted = 0;
        c.set_admit_predicate([&](const HotExpertCache::AdmitCtx & ctx) {
            ++consulted; CHECK(ctx.layer == L && ctx.capacity > 0, "§9.5 AdmitCtx carries {layer, capacity}");
            return false;   // never admit
        });
        std::vector<float> supp_out((size_t) HID); std::string cerr;
        c.compute(L, act.data(), 1, HID, tok, eid, wt, 2, supp_out.data(), &cerr);
        c.drain_for_test();
        CHECK(consulted >= 1, "§9.5 admission predicate was consulted before admit");
        CHECK(c.layer_resident_experts(L).empty(),
              "§9.5 a false predicate SUPPRESSES promotion (no experts become slab-resident)");
        // output identical to the default (always-admit) cache computed the same way (CPU miss path)
        HotExpertCache c2; c2.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        std::vector<float> def_out((size_t) HID); c2.compute(L, act.data(), 1, HID, tok, eid, wt, 2, def_out.data(), &cerr);
        CHECK(bit_identical(supp_out, def_out), "§9.5 suppressing promotion does NOT change compute output");
    }

    // --- §9.3 (gap-fix-1 G1): the REAL NVMe<->RAM boundary — DYNAMIC membership, plain LRU,
    //     admit-on-cold-serve, evict-coldest-non-anchor, anchors exempt. This is the seam test the
    //     review flagged: it now exercises the RAM tier itself, not the VRAM LruLayer. ---
    {
        const int64_t EXPB = 3 * (int64_t) HID * NFF * (int64_t) sizeof(float);   // 288 bytes/expert
        HotExpertCache c; std::string err;
        // budget = 3 experts => anchor {0} (floor, in cpu_experts_) + non-anchor RAM budget = 2.
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, 3 * EXPB, false);
        CHECK(ok && c.partial_mode(), "§9.3 partial init (budget=3 experts: anchor + 2 RAM slots)");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        CHECK(c.layer_anchor_experts(L) == std::vector<int>{0}, "§9.3 anchor floor = expert 0 (never in the LRU)");
        CHECK(!c.ram_tier_resident(L, 0), "§9.3 the anchor is NOT a RAM-tier LRU member");
        // Prewarm filled the non-anchor slots hottest-first: MRU..LRU == [(L,1),(L,2)].
        std::vector<std::pair<int,int>> o0 = c.ram_tier_order();
        CHECK(o0.size() == 2 && o0[0] == std::make_pair(L,1) && o0[1] == std::make_pair(L,2),
              "§9.3 prewarmed RAM tier MRU..LRU == [1,2] (hottest-first)");
        c.set_queue_bound_for_test(0);   // freeze VRAM promotion so serves stay on the RAM boundary
        auto serve = [&](int e) {
            std::vector<float> a = make_act(HID, 1, 100u + e), o((size_t) HID);
            uint32_t tk[1] = {0}, ei[1] = {(uint32_t) e}; float w[1] = {1.0f}; std::string ce;
            return c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);
        };
        // ADMIT-ON-COLD-SERVE: serving cold expert 3 admits it MRU and LRU-evicts the coldest
        // non-anchor (2) — the human's "NVMe->processor = plain LRU" ruling, live.
        CHECK(serve(3), "§9.3 cold serve (expert 3) computes");
        std::vector<std::pair<int,int>> o1 = c.ram_tier_order();
        CHECK(o1.size() == 2 && o1[0] == std::make_pair(L,3) && o1[1] == std::make_pair(L,1),
              "§9.3 cold serve ADMITTED 3 at MRU and EVICTED the coldest non-anchor (2)");
        CHECK(!c.ram_tier_resident(L, 2) && c.ram_tier_resident(L, 3),
              "§9.3 membership is DYNAMIC (2 out, 3 in)");
        // RECENCY: serving resident 1 touches it to MRU (a RAM-tier HIT, no admission).
        CHECK(serve(1), "§9.3 RAM-tier hit (expert 1) computes");
        std::vector<std::pair<int,int>> o2 = c.ram_tier_order();
        CHECK(o2.size() == 2 && o2[0] == std::make_pair(L,1) && o2[1] == std::make_pair(L,3),
              "§9.3 a RAM-tier hit TOUCHES MRU (recency alone decides)");
        // The evicted expert REJOINS the cold set and re-admits on the next serve.
        std::vector<int> cold_now = c.layer_cold_experts(L);
        CHECK(std::find(cold_now.begin(), cold_now.end(), 2) != cold_now.end(),
              "§9.3 the evicted expert rejoined the DYNAMIC cold set");
        CHECK(serve(2), "§9.3 re-serve of the evicted expert computes (re-admit)");
        CHECK(c.ram_tier_resident(L, 2), "§9.3 the evicted expert re-admitted on serve");
        // BUDGET: the byte budget is enforced over non-anchors at all times.
        CHECK(c.ram_tier_used_bytes() <= c.ram_tier_budget_bytes(),
              "§9.3 RAM-tier used bytes <= the non-anchor budget (G2 enforced)");
        // The anchor NEVER entered the LRU across all of the above.
        CHECK(!c.ram_tier_resident(L, 0), "§9.3 the anchor never entered the LRU (exempt floor)");
    }

    // --- §9.4 session-end hook is a callable no-op (2-29 serializes its heatmap here). ---
    {
        HotExpertCache c; std::string err;
        c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        c.on_session_end();   // must not crash / must be callable
        CHECK(true, "§9.4 on_session_end() is a callable no-op seam");
    }
}

// ============ todo-2-29: the placement-policy LAW (R-PLACEMENT-INVARIANT / PO-2) ============
// PO-2: LruLayer::admit(expert, -1) is byte-identical to the pre-2-29 admit (pure LRU); the
// preferred-victim hint only redirects the victim when the slab is FULL. R-PLACEMENT-INVARIANT: the
// live policy (FF_KCACHE_HEATMAP active, threshold engaged) never changes compute() output — a
// declined admission is a clean skip (envelope-equal per PO-5 under partial mixed-tier residency).
static void sub_policy(const std::string & base) {
    // --- PO-2: the config-1-null-safe victim hint. ---
    {
        auto fill = [](LruLayer & lc) { make_ready(lc, 0); make_ready(lc, 1); };  // lru = [1,0] (0 = LRU)
        LruLayer a(3, 2, 288, 100000); fill(a);
        LruLayer b(3, 2, 288, 100000); fill(b);
        // default (== admit(expert,-1)) evicts the LRU victim (0). Both paths are the SAME function.
        if (a.try_enqueue(2) == LruLayer::Enq::Queued) { auto ad = a.admit(2);      if (ad.kind==LruLayer::Admit::Reserved) a.publish(ad.slot, ad.generation, 2, true); }
        if (b.try_enqueue(2) == LruLayer::Enq::Queued) { auto ad = b.admit(2, -1);  if (ad.kind==LruLayer::Admit::Reserved) b.publish(ad.slot, ad.generation, 2, true); }
        CHECK(a.resident_experts() == b.resident_experts() && a.resident_experts() == (std::vector<int>{1,2}),
              "PO-2: admit(e) and admit(e,-1) are byte-identical (pure LRU evicts 0) -> {1,2}");
        // the preferred victim redirects the eviction to the HINTED resident (1), not the LRU victim (0).
        LruLayer c(3, 2, 288, 100000); fill(c);
        if (c.try_enqueue(2) == LruLayer::Enq::Queued) { auto ad = c.admit(2, /*preferred_victim*/1); if (ad.kind==LruLayer::Admit::Reserved) c.publish(ad.slot, ad.generation, 2, true); }
        CHECK(c.resident_experts() == (std::vector<int>{0,2}),
              "PO-2: a preferred victim (1) is evicted instead of the LRU victim (0) -> {0,2} (coldest-by-heatmap)");
        // a preferred victim that is NOT resident falls back to the LRU victim (correctness unaffected).
        LruLayer d(3, 2, 288, 100000); fill(d);
        if (d.try_enqueue(2) == LruLayer::Enq::Queued) { auto ad = d.admit(2, /*preferred*/99); if (ad.kind==LruLayer::Admit::Reserved) d.publish(ad.slot, ad.generation, 2, true); }
        CHECK(d.resident_experts() == (std::vector<int>{1,2}),
              "PO-2: an absent preferred victim falls back to the LRU victim -> {1,2}");
    }

    // --- R-PLACEMENT-INVARIANT: the live policy never changes compute() output. ---
    // R2 (gap-fix-2) STRENGTHENED: two partial-residency caches over the SAME synthetic shards + the
    // SAME decode trace, with the VRAM slab DELIBERATELY too small to hold every owned expert
    // (capacity 2 < the 5 non-anchor owned experts the trace cycles). Arm A: no policy (2-28 default,
    // always-admit) — pure LRU churns VRAM freely. Arm B: FF_KCACHE_HEATMAP active + threshold
    // engaged (FF_KCACHE_PROFILE_TOKENS=0) — the cost-aware predicate DECLINES cold admissions, so
    // the two arms reach GENUINELY DIFFERENT VRAM residency sets and B WITNESSES declined admissions.
    // The invariant that still must hold: same COMPUTE output. Because this hermetic tier runs on
    // "CPU" (the VRAM slab is host memory), a HIT and a MISS execute the identical f32 math, so
    // same-tier compositions are BIT-EXACT (== 0.0f, not merely <1e-3) — placement moves WHERE the
    // expert is served from, never WHAT is computed. Different residency + declined admissions +
    // bit-exact output is the honest triangle the earlier all-fit / <1e-3 test never proved.
    const int L = 9, NEXP = 6;
    std::string dir = write_set(base, "policy", L, NEXP);
    const int64_t EXPB = 3 * (int64_t) HID * NFF * (int64_t) sizeof(float);   // 288 bytes/expert
    const int64_t VRAM_CAP = 2 * EXPB;   // capacity 2 < 5 owned non-anchors => residency MUST diverge
    auto run_trace = [&](bool with_policy, std::vector<std::vector<float>> & outs,
                         std::vector<int> * vram_resident, LayerStats * layer_st) -> bool {
        std::string tmpdir = base + "/policy/hm"; ensure_dir(tmpdir);
        if (with_policy) { setenv("FF_KCACHE_HEATMAP", tmpdir.c_str(), 1); setenv("FF_KCACHE_PROFILE_TOKENS", "0", 1); }
        else { unsetenv("FF_KCACHE_HEATMAP"); unsetenv("FF_KCACHE_PROFILE_TOKENS"); }
        HotExpertCache c; std::string err;
        // partial (config 2): anchor {0} + RAM non-anchors; the VRAM slab holds only 2 experts, so
        // the trace's 5 distinct non-anchors CANNOT all be resident — the policy's decline vs the
        // always-admit LRU produce DIFFERENT VRAM residency (R2).
        if (!c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, VRAM_CAP, {}, &err, 3 * EXPB, false)) {
            std::fprintf(stderr, "  init err: %s\n", err.c_str()); return false;
        }
        // a decode trace with locality: expert 3 hot, the second expert cycles the OTHERS (distinct
        // within a token — the per-token distinctness guard rejects a repeated plane id). k=2.
        const int T = 40;
        const int second[4] = {1, 2, 4, 5};   // never 3 (and never the 0 anchor, kept simple)
        for (int t = 0; t < T; ++t) {
            std::vector<float> act = make_act(HID, 1, 200u + t);
            uint32_t tk[2] = {0, 0};
            uint32_t ei[2] = { (uint32_t) 3, (uint32_t) second[t % 4] };
            float w[2] = {0.6f, 0.4f};
            std::vector<float> o((size_t) HID); std::string ce;
            if (!c.compute(L, act.data(), 1, HID, tk, ei, w, 2, o.data(), &ce)) { std::fprintf(stderr, "  compute err: %s\n", ce.c_str()); return false; }
            outs.push_back(o);
            c.drain_for_test();   // let async promotions settle so the policy's verdicts take effect
        }
        if (vram_resident) *vram_resident = c.layer_resident_experts(L);   // the VRAM Ready set (before teardown)
        if (layer_st)      *layer_st = c.layer_stats(L);
        c.on_session_end();       // exercise the save path (§9.4) with the policy installed
        if (with_policy) { unsetenv("FF_KCACHE_HEATMAP"); unsetenv("FF_KCACHE_PROFILE_TOKENS"); }
        return true;
    };
    std::vector<std::vector<float>> outN, outP;
    std::vector<int> vramN, vramP; LayerStats stN{}, stP{};
    bool okN = run_trace(false, outN, &vramN, &stN);
    bool okP = run_trace(true, outP, &vramP, &stP);
    CHECK(okN && okP && outN.size() == outP.size(), "R-PLACEMENT-INVARIANT: both partial caches ran the trace");
    // R2 witness #1: the two arms reached DIFFERENT VRAM residency sets (the policy declined
    // admissions the always-admit LRU accepted). A capacity-2 slab over 5 cycled experts cannot be
    // identical unless the policy is inert — which is exactly what the earlier all-fit test failed to
    // catch.
    CHECK(vramN != vramP,
          "R-PLACEMENT-INVARIANT (R2): the policy arm reaches a DIFFERENT VRAM residency set than the "
          "always-admit LRU arm (cost-aware declines diverge placement)");
    std::fprintf(stdout, "  [R2 residency: always-admit={");
    for (size_t i = 0; i < vramN.size(); ++i) std::fprintf(stdout, "%s%d", i ? "," : "", vramN[i]);
    std::fprintf(stdout, "}  policy={");
    for (size_t i = 0; i < vramP.size(); ++i) std::fprintf(stdout, "%s%d", i ? "," : "", vramP[i]);
    std::fprintf(stdout, "}]\n");
    // R2 witness #2: the policy arm DECLINED admissions. In this drained (no queue-bound pressure)
    // run the only source of promo_dropped is the predicate's cancel_pending — so promo_dropped>0 in
    // the policy arm and ==0 in the always-admit arm is a clean decline witness.
    CHECK(stN.promo_dropped == 0,
          "R-PLACEMENT-INVARIANT (R2): the always-admit arm declined NOTHING (no predicate, no queue pressure)");
    CHECK(stP.promo_dropped > 0,
          "R-PLACEMENT-INVARIANT (R2): the policy arm WITNESSED declined admissions (cost-aware predicate skips)");
    std::fprintf(stdout, "  [R2 declines: always-admit promo_dropped=%lld  policy promo_dropped=%lld]\n",
                 (long long) stN.promo_dropped, (long long) stP.promo_dropped);
    // R2 witness #3: despite the divergent residency + declines, every token's output is BIT-EXACT
    // between the arms (host-memory tiers => a HIT and a MISS run identical f32 math). == 0.0f, not
    // the old <1e-3 envelope. This is the true same-tier-composition identity the residue demanded.
    float worst = 0.0f;
    for (size_t t = 0; t < outN.size() && t < outP.size(); ++t) worst = std::max(worst, maxabs(outN[t], outP[t]));
    CHECK(worst == 0.0f,
          "R-PLACEMENT-INVARIANT (R2): the live policy leaves compute() output BIT-EXACT (== 0.0f) vs "
          "always-admit — placement changes WHERE, never WHAT, even with divergent residency");
    std::fprintf(stdout, "  [placement-invariant worst per-token maxabs = %.3e (bit-exact)]\n", worst);
    // the heatmap file was written at session end (the save path, §9.4).
    std::string hmdir = base + "/policy/hm";
    bool any_hm = false;
    for (const auto & e : std::filesystem::directory_iterator(hmdir)) { if (e.path().filename().string().rfind(".ff_heatmap.", 0) == 0) any_hm = true; }
    CHECK(any_hm, "§9.4: the policy serialized a heatmap file at on_session_end (default-named .ff_heatmap.*.json)");

    // --- G4 (review-1): CONFIG-1 + HEATMAP INERTNESS. A heatmap FILE present while the cache runs
    // FULL-resident (config 1, ram_budget=0 => NOT partial_mode) must be completely INERT: no policy
    // is constructed (partial_mode_ is the gate) and compute() output is BIT-IDENTICAL to config-1
    // with no heatmap. This is the leak both review lanes half-saw — the policy OBJECT proof did not
    // cover the PREWARM path (Python derived heatmap->prewarm before partial-mode was known). The
    // Python gate closes it upstream; here we prove the C++ side is inert even IF a heatmap is set. ---
    {
        const int L1 = 7, N1 = 6;
        std::string d1 = write_set(base, "cfg1hm", L1, N1);
        auto run_cfg1 = [&](bool with_heatmap, std::vector<std::vector<float>> & outs) -> bool {
            std::string tdir = base + "/cfg1hm/hm"; ensure_dir(tdir);
            if (with_heatmap) setenv("FF_KCACHE_HEATMAP", tdir.c_str(), 1); else unsetenv("FF_KCACHE_HEATMAP");
            HotExpertCache c; std::string err;
            // ram_budget = 0 => config 1 (full-resident). A big VRAM layer budget so promotion runs.
            if (!c.init(d1, "f32", pairs_layer(L1, N1), "CPU", 1, 100000, {}, &err, /*ram_budget*/0, false)) {
                std::fprintf(stderr, "  cfg1 init err: %s\n", err.c_str()); unsetenv("FF_KCACHE_HEATMAP"); return false;
            }
            CHECK(!c.partial_mode(), "G4: config-1+heatmap — ram_budget=0 is NOT partial_mode (the policy gate is closed)");
            const int T = 24; const int second[4] = {1, 2, 4, 5};
            for (int t = 0; t < T; ++t) {
                std::vector<float> act = make_act(HID, 1, 500u + t);
                uint32_t tk[2] = {0, 0}; uint32_t ei[2] = { (uint32_t) 3, (uint32_t) second[t % 4] }; float w[2] = {0.6f, 0.4f};
                std::vector<float> o((size_t) HID); std::string ce;
                if (!c.compute(L1, act.data(), 1, HID, tk, ei, w, 2, o.data(), &ce)) { std::fprintf(stderr, "  cfg1 compute err: %s\n", ce.c_str()); unsetenv("FF_KCACHE_HEATMAP"); return false; }
                outs.push_back(o); c.drain_for_test();
            }
            c.on_session_end();
            unsetenv("FF_KCACHE_HEATMAP");
            return true;
        };
        std::vector<std::vector<float>> o_noh, o_hm;
        bool r1 = run_cfg1(false, o_noh);
        bool r2 = run_cfg1(true, o_hm);
        CHECK(r1 && r2 && o_noh.size() == o_hm.size(), "G4: config-1+heatmap — both config-1 runs completed");
        float worst_c1 = 0.0f;
        for (size_t t = 0; t < o_noh.size() && t < o_hm.size(); ++t) worst_c1 = std::max(worst_c1, maxabs(o_noh[t], o_hm[t]));
        CHECK(worst_c1 == 0.0f,
              "G4: config-1 with a heatmap FILE set is BIT-IDENTICAL to config-1 without it — the heatmap is INERT in full residency (the config-1 prewarm leak closed)");
        std::fprintf(stdout, "  [config-1+heatmap inertness worst maxabs = %.3e]\n", worst_c1);
        // and NO heatmap file was written in config 1 (the policy that saves was never constructed).
        std::string c1dir = base + "/cfg1hm/hm"; bool wrote = false;
        if (std::filesystem::exists(c1dir))
            for (const auto & e : std::filesystem::directory_iterator(c1dir)) if (e.path().filename().string().rfind(".ff_heatmap.", 0) == 0) wrote = true;
        CHECK(!wrote, "G4: config-1 wrote NO heatmap file (the saving policy is never constructed without partial_mode_)");
    }
}

// ============ todo-2-28 §8: the before/after promotion host-read measurement ============
// Baseline = the pre-2-28 path (3x fopen + gguf_init_from_file + fread). After = the 2-28 path
// (ONE gguf parse + ONE batched tier_io read). Emits a JSON line (n>=12 reps, mean+stdev, warm +
// best-effort cold). On this WSL2 box io_uring is EPERM so the reader is pread — reported honestly
// (the coalescing + single-parse win stands even without uring overlap; the release claim's true
// hardware number needs the staged gate21 shards, absent on this box). D-204 (honest wording): report, never inflate.
static void write_big_shard(const std::string & path, int hid, int nff, uint32_t seed) {
    ggml_init_params ip; ip.mem_size = (size_t) 3 * hid * nff * sizeof(float) + (size_t) 1024 * 1024;
    ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, nff);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, nff);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nff, hid);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    std::mt19937 rng(seed); std::normal_distribution<float> nd(0.0f, 0.6f);
    for (ggml_tensor * t : { gate, up, down }) { float * d = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng); }
    gguf_context * gg = gguf_init_empty();
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    gguf_write_to_file(gg, path.c_str(), false);
    gguf_free(gg); ggml_free(ctx);
}
static double mean_of(const std::vector<double> & v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
static double stdev_of(const std::vector<double> & v) {
    if (v.size() < 2) return 0; double m = mean_of(v), s = 0; for (double x : v) s += (x - m) * (x - m); return std::sqrt(s / (v.size() - 1));
}
static void sub_measure(const std::string & base) {
    namespace tier = ff::tier;
    std::string dir = base + "/measure"; ensure_dir(dir);
    const int HIDM = 256, NFFM = 700;   // ~0.7 MB/component, ~2.1 MB/shard (near real q4 expert scale)
    std::string path = dir + "/model-layer-0-expert-0.f32.gguf_ff";
    write_big_shard(path, HIDM, NFFM, 4242u);
    const char * names[3] = { "ffn_gate", "ffn_up", "ffn_down" };

    auto old_read = [&]() -> bool {   // the pre-2-28 path: 3x (fopen + gguf parse + fread)
        for (int w = 0; w < 3; ++w) {
            ggml_context * meta = nullptr; gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
            gguf_context * gg = gguf_init_from_file(path.c_str(), ip);
            if (!gg) return false;
            int64_t idx = gguf_find_tensor(gg, names[w]);
            ggml_tensor * t = ggml_get_tensor(meta, names[w]);
            size_t nbytes = ggml_nbytes(t);
            size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx);
            std::vector<uint8_t> buf(nbytes);
            FILE * f = std::fopen(path.c_str(), "rb");
            std::fseek(f, (long) off, SEEK_SET); size_t r = std::fread(buf.data(), 1, nbytes, f); (void) r; std::fclose(f);
            gguf_free(gg); if (meta) ggml_free(meta);
        }
        return true;
    };
    tier::TierIo io{};
    auto new_read = [&]() -> bool {   // the 2-28 path: 1 gguf parse + 1 batched tier_io read
        ggml_context * meta = nullptr; gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
        gguf_context * gg = gguf_init_from_file(path.c_str(), ip);
        if (!gg) return false;
        tier::ReadRequest reqs[3]; std::vector<std::vector<uint8_t>> bufs(3);
        for (int w = 0; w < 3; ++w) {
            int64_t idx = gguf_find_tensor(gg, names[w]);
            ggml_tensor * t = ggml_get_tensor(meta, names[w]);
            size_t nbytes = ggml_nbytes(t);
            size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx);
            bufs[w].resize(nbytes); reqs[w].offset = (int64_t) off; reqs[w].len = nbytes; reqs[w].dst = bufs[w].data(); reqs[w].tag = w;
        }
        std::string err; bool ok = io.read_batch(path, reqs, 3, &err);
        gguf_free(gg); if (meta) ggml_free(meta);
        return ok;
    };
    auto time_one = [](const std::function<bool()> & fn) -> double {
        auto t0 = std::chrono::steady_clock::now(); bool ok = fn(); auto t1 = std::chrono::steady_clock::now();
        return ok ? std::chrono::duration<double, std::micro>(t1 - t0).count() : -1.0;
    };
    auto drop_cache = [&]() {   // best-effort cold: evict the shard from the page cache
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
    };

    const int REPS = 16, WARMUP = 2;
    std::vector<double> old_warm, new_warm, old_cold, new_cold;
    for (int i = 0; i < WARMUP; ++i) { old_read(); new_read(); }   // warm the cache + tier_io
    for (int i = 0; i < REPS; ++i) { double d = time_one(old_read); if (d >= 0) old_warm.push_back(d); }
    for (int i = 0; i < REPS; ++i) { double d = time_one(new_read); if (d >= 0) new_warm.push_back(d); }
    for (int i = 0; i < REPS; ++i) { drop_cache(); double d = time_one(old_read); if (d >= 0) old_cold.push_back(d); }
    for (int i = 0; i < REPS; ++i) { drop_cache(); double d = time_one(new_read); if (d >= 0) new_cold.push_back(d); }

    double ow = mean_of(old_warm), nw = mean_of(new_warm), oc = mean_of(old_cold), nc = mean_of(new_cold);
    std::fprintf(stdout,
        "{\"todo\":\"2-28\",\"measure\":\"promotion_host_read_us\",\"io_engine\":\"%s\","
        "\"shard_bytes\":%lld,\"reps\":%d,"
        "\"warm\":{\"old_mean\":%.2f,\"old_stdev\":%.2f,\"new_mean\":%.2f,\"new_stdev\":%.2f,\"speedup\":%.3f},"
        "\"cold\":{\"old_mean\":%.2f,\"old_stdev\":%.2f,\"new_mean\":%.2f,\"new_stdev\":%.2f,\"speedup\":%.3f}}\n",
        io.engine_name(), (long long) (3LL * HIDM * NFFM * (int) sizeof(float)), REPS,
        ow, stdev_of(old_warm), nw, stdev_of(new_warm), nw > 0 ? ow / nw : 0.0,
        oc, stdev_of(old_cold), nc, stdev_of(new_cold), nc > 0 ? oc / nc : 0.0);
    CHECK(!old_warm.empty() && !new_warm.empty(), "§8 measurement produced samples for both paths");
    CHECK(true, "§8 before/after measurement emitted (NULL result is valid + reported honestly — D-204 (honest wording))");
}

// ======================= todo-2-27: the promotion-SOURCE reds (the RAM arm) =======================
// R-RAM-BYTES     — the RAM-arm byte-identity oracle: a promotion via the resident-memcpy arm lands
//                   the EXACT bytes a forced-NVMe (file-read) promotion lands, per component, and both
//                   equal the shard file bytes. Config 1 (cpu_experts_) + config 2 (an anchor + a
//                   ram_cache_ member). Witnessed via promo_source_stats() (ram>0, nvme==0).
// R-SELECTOR-POLICY — the selector verdict witnessed via the stats counters: config-1 promotions all
//                   RAM; FF_KCACHE_PROMO_SOURCE=nvme forces all-NVMe; config-2 cold->NVMe, resident->RAM;
//                   FF_KCACHE_PROMO_SOURCE=bogus is structural-fatal naming the knob + legal values.
// R-OFFLOCK-RAM   — the memcpy arm's off-lock discipline: gpu_mu_ acquirable during the between-plane
//                   ram_read_probe_ (positive); force_lock_across_read makes it fail (PN-6 negative).
// R-RAM-PIN       — the eviction race: a serve that would evict the source ram_cache_ entry mid-copy
//                   finds it PINNED (byte-correct promotion, pins drain, TierCharge bound holds); and
//                   the fallback limb (entry evicted BEFORE the read => ram_fallback++, bytes file-identical).
// Hermetic, device="CPU". A promotion is driven by a routed MISS + drain_for_test (the real mover path).

// Drive a real mover promotion of (L,E) into the VRAM slab: one k=1 request routing E, then drain.
static void drive_promotion(HotExpertCache & c, int L, int E, uint32_t seed) {
    std::vector<float> act = make_act(HID, 1, seed);
    std::vector<float> out((size_t) HID, 0.0f);
    uint32_t tok[1] = {0}, eid[1] = {(uint32_t) E}; float wt[1] = {1.0f};
    std::string cerr;
    c.compute(L, act.data(), 1, HID, tok, eid, wt, 1, out.data(), &cerr);
    c.drain_for_test();
}

static void sub_promosrc(const std::string & base) {
    const int L = 7, NEXP = 6;
    std::string dir = write_set(base, "promosrc", L, NEXP);
    const int64_t EXP_BYTES = 3 * (int64_t) HID * NFF * (int64_t) sizeof(float);
    const int64_t RAM3 = 3 * EXP_BYTES;   // config 2: anchor {0} + ram_cache_ {1,2}; cold {3,4,5}

    // ---- R-RAM-BYTES (a) config 1: promote via the RAM arm; slab plane == forced-NVMe slab plane
    //      == shard file bytes, all three components, all three ways. ----
    {
        // AUTO (RAM arm) promotion of a genuinely-non-prewarmed expert (2). In config 1 EVERY owned
        // expert is resident in cpu_experts_, so the selector returns Ram.
        HotExpertCache cram; std::string err;
        bool ok = cram.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        CHECK(ok, "R-RAM-BYTES(cfg1) auto init");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); return; }
        drive_promotion(cram, L, 2, 5u);
        auto ps = cram.promo_source_stats();
        CHECK(ps.ram >= 1 && ps.nvme == 0 && ps.ram_fallback == 0,
              "R-RAM-BYTES(cfg1) promotion served from the RAM arm (ram>=1, nvme==0, no fallback)");
        int slot_r = cram.debug_slot_of_for_test(L, 2);
        CHECK(slot_r >= 0, "R-RAM-BYTES(cfg1) expert 2 is slab-resident after the RAM promotion");

        // FORCED NVMe promotion of the same expert in a FRESH cache.
        setenv("FF_KCACHE_PROMO_SOURCE", "nvme", 1);
        HotExpertCache cnv; std::string err2;
        bool ok2 = cnv.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err2);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        CHECK(ok2, "R-RAM-BYTES(cfg1) forced-nvme init");
        drive_promotion(cnv, L, 2, 5u);
        auto ps2 = cnv.promo_source_stats();
        CHECK(ps2.nvme >= 1 && ps2.ram == 0, "R-RAM-BYTES(cfg1) forced arm served from NVMe (nvme>=1, ram==0)");
        int slot_n = cnv.debug_slot_of_for_test(L, 2);

        for (int w = 0; w < 3; ++w) {
            std::vector<uint8_t> ram_bytes, nvme_bytes; std::string d1, d2;
            bool r1 = slot_r >= 0 && cram.debug_read_slab_plane_for_test(L, slot_r, w, &ram_bytes, &d1);
            bool r2 = slot_n >= 0 && cnv.debug_read_slab_plane_for_test(L, slot_n, w, &nvme_bytes, &d2);
            std::vector<uint8_t> file_bytes = file_component_bytes(dir, L, 2, w);
            CHECK(r1 && r2, "R-RAM-BYTES(cfg1) both slab readbacks ok");
            CHECK(r1 && !file_bytes.empty() && ram_bytes == file_bytes,
                  "R-RAM-BYTES(cfg1) RAM-arm slab plane == shard file bytes (bit-identical)");
            CHECK(r1 && r2 && ram_bytes == nvme_bytes,
                  "R-RAM-BYTES(cfg1) RAM-arm slab plane == NVMe-arm slab plane (transport-invariant)");
        }
    }

    // ---- R-RAM-BYTES (b) config 2: an ANCHOR (expert 0, in cpu_experts_) and a ram_cache_ MEMBER
    //      (expert 1, prewarmed hot non-anchor) each promote via the RAM arm, byte-identical to NVMe. ----
    for (int E : {0, 1}) {
        const char * kind = (E == 0) ? "anchor" : "ram_cache_ member";
        HotExpertCache cram; std::string err;
        bool ok = cram.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, RAM3, false);
        CHECK(ok && cram.partial_mode(), "R-RAM-BYTES(cfg2) auto init (partial)");
        if (!ok) { std::fprintf(stderr, "  init err: %s\n", err.c_str()); continue; }
        drive_promotion(cram, L, E, 6u);
        auto ps = cram.promo_source_stats();
        CHECK(ps.ram >= 1 && ps.nvme == 0,
              (std::string("R-RAM-BYTES(cfg2 ") + kind + ") promotion via the RAM arm (ram>=1, nvme==0)").c_str());
        int slot_r = cram.debug_slot_of_for_test(L, E);

        setenv("FF_KCACHE_PROMO_SOURCE", "nvme", 1);
        HotExpertCache cnv; std::string err2;
        bool ok2 = cnv.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err2, RAM3, false);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        drive_promotion(cnv, L, E, 6u);
        auto ps2 = cnv.promo_source_stats();
        CHECK(ok2 && ps2.nvme >= 1 && ps2.ram == 0,
              (std::string("R-RAM-BYTES(cfg2 ") + kind + ") forced arm served from NVMe").c_str());
        int slot_n = cnv.debug_slot_of_for_test(L, E);

        for (int w = 0; w < 3; ++w) {
            std::vector<uint8_t> ram_bytes, nvme_bytes; std::string d1, d2;
            bool r1 = slot_r >= 0 && cram.debug_read_slab_plane_for_test(L, slot_r, w, &ram_bytes, &d1);
            bool r2 = slot_n >= 0 && cnv.debug_read_slab_plane_for_test(L, slot_n, w, &nvme_bytes, &d2);
            std::vector<uint8_t> file_bytes = file_component_bytes(dir, L, E, w);
            CHECK(r1 && r2 && !file_bytes.empty() && ram_bytes == file_bytes && ram_bytes == nvme_bytes,
                  (std::string("R-RAM-BYTES(cfg2 ") + kind + ") RAM slab == file == NVMe slab (bit-identical)").c_str());
        }
    }

    // ---- R-SELECTOR-POLICY ----
    // (a) config 1: after N promotions, ram == promo count, nvme == 0.
    {
        HotExpertCache c; std::string err;
        CHECK(c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err), "R-SELECTOR(a) cfg1 init");
        for (int E : {1, 2, 3}) drive_promotion(c, L, E, 100u + (uint32_t) E);
        auto ps = c.promo_source_stats();
        CHECK(ps.ram == 3 && ps.nvme == 0 && ps.ram_fallback == 0,
              "R-SELECTOR(a) cfg1 every promotion RAM (ram==3, nvme==0)");
    }
    // (b) FF_KCACHE_PROMO_SOURCE=nvme: all nvme, mode witnessed in stats_json.
    {
        setenv("FF_KCACHE_PROMO_SOURCE", "nvme", 1);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        CHECK(ok, "R-SELECTOR(b) forced-nvme init");
        for (int E : {1, 2}) drive_promotion(c, L, E, 200u + (uint32_t) E);
        auto ps = c.promo_source_stats();
        CHECK(ps.ram == 0 && ps.nvme == 2, "R-SELECTOR(b) forced-nvme: ram==0, nvme==2");
        std::string sj = c.stats_json();
        CHECK(sj.find("\"promotion_source\":{\"mode\":\"nvme\"") != std::string::npos,
              "R-SELECTOR(b) stats_json witnesses mode=nvme");
    }
    // (c) config 2: a genuinely-cold (never-RAM-resident) expert promotes via NVMe; a resident one
    //     via RAM. Use a ZERO-non-anchor-slot budget (RAM == anchor floor) so a cold serve stays
    //     TRANSIENT — the expert is never admitted to ram_cache_, so its VRAM promotion is a true
    //     NVMe read (a budgeted cold serve WOULD admit it to ram_cache_ and then legitimately promote
    //     from RAM — that is the fix working, but it is not the cold-arm this cell means to witness).
    {
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, EXP_BYTES, false);
        CHECK(ok && c.partial_mode() && c.ram_tier_budget_bytes() == 0, "R-SELECTOR(c) cfg2 zero-slot init");
        drive_promotion(c, L, 5, 301u);   // cold {3,4,5}, transient serve (no ram_cache_ admit) -> NVMe promotion
        auto ps1 = c.promo_source_stats();
        CHECK(ps1.nvme >= 1 && ps1.ram == 0, "R-SELECTOR(c) a genuinely-cold expert promotes via NVMe");
        drive_promotion(c, L, 0, 302u);   // anchor 0 (cpu_experts_-resident) -> RAM
        auto ps2 = c.promo_source_stats();
        CHECK(ps2.ram >= 1, "R-SELECTOR(c) a RESIDENT (anchor) expert promotes via RAM");
    }
    // (d) FF_KCACHE_PROMO_SOURCE=bogus => structural-fatal naming the knob + legal values.
    {
        setenv("FF_KCACHE_PROMO_SOURCE", "banana", 1);
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err);
        unsetenv("FF_KCACHE_PROMO_SOURCE");
        CHECK(!ok, "R-SELECTOR(d) bogus FF_KCACHE_PROMO_SOURCE is structural-fatal");
        CHECK(!ok && err.find("FF_KCACHE_PROMO_SOURCE") != std::string::npos
                  && err.find("auto") != std::string::npos && err.find("nvme") != std::string::npos,
              "R-SELECTOR(d) the fatal names the knob + the legal values (auto/nvme)");
    }

    // ---- R-OFFLOCK-RAM: the memcpy arm's off-lock discipline (the between-plane probe). ----
    // Positive: during the RAM-arm read, a SEPARATE thread can acquire gpu_mu_.
    {
        HotExpertCache c; std::string err;
        CHECK(c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err), "R-OFFLOCK-RAM init");
        std::atomic<int> tries{0}, acquired{0};
        c.set_ram_read_probe_for_test([&] {
            std::thread th([&] { ++tries; if (c.gpu_try_lock_for_test()) { ++acquired; c.gpu_unlock_for_test(); } });
            th.join();
        });
        drive_promotion(c, L, 2, 400u);   // config 1 => RAM arm => probe fires between planes
        CHECK(tries.load() > 0, "R-OFFLOCK-RAM between-plane probe fired (a RAM promotion ran)");
        CHECK(acquired.load() > 0 && acquired.load() == tries.load(),
              "R-OFFLOCK-RAM gpu_mu_ ACQUIRABLE during the memcpy arm (off-lock)");
    }
    // Negative (PN-6 defeat): force_lock_across_read brackets ALL of Phase A (both arms) => the same
    // probe must NOT acquire gpu_mu_, proving the guard is real for the memcpy path too.
    {
        HotExpertCache c; std::string err;
        CHECK(c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err), "R-OFFLOCK-RAM(neg) init");
        c.set_force_lock_across_read_for_test(true);
        std::atomic<int> tries{0}, acquired{0};
        c.set_ram_read_probe_for_test([&] {
            std::thread th([&] { ++tries; if (c.gpu_try_lock_for_test()) { ++acquired; c.gpu_unlock_for_test(); } });
            th.join();
        });
        drive_promotion(c, L, 2, 401u);
        CHECK(tries.load() > 0, "R-OFFLOCK-RAM(neg) probe fired");
        CHECK(acquired.load() == 0,
              "R-OFFLOCK-RAM(neg) lock-held-across-read version FAILS the off-lock probe (guard is real)");
    }

    // ---- R-RAM-PIN: the eviction race + accounting (config 2). ----
    // Limb 1 — the pin: stall the RAM-arm read of a ram_cache_ member mid-copy and drive a serve that
    // would evict it; the pinned entry survives until unpin, the promotion is byte-correct, pins drain
    // to 0, and the resident accounting returns to the resident-only level (the TierCharge bound holds).
    {
        // Budget for anchor {0} + exactly ONE ram_cache_ slot => admitting a new non-anchor must evict.
        const int64_t RAM2 = 2 * EXP_BYTES;   // anchor {0} + one non-anchor {1}; {2,3,4,5} cold
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, RAM2, false);
        CHECK(ok && c.partial_mode(), "R-RAM-PIN init (anchor + ONE non-anchor slot)");
        if (ok) {
            // ram_cache_ starts with expert 1 (the single hot non-anchor). Promote expert 1 via the RAM
            // arm; INSIDE the between-plane probe, run a serve routing a DIFFERENT non-anchor (expert 2)
            // that must evict-then-allocate — expert 1 is the only evictable member, and it is PINNED.
            std::atomic<int> fired{0};
            int64_t resident_before = c.ram_tier_used_bytes();
            c.set_ram_read_probe_for_test([&] {
                if (fired.fetch_add(1) != 0) return;   // only the first between-plane gap
                std::vector<float> a = make_act(HID, 1, 500u), o((size_t) HID, 0.0f);
                uint32_t tk[1] = {0}, ei[1] = {2}; float w[1] = {1.0f}; std::string ce;
                c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);   // wants expert 2 -> would evict 1
            });
            int slot_r = -1;
            {
                // Promote expert 1 (a ram_cache_ member) via the RAM arm.
                drive_promotion(c, L, 1, 501u);
                slot_r = c.debug_slot_of_for_test(L, 1);
            }
            c.set_ram_read_probe_for_test(nullptr);
            c.drain_for_test();
            CHECK(fired.load() > 0, "R-RAM-PIN the eviction-driving serve ran during the RAM-arm read");
            auto ps = c.promo_source_stats();
            CHECK(ps.ram >= 1, "R-RAM-PIN expert 1 promoted via the RAM arm (the pinned source survived)");
            // Byte-correct: the slab plane == the shard file bytes for expert 1.
            bool bytes_ok = slot_r >= 0;
            for (int w = 0; w < 3 && bytes_ok; ++w) {
                std::vector<uint8_t> sb; std::string d;
                bool r = c.debug_read_slab_plane_for_test(L, slot_r, w, &sb, &d);
                std::vector<uint8_t> fb = file_component_bytes(dir, L, 1, w);
                bytes_ok = r && !fb.empty() && sb == fb;
            }
            CHECK(bytes_ok, "R-RAM-PIN the pinned RAM promotion landed the EXACT shard bytes");
            // Pins drained + the accounting bound holds (resident never exceeds the budget).
            CHECK(c.ram_tier_used_bytes() <= c.ram_tier_budget_bytes(),
                  "R-RAM-PIN resident accounting <= budget after the race");
            CHECK(c.ram_tier_peak_live_bytes() <= c.ram_tier_budget_bytes() + 2 * EXP_BYTES,
                  "R-RAM-PIN peak live bounded by budget + the two staging actors");
            // gap-fix-1 G3: the packet's EXPLICIT drain assertions, now real (not implied).
            // (1) pins→0: every PinGuard (the pinned promotion source + the eviction-serve's own
            //     pin) has retired after drain_for_test(); NO pin leaked.
            CHECK(c.debug_ram_pins_total_for_test() == 0,
                  "R-RAM-PIN pins drain to 0 after the race (no leaked pin)");
            // (2) acc_live_→resident-only: once the mover's staging TierCharge credits back, the
            //     Σ-all-in-flight acc_live_ equals acc_resident_ (ram_tier_used_bytes) — no orphaned
            //     transient/staging charge lingers past the race (the pass-6 composition bound).
            CHECK(c.debug_acc_live_for_test() == c.ram_tier_used_bytes(),
                  "R-RAM-PIN acc_live_ returns to the resident-only level after the race");
            (void) resident_before;
        }
    }
    // Limb 1b — the PN-6 DEFEAT (gap-fix-1 G3): with the PinGuard decrement DISABLED (the test-seam
    // knob), the promotion's pin is taken but NEVER released — so the pins→0 drain assertion MUST
    // fail. This makes the pin-decrement's necessity RUNNABLE-provable (a comment claiming "pins
    // drain" is worthless without a leg that breaks when the drain is defeated). We run the SAME
    // pinned-race promotion, defeat the decrement, and assert the drain check would have FAILED —
    // i.e. the pin is observably leaked (>0). A live pin here == the pass-4/5 defect this red guards.
    {
        const int64_t RAM2 = 2 * EXP_BYTES;
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, RAM2, false);
        CHECK(ok && c.partial_mode(), "R-RAM-PIN(PN-6 defeat) init");
        if (ok) {
            c.set_disable_pin_decrement_for_test(true);   // DEFEAT: PinGuard skips --pins
            drive_promotion(c, L, 1, 801u);               // promote expert 1 (a ram_cache_ member) via RAM
            c.drain_for_test();
            // With the decrement defeated, the promotion's pin leaked: the drain assertion is broken.
            CHECK(c.debug_ram_pins_total_for_test() > 0,
                  "R-RAM-PIN(PN-6 defeat) the disabled decrement LEAKS a pin (drain assertion breaks) "
                  "— proving the PinGuard decrement is load-bearing");
            c.set_disable_pin_decrement_for_test(false);  // restore (byte-inert default)
        }
    }
    // Limb 2 — the fallback: the selector-to-read TOCTOU. The selector says Ram (expert 1 IS a
    // ram_cache_ member at verdict time); the pre-read probe then EVICTS expert 1 (by serving two
    // other cold non-anchors through the single slot) BEFORE read_expert_planes_ram runs. The read
    // finds no resident source (resident=false) => the NVMe fallback fires: ram_fallback increments
    // and the bytes are still shard-file-identical (degrade to the old correct path, never wrong bytes).
    {
        const int64_t RAM2 = 2 * EXP_BYTES;   // anchor {0} + ONE non-anchor slot; ram_cache_ starts {1}
        HotExpertCache c; std::string err;
        bool ok = c.init(dir, "f32", pairs_layer(L, NEXP), "CPU", 1, 100000, {}, &err, RAM2, false);
        CHECK(ok && c.partial_mode(), "R-RAM-PIN(fallback) init");
        if (ok) {
            std::atomic<int> evicted{0};
            c.set_promo_pre_read_probe_for_test([&](int pl, int pe) {
                if (pl != L || pe != 1) return;            // only the promotion of expert 1
                if (evicted.fetch_add(1) != 0) return;     // once
                c.set_queue_bound_for_test(0);             // keep the evicting serves on the RAM boundary
                for (int E : {2, 3}) {                     // two admits through one slot => expert 1 evicted
                    std::vector<float> a = make_act(HID, 1, 610u + (uint32_t) E), o((size_t) HID, 0.0f);
                    uint32_t tk[1] = {0}, ei[1] = {(uint32_t) E}; float w[1] = {1.0f}; std::string ce;
                    c.compute(L, a.data(), 1, HID, tk, ei, w, 1, o.data(), &ce);
                }
                c.set_queue_bound_for_test(4096);
            });
            drive_promotion(c, L, 1, 700u);   // selector: Ram (member) -> probe evicts -> read: not resident -> NVMe fallback
            c.set_promo_pre_read_probe_for_test(nullptr);
            auto ps = c.promo_source_stats();
            CHECK(evicted.load() > 0, "R-RAM-PIN(fallback) the pre-read eviction probe fired");
            CHECK(ps.ram_fallback >= 1 && ps.nvme >= 1,
                  "R-RAM-PIN(fallback) the evicted-in-TOCTOU promotion fell back to NVMe (ram_fallback>=1)");
            int slot = c.debug_slot_of_for_test(L, 1);
            bool bytes_ok = slot >= 0;
            for (int w = 0; w < 3 && bytes_ok; ++w) {
                std::vector<uint8_t> sb; std::string d;
                bool r = c.debug_read_slab_plane_for_test(L, slot, w, &sb, &d);
                std::vector<uint8_t> fb = file_component_bytes(dir, L, 1, w);
                bytes_ok = r && !fb.empty() && sb == fb;
            }
            CHECK(bytes_ok, "R-RAM-PIN(fallback) the fallback NVMe promotion is byte-identical to the shard");
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <sub> <scratch-dir>\n", argv[0]); return 2; }
    std::string sub = argv[1], base = argv[2];
    ensure_dir(base);
    if      (sub == "lru")    sub_lru(base);
    else if (sub == "async")  sub_async(base);
    else if (sub == "split")  sub_split(base);
    else if (sub == "capi")   sub_capi(base);
    else if (sub == "roster") sub_roster(base);
    else if (sub == "pinned") sub_pinned(base);
    else if (sub == "pintoggle") sub_pintoggle(base);
    else if (sub == "residency") sub_residency(base);
    else if (sub == "arch")   sub_arch(base);
    else if (sub == "tierio") sub_tierio(base);   // todo-2-28 Stage 0
    else if (sub == "offlock") sub_offlock(base); // todo-2-28 Stage 1
    else if (sub == "promosrc") sub_promosrc(base); // todo-2-27 the RAM arm (R-RAM-BYTES/SELECTOR/OFFLOCK-RAM/RAM-PIN)
    else if (sub == "partial") sub_partial(base); // todo-2-28 Stage 2
    else if (sub == "ragged")  sub_ragged(base);  // SI-055 / D-336 (ragged partial-kcache prefill): partial subset lane ragged prefill
    else if (sub == "seams")   sub_seams(base);   // todo-2-28 Stage 3
    else if (sub == "policy")  sub_policy(base);  // todo-2-29 the placement-policy LAW (PO-2 / R-PLACEMENT-INVARIANT)
    else if (sub == "measure") sub_measure(base); // todo-2-28 §8
    else { std::fprintf(stderr, "unknown sub %s\n", sub.c_str()); return 2; }
    std::fprintf(stdout, "test-ff-kcache-%s: %s (%d failures)\n", sub.c_str(), g_fail==0?"PASS":"FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
