// SPDX-License-Identifier: MIT
// todo-2-20f / SI-035 — the ff::kggml REUSE-fallback ORACLE (test-plan §1, U-REUSE-*).
//
// 2-20f installs a coverage FALLBACK: instead of hand-mirroring every upstream MoE-FFN branch into
// build_moe_graph, the worker can REUSE the fork's OWN extracted builder ff_build_moe_ffn
// (cpp/ff_llama.cpp/src/llama-graph-moe.{h,cpp}), linked into libffkggml WITHOUT LLAMA_SPEEDWAGON.
// This is the FIRST deliberate fork edit (the extraction) — so the reuse path must be proven a
// FAITHFUL substitute for the tuned hand mirror. The oracle: on a shape the mirror already covers,
// build_reuse_moe_graph (ff_build_moe_ffn) output == the SEPARATE-path mirror output, BIT-FOR-BIT,
// on the SAME resident weights + routing. That both proves the reuse fallback is correct AND gives
// the head-to-head where the dev-CPU perf delta is measured (recorded, not judged — the retirement
// question is out of scope, plan §"Open question").
//
//   U-REUSE-1{silu,gelu,relu,swiglu_oai}  reuse == separate mirror, BIT-EXACT (no bias).
//   U-REUSE-2{silu,swiglu_oai}            reuse == separate mirror, BIT-EXACT, WITH per-component
//                                         expert biases (2-20a add_id positions: up, gate, down).
//   U-REUSE relu_sqr (G5)                 reuse == UNGATED mirror, BIT-EXACT (the one ungated branch
//                                         build_reuse_moe_graph handles: relu(x)², no gate, no bias).
//   U-REUSE-3 / relu_sqr negatives        a gate/up-swapped (gated) or down-perturbed (ungated)
//                                         reference != reuse — the byte-comparison discriminates.
//   U-REUSE-DISPATCH                      the fallback POLICY + FAIL-LOUD guard + witness:
//                                         mirror_covers()/select_reuse_path() (+ FF_KGGML_FORCE_REUSE),
//                                         reuse_can_compute() (refuses a layout mismatch — G1), and the
//                                         dispatch witness incl. its C-ABI JSON (G3) — never silent.
//   PERF (recorded)                       WARM compute-only mirror-vs-reuse per-token (G4), dev-CPU-
//                                         small-shape — printed only, NOT a gate; device row deferred.
//
// A forced-FAIL negative that PASSED would mean byte-comparison missed a real divergence.

#include "ff/kggml.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>   // getpid — unique temp-dir suffix for the compute_request fatal-path fixture

using ff::kggml::Activation;
using ff::kggml::LayerTensors;
using ff::kggml::build_reuse_moe_graph;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

// dev-CPU-small shape shared by the correctness oracles AND the warm perf datum (G4): bigger than
// the old HID=4 toy (human ruling asked for a non-toy shape), small enough to stay a fast ctest.
static const int HID  = 64;   // n_embd
static const int NFF  = 48;   // n_ff
static const int NEXP = 8;    // resident experts (n_present)
static const int NTOK = 2;    // tokens
static const int K    = 4;    // experts used per token

static std::vector<float> randf(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> v(n);
    for (auto & x : v) { x = nd(rng); }
    return v;
}

// Owns one ggml context + CPU buffer of resident weight/bias tensors and a LayerTensors view of them.
struct ResidentSet {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    LayerTensors lt;
    ~ResidentSet() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

// Build a resident set: gate/up [HID,NFF,NEXP], down [NFF,HID,NEXP]; optional biases gate_b/up_b
// [NFF,NEXP], down_b [HID,NEXP]. `ungated` drops the gate tensor (relu² layout — not used here).
static void make_resident(ResidentSet & r, const std::vector<float> & g, const std::vector<float> & u,
                          const std::vector<float> & d, bool with_bias,
                          const std::vector<float> & gb, const std::vector<float> & ub,
                          const std::vector<float> & db) {
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * 12;
    r.ctx = ggml_init(wp);
    ggml_tensor * gate = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    ggml_tensor * up   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    ggml_tensor * down = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, NFF, HID, NEXP);
    ggml_tensor *gbt=nullptr,*ubt=nullptr,*dbt=nullptr;
    if (with_bias) {
        gbt = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, NFF, NEXP);
        ubt = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, NFF, NEXP);
        dbt = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, HID, NEXP);
    }
    r.buf = ggml_backend_alloc_ctx_tensors_from_buft(r.ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(gate, g.data(), 0, g.size()*sizeof(float));
    ggml_backend_tensor_set(up,   u.data(), 0, u.size()*sizeof(float));
    ggml_backend_tensor_set(down, d.data(), 0, d.size()*sizeof(float));
    if (with_bias) {
        ggml_backend_tensor_set(gbt, gb.data(), 0, gb.size()*sizeof(float));
        ggml_backend_tensor_set(ubt, ub.data(), 0, ub.size()*sizeof(float));
        ggml_backend_tensor_set(dbt, db.data(), 0, db.size()*sizeof(float));
    }
    r.lt.gate = gate; r.lt.up = up; r.lt.down = down;
    r.lt.gate_b = gbt; r.lt.up_b = ubt; r.lt.down_b = dbt; r.lt.has_bias = with_bias;
    r.lt.n_present = NEXP;
    r.lt.slot_of_expert.assign(NEXP, 0);
    for (int i = 0; i < NEXP; ++i) r.lt.slot_of_expert[i] = i;
}

// The independent SEPARATE-path mirror reference (op-for-op the fork's non-fused branch; bias add_id
// positions match ff_build_moe_ffn: up_b after up mm, gate_b after gate mm, down_b after down mm).
static ggml_tensor * build_separate_ref(ggml_context * ctx, const LayerTensors & lt,
                                        ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel,
                                        Activation act) {
    ggml_tensor * u = ggml_mul_mat_id(ctx, lt.up, cur, ids);
    if (lt.has_bias) u = ggml_add_id(ctx, u, lt.up_b, ids);
    ggml_tensor * g = ggml_mul_mat_id(ctx, lt.gate, cur, ids);
    if (lt.has_bias) g = ggml_add_id(ctx, g, lt.gate_b, ids);
    ggml_tensor * a = act == Activation::Silu      ? ggml_swiglu_split(ctx, g, u)
                    : act == Activation::Gelu      ? ggml_geglu_split(ctx, g, u)
                    : act == Activation::Relu      ? ggml_reglu_split(ctx, g, u)
                                                   : ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
    ggml_tensor * d = ggml_mul_mat_id(ctx, lt.down, a, ids);
    if (lt.has_bias) d = ggml_add_id(ctx, d, lt.down_b, ids);
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2],
                                              (size_t) i * weighted->nb[1]));
    return ggml_cont(ctx, moe);
}

// Run a graph whose builder is given `gf` (the reuse path expands into gf as it builds). `cur2d`
// selects the 2-D cur shape (reuse) vs 3-D (mirror). Returns host output [HID*NTOK].
template <typename BuildFn>
static std::vector<float> run(const std::vector<float> & cur_data, const std::vector<int32_t> & ids_data,
                              const std::vector<float> & wsel_data, bool cur2d, BuildFn build) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 96 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur = cur2d ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NTOK)
                              : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HID, 1, NTOK);
    ggml_set_input(cur);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, NTOK); ggml_set_input(ids);
    ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, NTOK); ggml_set_input(wsel);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * moe = build(ctx, gf, cur, ids, wsel);
    std::vector<float> out;
    if (moe) {
        ggml_set_output(moe);
        ggml_build_forward_expand(gf, moe);
        ggml_gallocr_alloc_graph(galloc, gf);
        ggml_backend_tensor_set(cur,  cur_data.data(),  0, cur_data.size()  * sizeof(float));
        ggml_backend_tensor_set(ids,  ids_data.data(),  0, ids_data.size()  * sizeof(int32_t));
        ggml_backend_tensor_set(wsel, wsel_data.data(), 0, wsel_data.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        out.resize((size_t) HID * NTOK);
        ggml_backend_tensor_get(moe, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return out;
}

static void oracle(const char * label, Activation act, bool with_bias, uint32_t seed) {
    auto g  = randf((size_t) HID*NFF*NEXP, seed+1);
    auto u  = randf((size_t) HID*NFF*NEXP, seed+2);
    auto d  = randf((size_t) NFF*HID*NEXP, seed+3);
    auto gb = randf((size_t) NFF*NEXP,     seed+4);
    auto ub = randf((size_t) NFF*NEXP,     seed+5);
    auto db = randf((size_t) HID*NEXP,     seed+6);
    auto cur_data  = randf((size_t) HID*NTOK, seed+7);
    auto wsel_data = randf((size_t) K*NTOK,   seed+8);
    std::vector<int32_t> ids_data((size_t) K*NTOK);
    { std::mt19937 rng(seed+9); for (auto & x : ids_data) x = (int32_t)(rng() % NEXP); }

    ResidentSet R; make_resident(R, g, u, d, with_bias, gb, ub, db);

    // reuse path (ff_build_moe_ffn), 2-D cur
    std::string rerr;
    auto reuse = run(cur_data, ids_data, wsel_data, /*cur2d*/true,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_reuse_moe_graph(c, gf, &R.lt, cur, ids, wsel, act, "qwen3moe", HID, K, NTOK, &rerr);
        });
    CHECK(!reuse.empty(), (std::string(label) + " reuse graph built + computed").c_str());
    if (reuse.empty()) { std::fprintf(stderr, "  reuse err: %s\n", rerr.c_str()); }

    // separate-path mirror reference on the SAME weights, 3-D cur
    auto ref = run(cur_data, ids_data, wsel_data, /*cur2d*/false,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            (void) gf; return build_separate_ref(c, R.lt, cur, ids, wsel, act);
        });

    bool bitexact = reuse.size() == ref.size() &&
                    std::memcmp(reuse.data(), ref.data(), reuse.size()*sizeof(float)) == 0;
    CHECK(bitexact, (std::string("U-REUSE ") + label + (with_bias?" [bias]":"") +
                     " reuse==separate-mirror (bit-exact oracle)").c_str());

    // U-REUSE-3 negative: gate/up SWAPPED reference must DIFFER (byte-comparison discriminates).
    if (!with_bias) {
        ResidentSet S; make_resident(S, u, g, d, false, gb, ub, db);   // gate<-u, up<-g
        auto swapped = run(cur_data, ids_data, wsel_data, false,
            [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
                (void) gf; return build_separate_ref(c, S.lt, cur, ids, wsel, act);
            });
        CHECK(reuse != swapped,
              (std::string("U-REUSE-3 ") + label + " reuse != gate/up-swapped reference").c_str());
    }
}

// ---- G5: the UNGATED relu² reuse-vs-mirror byte-exact case ----------------------------------
// relu_sqr is the ONE ungated branch build_reuse_moe_graph handles (no gate matmul, no bias). Build
// an ungated resident set (gate == nullptr) + the ungated MIRROR reference op-for-op the deployed
// build_moe_graph runs (kggml.cpp: up mul_mat_id -> relu -> sqr -> down mul_mat_id -> weight mul ->
// slot adds) and assert reuse == mirror BIT-FOR-BIT. A gate/up-free negative would be meaningless
// (there is no gate), so the discriminator is a DOWN-weights-perturbed reference.
static void make_resident_ungated(ResidentSet & r, const std::vector<float> & u,
                                  const std::vector<float> & d) {
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * 8;
    r.ctx = ggml_init(wp);
    ggml_tensor * up   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    ggml_tensor * down = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, NFF, HID, NEXP);
    r.buf = ggml_backend_alloc_ctx_tensors_from_buft(r.ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(up,   u.data(), 0, u.size()*sizeof(float));
    ggml_backend_tensor_set(down, d.data(), 0, d.size()*sizeof(float));
    r.lt.gate = nullptr; r.lt.up = up; r.lt.down = down;       // gate ABSENT (ungated layout)
    r.lt.gate_b = r.lt.up_b = r.lt.down_b = nullptr; r.lt.has_bias = false;
    r.lt.n_present = NEXP;
    r.lt.slot_of_expert.assign(NEXP, 0);
    for (int i = 0; i < NEXP; ++i) r.lt.slot_of_expert[i] = i;
}

// The ungated (relu²) MIRROR reference — op-for-op build_moe_graph's ungated branch (no gate, no bias).
static ggml_tensor * build_ungated_ref(ggml_context * ctx, const LayerTensors & lt,
                                       ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
    ggml_tensor * u = ggml_mul_mat_id(ctx, lt.up, cur, ids);
    ggml_tensor * a = ggml_sqr(ctx, ggml_relu(ctx, u));       // relu(x)² on the up projection
    ggml_tensor * d = ggml_mul_mat_id(ctx, lt.down, a, ids);
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2],
                                              (size_t) i * weighted->nb[1]));
    return ggml_cont(ctx, moe);
}

static void oracle_relu_sqr(uint32_t seed) {
    auto u = randf((size_t) HID*NFF*NEXP, seed+2);
    auto d = randf((size_t) NFF*HID*NEXP, seed+3);
    auto cur_data  = randf((size_t) HID*NTOK, seed+7);
    auto wsel_data = randf((size_t) K*NTOK,   seed+8);
    std::vector<int32_t> ids_data((size_t) K*NTOK);
    { std::mt19937 rng(seed+9); for (auto & x : ids_data) x = (int32_t)(rng() % NEXP); }

    ResidentSet R; make_resident_ungated(R, u, d);
    std::string rerr;
    auto reuse = run(cur_data, ids_data, wsel_data, /*cur2d*/true,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_reuse_moe_graph(c, gf, &R.lt, cur, ids, wsel, Activation::ReluSqr, "qwen3moe", HID, K, NTOK, &rerr);
        });
    CHECK(!reuse.empty(), "relu_sqr reuse graph built + computed (ungated)");
    if (reuse.empty()) { std::fprintf(stderr, "  reuse err: %s\n", rerr.c_str()); }

    auto ref = run(cur_data, ids_data, wsel_data, /*cur2d*/false,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            (void) gf; return build_ungated_ref(c, R.lt, cur, ids, wsel);
        });
    bool bitexact = reuse.size() == ref.size() &&
                    std::memcmp(reuse.data(), ref.data(), reuse.size()*sizeof(float)) == 0;
    CHECK(bitexact, "U-REUSE relu_sqr reuse==ungated-mirror (bit-exact oracle)");

    // Discriminator: a DOWN-perturbed reference must DIFFER (byte-comparison catches a real bug).
    // Perturb EVERY down element so the difference is independent of which experts the ids select.
    auto d2 = d; for (auto & x : d2) { x += 0.5f; }
    ResidentSet S; make_resident_ungated(S, u, d2);
    auto perturbed = run(cur_data, ids_data, wsel_data, false,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            (void) gf; return build_ungated_ref(c, S.lt, cur, ids, wsel);
        });
    CHECK(reuse != perturbed, "U-REUSE relu_sqr reuse != down-perturbed reference (negative)");
}

// ---- G4: the WARM per-token microbench (replaces the cold-setup-noise datum) -----------------
// Human ruling 2026-07-16: the committed cold datum re-init'd backend/alloc/graph EVERY sample (no
// warmup) — Codex's rerun got a different ratio; it is noise. This one drops setup/alloc/graph-BUILD
// entirely OUT of the timed region: build+alloc the graph ONCE per path, prime with 1 untimed
// compute, then time ONLY N warm ggml_backend_graph_compute() calls (the recompute — inputs are
// already resident). Shape is a dev-CPU-SMALL decode shape (bigger than the HID=4 toy, small enough
// to run in ctest), labeled honestly: the DECIDING number is the device backend the mirror was tuned
// for (todo-2-20g / hardware row), NOT this dev-CPU datum.
// Warm timer: builds the graph ONCE via `build`, allocs ONCE (setup OUTSIDE the timer), PRIMES with
// one untimed compute, then times N warm iterations of {re-set the 3 inputs, then compute}. The
// input re-set is the REAL decode pattern (llama sets each step's token before compute) AND it is
// REQUIRED here: the hand-mirror reduction lets gallocr alias an intermediate onto the `ids` buffer,
// so a recompute without re-setting ids would read corrupted expert indices (OOB). The re-set is 3
// tiny copies (~ns), negligible vs the matmuls. Returns per-token warm compute time (us).
template <typename BuildFn>
static double warm_time(const std::vector<float> & cur_data, const std::vector<int32_t> & ids_data,
                        const std::vector<float> & wsel_data, bool cur2d, int N, BuildFn build) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 96 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur = cur2d ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NTOK)
                              : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HID, 1, NTOK);
    ggml_set_input(cur);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, NTOK); ggml_set_input(ids);
    ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, NTOK); ggml_set_input(wsel);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * moe = build(ctx, gf, cur, ids, wsel);
    double per_tok = -1.0;
    if (moe) {
        ggml_set_output(moe);
        ggml_build_forward_expand(gf, moe);
        ggml_gallocr_alloc_graph(galloc, gf);
        auto set_inputs = [&]() {
            ggml_backend_tensor_set(cur,  cur_data.data(),  0, cur_data.size()  * sizeof(float));
            ggml_backend_tensor_set(ids,  ids_data.data(),  0, ids_data.size()  * sizeof(int32_t));
            ggml_backend_tensor_set(wsel, wsel_data.data(), 0, wsel_data.size() * sizeof(float));
        };
        set_inputs();
        ggml_backend_graph_compute(backend, gf);   // PRIME (untimed) — warms caches/allocs
        double best = 1e30;
        for (int it = 0; it < N; ++it) {
            set_inputs();   // refresh inputs (ids aliasing) — see note above
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, gf);
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us < best) { best = us; }   // min = least-noisy floor on a shared dev box
        }
        per_tok = best / (double) NTOK;
    }
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return per_tok;
}

static void perf_datum() {
    const uint32_t seed = 7000;
    auto g  = randf((size_t)HID*NFF*NEXP, seed+1), u = randf((size_t)HID*NFF*NEXP, seed+2),
         d  = randf((size_t)NFF*HID*NEXP, seed+3);
    std::vector<float> none;
    auto cur_data  = randf((size_t)HID*NTOK, seed+7), wsel_data = randf((size_t)K*NTOK, seed+8);
    std::vector<int32_t> ids_data((size_t)K*NTOK);
    { std::mt19937 rng(seed+9); for (auto & x : ids_data) x = (int32_t)(rng()%NEXP); }
    ResidentSet R; make_resident(R, g, u, d, false, none, none, none);

    const int N = 500;   // warm iterations (compute-only)
    double reuse_us  = warm_time(cur_data, ids_data, wsel_data, /*cur2d*/true,  N,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            std::string e; return build_reuse_moe_graph(c, gf, &R.lt, cur, ids, wsel, Activation::Silu, "qwen3moe", HID, K, NTOK, &e);
        });
    double mirror_us = warm_time(cur_data, ids_data, wsel_data, /*cur2d*/false, N,
        [&](ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            (void) gf; return build_separate_ref(c, R.lt, cur, ids, wsel, Activation::Silu);
        });
    std::fprintf(stdout,
        "PERF (dev-CPU-small-shape, WARM compute-only min-of-%d, per-token, HID=%d NFF=%d NEXP=%d NTOK=%d K=%d):\n"
        "  mirror = %.3f us/tok   reuse = %.3f us/tok   ratio(reuse/mirror) = %.3f\n"
        "  METHOD: setup/alloc/graph-build EXCLUDED from the timer; 1 untimed prime; time only N warm\n"
        "  ggml_backend_graph_compute recomputes (inputs resident) — fixes the old cold-setup-noise\n"
        "  datum. Recorded, NOT a pass/fail gate. dev-CPU-small-shape; the DECIDING mirror-vs-reuse\n"
        "  number is the DEVICE backend the mirror was tuned for (todo-2-20g / hardware row).\n",
        N, HID, NFF, NEXP, NTOK, K, mirror_us, reuse_us, reuse_us / mirror_us);
}

// R1 (gap-fix-2): write a minimal, loader-valid single-expert `gated_separate` shard whose
// general.architecture is `arch`. F32 zero weights — the fatal path returns at the arch guard BEFORE
// any compute, so values are irrelevant; the point is a shard set the ff-split ADMITS that reaches
// dispatch. gate/up are [hid,ff], down is [ff,hid] (one expert => 2-D, as the resident loader expects).
static bool write_synth_shard(const std::string & path, const char * arch,
                              int hid, int ff, int L, int E) {
    ggml_init_params ip; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ip.mem_size = ggml_tensor_overhead() * 8 + (size_t) (2 * hid * ff + ff * hid) * sizeof(float) + 4096;
    ggml_context * c = ggml_init(ip);
    if (!c) { return false; }
    ggml_tensor * g = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(g, "ffn_gate");
    ggml_tensor * u = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(u, "ffn_up");
    ggml_tensor * d = ggml_new_tensor_2d(c, GGML_TYPE_F32, ff,  hid); ggml_set_name(d, "ffn_down");
    float * gd = static_cast<float *>(g->data);
    float * ud = static_cast<float *>(u->data);
    float * dd = static_cast<float *>(d->data);
    for (int i = 0; i < hid * ff; ++i) {
        gd[i] = 0.001f * (float) (E + 1) + 0.00001f * (float) (i + 1);
        ud[i] = 0.0015f * (float) (E + 1) - 0.00001f * (float) (i + 1);
        dd[i] = 0.0007f * (float) (E + 1) + 0.00002f * (float) (i + 1);
    }
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_str(gg, "general.architecture",               arch);
    gguf_set_val_u32(gg, "speedwagon.hidden_size",           (uint32_t) hid);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) ff);
    gguf_set_val_str(gg, "speedwagon.activation_fn",         "silu");
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version",  2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout",            "gated_separate");
    gguf_set_val_u32(gg, "speedwagon.layer_idx",             (uint32_t) L);
    gguf_set_val_u32(gg, "speedwagon.expert_id",             (uint32_t) E);
    gguf_add_tensor(gg, g);
    gguf_add_tensor(gg, u);
    gguf_add_tensor(gg, d);
    bool ok = gguf_write_to_file(gg, path.c_str(), /*only_meta=*/false);
    gguf_free(gg);
    ggml_free(c);
    return ok;
}

// U-REUSE-DISPATCH-FATAL (2-20g gap-fix-1, G1/G2): the arch fail-loud through the PRODUCTION entry
// point, on the DEFAULT path — NO FF_KGGML_FORCE_REUSE. review-1 G1: arch admissibility is a MODEL
// property (weight_before_ffn / unknown arch), not a per-leg one — the hand mirror computes the SAME
// neutral expert-FFN as reuse, so an unmappable arch must fatal BEFORE path selection regardless of
// which leg would serve. A plain-silu shard is mirror-COVERED, so with no force it selects the MIRROR;
// the earlier test masked the defect by forcing reuse (the reuse-only guard fired) — this one proves the
// DEFAULT (mirror-selecting) path fatals. Two fatal arches: llama4 (weight-before-ffn, S1 hazard,
// v0-excluded) and an UNKNOWN string not in the 2-20g allowlist (G2 — the future-arch silent-wrong).
static void dispatch_fatal_arch(const char * arch, const char * label) {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int L = 3, HIDl = 8, FFl = 6;
    fs::path dir = fs::temp_directory_path()
                 / ("ff-reuse-arch-" + std::string(label) + "-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    std::string shard = (dir / ("model-layer-" + std::to_string(L) + "-expert-0.f32.gguf_ff")).string();
    bool wrote = write_synth_shard(shard, arch, HIDl, FFl, L, 0);
    CHECK(wrote, (std::string("U-REUSE-DISPATCH-FATAL[") + label + "] synth shard written").c_str());
    if (wrote) {
        ExpertSet es; std::string err;
        std::vector<std::pair<int, int>> pairs = {{L, 0}};
        bool loaded = es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
        CHECK(loaded, (std::string("U-REUSE-DISPATCH-FATAL[") + label + "] shard set LOADS + reaches dispatch").c_str());
        if (!loaded) { std::fprintf(stderr, "  load err: %s\n", err.c_str()); }
        CHECK(std::string(es.source_arch()) == arch,
              (std::string("U-REUSE-DISPATCH-FATAL[") + label + "] loaded set surfaces source_arch()").c_str());
        if (loaded) {
            Compute compute(1);
            CHECK(compute.ok(), "U-REUSE-DISPATCH-FATAL compute backend ready");
            std::vector<float> act((size_t) HIDl, 0.0f), out((size_t) HIDl, 0.0f);
            uint32_t tok[1] = {0}, exp[1] = {0}; float w[1] = {1.0f};
            // DEFAULT PATH: no FF_KGGML_FORCE_REUSE. A plain-silu shard is mirror-covered, so this
            // selects the MIRROR; the arch guard (moved before path selection, G1) must still fatal.
            unsetenv("FF_KGGML_FORCE_REUSE");
            std::string cerr;
            bool ok = compute_request(es, compute, L, act.data(), /*n_tokens*/1, HIDl,
                                      tok, exp, w, /*n_assignments*/1, out.data(), &cerr);
            CHECK(!ok, (std::string("U-REUSE-DISPATCH-FATAL[") + label + "] compute_request FAILS-LOUD "
                        "on the DEFAULT (mirror-selecting) path — no force, not a silent wrong compute").c_str());
            CHECK(cerr.find("2-20g") != std::string::npos && cerr.find(arch) != std::string::npos,
                  (std::string("U-REUSE-DISPATCH-FATAL[") + label + "] the fatal error names the arch + points at todo-2-20g").c_str());
            std::fprintf(stdout, "  (compute_request fatal err: %s)\n", cerr.c_str());
        }
    }
    fs::remove_all(dir, ec);
}
static void dispatch_fatal_path() {
    dispatch_fatal_arch("llama4", "llama4");            // weight-before-ffn (S1 hazard)
    dispatch_fatal_arch("frobnicate9000", "unknown");   // G2: unknown string not in the allowlist
}

static void dispatch_ragged_path() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int L = 4, hid = 8, ff = 6, nexp = 4, ntok = 5;
    fs::path dir = fs::temp_directory_path()
                 / ("ff-reuse-ragged-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    std::vector<std::pair<int, int>> pairs;
    bool wrote = true;
    for (int e = 0; e < nexp; ++e) {
        const std::string shard = (dir / ("model-layer-" + std::to_string(L) + "-expert-"
                                                 + std::to_string(e) + ".f32.gguf_ff")).string();
        wrote = wrote && write_synth_shard(shard, "qwen3moe", hid, ff, L, e);
        pairs.push_back({L, e});
    }
    CHECK(wrote, "U-REUSE-RAGGED synthetic resident set written");
    if (!wrote) { fs::remove_all(dir, ec); return; }

    ExpertSet es; std::string err;
    CHECK(es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err),
          "U-REUSE-RAGGED synthetic resident set loaded");
    if (es.empty()) { std::fprintf(stderr, "  load err: %s\n", err.c_str()); fs::remove_all(dir, ec); return; }

    std::vector<float> act((size_t) ntok * hid);
    for (size_t i = 0; i < act.size(); ++i) { act[i] = 0.02f * (float) ((int) i - 11); }
    const std::vector<uint32_t> tok = {0, 1, 1, 1, 2, 2, 3, 3, 3};
    const std::vector<uint32_t> eid = {0, 0, 1, 2, 1, 3, 0, 2, 3};
    const std::vector<float> weights = {0.1f, 0.2f, 0.3f, 0.4f, 0.25f, 0.5f, 0.15f, 0.35f, 0.55f};
    Compute compute(1);
    std::vector<float> mirror((size_t) ntok * hid, 9.0f);
    unsetenv("FF_KGGML_FORCE_REUSE");
    reset_dispatch_witness();
    bool ok = compute_request(es, compute, L, act.data(), ntok, hid, tok.data(), eid.data(),
                              weights.data(), (int) tok.size(), mirror.data(), &err);
    DispatchWitness witness = dispatch_witness();
    std::string witness_json = dispatch_witness_json();
    CHECK(ok, "U-REUSE-RAGGED mirror coordinator computes [1,3,2,3,0]");
    if (!ok) { std::fprintf(stderr, "  compute err: %s\n", err.c_str()); }
    CHECK(witness.mirror_count == 1 && witness.reuse_count == 0,
          "U-REUSE-RAGGED mirror dispatch witness counted once, not per bucket");
    CHECK(witness_json.find("\"ragged_request_count\":1") != std::string::npos &&
          witness_json.find("\"bucket_graph_count\":3") != std::string::npos &&
          witness_json.find("\"last_bucket_graphs\":3") != std::string::npos &&
          witness_json.find("\"last_bucket_histogram\":\"1:1,2:1,3:2\"") != std::string::npos,
          "U-REUSE-RAGGED exact bucket structure is separately witnessed");

    std::vector<float> reference((size_t) ntok * hid, 0.0f);
    Compute per_token_compute(1);
    size_t begin = 0;
    bool ref_ok = true;
    for (int t = 0; t < ntok; ++t) {
        size_t end = begin;
        while (end < tok.size() && tok[end] == (uint32_t) t) { ++end; }
        if (end > begin) {
            std::vector<uint32_t> local_tok(end - begin, 0);
            ref_ok = ref_ok && compute_request(es, per_token_compute, L,
                                               act.data() + (size_t) t * hid, 1, hid,
                                               local_tok.data(), eid.data() + begin,
                                               weights.data() + begin, (int) (end - begin),
                                               reference.data() + (size_t) t * hid, &err);
        }
        begin = end;
    }
    CHECK(ref_ok && mirror == reference,
          "U-REUSE-RAGGED mirror batch equals concatenated exact one-token calls");
    bool zero_row = true;
    const uint8_t * zero = reinterpret_cast<const uint8_t *>(mirror.data() + (size_t) 4 * hid);
    for (size_t i = 0; i < (size_t) hid * sizeof(float); ++i) { zero_row = zero_row && zero[i] == 0; }
    CHECK(zero_row, "U-REUSE-RAGGED k_t=0 row is exact positive zero bytes");

    std::vector<float> reuse((size_t) ntok * hid, 9.0f);
    setenv("FF_KGGML_FORCE_REUSE", "1", 1);
    reset_dispatch_witness();
    ok = compute_request(es, compute, L, act.data(), ntok, hid, tok.data(), eid.data(),
                         weights.data(), (int) tok.size(), reuse.data(), &err);
    witness = dispatch_witness();
    witness_json = dispatch_witness_json();
    unsetenv("FF_KGGML_FORCE_REUSE");
    CHECK(ok && reuse == mirror,
          "U-REUSE-RAGGED forced reuse equals mirror and per-token reference bytes");
    CHECK(witness.reuse_count == 1 && witness.mirror_count == 0,
          "U-REUSE-RAGGED reuse dispatch witness counted once, not per bucket");
    CHECK(witness_json.find("\"ragged_request_count\":1") != std::string::npos &&
          witness_json.find("\"bucket_graph_count\":3") != std::string::npos,
          "U-REUSE-RAGGED forced reuse reports bucket graphs separately from requests");

    uint32_t dup_tok[2] = {0, 0}, dup_eid[2] = {1, 1}; float dup_w[2] = {0.2f, 0.3f};
    std::vector<float> one_act((size_t) hid, 0.5f), one_out((size_t) hid);
    CHECK(!compute_request(es, compute, L, one_act.data(), 1, hid, dup_tok, dup_eid, dup_w, 2,
                           one_out.data(), &err),
          "U-REUSE-RAGGED duplicate pair rejects before graph construction");
    uint32_t bad_tok[1] = {UINT32_MAX}, good_eid[1] = {0}; float good_w[1] = {1.0f};
    CHECK(!compute_request(es, compute, L, one_act.data(), 1, hid, bad_tok, good_eid, good_w, 1,
                           one_out.data(), &err),
          "U-REUSE-RAGGED high-bit token rejects before indexing");

    for (int i = 0; i < 5; ++i) {
        std::vector<float> again((size_t) ntok * hid);
        CHECK(compute_request(es, compute, L, act.data(), ntok, hid, tok.data(), eid.data(),
                              weights.data(), (int) tok.size(), again.data(), &err) && again == mirror,
              "U-REUSE-RAGGED repeated mixed-shape gallocr reuse is byte stable");
    }

    reset_dispatch_witness();
    const uint32_t uniform_tok[4] = {0, 0, 1, 1};
    const uint32_t uniform_eid[4] = {0, 1, 2, 3};
    const float uniform_w[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> uniform_out((size_t) 2 * hid);
    CHECK(compute_request(es, compute, L, act.data(), 2, hid, uniform_tok, uniform_eid, uniform_w, 4,
                          uniform_out.data(), &err),
          "U-REUSE-RAGGED uniform control computes after mixed bucket shapes");
    witness = dispatch_witness();
    witness_json = dispatch_witness_json();
    CHECK(witness.mirror_count == 1 &&
          witness_json.find("\"ragged_request_count\":0") != std::string::npos &&
          witness_json.find("\"bucket_graph_count\":0") != std::string::npos,
          "U-REUSE-RAGGED uniform control has no ragged scratch/bucket witness");
    fs::remove_all(dir, ec);
}

int main() {
    // U-REUSE-1: bit-exact across the gated activation family the mirror covers (no bias).
    oracle("silu",       Activation::Silu,      false, 100);
    oracle("gelu",       Activation::Gelu,      false, 200);
    oracle("relu",       Activation::Relu,      false, 300);
    oracle("swiglu_oai", Activation::SwigluOai, false, 400);
    // U-REUSE-2: bit-exact WITH per-component expert biases (2-20a add_id positions).
    oracle("silu",       Activation::Silu,      true,  500);
    oracle("swiglu_oai", Activation::SwigluOai, true,  600);
    // U-REUSE relu_sqr (G5): the ungated branch — reuse == ungated mirror, bit-exact.
    oracle_relu_sqr(700);

    // U-REUSE-DISPATCH: the fallback policy + FAIL-LOUD guard + witness are wired and observable.
    {
        using namespace ff::kggml;
        // todo-2-20g: mirror_covers is now shape-tuple-aware. A PLAIN gated/ungated shape (no scale/
        // clamp/fused) is mirror-covered for the mirror's activation set.
        LayerTensors plain; plain.gate = (ggml_tensor*) 0x1; plain.up = (ggml_tensor*) 0x1; plain.down = (ggml_tensor*) 0x1;
        LayerTensors plain_ung; plain_ung.up = (ggml_tensor*) 0x1; plain_ung.down = (ggml_tensor*) 0x1;
        CHECK(mirror_covers(plain, Activation::Silu) && mirror_covers(plain, Activation::SwigluOai) &&
              mirror_covers(plain_ung, Activation::ReluSqr), "U-REUSE-DISPATCH mirror_covers() true for a plain v0 shape");
        // default: covered shape -> mirror (no force).
        unsetenv("FF_KGGML_FORCE_REUSE");
        CHECK(!select_reuse_path(plain, Activation::Silu),
              "U-REUSE-DISPATCH covered shape -> mirror by default (no force)");
        // FF_KGGML_FORCE_REUSE=1 -> covered shape routes to the fallback (the coverage-red vehicle).
        setenv("FF_KGGML_FORCE_REUSE", "1", 1);
        CHECK(select_reuse_path(plain, Activation::Silu),
              "U-REUSE-DISPATCH FF_KGGML_FORCE_REUSE=1 forces reuse on a mirror-covered shape");
        unsetenv("FF_KGGML_FORCE_REUSE");

        // G1 FAIL-LOUD guard (unit layer): reuse_can_compute admits the validated qwen3moe-family
        // shapes and REFUSES (a) a non-validated SOURCE ARCH (R1 family boundary), (b) an absent arch,
        // (c) a layout mismatch (a gated activation with no gate; an ungated activation with a gate) —
        // never a silent wrong-reuse path. The compute_request-level fatal PATH is exercised below.
        const std::string QWEN = "qwen35moe";   // the engine-rung-validated family (allowlisted)
        LayerTensors ok_gated; ok_gated.gate = (ggml_tensor*) 0x1;   // sentinel non-null (structural)
        ok_gated.up = (ggml_tensor*) 0x1; ok_gated.down = (ggml_tensor*) 0x1;
        std::string why;
        CHECK(reuse_can_compute(ok_gated, Activation::Silu, QWEN, &why),
              "U-REUSE-DISPATCH reuse_can_compute admits qwen35moe gated_separate silu");
        CHECK(arch_is_reuse_mappable("qwen3moe") && arch_is_reuse_mappable("qwen2moe") &&
              arch_is_reuse_mappable("qwen35moe") && arch_is_reuse_mappable("deepseek2"),
              "U-REUSE-DISPATCH arch_is_reuse_mappable true for the qwen3moe family + deepseek2 (2-20g)");
        // G2 (gap-fix-1): the mapper is now an EXPLICIT Part-B allowlist — the 8 splitter-admitted arches
        // (source_check.py ACTIVATION_TABLE) + deepseek4 map through; everything else fails loud.
        CHECK(arch_is_reuse_mappable("smallthinker") && arch_is_reuse_mappable("olmoe") &&
              arch_is_reuse_mappable("gpt-oss") && arch_is_reuse_mappable("nemotron_h_moe") &&
              arch_is_reuse_mappable("deepseek4"),
              "U-REUSE-DISPATCH arch_is_reuse_mappable true for ALL 8 splitter arches + deepseek4 (2-20g G2 allowlist)");
        CHECK(!arch_is_reuse_mappable("llama4") && !arch_is_reuse_mappable(""),
              "U-REUSE-DISPATCH arch_is_reuse_mappable FALSE for llama4 (weight-before-ffn) + absent arch");
        // G2: an UNKNOWN/typo'd arch string (NOT in the allowlist) fails loud — the future-arch
        // silent-wrong this todo prevents. "qwen3" (missing the "moe") is a plausible typo -> FATAL.
        CHECK(!arch_is_reuse_mappable("frobnicate9000") && !arch_is_reuse_mappable("qwen3") &&
              !arch_is_reuse_mappable("gpt_oss"),
              "U-REUSE-DISPATCH arch_is_reuse_mappable FALSE for an unknown/typo arch string (2-20g G2)");
        why.clear();
        CHECK(!reuse_can_compute(ok_gated, Activation::Silu, "frobnicate9000", &why) &&
              why.find("frobnicate9000") != std::string::npos && why.find("allowlist") != std::string::npos,
              "U-REUSE-DISPATCH reuse_can_compute REFUSES an unknown arch, naming the string + the allowlist (2-20g G2)");
        LayerTensors ok_ungated; ok_ungated.gate = nullptr;
        ok_ungated.up = (ggml_tensor*) 0x1; ok_ungated.down = (ggml_tensor*) 0x1;
        CHECK(reuse_can_compute(ok_ungated, Activation::ReluSqr, QWEN, &why),
              "U-REUSE-DISPATCH reuse_can_compute admits qwen35moe ungated relu_sqr");
        // 2-20g: deepseek2 is now ADMITTED (mapped to the neutral tuple) — reuse_can_compute ACCEPTS it.
        why.clear();
        CHECK(reuse_can_compute(ok_gated, Activation::Silu, "deepseek2", &why),
              "U-REUSE-DISPATCH reuse_can_compute ADMITS deepseek2 gated_separate silu (2-20g second arch)");
        // llama4 (weight-before-ffn, S1 hazard) stays fail-loud.
        why.clear();
        CHECK(!reuse_can_compute(ok_gated, Activation::Silu, "llama4", &why) &&
              why.find("llama4") != std::string::npos,
              "U-REUSE-DISPATCH reuse_can_compute REFUSES llama4 (weight-before-ffn) fail-loud");
        why.clear();
        CHECK(!reuse_can_compute(ok_gated, Activation::Silu, "", &why) && !why.empty(),
              "U-REUSE-DISPATCH reuse_can_compute REFUSES an absent arch (never assume) fail-loud");
        why.clear();
        CHECK(!reuse_can_compute(ok_gated, Activation::ReluSqr, QWEN, &why) && !why.empty(),
              "U-REUSE-DISPATCH reuse_can_compute REFUSES ungated relu_sqr carrying a gate (fail-loud)");
        why.clear();
        CHECK(!reuse_can_compute(ok_ungated, Activation::Silu, QWEN, &why) && !why.empty(),
              "U-REUSE-DISPATCH reuse_can_compute REFUSES gated silu with no gate tensor (fail-loud)");

        // witness API round-trips (C++ struct + the C-ABI-facing JSON, G3).
        reset_dispatch_witness();
        DispatchWitness w = dispatch_witness();
        CHECK(w.mirror_count == 0 && w.reuse_count == 0, "U-REUSE-DISPATCH witness resets to zero");
        std::string wj = dispatch_witness_json();
        CHECK(wj.find("\"mirror_count\":0") != std::string::npos &&
              wj.find("\"reuse_count\":0") != std::string::npos &&
              wj.find("\"last_reuse\":false") != std::string::npos,
              "U-REUSE-DISPATCH dispatch_witness_json() renders the zeroed witness (C-ABI surface)");
    }

    // U-REUSE-RAGGED: production entry point on a hermetic multi-expert shard set.
    dispatch_ragged_path();

    // U-REUSE-DISPATCH-FATAL: the arch guard through compute_request (production entry point, R1).
    dispatch_fatal_path();

    // PERF datum (recorded).
    perf_datum();

    if (g_fail) { std::fprintf(stderr, "test-ff-kggml-reuse: %d CHECK(s) failed\n", g_fail); return 1; }
    std::fprintf(stdout, "test-ff-kggml-reuse: all reuse-oracle checks passed\n");
    return 0;
}
