// SPDX-License-Identifier: MIT
// todo-2-20c (D-218 (fused ffn_gate_up enabler)) — the ff::kggml FUSED-expert compute ORACLE (test-plan §1, U-FUSED-*).
//
// The unit-only deliverable of 2-20c: a BYTE-EXACT correctness gate for the fused-expert compute
// path (build_fused_moe_graph, the extension point a future bespoke fused kernel REPLACES). No
// real fused GGUF exists (SI-034 blocks the DeepSeek convert; the row is unit-only by human
// ruling), so the fused weights are SYNTHETIC F32 tensors, and the reference is INDEPENDENT: the
// SEPARATE-path mirror on the SAME weights, gate = gate_up[:, :n_ff], up = gate_up[:, n_ff:]. A
// carry-fused [H, 2I] tensor is mathematically identical to that pair (the [H, 2I] matmul output,
// split at its ne[0] midpoint, IS the two separate matmul outputs — ff-split v0v9 §7 "first I cols
// gate, second I up"). So the oracle is: fused-path output == separate-path output, bit-for-bit.
// This is EXACTLY the gate a future fused kernel is validated against (a kernel is a function; you
// run it against the reference).
//
//   U-FUSED-1{silu,gelu,relu,swiglu_oai}  fused-path output == separate-path reference, BIT-EXACT.
//   U-FUSED-2 (view-split)   a fused graph with the gate/up VIEWS SWAPPED != the reference (the
//                            view offsets are load-bearing; swiglu is asymmetric).
//   U-FUSED-3 (gate/up swap) a reference built with the gate/up weight HALVES swapped != the fused
//                            path (the "first I = gate" column convention is load-bearing).
//   U-FUSED-4 (wrong axis)   a reference that de-interleaves (even cols = gate, odd = up) instead
//                            of splitting into contiguous halves != the fused path.
//   U-FUSED-5 (relu_sqr)     build_fused_moe_graph rejects relu_sqr (a gated_fused shard cannot be
//                            structurally-ungated relu²; the fork aborts a gated squared relu).
//
// A forced-FAIL negative (U-FUSED-2/3/4) that PASSED would mean the compute got the fused split
// wrong in a way byte-comparison alone would miss — so each names a distinct way to get it wrong.

#include "ff/kggml.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ff::kggml::Activation;
using ff::kggml::build_fused_moe_graph;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static const int HID  = 4;    // n_embd (hidden_size / seam width)
static const int NFF  = 6;    // n_ff  (ffn_intermediate_size)
static const int NEXP = 3;    // resident experts (ne[2])
static const int NTOK = 2;    // tokens
static const int K    = 2;    // experts used per token

// Deterministic random f32 filler, centred at 0 so gate values straddle 0 (silu/gelu/relu differ).
static std::vector<float> randf(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> v(n);
    for (auto & x : v) { x = nd(rng); }
    return v;
}

// A resident weight set: one ggml context + CPU backend buffer owning the named tensors.
struct WeightCtx {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~WeightCtx() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

// Build+run a MoE graph over resident weights. `build` returns the moe-output node. Shared input
// wiring (cur/ids/wsel) so fused and separate see identical routing. Returns the host output.
template <typename BuildFn>
static std::vector<float> run_graph(WeightCtx & w, const std::vector<float> & cur_data,
                                    const std::vector<int32_t> & ids_data,
                                    const std::vector<float> & wsel_data, BuildFn build) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HID, 1, NTOK); ggml_set_input(cur);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, NTOK);      ggml_set_input(ids);
    ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, NTOK);   ggml_set_input(wsel);
    ggml_tensor * moe  = build(ctx, cur, ids, wsel);
    std::vector<float> out;
    if (moe) {
        ggml_set_output(moe);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe);
        ggml_gallocr_alloc_graph(galloc, gf);
        ggml_backend_tensor_set(cur,  cur_data.data(),  0, cur_data.size()  * sizeof(float));
        ggml_backend_tensor_set(ids,  ids_data.data(),  0, ids_data.size()  * sizeof(int32_t));
        ggml_backend_tensor_set(wsel, wsel_data.data(), 0, wsel_data.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        out.resize((size_t) HID * NTOK);
        ggml_backend_tensor_get(moe, out.data(), 0, out.size() * sizeof(float));
    }
    (void) w;
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return out;
}

// Allocate a fused weight set: gate_up [HID, 2*NFF, NEXP], down [NFF, HID, NEXP], from host bytes.
static void make_fused_weights(WeightCtx & w, ggml_tensor ** gate_up, ggml_tensor ** down,
                               const std::vector<float> & gate_up_data,
                               const std::vector<float> & down_data) {
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * 8;
    w.ctx = ggml_init(wp);
    *gate_up = ggml_new_tensor_3d(w.ctx, GGML_TYPE_F32, HID, 2 * NFF, NEXP);
    *down    = ggml_new_tensor_3d(w.ctx, GGML_TYPE_F32, NFF, HID, NEXP);
    w.buf = ggml_backend_alloc_ctx_tensors_from_buft(w.ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(*gate_up, gate_up_data.data(), 0, gate_up_data.size() * sizeof(float));
    ggml_backend_tensor_set(*down,    down_data.data(),    0, down_data.size()    * sizeof(float));
}

// Allocate a separate weight set from EXPLICIT gate/up host arrays [HID, NFF, NEXP] + down.
static void make_separate_weights(WeightCtx & w, ggml_tensor ** gate, ggml_tensor ** up,
                                  ggml_tensor ** down, const std::vector<float> & gate_data,
                                  const std::vector<float> & up_data,
                                  const std::vector<float> & down_data) {
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * 12;
    w.ctx = ggml_init(wp);
    *gate = ggml_new_tensor_3d(w.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    *up   = ggml_new_tensor_3d(w.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    *down = ggml_new_tensor_3d(w.ctx, GGML_TYPE_F32, NFF, HID, NEXP);
    w.buf = ggml_backend_alloc_ctx_tensors_from_buft(w.ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_tensor_set(*gate, gate_data.data(), 0, gate_data.size() * sizeof(float));
    ggml_backend_tensor_set(*up,   up_data.data(),   0, up_data.size()   * sizeof(float));
    ggml_backend_tensor_set(*down, down_data.data(), 0, down_data.size() * sizeof(float));
}

// The independent SEPARATE-path graph (mirrors llama-graph.cpp's non-fused branch op-for-op:
// up mul_mat_id, gate mul_mat_id, gated activation, down mul_mat_id, routing-weight combine).
static ggml_tensor * build_separate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up,
                                    ggml_tensor * down, ggml_tensor * cur, ggml_tensor * ids,
                                    ggml_tensor * wsel, Activation act) {
    ggml_tensor * u = ggml_mul_mat_id(ctx, up,   cur, ids);   // [NFF, K, NTOK]
    ggml_tensor * g = ggml_mul_mat_id(ctx, gate, cur, ids);   // [NFF, K, NTOK]
    ggml_tensor * a = act == Activation::Silu      ? ggml_swiglu_split(ctx, g, u)
                    : act == Activation::Gelu      ? ggml_geglu_split(ctx, g, u)
                    : act == Activation::Relu      ? ggml_reglu_split(ctx, g, u)
                                                   : ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
    ggml_tensor * d = ggml_mul_mat_id(ctx, down, a, ids);     // [HID, K, NTOK]
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i) {
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2],
                                              (size_t) i * weighted->nb[1]));
    }
    return ggml_cont(ctx, moe);
}

// slice gate_up [HID, 2*NFF, NEXP] host bytes into a [HID, NFF, NEXP] half. `second`=false -> the
// first NFF columns (ne[1] rows 0..NFF-1, "gate"); true -> the second NFF ("up"). Host layout is
// innermost ne[0]=HID, then ne[1], then ne[2]=NEXP.
static std::vector<float> slice_half(const std::vector<float> & gu, bool second) {
    std::vector<float> out((size_t) HID * NFF * NEXP);
    const int base = second ? NFF : 0;
    for (int e = 0; e < NEXP; ++e)
        for (int r = 0; r < NFF; ++r)
            for (int i = 0; i < HID; ++i)
                out[((size_t) e * NFF + r) * HID + i] =
                    gu[((size_t) e * (2 * NFF) + (base + r)) * HID + i];
    return out;
}

// De-interleave gate_up: pick columns base, base+2, base+4, ... (the WRONG-axis reference — an
// interleaved packing instead of contiguous halves). base=0 -> even cols, base=1 -> odd cols.
static std::vector<float> slice_interleaved(const std::vector<float> & gu, int base) {
    std::vector<float> out((size_t) HID * NFF * NEXP);
    for (int e = 0; e < NEXP; ++e)
        for (int r = 0; r < NFF; ++r)
            for (int i = 0; i < HID; ++i)
                out[((size_t) e * NFF + r) * HID + i] =
                    gu[((size_t) e * (2 * NFF) + (base + 2 * r)) * HID + i];
    return out;
}

static void oracle(const char * label, Activation act, uint32_t seed) {
    auto gu_data   = randf((size_t) HID * 2 * NFF * NEXP, seed + 1);
    auto down_data = randf((size_t) NFF * HID * NEXP,     seed + 2);
    auto cur_data  = randf((size_t) HID * NTOK,           seed + 3);
    auto wsel_data = randf((size_t) K * NTOK,             seed + 4);
    std::vector<int32_t> ids_data((size_t) K * NTOK);
    { std::mt19937 rng(seed + 5); for (auto & x : ids_data) x = (int32_t) (rng() % NEXP); }

    // --- fused path (the extension point under test) ---
    WeightCtx wf; ggml_tensor * gate_up = nullptr; ggml_tensor * fdown = nullptr;
    make_fused_weights(wf, &gate_up, &fdown, gu_data, down_data);
    std::string ferr;
    auto fused = run_graph(wf, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_fused_moe_graph(c, gate_up, fdown, cur, ids, wsel, act, HID, K, NTOK, &ferr);
        });
    CHECK(!fused.empty(), (std::string(label) + " fused graph built + computed").c_str());

    // --- separate reference on the SAME weights (gate=first half, up=second half) ---
    WeightCtx ws; ggml_tensor * g = nullptr; ggml_tensor * u = nullptr; ggml_tensor * sdown = nullptr;
    make_separate_weights(ws, &g, &u, &sdown, slice_half(gu_data, false), slice_half(gu_data, true), down_data);
    auto ref = run_graph(ws, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_separate(c, g, u, sdown, cur, ids, wsel, act);
        });

    // U-FUSED-1: BIT-EXACT parity (memcmp of the raw f32 bytes — not epsilon; the fused split is a
    // view of the separate matmul outputs, so the two are bit-identical or a bug is present).
    bool bitexact = fused.size() == ref.size() &&
                    std::memcmp(fused.data(), ref.data(), fused.size() * sizeof(float)) == 0;
    CHECK(bitexact, (std::string("U-FUSED-1 ") + label + " fused==separate (bit-exact oracle)").c_str());

    // U-FUSED-3 (gate/up swap): the reference with gate/up HALVES swapped must DIFFER from the fused
    // path (proves "first I cols = gate" is load-bearing, not an arbitrary convention).
    WeightCtx wsw; ggml_tensor * g2 = nullptr; ggml_tensor * u2 = nullptr; ggml_tensor * d2 = nullptr;
    make_separate_weights(wsw, &g2, &u2, &d2, slice_half(gu_data, true), slice_half(gu_data, false), down_data);
    auto swapped = run_graph(wsw, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_separate(c, g2, u2, d2, cur, ids, wsel, act);
        });
    CHECK(fused != swapped,
          (std::string("U-FUSED-3 ") + label + " fused != gate/up-swapped reference").c_str());

    // U-FUSED-4 (wrong axis): an INTERLEAVED (even/odd column) split instead of contiguous halves
    // must DIFFER from the fused path (proves the split AXIS/stride is load-bearing).
    WeightCtx wil; ggml_tensor * g3 = nullptr; ggml_tensor * u3 = nullptr; ggml_tensor * d3 = nullptr;
    make_separate_weights(wil, &g3, &u3, &d3, slice_interleaved(gu_data, 0), slice_interleaved(gu_data, 1), down_data);
    auto interleaved = run_graph(wil, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_separate(c, g3, u3, d3, cur, ids, wsel, act);
        });
    CHECK(fused != interleaved,
          (std::string("U-FUSED-4 ") + label + " fused != interleaved (wrong-axis) reference").c_str());
}

// U-FUSED-2 (view-split): a fused graph with the gate/up VIEWS SWAPPED must differ from the correct
// fused path (the view OFFSETS are load-bearing). Built inline so we control the offsets directly.
static ggml_tensor * build_fused_view_swapped(ggml_context * ctx, ggml_tensor * gate_up,
                                              ggml_tensor * down, ggml_tensor * cur,
                                              ggml_tensor * ids, ggml_tensor * wsel, Activation act) {
    ggml_tensor * go = ggml_mul_mat_id(ctx, gate_up, cur, ids);
    const int64_t n_ff = go->ne[0] / 2;
    // SWAPPED: gate <- second half, up <- first half (the bug this negative guards).
    ggml_tensor * gate = ggml_view_3d(ctx, go, n_ff, go->ne[1], go->ne[2], go->nb[1], go->nb[2],
                                      (size_t) n_ff * go->nb[0]);
    ggml_tensor * up   = ggml_view_3d(ctx, go, n_ff, go->ne[1], go->ne[2], go->nb[1], go->nb[2], 0);
    ggml_tensor * a = act == Activation::Silu ? ggml_swiglu_split(ctx, gate, up)
                                              : ggml_geglu_split(ctx, gate, up);
    ggml_tensor * d = ggml_mul_mat_id(ctx, down, a, ids);
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2],
                                             (size_t) i * weighted->nb[1]));
    return ggml_cont(ctx, moe);
}

static void view_split_negative(uint32_t seed) {
    auto gu_data   = randf((size_t) HID * 2 * NFF * NEXP, seed + 1);
    auto down_data = randf((size_t) NFF * HID * NEXP,     seed + 2);
    auto cur_data  = randf((size_t) HID * NTOK,           seed + 3);
    auto wsel_data = randf((size_t) K * NTOK,             seed + 4);
    std::vector<int32_t> ids_data((size_t) K * NTOK);
    { std::mt19937 rng(seed + 5); for (auto & x : ids_data) x = (int32_t) (rng() % NEXP); }

    WeightCtx wf; ggml_tensor * gate_up = nullptr; ggml_tensor * fdown = nullptr;
    make_fused_weights(wf, &gate_up, &fdown, gu_data, down_data);
    std::string ferr;
    auto correct = run_graph(wf, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_fused_moe_graph(c, gate_up, fdown, cur, ids, wsel, Activation::Silu, HID, K, NTOK, &ferr);
        });
    WeightCtx wf2; ggml_tensor * gate_up2 = nullptr; ggml_tensor * fdown2 = nullptr;
    make_fused_weights(wf2, &gate_up2, &fdown2, gu_data, down_data);
    auto swapped = run_graph(wf2, cur_data, ids_data, wsel_data,
        [&](ggml_context * c, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel) {
            return build_fused_view_swapped(c, gate_up2, fdown2, cur, ids, wsel, Activation::Silu);
        });
    CHECK(!correct.empty() && correct != swapped,
          "U-FUSED-2 view-split: swapping the gate/up VIEW offsets changes the output (offsets load-bearing)");
}

int main() {
    // U-FUSED-1/3/4 across the gated activation family the fused path supports.
    oracle("silu",       Activation::Silu,      100);
    oracle("gelu",       Activation::Gelu,      200);
    oracle("relu",       Activation::Relu,      300);
    oracle("swiglu_oai", Activation::SwigluOai, 400);

    // U-FUSED-2: the view offsets are load-bearing.
    view_split_negative(500);

    // U-FUSED-5: relu_sqr (structurally ungated) has no fused form — the builder refuses it.
    {
        auto gu   = randf((size_t) HID * 2 * NFF * NEXP, 601);
        auto down = randf((size_t) NFF * HID * NEXP,     602);
        WeightCtx wf; ggml_tensor * gate_up = nullptr; ggml_tensor * fdown = nullptr;
        make_fused_weights(wf, &gate_up, &fdown, gu, down);
        ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
        gp.mem_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HID, 1, NTOK);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, NTOK);
        ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, NTOK);
        std::string err;
        ggml_tensor * moe = build_fused_moe_graph(ctx, gate_up, fdown, cur, ids, wsel,
                                                  Activation::ReluSqr, HID, K, NTOK, &err);
        CHECK(moe == nullptr, "U-FUSED-5 relu_sqr fused -> refused (nullptr)");
        CHECK(err.find("relu_sqr") != std::string::npos || err.find("ungated") != std::string::npos,
              "U-FUSED-5 refusal names relu_sqr/ungated");
        ggml_free(ctx);
    }

    if (g_fail) { std::fprintf(stderr, "test-ff-kggml-fused: %d CHECK(s) failed\n", g_fail); return 1; }
    std::fprintf(stdout, "test-ff-kggml-fused: all fused-oracle checks passed\n");
    return 0;
}
