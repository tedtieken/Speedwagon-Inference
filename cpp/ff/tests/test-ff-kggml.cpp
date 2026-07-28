// SPDX-License-Identifier: MIT
// T23 ff_kggml unit tier (hld D2 / test-plan §U). One binary, subtest-dispatched so ctest
// registers distinct names test-ff-kggml-{load,byteident,golden,reject,smoke}:
//
//   test-ff-kggml <subtest> <shards-root> [source-gguf]
//
//   load       U-1  loader byte-equality: assembled 3-D tensor bytes == source-gguf targeted slab
//                    (needs the source gguf; resident nbytes == Σ quantized shard bytes always).
//   byteident  U-2  handler payload byte== an INDEPENDENT in-test replay graph; thread-invariance
//                    {1,8,16}; n_tokens {1,17}; plain-vs-repack delta RECORDED (D2 discriminator).
//   golden     U-3  payload vs kcpp::compute fp32 within the quant-dequant band (independent
//                    ancestry — kggml/replay share it, kcpp does not).
//   reject     U-4  ragged equality plus branch-routed negatives (PN-6 can-fail): malformed order,
//                    duplicate/bounds/absent expert, nonfinite weight, hidden mismatch, bad frames.
//   smoke      U-5  describe body carries backend_kind: ggml_cpu / compute_kind: k_ggml; a valid
//                    expert_compute returns a 2-frame full-size response.
//
// Real-artifact test (bench-ff-kggml precedent): SKIPs (rc 77, ctest SKIP_RETURN_CODE) when the
// staged shards are absent, like the kcpp load test's fixture gating.

#include "ff/kggml.h"
#include "ff/kcpp.h"
#include "ff/profile_handlers.h"
#include "ff/reop_wire.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using ff::kggml::ExpertSet;
using ff::kggml::BufferMode;

static const int TEST_LAYER = 10;
static const int N_EXPERTS  = 16;   // resident subset for the unit tier (fast: ~33 MB)

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static bool shards_present(const std::string & root) {
    std::string p = root + "/model-layer-" + std::to_string(TEST_LAYER) + "-expert-0.q4_k_m.gguf_ff";
    FILE * f = std::fopen(p.c_str(), "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

static std::vector<std::pair<int,int>> pairs_layer(int L, int n) {
    std::vector<std::pair<int,int>> v;
    for (int e = 0; e < n; ++e) v.push_back({L, e});
    return v;
}

// Deterministic activation for a request [hidden x n_tokens] (col-major = [token][hidden]).
static std::vector<float> make_activation(int hidden, int n_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> a((size_t) hidden * n_tokens);
    for (auto & x : a) x = u(rng);
    return a;
}

// Build a valid token-major/rank-order SoA over resident experts [0, N_EXPERTS): each token picks
// k distinct experts (t+j)%N. weight varied but positive.
static void make_soa(int n_tokens, int k, int n_present,
                     std::vector<uint32_t> * tok, std::vector<uint32_t> * eid, std::vector<float> * w) {
    tok->clear(); eid->clear(); w->clear();
    for (int t = 0; t < n_tokens; ++t) {
        for (int j = 0; j < k; ++j) {
            tok->push_back((uint32_t) t);
            eid->push_back((uint32_t) ((t + j) % n_present));
            w->push_back(0.05f + 0.1f * (float) j + 0.01f * (float) t);
        }
    }
}

// Independent replay of the mirror graph (written separately from kggml::compute_request — the U-2
// anti-regression reference). Reads the resident tensors directly.
static std::vector<float> replay(const ExpertSet & es, int layer, int hidden, int n_ff,
                                 const std::vector<float> & act, int n_tokens,
                                 const std::vector<uint32_t> & eid, const std::vector<float> & w,
                                 int k, int threads) {
    const ff::kggml::LayerTensors * lt = es.get(layer);
    std::vector<int32_t> ids((size_t) k * n_tokens);
    std::vector<float>   wsel((size_t) k * n_tokens);
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            size_t a = (size_t) t * k + j;
            ids[a]  = lt->slot_of_expert[eid[a]];
            wsel[a] = w[a];
        }
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, threads);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * (size_t)(4 * k + 48) + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, n_tokens); ggml_set_input(cur);
    ggml_tensor * idt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens); ggml_set_input(idt);
    ggml_tensor * wst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens); ggml_set_input(wst);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, lt->up,   cur, idt);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, lt->gate, cur, idt);
    ggml_tensor * a2   = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * dn   = ggml_mul_mat_id(ctx, lt->down, a2, idt);
    ggml_tensor * wgt  = ggml_mul(ctx, dn, wst);
    ggml_tensor * moe  = ggml_view_2d(ctx, wgt, hidden, n_tokens, wgt->nb[2], 0);
    for (int i = 1; i < k; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, wgt, hidden, n_tokens, wgt->nb[2], (size_t) i * wgt->nb[1]));
    moe = ggml_cont(ctx, moe); ggml_set_output(moe);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe);
    ggml_gallocr_alloc_graph(galloc, gf);
    ggml_backend_tensor_set(cur, act.data(), 0, act.size() * sizeof(float));
    ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(wst, wsel.data(), 0, wsel.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) hidden * n_tokens);
    ggml_backend_tensor_get(moe, out.data(), 0, out.size() * sizeof(float));
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return out;
}

// Read the source-gguf targeted slab for blk.{L}.ffn_{which}_exps.weight, first `n` experts.
static bool source_slab(const std::string & gguf, int L, const char * which, int n,
                        std::vector<uint8_t> * out) {
    ggml_context * meta = nullptr;
    gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
    gguf_context * gg = gguf_init_from_file(gguf.c_str(), ip);
    if (!gg) return false;
    char name[128]; std::snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", L, which);
    int64_t idx = gguf_find_tensor(gg, name);
    bool ok = false;
    if (idx >= 0) {
        ggml_tensor * t = ggml_get_tensor(meta, name);
        size_t per_expert = ggml_nbytes(t) / (size_t) t->ne[2];   // ne[2] = 256 experts
        size_t off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, idx);
        out->resize(per_expert * (size_t) n);
        FILE * f = std::fopen(gguf.c_str(), "rb");
        if (f) {
            if (std::fseek(f, (long) off, SEEK_SET) == 0 &&
                std::fread(out->data(), 1, out->size(), f) == out->size()) ok = true;
            std::fclose(f);
        }
    }
    gguf_free(gg); if (meta) ggml_free(meta);
    return ok;
}

// Build a 5-frame expert_compute request from a header + SoA.
static ff::profile::Frames make_request(uint32_t layer, uint32_t n_tokens, uint32_t hidden,
                                        const std::vector<float> & act,
                                        const std::vector<uint32_t> & tok,
                                        const std::vector<uint32_t> & eid,
                                        const std::vector<float> & w) {
    ff::reop::Header h;
    h.verb = ff::reop::VERB_EXPERT_COMPUTE; h.activation_dtype = ff::reop::DTYPE_FP32;
    h.layer_idx = layer; h.n_tokens = n_tokens; h.hidden_dim = hidden;
    h.n_assignments = (uint32_t) tok.size();
    ff::profile::Frame f0(ff::reop::HEADER_SIZE);
    ff::reop::pack_header(h, f0.data());
    auto bytes = [](const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p; return ff::profile::Frame(b, b + n);
    };
    ff::profile::Frames req;
    req.push_back(std::move(f0));
    req.push_back(bytes(act.data(), act.size() * sizeof(float)));
    req.push_back(bytes(tok.data(), tok.size() * sizeof(uint32_t)));
    req.push_back(bytes(eid.data(), eid.size() * sizeof(uint32_t)));
    req.push_back(bytes(w.data(),   w.size()   * sizeof(float)));
    return req;
}

static std::vector<float> handler_payload(const ff::profile::Handler & H, const ff::profile::Frames & req) {
    ff::profile::HandlerResult r = H.handle_expert_compute(req);
    if (r.is_error || r.frames.size() != 2) return {};
    const ff::profile::Frame & p = r.frames[1];
    std::vector<float> out(p.size() / sizeof(float));
    std::memcpy(out.data(), p.data(), p.size());
    return out;
}

static bool per_token_reference(const ExpertSet & es, ff::kggml::Compute & compute,
                                int layer, int hidden, const std::vector<float> & activation,
                                int n_tokens, const std::vector<uint32_t> & token_idx,
                                const std::vector<uint32_t> & expert_id,
                                const std::vector<float> & weight,
                                std::vector<float> * out, std::string * err) {
    out->assign((size_t) n_tokens * hidden, 0.0f);
    size_t begin = 0;
    for (int t = 0; t < n_tokens; ++t) {
        while (begin < token_idx.size() && token_idx[begin] < (uint32_t) t) { ++begin; }
        size_t end = begin;
        while (end < token_idx.size() && token_idx[end] == (uint32_t) t) { ++end; }
        if (end != begin) {
            std::vector<uint32_t> local_token(end - begin, 0);
            if (!ff::kggml::compute_request(es, compute, layer,
                                            activation.data() + (size_t) t * hidden, 1, hidden,
                                            local_token.data(), expert_id.data() + begin,
                                            weight.data() + begin, (int) (end - begin),
                                            out->data() + (size_t) t * hidden, err)) {
                return false;
            }
        }
        begin = end;
    }
    return begin == token_idx.size();
}

static bool row_is_positive_zero_bytes(const std::vector<float> & out, int row, int hidden) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(out.data() + (size_t) row * hidden);
    for (size_t i = 0; i < (size_t) hidden * sizeof(float); ++i) {
        if (p[i] != 0) { return false; }
    }
    return true;
}

// ---- subtests ----

static int sub_load(const std::string & root, const std::string & src) {
    ExpertSet es; std::string err;
    CHECK(es.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Plain, &err), "plain load");
    if (g_fail) { std::fprintf(stderr, "load err: %s\n", err.c_str()); return g_fail; }
    CHECK(es.hidden() == 2048 && es.inter() == 512, "hidden/inter");
    // resident nbytes == Σ quantized shard bytes (16*(589824+589824+860160)).
    size_t want = (size_t) N_EXPERTS * (589824 + 589824 + 860160);
    CHECK(es.nbytes_resident() == want, "resident nbytes == Σ quantized bytes (NOT fp32)");
    // U-1 loader byte-equality vs source-gguf slab (gate/up/down), if the source gguf is provided.
    if (!src.empty()) {
        const char * which[3] = { "gate", "up", "down" };
        for (int wi = 0; wi < 3; ++wi) {
            std::vector<uint8_t> resident, slab;
            std::string e2;
            bool rok = es.debug_read_layer_bytes(TEST_LAYER, wi, &resident, &e2);
            bool sok = source_slab(src, TEST_LAYER, which[wi], N_EXPERTS, &slab);
            CHECK(rok && sok && resident.size() == slab.size() &&
                  std::memcmp(resident.data(), slab.data(), slab.size()) == 0,
                  (std::string("U-1 assembled bytes == source slab: ") + which[wi]).c_str());
        }
    } else {
        std::fprintf(stdout, "SKIP-DECLARED: U-1 source-slab compare (no source gguf arg)\n");
    }
    return g_fail;
}

static int sub_byteident(const std::string & root) {
    std::string err;
    ExpertSet plain; CHECK(plain.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Plain, &err), "plain load");
    ExpertSet repack; CHECK(repack.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Repack, &err), "repack load");
    if (g_fail) { std::fprintf(stderr, "load err: %s\n", err.c_str()); return g_fail; }
    std::fprintf(stdout, "repack_available=%s\n", repack.repack_available() ? "true" : "false");
    const int k = 8;
    for (int n_tokens : { 1, 17 }) {
        auto act = make_activation(2048, n_tokens, 100 + n_tokens);
        std::vector<uint32_t> tok, eid; std::vector<float> w;
        make_soa(n_tokens, k, N_EXPERTS, &tok, &eid, &w);
        auto req = make_request(TEST_LAYER, n_tokens, 2048, act, tok, eid, w);
        // independent replay reference (threads=8).
        auto ref = replay(plain, TEST_LAYER, 2048, 512, act, n_tokens, eid, w, k, 8);
        std::vector<float> base;
        for (int threads : { 1, 8, 16 }) {
            ff::profile::Handler H = ff::profile::Handler::make_ggml(plain, threads, "u2");
            auto got = handler_payload(H, req);
            CHECK(got.size() == ref.size(), "payload sized");
            bool eq_ref = got == ref;
            CHECK(eq_ref, (std::string("U-2 handler==independent replay n_tokens=") + std::to_string(n_tokens)
                          + " threads=" + std::to_string(threads)).c_str());
            if (threads == 1) base = got;
            else CHECK(got == base, (std::string("U-2 thread-count invariance n_tokens=") + std::to_string(n_tokens)
                                    + " threads=" + std::to_string(threads)).c_str());
        }
        // plain-vs-repack delta RECORDED (equal or not — the head-matching discriminator, D2).
        ff::profile::Handler Hp = ff::profile::Handler::make_ggml(plain, 8, "u2p");
        ff::profile::Handler Hr = ff::profile::Handler::make_ggml(repack, 8, "u2r");
        auto gp = handler_payload(Hp, req);
        auto gr = handler_payload(Hr, req);
        double maxd = 0; for (size_t i = 0; i < gp.size() && i < gr.size(); ++i) maxd = std::max(maxd, (double) std::fabs(gp[i]-gr[i]));
        std::fprintf(stdout, "RECORD: plain-vs-repack max|delta| n_tokens=%d = %.3e (byte-equal=%s)\n",
                     n_tokens, maxd, (gp == gr ? "true" : "false"));
    }
    return g_fail;
}

static int sub_golden(const std::string & root) {
    std::string err;
    ExpertSet es; CHECK(es.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Plain, &err), "load");
    ff::kcpp::ExpertSet kc; CHECK(kc.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), &err), "kcpp load");
    if (g_fail) { std::fprintf(stderr, "err: %s\n", err.c_str()); return g_fail; }
    const int n_tokens = 3, k = 8;
    auto act = make_activation(2048, n_tokens, 7);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(n_tokens, k, N_EXPERTS, &tok, &eid, &w);
    auto req = make_request(TEST_LAYER, n_tokens, 2048, act, tok, eid, w);
    ff::profile::Handler H = ff::profile::Handler::make_ggml(es, 8, "u3");
    auto got = handler_payload(H, req);
    std::vector<float> ref((size_t) n_tokens * 2048);
    CHECK(ff::kcpp::compute(kc, TEST_LAYER, act.data(), n_tokens, 2048, tok.data(), eid.data(), w.data(),
                            (int) tok.size(), ref.data(), 8, &err), "kcpp compute");
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { double d = got[i]-ref[i]; num += d*d; den += (double) ref[i]*ref[i]; }
    double rel_l2 = den > 0 ? std::sqrt(num/den) : 0;
    std::fprintf(stdout, "U-3 rel_l2(ggml-Q4 vs kcpp-fp32) = %.3e\n", rel_l2);
    CHECK(rel_l2 < 0.05, "U-3 within quant-dequant band (rel_l2 < 5e-2)");
    return g_fail;
}

static int sub_reject(const std::string & root) {
    std::string err;
    ExpertSet es; CHECK(es.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Plain, &err), "load");
    if (g_fail) { std::fprintf(stderr, "err: %s\n", err.c_str()); return g_fail; }
    ff::profile::Handler H = ff::profile::Handler::make_ggml(es, 8, "u4");
    ff::kggml::Compute reference_compute(8);

    auto check_ragged = [&](const char * label, int n_tokens,
                            const std::vector<uint32_t> & tok,
                            const std::vector<uint32_t> & eid,
                            const std::vector<float> & w,
                            const std::vector<int> & zero_rows,
                            bool test_forced_reuse) {
        auto act = make_activation(2048, n_tokens, 1000 + n_tokens + (int) tok.size());
        auto req = make_request(TEST_LAYER, n_tokens, 2048, act, tok, eid, w);
        ff::kggml::reset_dispatch_witness();
        auto got = handler_payload(H, req);
        const auto witness = ff::kggml::dispatch_witness();
        CHECK(witness.mirror_count + witness.reuse_count == 1,
              (std::string(label) + " records one logical dispatch witness").c_str());
        std::vector<float> ref;
        bool ref_ok = per_token_reference(es, reference_compute, TEST_LAYER, 2048, act, n_tokens,
                                          tok, eid, w, &ref, &err);
        const bool outputs_ok = ref_ok && got == ref;
        CHECK(outputs_ok, (std::string(label) + " equals concatenated one-token calls").c_str());
        if (!outputs_ok) { return; }
        for (int row : zero_rows) {
            CHECK(row_is_positive_zero_bytes(got, row, 2048),
                  (std::string(label) + " zero-owned row is exact +0").c_str());
        }
        if (test_forced_reuse) {
            setenv("FF_KGGML_FORCE_REUSE", "1", 1);
            ff::kggml::reset_dispatch_witness();
            auto forced = handler_payload(H, req);
            const auto forced_witness = ff::kggml::dispatch_witness();
            unsetenv("FF_KGGML_FORCE_REUSE");
            CHECK(forced == got, (std::string(label) + " forced-reuse equals mirror bytes").c_str());
            CHECK(forced_witness.reuse_count == 1 && forced_witness.mirror_count == 0,
                  (std::string(label) + " forced-reuse witness counted once").c_str());
        }
    };

    check_ragged("U-4 [2,1]", 2,
                 {0, 0, 1}, {0, 1, 2}, {0.1f, 0.2f, 0.3f}, {}, true);
    check_ragged("U-4 [2,0,1]", 3,
                 {0, 0, 2}, {0, 1, 2}, {0.1f, 0.2f, 0.3f}, {1}, true);
    check_ragged("U-4 [1,3,2,3,0]", 5,
                 {0, 1, 1, 1, 2, 2, 3, 3, 3},
                 {0, 1, 2, 3, 4, 5, 6, 7, 8},
                 {0.1f, 0.11f, 0.12f, 0.13f, 0.2f, 0.21f, 0.3f, 0.31f, 0.32f},
                 {4}, true);
    check_ragged("U-4 missing leading/interior/trailing", 5,
                 {1, 1, 3}, {0, 1, 2}, {0.1f, 0.2f, 0.3f}, {0, 2, 4}, false);
    check_ragged("U-4 same expert distinct tokens", 3,
                 {0, 2}, {3, 3}, {0.1f, 0.2f}, {1}, false);

    auto act = make_activation(2048, 2, 1);
    auto expect_error = [&](const char * label, const std::vector<uint32_t> & tok,
                            const std::vector<uint32_t> & eid, const std::vector<float> & w) {
        auto req = make_request(TEST_LAYER, 2, 2048, act, tok, eid, w);
        CHECK(H.handle_expert_compute(req).is_error, label);
    };
    expect_error("U-4 decreasing/interleaved token order -> error",
                 {0, 1, 0, 1}, {0, 1, 2, 3}, {0.1f, 0.2f, 0.3f, 0.4f});
    expect_error("U-4 duplicate (token,expert) -> error",
                 {0, 0, 1}, {2, 2, 3}, {0.1f, 0.2f, 0.3f});
    expect_error("U-4 high-bit token -> error",
                 {0, std::numeric_limits<uint32_t>::max()}, {0, 1}, {0.1f, 0.2f});
    expect_error("U-4 absent expert slot -> error",
                 {0, 0, 1, 1}, {0, 999, 2, 3}, {0.1f, 0.2f, 0.3f, 0.4f});
    expect_error("U-4 nonfinite weight -> error",
                 {0, 1}, {0, 1}, {0.1f, std::numeric_limits<float>::infinity()});

    {
        auto badact = make_activation(1024, 2, 1);
        std::vector<uint32_t> tok = {0,0,1,1}, eid = {0,1,2,3};
        std::vector<float> w = {0.1f,0.2f,0.3f,0.4f};
        auto req = make_request(TEST_LAYER, 2, 1024, badact, tok, eid, w);
        CHECK(H.handle_expert_compute(req).is_error, "U-4 hidden mismatch -> error frame");
    }
    {
        std::vector<uint32_t> tok = {0,0,1,1}, eid = {0,1,2,3};
        std::vector<float> w = {0.1f,0.2f,0.3f,0.4f};
        auto req = make_request(TEST_LAYER, 2, 2048, act, tok, eid, w);
        req.pop_back();
        CHECK(H.handle_expert_compute(req).is_error, "U-4 bad frame count -> error frame");
    }
    {
        std::vector<float> out(4096, 1.0f);
        ff::kggml::Compute compute(8);
        CHECK(!ff::kggml::compute_request(es, compute, TEST_LAYER, act.data(), 2, 2048,
                                          nullptr, nullptr, nullptr, 0, out.data(), &err),
              "U-4 globally empty owner leg -> direct rejection");
    }

    for (int repetition = 0; repetition < 5; ++repetition) {
        check_ragged("U-4 repeated mixed shapes", repetition % 2 ? 3 : 2,
                     repetition % 2 ? std::vector<uint32_t>{0, 0, 2}
                                    : std::vector<uint32_t>{0, 0, 1},
                     {0, 1, 2}, {0.1f, 0.2f, 0.3f}, repetition % 2 ? std::vector<int>{1}
                                                                    : std::vector<int>{}, false);
    }

    {
        std::vector<uint32_t> tok, eid; std::vector<float> w;
        make_soa(2, 8, N_EXPERTS, &tok, &eid, &w);
        auto req = make_request(TEST_LAYER, 2, 2048, act, tok, eid, w);
        ff::kggml::reset_dispatch_witness();
        auto res = H.handle_expert_compute(req);
        const auto witness = ff::kggml::dispatch_witness();
        CHECK(!res.is_error && res.frames.size() == 2, "U-4 uniform positive control succeeds");
        CHECK(witness.mirror_count == 1 && witness.reuse_count == 0,
              "U-4 uniform path remains one direct graph/witness");
    }
    return g_fail;
}

static int sub_smoke(const std::string & root) {
    std::string err;
    ExpertSet es; CHECK(es.load(root, "q4_k_m", pairs_layer(TEST_LAYER, N_EXPERTS), BufferMode::Plain, &err), "load");
    if (g_fail) { std::fprintf(stderr, "err: %s\n", err.c_str()); return g_fail; }
    ff::profile::Handler H = ff::profile::Handler::make_ggml(es, 8, "u5");
    // describe carries the D5 registration name.
    ff::reop::Header dh; dh.verb = ff::reop::VERB_DESCRIBE;
    ff::profile::Frame f0(ff::reop::HEADER_SIZE); ff::reop::pack_header(dh, f0.data());
    ff::profile::Frames dreq; dreq.push_back(f0);
    auto dr = H.handle_describe(dreq);
    std::string body(dr.frames.at(1).begin(), dr.frames.at(1).end());
    CHECK(body.find("backend_kind: ggml_cpu") != std::string::npos, "U-5 describe backend_kind: ggml_cpu");
    CHECK(body.find("compute_kind: k_ggml") != std::string::npos, "U-5 describe compute_kind: k_ggml");
    // valid expert_compute -> 2-frame full-size response.
    auto act = make_activation(2048, 1, 3);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(1, 8, N_EXPERTS, &tok, &eid, &w);
    auto req = make_request(TEST_LAYER, 1, 2048, act, tok, eid, w);
    auto res = H.handle_expert_compute(req);
    CHECK(!res.is_error && res.frames.size() == 2 && res.frames[1].size() == 2048 * sizeof(float),
          "U-5 expert_compute 2-frame full-size response");
    return g_fail;
}

// Diagnostic (OQ-3 / hld D6): time compute_request in isolation (single process, no transport)
// so the per-request worker cost is separated from head/transport contention. Loads the FULL
// 256-expert layer (the measurement topology) so mul_mat_id indexes into a real 256-slot tensor.
static int sub_bench(const std::string & root, int n_experts_full, int threads, int iters, int n_tokens) {
    std::string err;
    ExpertSet es;
    if (!es.load(root, "q4_k_m", pairs_layer(TEST_LAYER, n_experts_full), ff::kggml::BufferMode::Repack, &err)) {
        std::fprintf(stderr, "load err: %s\n", err.c_str()); return 1;
    }
    ff::kggml::Compute cmp(threads);
    const int k = 8;
    auto act = make_activation(2048, n_tokens, 42);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(n_tokens, k, n_experts_full, &tok, &eid, &w);
    std::vector<float> out((size_t) 2048 * n_tokens);
    auto ms_now = []{ return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (int i = 0; i < 32; ++i)   // warmup
        ff::kggml::compute_request(es, cmp, TEST_LAYER, act.data(), n_tokens, 2048,
                                   tok.data(), eid.data(), w.data(), (int) tok.size(), out.data(), &err);
    double t0 = ms_now();
    for (int i = 0; i < iters; ++i) {
        // re-randomize ids per iter (DRAM-stream honesty, bench precedent) — pick fresh experts.
        make_soa(n_tokens, k, n_experts_full, &tok, &eid, &w);
        for (int j = 0; j < k; ++j) eid[j] = (uint32_t) ((eid[j] * 7 + i * 13) % n_experts_full);
        ff::kggml::compute_request(es, cmp, TEST_LAYER, act.data(), n_tokens, 2048,
                                   tok.data(), eid.data(), w.data(), (int) tok.size(), out.data(), &err);
    }
    double dt = (ms_now() - t0) / iters;
    std::fprintf(stdout, "BENCH compute_request: layer %d, %d experts resident, threads=%d, "
                 "n_tokens=%d k=8 -> %.4f ms/call (%d iters)\n", TEST_LAYER, n_experts_full, threads, n_tokens, dt, iters);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <subtest> <shards-root> [source-gguf|threads]\n", argv[0]); return 2; }
    std::string sub = argv[1], root = argv[2], src = argc > 3 ? argv[3] : "";
    if (sub == "bench") {
        int threads = argc > 3 ? std::atoi(argv[3]) : 16;
        int nexp = argc > 4 ? std::atoi(argv[4]) : 256;
        int iters = argc > 5 ? std::atoi(argv[5]) : 500;
        int n_tokens = argc > 6 ? std::atoi(argv[6]) : 1;
        if (!shards_present(root)) { std::fprintf(stdout, "SKIP-DECLARED: shards absent\n"); return 77; }
        return sub_bench(root, nexp, threads, iters, n_tokens);
    }
    if (!shards_present(root)) {
        std::fprintf(stdout, "SKIP-DECLARED: shards absent under %s (real-artifact test, bench precedent)\n", root.c_str());
        return 77;   // ctest SKIP_RETURN_CODE
    }
    int rc = 0;
    if      (sub == "load")      rc = sub_load(root, src);
    else if (sub == "byteident") rc = sub_byteident(root);
    else if (sub == "golden")    rc = sub_golden(root);
    else if (sub == "reject")    rc = sub_reject(root);
    else if (sub == "smoke")     rc = sub_smoke(root);
    else { std::fprintf(stderr, "unknown subtest %s\n", sub.c_str()); return 2; }
    std::fprintf(stdout, "%s: %s (%d failures)\n", sub.c_str(), rc == 0 ? "PASS" : "FAIL", rc);
    return rc == 0 ? 0 : 1;
}
