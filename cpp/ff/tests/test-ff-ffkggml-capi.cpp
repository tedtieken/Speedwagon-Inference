// SPDX-License-Identifier: MIT
// U-FACADE (todo-2-15, test-plan §U) — libffkggml C ABI round-trip + numeric transparency.
//
//   test-ff-ffkggml-capi <shards-root>
//
// Loads a staged expert set through the extern "C" facade (ffkggml_load), reads back
// hidden/inter/nbytes_resident/repack_available/loaded_pairs, runs one ffkggml_compute, and
// compares its `out` BIT-IDENTICALLY to a direct ff::kggml::compute_request on the same
// inputs — proving the facade/ctypes boundary is numerically transparent (the U-BACKEND /
// G-BYTE precedent leans on this). Also drives the error paths (null handle, bad n_pairs,
// structural compute violation) to prove they return nonzero+errbuf rather than throw.
//
// Real-artifact test (bench-ff-kggml / T23 precedent): SKIPs (rc 77, ctest SKIP_RETURN_CODE)
// when the staged shards are absent. Reuses FF_T23_SHARDS.

#include "ff/ffkggml_capi.h"
#include "ff/kggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int TEST_LAYER = 10;
static const int N_EXPERTS  = 16;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static bool shards_present(const std::string& root) {
    std::string p = root + "/model-layer-" + std::to_string(TEST_LAYER) + "-expert-0.q4_k_m.gguf_ff";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

static std::vector<float> make_activation(int hidden, int n_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> a((size_t) hidden * n_tokens);
    for (auto& x : a) x = u(rng);
    return a;
}

// token-major / rank-order SoA over resident experts [0, N): each token picks k distinct.
static void make_soa(int n_tokens, int k, int n_present,
                     std::vector<uint32_t>* tok, std::vector<uint32_t>* eid, std::vector<float>* w) {
    tok->clear(); eid->clear(); w->clear();
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            tok->push_back((uint32_t) t);
            eid->push_back((uint32_t) ((t + j) % n_present));
            w->push_back(0.05f + 0.1f * (float) j + 0.01f * (float) t);
        }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <shards-root>\n", argv[0]); return 2; }
    std::string root = argv[1];

    // todo-2-20f G3: the dispatch witness crosses the C ABI (no set/shards needed — it is
    // process-global). Prove ffkggml_dispatch_witness_json + reset round-trip through the facade,
    // so "never silent / stats-describe surface" is TRUE at the boundary the claim names.
    {
        ffkggml_reset_dispatch_witness();
        char wj[256] = {0};
        int need = ffkggml_dispatch_witness_json(nullptr, 0);
        int got  = ffkggml_dispatch_witness_json(wj, (int) sizeof wj);
        CHECK(need > 0 && got == need, "U-CAPI-WITNESS dispatch_witness_json sizes + fills");
        CHECK(std::strstr(wj, "\"mirror_count\":0") && std::strstr(wj, "\"reuse_count\":0") &&
              std::strstr(wj, "\"last_reuse\":false"),
              "U-CAPI-WITNESS dispatch_witness_json renders the zeroed witness across the ABI");
    }

    if (!shards_present(root)) {
        std::fprintf(stdout, "SKIP-DECLARED: shards absent under %s (real-artifact test)\n", root.c_str());
        return 77;
    }

    char errbuf[512];

    // --- error paths first (no set required) ---------------------------------
    {
        int32_t L = TEST_LAYER, E = 0;
        ffkggml_set* bad = ffkggml_load(nullptr, "q4_k_m", &L, &E, 1, 1, errbuf, sizeof errbuf);
        CHECK(bad == nullptr, "null root -> NULL + errbuf (no throw across ABI)");
    }
    // U-CAPI-ACT (todo-2-4): null handle -> -1 (before any real load).
    CHECK(ffkggml_activation_fn(nullptr) == -1, "U-CAPI-ACT null handle -> -1");

    // --- load via the facade -------------------------------------------------
    std::vector<int32_t> layers(N_EXPERTS, TEST_LAYER), experts(N_EXPERTS);
    for (int e = 0; e < N_EXPERTS; ++e) experts[e] = e;
    ffkggml_set* set = ffkggml_load(root.c_str(), "q4_k_m", layers.data(), experts.data(),
                                    N_EXPERTS, /*repack=*/1, errbuf, sizeof errbuf);
    CHECK(set != nullptr, "facade load (repack)");
    if (!set) { std::fprintf(stderr, "load err: %s\n", errbuf); return 1; }

    CHECK(ffkggml_hidden(set) == 2048 && ffkggml_inter(set) == 512, "facade hidden/inter");
    // U-CAPI-ACT (todo-2-4): the gate21 shards are qwen35moe (silu) -> enum 0.
    CHECK(ffkggml_activation_fn(set) == 0, "U-CAPI-ACT loaded set activation_fn == 0 (silu)");
    int64_t want = (int64_t) N_EXPERTS * (589824 + 589824 + 860160);
    CHECK(ffkggml_nbytes_resident(set) == want, "facade nbytes_resident == Σ quantized bytes");

    int n_pairs = ffkggml_loaded_pairs(set, nullptr, nullptr, 0);
    CHECK(n_pairs == N_EXPERTS, "facade loaded_pairs count");
    std::vector<int32_t> ol(n_pairs), oe(n_pairs);
    int got = ffkggml_loaded_pairs(set, ol.data(), oe.data(), n_pairs);
    bool pairs_ok = (got == N_EXPERTS);
    for (int i = 0; i < n_pairs && pairs_ok; ++i) pairs_ok = (ol[i] == TEST_LAYER && oe[i] == i);
    CHECK(pairs_ok, "facade loaded_pairs enumerates (layer,expert) ascending");

    // --- numeric transparency: facade == direct compute_request (bit-identical; the assert
    //     is float value-equality (vector<float> operator==), not memcmp — equivalent in
    //     substance for this same-engine comparison: -0.0/+0.0 alias would pass, NaN fail) ---
    ffkggml_ctx* ctx = ffkggml_ctx_new(8);
    CHECK(ctx != nullptr, "facade ctx_new");

    // A direct ExpertSet for the reference leg (independent of the facade's internal set).
    ff::kggml::ExpertSet ref_set;
    std::string rerr;
    std::vector<std::pair<int, int>> ref_pairs;
    for (int e = 0; e < N_EXPERTS; ++e) ref_pairs.emplace_back(TEST_LAYER, e);
    CHECK(ref_set.load(root, "q4_k_m", ref_pairs, ff::kggml::BufferMode::Repack, &rerr),
          "reference direct load");
    ff::kggml::Compute ref_cmp(8);

    for (int n_tokens : { 1, 8, 17 }) {
        const int k = 8;
        auto act = make_activation(2048, n_tokens, 200 + n_tokens);
        std::vector<uint32_t> tok, eid; std::vector<float> w;
        make_soa(n_tokens, k, N_EXPERTS, &tok, &eid, &w);

        std::vector<float> out_facade((size_t) 2048 * n_tokens, -1.0f);
        int rc = ffkggml_compute(set, ctx, TEST_LAYER, act.data(), n_tokens, 2048,
                                 tok.data(), eid.data(), w.data(), (int) tok.size(),
                                 out_facade.data(), errbuf, sizeof errbuf);
        CHECK(rc == 0, "facade compute rc==0");
        if (rc != 0) std::fprintf(stderr, "compute err: %s\n", errbuf);

        std::vector<float> out_direct((size_t) 2048 * n_tokens, -2.0f);
        std::string cerr;
        bool ok = ff::kggml::compute_request(ref_set, ref_cmp, TEST_LAYER, act.data(), n_tokens, 2048,
                                             tok.data(), eid.data(), w.data(), (int) tok.size(),
                                             out_direct.data(), &cerr);
        CHECK(ok, "direct compute_request ok");
        CHECK(out_facade == out_direct,
              (std::string("U-FACADE bit-identical facade==direct n_tokens=") + std::to_string(n_tokens)).c_str());
    }

    // todo-2-38: additive request-scoped native phase profile. The legacy compute
    // symbol remains the data path; enabling markers must not change one output bit.
    {
        auto act = make_activation(2048, 1, 238);
        std::vector<uint32_t> tok, eid; std::vector<float> w;
        make_soa(1, 8, N_EXPERTS, &tok, &eid, &w);
        std::vector<float> legacy(2048, -3.0f), profiled(2048, -4.0f), off_again(2048, -5.0f);
        int r0 = ffkggml_compute(set, ctx, TEST_LAYER, act.data(), 1, 2048,
                                 tok.data(), eid.data(), w.data(), (int) tok.size(),
                                 legacy.data(), errbuf, sizeof errbuf);
        ffkggml_compute_profile p{};
        CHECK(ffkggml_compute_profile_last(nullptr) == 0,
              "U-CAPI-PROFILE null output guard");
        ffkggml_compute_profile_enable(1);
        int r1 = ffkggml_compute(set, ctx, TEST_LAYER, act.data(), 1, 2048,
                                 tok.data(), eid.data(), w.data(), (int) tok.size(),
                                 profiled.data(), errbuf, sizeof errbuf);
        int have = ffkggml_compute_profile_last(&p);
        ffkggml_compute_profile_enable(0);
        int r2 = ffkggml_compute(set, ctx, TEST_LAYER, act.data(), 1, 2048,
                                 tok.data(), eid.data(), w.data(), (int) tok.size(),
                                 off_again.data(), errbuf, sizeof errbuf);
        CHECK(r0 == 0 && r1 == 0 && r2 == 0 && legacy == profiled && legacy == off_again,
              "U-CAPI-PROFILE profiled/off outputs bit-identical to legacy");
        CHECK(have == 1 && p.setup_start_ns > 0 &&
              p.setup_start_ns <= p.setup_end_ns &&
              p.setup_end_ns <= p.compute_start_ns &&
              p.compute_start_ns <= p.compute_end_ns &&
              p.compute_end_ns <= p.output_start_ns &&
              p.output_start_ns <= p.output_end_ns,
              "U-CAPI-PROFILE CLOCK_MONOTONIC_RAW phase order");
    }

    // --- structural compute error path returns nonzero + errbuf --------------
    {
        auto act = make_activation(2048, 2, 1);
        // absent expert slot: id 999 not resident -> backend structural error.
        std::vector<uint32_t> tok = {0, 0, 1, 1}, eid = {0, 999, 2, 3};
        std::vector<float> w = {0.1f, 0.2f, 0.3f, 0.4f};
        std::vector<float> out((size_t) 2048 * 2, 0.0f);
        int rc = ffkggml_compute(set, ctx, TEST_LAYER, act.data(), 2, 2048,
                                 tok.data(), eid.data(), w.data(), 4, out.data(), errbuf, sizeof errbuf);
        CHECK(rc != 0, "facade compute structural error -> nonzero + errbuf (no throw)");
    }

    // --- todo-2-6 (V-b1.1): the ADDITIVE _dev ABI tier, CPU-reachable cells ------------
    {
        // (a) ffkggml_device echo: "CPU" on the legacy set + on a NULL handle.
        CHECK(std::strcmp(ffkggml_device(set), "CPU") == 0, "U-DEV-ABI device(set)==\"CPU\" (legacy path)");
        CHECK(std::strcmp(ffkggml_device(nullptr), "CPU") == 0, "U-DEV-ABI device(NULL)==\"CPU\"");

        // (b) load_dev(device=NULL) == load: same footprint + bit-identical compute
        //     (D-b1 byte-preservation at the ABI).
        ffkggml_set* set_dev = ffkggml_load_dev(root.c_str(), "q4_k_m", layers.data(), experts.data(),
                                                N_EXPERTS, 1, nullptr, errbuf, sizeof errbuf);
        CHECK(set_dev != nullptr, "U-DEV-ABI load_dev(NULL device) loads");
        if (set_dev) {
            CHECK(ffkggml_nbytes_resident(set_dev) == ffkggml_nbytes_resident(set),
                  "U-DEV-ABI load_dev footprint == load footprint");
            ffkggml_ctx* ctx_dev = ffkggml_ctx_new_dev(nullptr, 8);
            CHECK(ctx_dev != nullptr, "U-DEV-ABI ctx_new_dev(NULL) ok");
            if (ctx_dev) {
                auto act2 = make_activation(2048, 2, 300);
                std::vector<uint32_t> tok2, eid2; std::vector<float> w2;
                make_soa(2, 8, N_EXPERTS, &tok2, &eid2, &w2);
                std::vector<float> o_legacy((size_t) 2048 * 2), o_dev = o_legacy;
                int r1 = ffkggml_compute(set, ctx, TEST_LAYER, act2.data(), 2, 2048,
                                         tok2.data(), eid2.data(), w2.data(), (int) tok2.size(),
                                         o_legacy.data(), errbuf, sizeof errbuf);
                int r2 = ffkggml_compute(set_dev, ctx_dev, TEST_LAYER, act2.data(), 2, 2048,
                                         tok2.data(), eid2.data(), w2.data(), (int) tok2.size(),
                                         o_dev.data(), errbuf, sizeof errbuf);
                CHECK(r1 == 0 && r2 == 0 && o_legacy == o_dev,
                      "U-DEV-ABI load_dev(NULL)+ctx_new_dev(NULL) compute BIT-IDENTICAL to legacy");
                ffkggml_ctx_free(ctx_dev);
            }
            ffkggml_free(set_dev);
        }

        // (c) unknown device fail-fast: NULL + errbuf names device+registry; ctx_new_dev NULL.
        ffkggml_set* bad2 = ffkggml_load_dev(root.c_str(), "q4_k_m", layers.data(), experts.data(),
                                             N_EXPERTS, 0, "BOGUS9", errbuf, sizeof errbuf);
        CHECK(bad2 == nullptr, "U-DEV-ABI load_dev(unknown device) -> NULL");
        CHECK(std::strstr(errbuf, "BOGUS9") != nullptr && std::strstr(errbuf, "registry") != nullptr,
              "U-DEV-ABI errbuf names the device + the registry");
        CHECK(ffkggml_ctx_new_dev("BOGUS9", 1) == nullptr, "U-DEV-ABI ctx_new_dev(unknown) -> NULL");

        // (d) guard: over-long device name rejected cleanly (lesson-34 day-one ABI guard).
        std::string longdev(200, 'X');
        CHECK(ffkggml_load_dev(root.c_str(), "q4_k_m", layers.data(), experts.data(), N_EXPERTS, 0,
                               longdev.c_str(), errbuf, sizeof errbuf) == nullptr,
              "U-DEV-ABI over-long device name -> NULL (ABI guard)");
    }

    ffkggml_ctx_free(ctx);
    ffkggml_free(set);

    std::fprintf(stdout, "U-FACADE: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
