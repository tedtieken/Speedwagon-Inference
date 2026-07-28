// SPDX-License-Identifier: MIT
// T21 U-1 — ff_kcpp shard loader: dequant-to-fp32, orientation by (hidden,inter), square
// rejection, identity cross-check. Fixtures from tests/gen_kcpp_golden.py (argv[1] = fix dir).

#include "ff/kcpp.h"

#include <cmath>
#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } \
} while (0)

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]); return 2; }
    const std::string fix = argv[1];

    // --- positive load: a q8_0 expert shard dequants + orients correctly ---
    {
        ff::kcpp::ExpertWeights w; std::string err;
        std::string p = fix + "/golden/model-layer-10-expert-0.q8_0.gguf_ff";
        bool ok = ff::kcpp::load_shard(p, &w, &err);
        CHECK(ok, ("load golden expert-0 failed: " + err).c_str());
        CHECK(w.layer_idx == 10, "layer_idx != 10");
        CHECK(w.expert_id == 0, "expert_id != 0");
        CHECK(w.hidden == 32 && w.inter == 64, "dims != (32,64)");
        CHECK(w.gate.size() == 32u * 64u, "gate size (hidden*inter) wrong");
        CHECK(w.up.size() == 32u * 64u, "up size wrong");
        CHECK(w.down.size() == 64u * 32u, "down size (inter*hidden) wrong");
        CHECK(w.activation_fn == "silu", "activation_fn != silu");
        CHECK(w.source_identity == "toy@q8_0", "source_model_identity cross-check value wrong");
        // dequant sanity: not all zero, finite.
        bool nonzero = false, finite = true;
        for (float x : w.gate) { if (x != 0.0f) { nonzero = true; } if (!std::isfinite(x)) { finite = false; } }
        CHECK(nonzero, "gate dequant all-zero");
        CHECK(finite, "gate dequant non-finite");
    }

    // --- orientation: in_out (expert 0) vs transposed (expert 1), SAME seed, f32 (lossless)
    //     → identical logical [hidden][inter] weights after the loader's D-027 (weight orientation by metadata) orientation. ---
    {
        ff::kcpp::ExpertWeights a, b; std::string ea, eb;
        bool oka = ff::kcpp::load_shard(fix + "/orient/model-layer-10-expert-0.f32.gguf_ff", &a, &ea);
        bool okb = ff::kcpp::load_shard(fix + "/orient/model-layer-10-expert-1.f32.gguf_ff", &b, &eb);
        CHECK(oka, ("load orient in_out failed: " + ea).c_str());
        CHECK(okb, ("load orient transposed failed: " + eb).c_str());
        if (oka && okb) {
            CHECK(a.gate.size() == b.gate.size() && a.down.size() == b.down.size(), "orient size mismatch");
            bool eq = (a.gate == b.gate) && (a.up == b.up) && (a.down == b.down);
            CHECK(eq, "transposed shard did not recover to identical logical weights (orientation bug)");
        }
    }

    // --- square rejection: hidden == inter is ambiguous → load_shard must fail naming it. ---
    {
        ff::kcpp::ExpertWeights w; std::string err;
        bool ok = ff::kcpp::load_shard(fix + "/square/model-layer-10-expert-9.f32.gguf_ff", &w, &err);
        CHECK(!ok, "square (hidden==inter) shard was accepted — must be rejected");
        CHECK(err.find("square") != std::string::npos || err.find("ambiguous") != std::string::npos,
              "square rejection error did not name the ambiguity");
    }

    // --- ExpertSet.load loads a lane and cross-checks dims ---
    {
        ff::kcpp::ExpertSet set; std::string err;
        bool ok = set.load(fix + "/golden", "q8_0", {{10, 0}, {10, 1}, {10, 2}}, &err);
        CHECK(ok, ("ExpertSet.load failed: " + err).c_str());
        CHECK(set.hidden() == 32 && set.inter() == 64, "ExpertSet dims wrong");
        auto ids = set.present_ascending(10);
        CHECK(ids.size() == 3 && ids[0] == 0 && ids[1] == 1 && ids[2] == 2, "present_ascending order wrong");
    }

    if (g_fail == 0) { std::fprintf(stdout, "test-ff-kcpp-load: PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-kcpp-load: %d failure(s)\n", g_fail);
    return 1;
}
