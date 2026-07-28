// SPDX-License-Identifier: MIT
// ff-tier-ab — todo-2-28 gap-fix-1 (G8): the CROSS-BUILD config-1 cache-enabled A/B instrument.
//
// Drives REAL gate21 expert shards through the REAL HotExpertCache (device="CPU", config 1 =
// default full-resident, num_threads=1) with a FIXED deterministic trace (seeded ids/weights,
// drain_for_test() after every request so promotion state — and therefore hit/miss classification —
// is identical across runs), and dumps every request's output floats to a raw binary file.
//
// The G8 protocol: compile this SAME source against (a) the pre-2-28 baseline worktree build
// (4a777a5) and (b) the HEAD build; run both on the SAME shards + trace; `cmp` the output files.
// Byte-identical outputs demonstrate — not infer — that the 2-28 tier machinery left the default
// cache-enabled compute untouched on real weights. (The full-token decode form of this A/B needs a
// CUDA lane — the deployed cache is ggml_cuda-only and this box has no GPU; this instrument is the
// executable equivalent at the cache boundary, stated honestly in the evidence.)
//
// Usage: ff-tier-ab <shards-root> <quant_tag> <layer> <n_experts> <out.bin>
// Evidence-producing tool (real artifacts, no ctest) — the ff-kcache-bench precedent.

#include "ff/kcache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ff::kggml::HotExpertCache;

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <shards-root> <quant_tag> <layer> <n_experts> <out.bin>\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1], tag = argv[2], outp = argv[5];
    const int L = std::atoi(argv[3]);
    const int NE = std::atoi(argv[4]);

    std::vector<std::pair<int, int>> pairs;
    for (int e = 0; e < NE; ++e) pairs.push_back({L, e});
    std::vector<std::pair<int, int>> prewarm;   // prewarm the first 4 (synchronous, deterministic)
    for (int e = 0; e < 4 && e < NE; ++e) prewarm.push_back({L, e});

    HotExpertCache cache;
    std::string err;
    // 16 MB/layer VRAM-slab budget (CPU-as-device here) => a genuine hit/miss/promotion mix over
    // ~2.2 MB q4 experts. Config 1: no ram_budget arg — the 8-arg call compiles at 4a777a5 AND HEAD.
    if (!cache.init(root, tag, pairs, "CPU", 1, 16LL * 1024 * 1024, prewarm, &err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    const int hidden = cache.hidden();
    std::fprintf(stderr, "loaded: layer %d x %d experts, hidden=%d\n", L, NE, hidden);

    FILE * f = std::fopen(outp.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", outp.c_str()); return 1; }

    std::mt19937 rng(0x2A2828u);   // FIXED seed — the trace is part of the A/B contract
    std::uniform_real_distribution<float> uact(-1.0f, 1.0f);
    const int REQS = 40, K = 2;
    for (int r = 0; r < REQS; ++r) {
        int n_tokens = 1 + (int) (rng() % 4);
        std::vector<float> act((size_t) hidden * n_tokens);
        for (auto & x : act) x = uact(rng);
        std::vector<uint32_t> tok((size_t) n_tokens * K), eid((size_t) n_tokens * K);
        std::vector<float> w((size_t) n_tokens * K);
        for (int t = 0; t < n_tokens; ++t) {
            int e0 = (int) (rng() % NE), e1 = (int) (rng() % NE);
            if (e1 == e0) e1 = (e0 + 1) % NE;   // distinct experts per token
            float w0 = 0.3f + 0.4f * uact(rng) * 0.5f;
            tok[(size_t) t * K]     = (uint32_t) t; eid[(size_t) t * K]     = (uint32_t) e0; w[(size_t) t * K]     = w0;
            tok[(size_t) t * K + 1] = (uint32_t) t; eid[(size_t) t * K + 1] = (uint32_t) e1; w[(size_t) t * K + 1] = 1.0f - w0;
        }
        std::vector<float> out((size_t) hidden * n_tokens, 0.0f);
        std::string cerr;
        if (!cache.compute(L, act.data(), n_tokens, hidden, tok.data(), eid.data(), w.data(),
                           n_tokens * K, out.data(), &cerr)) {
            std::fprintf(stderr, "compute %d failed: %s\n", r, cerr.c_str());
            std::fclose(f);
            return 1;
        }
        std::fwrite(out.data(), sizeof(float), out.size(), f);
        // Drain the mover after EVERY request: promotion state (and so the next request's hit/miss
        // classification) becomes deterministic — identical across builds by construction.
        cache.drain_for_test();
    }
    std::fclose(f);
    std::fprintf(stderr, "wrote %s (%d requests)\n", outp.c_str(), REQS);
    // todo-2-27: OPTIONAL 6th arg — a stats-json sink. Does NOT touch the trace, the RNG, or any
    // compute (dumped AFTER the last request), so the output bytes are byte-identical whether or not
    // it is passed — the 4a777a5-compat contract holds (stats_json() exists on both trees; the
    // promotion_source field is HEAD-only and only the HEAD leg is asked to dump it). It exists so the
    // cross-build A/B can WITNESS that the auto leg actually ran the RAM arm (promotion_source.ram>0)
    // and the forced leg the NVMe arm (nvme>0) — defeating a "selector silently always-NVMe" masked
    // defect that would otherwise pass a byte-identity check vacuously.
    if (argc >= 7) {
        FILE * s = std::fopen(argv[6], "w");
        if (s) { std::string js = cache.stats_json(); std::fwrite(js.data(), 1, js.size(), s); std::fclose(s); }
    }
    return 0;
}
