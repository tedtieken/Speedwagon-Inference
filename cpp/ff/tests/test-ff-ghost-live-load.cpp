// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-2-5 live-load END-TO-END integration (Gate-0.1 airtight
// + Gate-2). ctest: ff-2-5-ghost-live-load (labels ff, ff-4.2). Links libllama.
//
// Proves the synthesized override survives a REAL llama_model_load_from_file with
// ZERO fork edit: the generic fork call site (llama-model-loader.cpp:566) consumes
// the synthesized GhostState verbatim, constructs storage-less ghost descriptors,
// and registers the state. Gate-2: the live model's ghost set + FFMetadata ==
// the split head_ghost.gguf_ff's, field-for-field, under forced non-mmap (§C2).
#include "ff/ghost.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
    else         { std::fprintf(stderr, "  ok:   %s\n", (msg)); } \
} while (0)

static std::string ART;
static std::string P(const char * f) { return ART + "/" + f; }

static llama_model * load(const std::string & path, bool use_mmap) {
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = use_mmap;
    mp.n_gpu_layers = 0;
    return llama_model_load_from_file(path.c_str(), mp);
}

// Build the canonical toy placement: every routed main-stack layer intercepts.
static ff::LivePlacement toy_placement(const std::string & src) {
    ff::LivePlacement pl;
    pl.arch = "qwen3moe";
    pl.source_path = src;
    pl.n_layers = 3;
    pl.layer_modes[0] = ff::FF_LAYER_INTERCEPT;
    pl.layer_modes[1] = ff::FF_LAYER_INTERCEPT;
    pl.layer_modes[2] = ff::FF_LAYER_INTERCEPT;
    pl.swarm_yaml_sha256 = "";
    return pl;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact-dir>\n", argv[0]); return 2; }
    ART = argv[1];
    llama_backend_init();
    // silence loader chatter
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);

    const std::string src  = P("toy_source.gguf");
    const std::string head = P("head_ghost.gguf_ff");

    // --- L-STOCK-UNCHANGED end-to-end: unarmed stock load registers NO ghost state.
    std::fprintf(stderr, "[E2E L-STOCK-UNCHANGED: unarmed stock .gguf]\n");
    ff::clear_live_ghost_override();
    llama_model * m_stock = load(src, /*mmap*/ true);
    CHECK(m_stock != nullptr, "unarmed stock toy_source.gguf loads");
    if (m_stock) {
        CHECK(ff::ghost_state(*m_stock) == nullptr, "unarmed stock -> no ghost state registered");
        llama_model_free(m_stock);
    }

    // --- GATE-0.1 airtight + GATE-2: armed live-load through the generic fork path.
    std::fprintf(stderr, "[E2E GATE-0.1/GATE-2: armed live-load of stock .gguf, forced non-mmap]\n");
    // Pre-scan the source to synthesize (the ff_head bringup shape).
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * meta = gguf_init_from_file(src.c_str(), gp);
    CHECK(meta != nullptr, "pre-scan opens toy_source.gguf");
    if (!meta) { goto done; }
    {
        ff::GhostState synth = ff::synthesize_live_ghost_state(meta, toy_placement(src));
        const bool force_non_mmap = synth.meta.force_non_mmap;   // §C2 => caller sets use_mmap=false
        CHECK(force_non_mmap, "synth requests forced non-mmap");
        ff::set_live_ghost_override(src, std::move(synth));

        // The enforcing caller honors §C2: load with use_mmap=false for HEAD_GHOST.
        llama_model * m_live = load(src, /*mmap*/ !force_non_mmap);
        CHECK(m_live != nullptr, "GATE-0.1: armed stock .gguf live-loads through the fork with NO edit");
        CHECK(!ff::live_ghost_override_armed(), "override consumed during load (one-shot)");

        // Split head loaded normally, for the identity comparison.
        llama_model * m_split = load(head, /*mmap*/ true);
        CHECK(m_split != nullptr, "split head_ghost.gguf_ff loads");

        if (m_live && m_split) {
            const auto & live_set  = ff::ghost_set(*m_live);
            const auto & split_set = ff::ghost_set(*m_split);
            std::set<std::string> ls(live_set.begin(), live_set.end());
            std::set<std::string> ss(split_set.begin(), split_set.end());
            CHECK(!ls.empty(), "live model has a ghost set");
            CHECK(ls == ss, "GATE-2: live ghost set == split head ghost set (field-for-field)");

            const ff::FFMetadata * lm = ff::ff_metadata(*m_live);
            const ff::FFMetadata * sm = ff::ff_metadata(*m_split);
            CHECK(lm && sm, "both models expose FFMetadata");
            if (lm && sm) {
                CHECK(lm->file_kind == "head_ghost", "GATE-2: live file_kind=head_ghost");
                CHECK(lm->file_kind == sm->file_kind, "GATE-2: file_kind matches split");
                CHECK(lm->n_layers == sm->n_layers, "GATE-2: n_layers matches split");
                CHECK(lm->live_synthesized, "GATE-2: live model marked live_synthesized");
                CHECK(!sm->live_synthesized, "GATE-2: split model NOT live_synthesized (baked)");
                CHECK(lm->swarm_yaml_sha256.empty(),
                      "GATE-2: canonical live comparison has no baked swarm hash");
            }
            // Each ghost is storage-less (no data pointer) in the live model.
            bool all_ghostless = true;
            for (const auto & n : live_set) {
                const ggml_tensor * t = ff::ghost_tensor(*m_live, n);
                if (!t || t->data != nullptr || t->buffer != nullptr) { all_ghostless = false; }
            }
            CHECK(all_ghostless, "GATE-2: every live ghost descriptor is storage-less (§5.4/§5.6)");
        }
        if (m_live)  { llama_model_free(m_live); }
        if (m_split) { llama_model_free(m_split); }
        gguf_free(meta);
    }

done:
    ff::clear_live_ghost_override();
    llama_backend_free();
    if (g_failures) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::fprintf(stderr, "PASS\n");
    return 0;
}
