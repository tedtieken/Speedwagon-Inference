// SPDX-License-Identifier: MIT
// SI-043: frontend ModelFacts must use llama.cpp's normalized MoE hparams, not
// reconstruct an architecture-prefixed metadata key from optional GhostState.
#include "ff/ghost.h"
#include "ff/provision.h"
#include "llama.h"
#include "llama-ext.h"

#include <cstdio>
#include <exception>
#include <string>

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
    else         { std::fprintf(stderr, "  ok:   %s\n", (msg)); } \
} while (0)

struct ModelCase {
    const char * path;
    const char * arch;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t hidden;
};

static void check_loaded_model(const ModelCase & tc) {
    llama_model_params params = llama_model_default_params();
    params.use_mmap = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(tc.path, params);
    const std::string load_msg = std::string("loadable ") + tc.arch + " fixture loads";
    CHECK(model != nullptr, load_msg.c_str());
    if (!model) {
        return;
    }

    CHECK(ff::ghost_state(*model) == nullptr,
          "unarmed loaded model has no registered GhostState");
    CHECK((uint32_t) llama_model_n_expert_used(model) == tc.top_k,
          "canonical n_expert_used accessor returns the loaded router top-k");
    try {
        const ff::ffsw::ModelFacts facts = ff::provision::assemble_facts(model);
        std::fprintf(stderr,
                     "  evidence: arch=%s n_layers=%u n_routed=%u top_k=%u hidden=%u ghost_state=null\n",
                     tc.arch, facts.n_layers, facts.n_routed_experts,
                     facts.router_top_k, facts.hidden_size);
        CHECK(facts.n_layers == tc.n_layers, "n_layers comes from llama_model_n_layer");
        CHECK(facts.n_routed_experts == tc.n_experts,
              "n_routed_experts comes from llama_model_n_expert");
        CHECK(facts.router_top_k == tc.top_k,
              "router_top_k comes from normalized llama hparams");
        CHECK(facts.hidden_size == tc.hidden, "hidden_size comes from llama_model_n_embd");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "  FAIL: assemble_facts threw for %s: %s\n", tc.arch, e.what());
        ++g_failures;
    }
    llama_model_free(model);
}

static llama_model * mock_model(uint32_t n_expert) {
    llama_quant_model_desc desc = {};
    desc.architecture = "llama";
    desc.n_embd = 64;
    desc.n_ff = 96;
    desc.n_layer = 2;
    desc.n_head = 2;
    desc.n_head_kv = 1;
    desc.n_expert = n_expert;
    desc.n_embd_head_k = 32;
    desc.n_embd_head_v = 32;
    return llama_quant_model_from_metadata(&desc);
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr,
                     "usage: %s <qwen3moe-top2.gguf> <qwen2moe-top2.gguf> <qwen35moe-top8.gguf>\n",
                     argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);

    const ModelCase cases[] = {
        {argv[1], "qwen3moe",  3, 4, 2, 64},
        {argv[2], "qwen2moe",  3, 4, 2, 64},
        {argv[3], "qwen35moe", 2, 8, 8, 64},
    };
    for (const ModelCase & tc : cases) {
        check_loaded_model(tc);
    }

    llama_model * dense = mock_model(0);
    CHECK(dense != nullptr, "dense zero-expert mock model is constructed");
    if (dense) {
        CHECK(llama_model_n_expert_used(dense) == 0,
              "zero n_expert_used is valid for a dense model");
        try {
            const ff::ffsw::ModelFacts facts = ff::provision::assemble_facts(dense);
            CHECK(facts.n_routed_experts == 0 && facts.router_top_k == 0,
                  "dense ModelFacts preserve the valid zero/zero pair");
        } catch (const std::exception & e) {
            std::fprintf(stderr, "  FAIL: dense assemble_facts threw: %s\n", e.what());
            ++g_failures;
        }
        llama_model_free(dense);
    }

    llama_model * invalid_moe = mock_model(4);
    CHECK(invalid_moe != nullptr, "zero-top-k MoE mock model is constructed");
    if (invalid_moe) {
        CHECK(llama_model_n_expert_used(invalid_moe) == 0,
              "invalid MoE mock exposes zero n_expert_used");
        bool rejected = false;
        try {
            (void) ff::provision::assemble_facts(invalid_moe);
        } catch (const std::exception & e) {
            rejected = std::string(e.what()).find("[router_top_k_unresolved]") != std::string::npos;
        }
        CHECK(rejected, "MoE n_expert_used=0 fails loud as router_top_k_unresolved");
        llama_model_free(invalid_moe);
    }

    llama_backend_free();
    if (g_failures) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "PASS\n");
    return 0;
}
