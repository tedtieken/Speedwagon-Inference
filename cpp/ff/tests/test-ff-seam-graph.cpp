// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam graph-structure tests (todo-8 / T6, test-plan §B). Loads
// toys, installs mock plans, inspects the graph STRUCTURE via llama_graph_reserve
// WITHOUT executing. Covers 4.3.1(row2)/4.3.3/4.3.4/PP1/shexp/planless.

#include "ff/seam.h"
#include "ff_test_util.h"

#include "ggml.h"
#include "llama.h"
#include "llama-ext.h"   // llama_graph_reserve + llama_ff_set_pass (PRIVATE header)

#include <string>
#include <vector>

using namespace fftest;
LogCapture * LogCapture::active = nullptr;

static ff::FileKind kind_of(const llama_model * m) {
    const ff::FFMetadata * meta = ff::ff_metadata(*m);
    if (meta && meta->file_kind == "head_ghost")          { return ff::FileKind::HEAD_GHOST; }
    if (meta && meta->file_kind == "head_prefill_local")  { return ff::FileKind::HEAD_PREFILL_LOCAL; }
    return ff::FileKind::UNKNOWN;
}

// Build a plan: ghost layers -> INTERCEPT, everything else -> `other`.
static ff::SeamPlan plan_from_ghosts(const llama_model * m, int n_layer, ff::LayerMode other) {
    ff::SeamPlan p;
    p.modes.assign(n_layer, other);
    const ff::FFMetadata * meta = ff::ff_metadata(*m);
    if (meta) {
        for (uint32_t il : meta->ghost_tensor_layers) {
            if ((int) il < n_layer) { p.modes[il] = ff::LayerMode::INTERCEPT; }
        }
    }
    return p;
}

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_threads = 2;
    return llama_init_from_model(m, cp);
}

// ---- graph walkers ---------------------------------------------------------
// The arch caller renames the returned moe_out (incl. our seam node) to
// "ffn_moe_out-<il>", so identify a seam node by op==GGML_OP_CUSTOM (there are no
// other custom ops in these graphs) and map to a layer via that name.
static int count_seam_nodes(const ggml_cgraph * gf) {
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i) {
        if (ggml_graph_node(const_cast<ggml_cgraph*>(gf), i)->op == GGML_OP_CUSTOM) { ++n; }
    }
    return n;
}
static bool has_seam_node_layer(const ggml_cgraph * gf, int il) {
    char want[64]; std::snprintf(want, sizeof(want), "ffn_moe_out-%d", il);
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i) {
        ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        if (t->op == GGML_OP_CUSTOM && std::strcmp(t->name, want) == 0) { return true; }
    }
    return false;
}
// A local routed-expert op for layer il: a MUL_MAT_ID whose src0 is blk.<il>.ffn_*_exps.
static bool has_local_expert_layer(const ggml_cgraph * gf, int il) {
    char pfx[32]; std::snprintf(pfx, sizeof(pfx), "blk.%d.ffn_", il);
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i) {
        ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        if (t->op != GGML_OP_MUL_MAT_ID) { continue; }
        ggml_tensor * s0 = t->src[0];
        if (s0 && std::strncmp(s0->name, pfx, std::strlen(pfx)) == 0 &&
            std::strstr(s0->name, "_exps")) { return true; }
    }
    return false;
}
static int count_topk_chains(const ggml_cgraph * gf) {
    // one ffn_moe_topk (ARGSORT-derived) per MoE layer, regardless of intercept.
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i) {
        ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        if (std::strncmp(t->name, "ffn_moe_topk-", 13) == 0) { ++n; }
    }
    return n;
}
static bool has_ghost_consumer(const llama_model * m, const ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i) {
        ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && ff::is_ghost_tensor(*m, t->src[s])) { return true; }
        }
    }
    return false;
}

static int first_ghost_layer(const llama_model * m) {
    const ff::FFMetadata * meta = ff::ff_metadata(*m);
    if (meta && !meta->ghost_tensor_layers.empty()) { return (int) meta->ghost_tensor_layers[0]; }
    return -1;
}

static ggml_cgraph * reserve(llama_context * ctx, ff::ff_pass_type pass) {
    llama_ff_set_pass(ctx, (int) pass);
    return llama_graph_reserve(ctx, 4, 1, 1);
}

// ---- 4.3.3 head_prefill_local, per pass ------------------------------------
static void test_prefill_local_passes(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_prefill_local.gguf_ff", true);
    FF_CHECK(m != nullptr, "load head_prefill_local");
    if (!m) { return; }
    const int nl = llama_model_n_layer(m);
    // prefill_local has no ghost metadata; mock-intercept ALL MoE layers.
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::INTERCEPT);
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_PREFILL_LOCAL, nullptr);
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "ctx head_prefill_local");
    if (ctx) {
        const int il = nl - 1; // an intercept-mode layer
        ggml_cgraph * gp = reserve(ctx, ff::ff_pass_type::PREFILL);
        FF_CHECK(has_local_expert_layer(gp, il), "4.3.3a prefill: local MUL_MAT_ID present");
        FF_CHECK(!has_seam_node_layer(gp, il), "4.3.3a prefill: zero seam nodes on layer");
        ggml_cgraph * gd = reserve(ctx, ff::ff_pass_type::DECODE);
        FF_CHECK(has_seam_node_layer(gd, il), "4.3.3b decode: one seam node");
        FF_CHECK(!has_local_expert_layer(gd, il), "4.3.3b decode: zero local expert MUL_MAT_ID");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- decline row (4.3.1/§6 row 2) ------------------------------------------
static void test_decline_local(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_prefill_local (decline)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::DECLINE);
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_PREFILL_LOCAL, nullptr);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        ggml_cgraph * g = reserve(ctx, ff::ff_pass_type::DECODE);
        FF_CHECK(count_seam_nodes(g) == 0, "decline: no seam nodes anywhere");
        FF_CHECK(has_local_expert_layer(g, nl-1), "decline: local expert ops present");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- 4.3.4 head_ghost both passes ------------------------------------------
static void test_ghost_both_passes(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost"); return; }
    const int nl = llama_model_n_layer(m);
    const int gl = first_ghost_layer(m);
    FF_CHECK(gl >= 0, "head_ghost has a ghost layer");
    ff::seam_install(*m, plan_from_ghosts(m, nl, ff::LayerMode::DECLINE), {},
                     ff::FileKind::HEAD_GHOST, nullptr);
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "ctx head_ghost");
    if (ctx && gl >= 0) {
        for (auto pass : { ff::ff_pass_type::PREFILL, ff::ff_pass_type::DECODE }) {
            ggml_cgraph * g = reserve(ctx, pass);
            FF_CHECK(has_seam_node_layer(g, gl), "4.3.4 ghost: seam node present (both passes)");
            FF_CHECK(!has_local_expert_layer(g, gl), "4.3.4 ghost: no local expert ops");
            FF_CHECK(!has_ghost_consumer(m, g), "4.3.4 ghost: no ghost consumer in graph");
        }
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- PP1 routing-once ------------------------------------------------------
static void test_routing_once(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (routing)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::seam_install(*m, plan_from_ghosts(m, nl, ff::LayerMode::DECLINE), {},
                     ff::FileKind::HEAD_GHOST, nullptr);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        ggml_cgraph * g = reserve(ctx, ff::ff_pass_type::DECODE);
        // exactly one topk chain per MoE layer (all layers are MoE in the toy)
        FF_CHECK(count_topk_chains(g) == nl, "PP1: one ffn_moe_topk per layer (no duplicate routing)");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- shexp local (qwen2moe) ------------------------------------------------
static void test_shexp_local(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost_shexp.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost_shexp"); return; }
    const int nl = llama_model_n_layer(m);
    const int gl = first_ghost_layer(m);
    ff::seam_install(*m, plan_from_ghosts(m, nl, ff::LayerMode::DECLINE), {},
                     ff::FileKind::HEAD_GHOST, nullptr);
    llama_context * ctx = make_ctx(m);
    if (ctx && gl >= 0) {
        ggml_cgraph * g = reserve(ctx, ff::ff_pass_type::DECODE);
        FF_CHECK(has_seam_node_layer(g, gl), "shexp: seam node present on intercepted layer");
        // shared-expert FFN nodes are composed OUTSIDE build_moe_ffn — a shexp mul_mat
        // (blk.<gl>.ffn_*_shexp) must still be present.
        bool shexp = false;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            ggml_tensor * t = ggml_graph_node(g, i);
            if (t->src[0] && std::strstr(t->src[0]->name, "shexp")) { shexp = true; break; }
        }
        FF_CHECK(shexp, "shexp: shared-expert nodes remain local");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- planless ghost (hld D5) -----------------------------------------------
static void test_planless_ghost(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (planless)"); return; }
    const int gl = first_ghost_layer(m);
    // NO seam_install — planless. Ghost set is active; structural guard builds seam nodes.
    llama_context * ctx = make_ctx(m);   // reserve/build must complete
    FF_CHECK(ctx != nullptr, "planless: context/reserve completes");
    if (ctx && gl >= 0) {
        ggml_cgraph * g = reserve(ctx, ff::ff_pass_type::DECODE);
        FF_CHECK(has_seam_node_layer(g, gl), "planless: ghost layer carries a seam node");
        FF_CHECK(!has_ghost_consumer(m, g), "planless: no local ghost consumers anywhere");
        llama_free(ctx);
    }
    llama_model_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact_dir>\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    llama_log_set(&LogCapture::silence, nullptr);
    llama_backend_init();
    test_prefill_local_passes(dir);
    test_decline_local(dir);
    test_ghost_both_passes(dir);
    test_routing_once(dir);
    test_shexp_local(dir);
    test_planless_ghost(dir);
    llama_backend_free();
    if (g_failures == 0) { std::printf("test-ff-seam-graph: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-seam-graph: %d FAILURES\n", g_failures);
    return 1;
}
