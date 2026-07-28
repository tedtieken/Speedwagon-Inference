// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam unit tests (todo-8 / T6, test-plan §A). No model load; pure
// functions + synthetic ggml tensor descriptors. Covers 4.3.1 (mode+decision),
// 4.3.7 (bounds+overflow), seam §10-3/4 (SoA + validation), seam §7 (view).

#include "ff/seam.h"
#include "ff_test_util.h"
#include "ff_seam_mock.h"

#include "ggml.h"

#include <cstdint>
#include <cmath>
#include <string>

using namespace fftest;
LogCapture * LogCapture::active = nullptr;

// A key-only fake model pointer: ff::seam_* uses &model purely as a registry key and
// never dereferences it (ghost §4 / seam §3 pattern), so a non-null distinct address
// is a valid "no model load" stand-in for the mode-table test.
static const llama_model * fake_model(int tag) {
    static char buf[64];
    return reinterpret_cast<const llama_model *>(buf + (tag & 15) * 4);
}

static ff::SeamArchParams toy_arch() {
    ff::SeamArchParams a;
    a.n_layers = 4;
    a.n_routed_experts = 8;
    a.router_top_k = 2;
    a.hidden_dim = 16;
    a.activation_dtype = GGML_TYPE_F32;
    a.max_tokens_per_request = 8192;
    a.max_assignments_per_request = 65536;
    return a;
}

// ---- 4.3.1 mode half -------------------------------------------------------
static void test_mode_table() {
    const llama_model & m = *fake_model(1);
    ff::SeamPlan plan;
    plan.modes = { ff::LayerMode::DENSE, ff::LayerMode::DECLINE,
                   ff::LayerMode::INTERCEPT, ff::LayerMode::DECLINE };
    ff::seam_install(m, plan, toy_arch(), ff::FileKind::HEAD_GHOST, nullptr);

    ff::SeamState * st = ff::seam_state(m);
    FF_CHECK(st != nullptr, "seam_state present after install");
    FF_CHECK(st->get_layer_mode(0) == ff::LayerMode::DENSE, "layer 0 dense");
    FF_CHECK(st->get_layer_mode(1) == ff::LayerMode::DECLINE, "layer 1 decline");
    FF_CHECK(st->get_layer_mode(2) == ff::LayerMode::INTERCEPT, "layer 2 intercept");
    FF_CHECK(st->is_intercept(2), "layer 2 is_intercept");
    FF_CHECK(!st->is_intercept(1), "layer 1 not intercept");
    // out-of-range il → not intercepted (defensive, hld D6 MTP note)
    FF_CHECK(st->get_layer_mode(99) == ff::LayerMode::DECLINE, "OOR il -> decline");
    FF_CHECK(st->get_layer_mode(-1) == ff::LayerMode::DECLINE, "negative il -> decline");
    ff::release_seam_state(m);

    // planless model → no state
    const llama_model & m2 = *fake_model(2);
    FF_CHECK(ff::seam_state(m2) == nullptr, "no state for un-installed model");

    // dynamic in plan → fatal [seam_dynamic_reserved]
    const llama_model & m3 = *fake_model(3);
    ff::SeamPlan bad;
    bad.modes = { ff::LayerMode::INTERCEPT, ff::LayerMode::DYNAMIC };
    bool threw = false;
    try {
        ff::seam_install(m3, bad, toy_arch(), ff::FileKind::HEAD_GHOST, nullptr);
    } catch (const std::exception & e) {
        threw = std::string(e.what()).find("[seam_dynamic_reserved]") != std::string::npos;
    }
    FF_CHECK(threw, "dynamic mode -> [seam_dynamic_reserved]");
    // can-fail: install WITHOUT the doctored dynamic mode must NOT throw
    bool threw2 = false;
    try {
        ff::SeamPlan ok; ok.modes = { ff::LayerMode::INTERCEPT, ff::LayerMode::DECLINE };
        ff::seam_install(m3, ok, toy_arch(), ff::FileKind::HEAD_GHOST, nullptr);
    } catch (...) { threw2 = true; }
    FF_CHECK(!threw2, "can-fail: clean plan installs without throwing");
    ff::release_seam_state(m3);
}

// ---- 4.3.1 decision half — §6 table VERBATIM (transcribed, not re-derived) --
static void test_decision_table() {
    using ff::LayerMode; using ff::FileKind; using ff::ff_pass_type;
    using ff::GraphDecision; using ff::seam_graph_decision;
    const auto P = ff_pass_type::PREFILL;
    const auto D = ff_pass_type::DECODE;
    const auto L = GraphDecision::LOCAL_STOCK;
    const auto S = GraphDecision::SEAM_NODE;

    // dense any/any -> LOCAL_STOCK (N/A-by-arch — recorded)
    FF_CHECK(seam_graph_decision(LayerMode::DENSE, FileKind::HEAD_GHOST, P) == L, "dense/P");
    FF_CHECK(seam_graph_decision(LayerMode::DENSE, FileKind::HEAD_PREFILL_LOCAL, D) == L, "dense/D");
    // decline any/any -> LOCAL_STOCK
    FF_CHECK(seam_graph_decision(LayerMode::DECLINE, FileKind::HEAD_GHOST, P) == L, "decline/P");
    FF_CHECK(seam_graph_decision(LayerMode::DECLINE, FileKind::HEAD_PREFILL_LOCAL, D) == L, "decline/D");
    // intercept + head_ghost + any -> SEAM_NODE
    FF_CHECK(seam_graph_decision(LayerMode::INTERCEPT, FileKind::HEAD_GHOST, P) == S, "intercept/ghost/P");
    FF_CHECK(seam_graph_decision(LayerMode::INTERCEPT, FileKind::HEAD_GHOST, D) == S, "intercept/ghost/D");
    // intercept + head_prefill_local + prefill -> LOCAL_STOCK
    FF_CHECK(seam_graph_decision(LayerMode::INTERCEPT, FileKind::HEAD_PREFILL_LOCAL, P) == L, "intercept/local/P");
    // intercept + head_prefill_local + decode -> SEAM_NODE
    FF_CHECK(seam_graph_decision(LayerMode::INTERCEPT, FileKind::HEAD_PREFILL_LOCAL, D) == S, "intercept/local/D");
    // dynamic (reserved) treated as intercept if it ever appears
    FF_CHECK(seam_graph_decision(LayerMode::DYNAMIC, FileKind::HEAD_GHOST, P) == S, "dynamic/treated-intercept");
}

// ---- 4.3.7 bounds ----------------------------------------------------------
static void test_bounds() {
    ff::SeamArchParams a = toy_arch();
    a.max_tokens_per_request = 8;
    a.max_assignments_per_request = 16;
    std::string tok;
    FF_CHECK(ff::seam_validate_bounds(4, 2, 16, a, &tok), "in-bounds ok");
    // n_tokens > max
    FF_CHECK(!ff::seam_validate_bounds(9, 2, 16, a, &tok) &&
             tok.find("[seam_bounds]") != std::string::npos, "n_tokens over -> [seam_bounds]");
    // n_tokens*top_k > max_assignments (8*2=16 ok; 8*3=24 > 16)
    ff::SeamArchParams a2 = a; a2.max_tokens_per_request = 100;
    FF_CHECK(!ff::seam_validate_bounds(8, 3, 16, a2, &tok) &&
             tok.find("[seam_bounds]") != std::string::npos, "n_assign over -> [seam_bounds]");
    // hidden_dim mismatch
    FF_CHECK(!ff::seam_validate_bounds(1, 2, 15, a, &tok) &&
             tok.find("[seam_bounds]") != std::string::npos, "hidden mismatch -> [seam_bounds]");
    // can-fail: a strictly-in-bounds call passes (proves the checks can succeed)
    FF_CHECK(ff::seam_validate_bounds(8, 2, 16, a, &tok), "can-fail: exact-bound ok");
}

// ---- 4.3.7 overflow (synthetic metadata only; NO 2^31 allocation) ----------
static void test_overflow() {
    ff::SeamArchParams a = toy_arch();
    a.max_tokens_per_request = 0x7fffffffu;
    a.max_assignments_per_request = 0xffffffffu;
    a.hidden_dim = 16;
    std::string tok;
    // n_tokens = 2^31, top_k = 2 -> n_assign = 2^32 > max_assignments (caught, no alloc)
    FF_CHECK(!ff::seam_validate_bounds((int64_t)1 << 31, 2, 16, a, &tok),
             "2^31 * 2 assignments over bound");
    // top_k huge: 2^62 / top_k + 1 style — force the multiply-overflow branch
    FF_CHECK(!ff::seam_validate_bounds((int64_t)1 << 62, 4, 16, a, &tok) &&
             tok.find("[seam_bounds]") != std::string::npos, "n_tokens*top_k overflow caught");
    // n_tokens*hidden_dim*esize overflow
    FF_CHECK(!ff::seam_validate_bounds((int64_t)1 << 60, 1, 16, a, &tok),
             "n_tokens*hidden*esize overflow caught");
}

// ---- seam §10-3 SoA + §10-4 validation -------------------------------------
static void test_soa_and_validation() {
    const int top_k = 2, n_tokens = 3;
    ff::SeamArchParams a = toy_arch();
    a.router_top_k = top_k;
    a.n_routed_experts = 8;
    a.hidden_dim = 16;

    ggml_init_params ip{ (size_t)16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    // topk i32 ne{top_k, n_tokens}; weights f32 3D ne{1, top_k, n_tokens} (b9867 layout)
    ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, top_k, n_tokens);
    // known values: token t, rank k -> expert (t*top_k+k)%8, weight 0.1*(k+1)
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            *(int32_t*)((char*)topk->data + t*topk->nb[1] + k*topk->nb[0]) = (t*top_k+k) % 8;
            *(float*)((char*)w->data + t*w->nb[2] + k*w->nb[1]) = 0.1f*(k+1);
        }
    }
    ff::AssignmentArrays soa;
    std::string tok;
    FF_CHECK(ff::seam_build_assignments(topk, w, a, &soa, &tok), "SoA build ok");
    FF_CHECK((int)soa.size() == n_tokens*top_k, "SoA length n_tokens*top_k");
    // token-row order then rank; token_idx nondecreasing
    bool nondec = true; for (size_t i=1;i<soa.token_idx.size();++i) if (soa.token_idx[i] < soa.token_idx[i-1]) nondec=false;
    FF_CHECK(nondec, "token_idx nondecreasing (token-major)");
    FF_CHECK(soa.expert_id[0]==0 && soa.expert_id[1]==1 && soa.expert_id[2]==2, "expert ids in token-rank order");
    FF_CHECK(std::fabs(soa.weight[0]-0.1f)<1e-6 && std::fabs(soa.weight[1]-0.2f)<1e-6, "weights in order");

    // NaN weight -> [seam_validate]; can-fail: finite passes (already proven above)
    *(float*)((char*)w->data + 0*w->nb[2] + 0*w->nb[1]) = std::nanf("");
    FF_CHECK(!ff::seam_build_assignments(topk, w, a, &soa, &tok) &&
             tok.find("[seam_validate]") != std::string::npos, "NaN weight -> [seam_validate]");
    // out-of-range expert id -> [seam_validate]
    *(float*)((char*)w->data) = 0.5f; // restore finite
    *(int32_t*)topk->data = 999;
    FF_CHECK(!ff::seam_build_assignments(topk, w, a, &soa, &tok) &&
             tok.find("[seam_validate]") != std::string::npos, "OOR expert id -> [seam_validate]");
    *(int32_t*)topk->data = 0;

    // seam_validate_shapes: activation ne{hidden, n_tokens} f32
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a.hidden_dim, n_tokens);
    FF_CHECK(ff::seam_validate_shapes(0, a, act, topk, w, &tok), "shapes valid");
    // wrong dtype topk
    ggml_tensor * topk_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, top_k, n_tokens);
    FF_CHECK(!ff::seam_validate_shapes(0, a, act, topk_bad, w, &tok) &&
             tok.find("[seam_validate]") != std::string::npos, "topk wrong dtype -> [seam_validate]");
    // out-of-range layer_idx
    FF_CHECK(!ff::seam_validate_shapes(99, a, act, topk, w, &tok), "OOR layer_idx -> [seam_validate]");

    ggml_free(ctx);
}

// ---- seam §10-3 strided/transposed weights read (ne-order guard) -----------
static void test_soa_strided() {
    const int top_k = 2, n_tokens = 2;
    ff::SeamArchParams a = toy_arch();
    a.router_top_k = top_k; a.n_routed_experts = 8;
    ggml_init_params ip{ (size_t)8*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    // 2D weights variant ne{top_k, n_tokens} (non-3D layout) — read through strides
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, top_k, n_tokens);
    for (int t=0;t<n_tokens;++t) for (int k=0;k<top_k;++k) {
        *(int32_t*)((char*)topk->data + t*topk->nb[1] + k*topk->nb[0]) = k;
        *(float*)((char*)w->data + t*w->nb[1] + k*w->nb[0]) = (float)(t*10+k);
    }
    ff::AssignmentArrays soa; std::string tok;
    FF_CHECK(ff::seam_build_assignments(topk, w, a, &soa, &tok), "2D weights SoA ok");
    FF_CHECK(std::fabs(soa.weight[0]-0.0f)<1e-6 && std::fabs(soa.weight[1]-1.0f)<1e-6 &&
             std::fabs(soa.weight[2]-10.0f)<1e-6, "2D strided weights read correctly");
    ggml_free(ctx);
}

// ---- seam §7 view preconditions --------------------------------------------
static void test_view_preconditions() {
    ff::SeamArchParams a = toy_arch();
    a.hidden_dim = 4; a.activation_dtype = GGML_TYPE_F32;
    ggml_init_params ip{ (size_t)8*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    for (int i=0;i<12;++i) ((float*)act->data)[i] = (float)i;
    std::vector<uint8_t> staging;
    ff::ActivationView v = ff::seam_make_activation_view(act, a, staging);
    FF_CHECK(v.contiguous_zero_copy, "contiguous f32 -> zero-copy view");
    FF_CHECK(v.data == act->data, "zero-copy view points at tensor data");
    FF_CHECK(v.hidden_dim == 4 && v.n_tokens == 3, "view logical shape");

    // non-contiguous (transposed view) -> staging fallback, bytes equal, ptr differs
    ggml_tensor * tr = ggml_transpose(ctx, act); // ne{3,4}, non-contiguous
    ff::SeamArchParams a2 = a; a2.hidden_dim = 3;
    std::vector<uint8_t> staging2;
    ff::ActivationView v2 = ff::seam_make_activation_view(tr, a2, staging2);
    FF_CHECK(!v2.contiguous_zero_copy, "transposed -> staging fallback");
    FF_CHECK(v2.data != tr->data, "staging view pointer differs from tensor data");
    ggml_free(ctx);
}

// ---- T-23: hook-entry pending-error refusal (hld D11.2; ADR-003 risk 1) -----
// The guard's default arm (dispatch after a recorded fatal) is engine-internal-future
// (multi-split graphs), so its liveness is a DOCTORED direct drive (lesson-20 bend
// clause, recorded). A real seam node is built over valid routing data with a
// SeamState wired to an AbortSentinelScheduler.
static void test_hook_entry_pending_error() {
    const int top_k = 2, n_tokens = 2, hidden = 8, layer = 1, n_layers = 3, n_exp = 4;
    ggml_init_params ip{ (size_t) 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
    ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, top_k, n_tokens);
    for (int i = 0; i < hidden * n_tokens; ++i) { ((float *) act->data)[i] = 0.5f * i; }
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            *(int32_t *) ((char *) topk->data + t * topk->nb[1] + k * topk->nb[0]) = k; // 0,1 valid
            *(float *) ((char *) w->data + t * w->nb[2] + k * w->nb[1]) = 0.25f * (k + 1);
        }
    }

    ff::SeamState state;
    state.arch.n_layers = n_layers; state.arch.n_routed_experts = n_exp;
    state.arch.router_top_k = top_k; state.arch.hidden_dim = hidden;
    state.arch.activation_dtype = GGML_TYPE_F32;
    state.arch.max_tokens_per_request = 8192; state.arch.max_assignments_per_request = 65536;
    state.plan.modes.assign(n_layers, ff::LayerMode::DECLINE);
    state.plan.modes[layer] = ff::LayerMode::INTERCEPT;
    state.file_kind = ff::FileKind::HEAD_GHOST;
    state.planless = false;
    fftest::AbortSentinelScheduler sentinel;
    state.scheduler = &sentinel;

    ff::SeamCallbackContext slot;
    slot.layer_idx = layer; slot.build_pass = ff::ff_pass_type::DECODE;
    slot.head_kind = ff::FileKind::HEAD_GHOST; slot.planless = false; slot.state = &state;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * node = ff::seam_build_node(ctx, gf, act, topk, w, GGML_TYPE_F32,
                                             hidden, n_tokens, &slot, layer);

    // LIVENESS + guard: with a fatal already recorded, refuse; original preserved; no dispatch.
    std::string out;
    bool r = ff::seam_debug_drive_seam_dispatch(&state, node, "[seam_original_fatal]", &out);
    FF_CHECK(r == false, "T-23: pending-error entry check refuses dispatch (returns false)");
    FF_CHECK(out == "[seam_original_fatal]",
             "T-23: original fatal preserved — no NEW token recorded");
    FF_CHECK(sentinel.called.load() == 0,
             "T-23: Scheduler NOT reached when a fatal is already pending");

    // CAN-FAIL: with NO pending error the SAME node dispatches (Scheduler reached once) —
    // proving the refusal above is caused by the pending error, not a broken node. (The
    // AbortSentinel reports bytes_written=0 so seam_run_intercept then aborts step-8 — but
    // the Scheduler WAS reached: called==1 is exactly the PN-6 defeat signature.)
    std::string out2;
    ff::seam_debug_drive_seam_dispatch(&state, node, "", &out2);
    FF_CHECK(sentinel.called.load() == 1,
             "T-23 can-fail: with no pending error the node dispatches (Scheduler reached)");

    ggml_free(ctx);
}

int main() {
    LogCapture::off(); // silence llama logs (none here)
    test_mode_table();
    test_decision_table();
    test_bounds();
    test_overflow();
    test_soa_and_validation();
    test_soa_strided();
    test_view_preconditions();
    test_hook_entry_pending_error();
    if (g_failures == 0) { std::printf("test-ff-seam-unit: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-seam-unit: %d FAILURES\n", g_failures);
    return 1;
}
