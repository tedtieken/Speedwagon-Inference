// SPDX-License-Identifier: MIT
// Speedwagon v0 — group 4.2 UNIT routes (todo-7 / T5). ctest labels ff, ff-4.2.
//
// Covers the branches unreachable via a whole-file load (lesson-13): the
// classifier table (D4), the 4.2.11 MTP-accept direction via ff::parse_and_validate
// (a full MTP load can't complete at b9867 — no MTP arch support), and the three
// §5 internal-error checks via a doctored post-load state (these double as the
// lesson-7 can-fail proofs). See test-plan §C + the 4.2.11 note.
#include "ff_test_util.h"
#include "ff/ghost.h"

#include <stdexcept>

using namespace fftest;

LogCapture * LogCapture::active = nullptr;

static std::string ART;
static std::string P(const char * f) { return ART + "/" + f; }

static void test_classifier() {
    std::fprintf(stderr, "[unit classifier table]\n");
    // routed-expert TRUE across the three shipped archs, Pattern B + Pattern A.
    for (const char * arch : {"qwen3moe", "qwen2moe", "qwen35moe"}) {
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.0.ffn_gate_exps.weight"), "B gate true");
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.7.ffn_up_exps.weight"),   "B up true");
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.3.ffn_down_exps.weight"), "B down true");
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.0.ffn_gate_exps.2.weight"), "A true");
    }
    // 2-20c (D-218 (fused ffn_gate_up enabler)): the carry-fused ffn_gate_up_exps WEIGHT is now ROUTED for a fused-allowlisted
    // arch (qwen35moe) — Pattern B AND Pattern A. Flipped from the pre-2-20c "fused false".
    FF_CHECK(ff::is_routed_expert_tensor_name("qwen35moe", "blk.0.ffn_gate_up_exps.weight"), "qwen35moe fused B routed (2-20c)");
    FF_CHECK(ff::is_routed_expert_tensor_name("qwen35moe", "blk.2.ffn_gate_up_exps.3.weight"), "qwen35moe fused A routed (2-20c)");
    // FALSE: shared expert, router, fused-on-NON-allowlisted arch, fused BIAS sidecar (§3.2
    // fused sidecars forbidden), scale sidecar, attention, embedding.
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen2moe", "blk.0.ffn_gate_shexp.weight"), "shexp false");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen3moe", "blk.0.ffn_gate_inp.weight"),   "router false");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen3moe", "blk.0.ffn_gate_up_exps.weight"), "fused false on non-allowlisted arch");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen35moe", "blk.0.ffn_gate_up_exps.bias"), "fused bias sidecar false (§3.2)");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen3moe", "blk.0.ffn_gate_exps_s.weight"), "scale sidecar false");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen3moe", "blk.0.attn_q.weight"), "attn false");
    FF_CHECK(!ff::is_routed_expert_tensor_name("qwen3moe", "token_embd.weight"), "embed false");
    // todo-2-4: the guard extends in LOCKSTEP with the splitter's ACTIVATION_TABLE — deepseek2 +
    // smallthinker (executed e2e) + olmoe (cite-only) accept the identical routed-expert naming;
    // shexp (deepseek2 shared experts) stays false (head-local by construction).
    // Canonical single-copy boundary: admitted component expert biases are ghosted;
    // router biases remain head-real.
    for (const char * arch : {"deepseek2", "smallthinker", "olmoe", "gpt-oss"}) {
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.1.ffn_gate_exps.weight"), "2-4 arch B gate true");
        FF_CHECK(ff::is_routed_expert_tensor_name(arch, "blk.5.ffn_down_exps.weight"), "2-4 arch B down true");
        FF_CHECK(!ff::is_routed_expert_tensor_name(arch, "blk.1.ffn_gate_inp.weight"), "2-4 arch router false");
    }
    FF_CHECK(!ff::is_routed_expert_tensor_name("deepseek2", "blk.1.ffn_gate_shexp.weight"), "deepseek2 shexp false");
    FF_CHECK(ff::is_routed_expert_tensor_name("gpt-oss", "blk.0.ffn_down_exps.bias"), "gpt-oss expert bias true (bank-only)");
    FF_CHECK(!ff::is_routed_expert_tensor_name("gpt-oss", "blk.0.ffn_gate_inp.bias"), "gpt-oss router bias false (head-side)");
    // 2-20b: nemotron_h_moe joins the allowlist in lockstep — STRUCTURALLY UNGATED, so its routed
    // experts are ONLY ffn_{up,down}_exps.weight (the anchored forms already match). The router bias
    // (exp_probs_b) + shared experts stay head-real / classify false.
    FF_CHECK(ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.ffn_up_exps.weight"), "nemotron up true");
    FF_CHECK(ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.ffn_down_exps.weight"), "nemotron down true");
    FF_CHECK(ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.ffn_up_exps.3.weight"), "nemotron A up true");
    FF_CHECK(!ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.ffn_gate_inp.weight"), "nemotron router false");
    FF_CHECK(!ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.exp_probs_b.bias"), "nemotron router bias false (head-side)");
    FF_CHECK(!ff::is_routed_expert_tensor_name("nemotron_h_moe", "blk.6.ffn_down_shexp.weight"), "nemotron shexp false");
    // Unknown architecture ⇒ conservative reject.
    FF_CHECK(!ff::is_routed_expert_tensor_name("llama", "blk.0.ffn_gate_exps.weight"), "unknown arch false");
}

static void test_mtp_positive_unit() {
    std::fprintf(stderr, "[4.2.11 mtp-accept via parse_and_validate]\n");
    const std::string path = P("n20_mtp_positive.gguf_ff");
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    FF_CHECK(g != nullptr, "n20 gguf opens");
    if (!g) { return; }
    std::string arch;
    int64_t aid = gguf_find_key(g, "general.architecture");
    if (aid >= 0 && gguf_get_kv_type(g, aid) == GGUF_TYPE_STRING) { arch = gguf_get_val_str(g, aid); }

    bool out_of_range = false;
    try {
        ff::parse_and_validate(g, path, arch); // mtp index >= n_layers, declared in mtp_layers
    } catch (const std::exception & e) {
        // A different branch is acceptable; ghost_layers_out_of_range is NOT — that
        // would mean the mtp namespace union was not honored (the point of 4.2.11).
        if (std::string(e.what()).find("[ghost_layers_out_of_range]") != std::string::npos) {
            out_of_range = true;
        }
    }
    FF_CHECK(!out_of_range, "mtp index in mtp_layers is NOT out-of-range (namespace union honored)");
    gguf_free(g);
}

// Build a doctored (name,tensor) list + GhostState to force each §5 internal-error
// branch. These are the can-fail proofs (lesson-7).
static void expect_branch(ff::GhostState & st,
                          const std::vector<std::pair<std::string, ggml_tensor *>> & tensors,
                          const char * token) {
    bool fired = false;
    try {
        ff::post_load_validate(st, tensors);
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(token) != std::string::npos) { fired = true; }
        else { std::fprintf(stderr, "  (got: %s)\n", e.what()); }
    }
    FF_CHECK(fired, token);
}

static void test_post_load_internal_errors() {
    std::fprintf(stderr, "[unit post-load internal-error can-fail proofs]\n");
    ggml_init_params ip{ 4 * ggml_tensor_overhead(), nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * ghost = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_set_name(ghost, "blk.1.ffn_gate_exps.weight");
    ggml_tensor * real = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_set_name(real, "token_embd.weight");

    int dummy = 0;

    auto make_state = []() {
        ff::GhostState st;
        st.meta.ff_path = true;
        st.meta.source_path = "doctored";
        st.ghost_names = {"blk.1.ffn_gate_exps.weight"};
        return st;
    };
    std::vector<std::pair<std::string, ggml_tensor *>> tensors = {
        {"blk.1.ffn_gate_exps.weight", ghost},
        {"token_embd.weight", real},
    };

    // Baseline (well-formed): ghost null-storage, real has data — must NOT throw.
    {
        ghost->data = nullptr; ghost->buffer = nullptr;
        real->data = &dummy;   real->buffer = nullptr;
        ff::GhostState st = make_state();
        bool threw = false;
        try { ff::post_load_validate(st, tensors); } catch (...) { threw = true; }
        FF_CHECK(!threw, "well-formed doctored state passes");
        FF_CHECK(st.ghost_tensors.count("blk.1.ffn_gate_exps.weight") == 1, "ghost ptr exposed");
    }
    // ghost_has_storage: ghost with a non-null data pointer.
    {
        ghost->data = &dummy; ghost->buffer = nullptr;
        real->data = &dummy;
        ff::GhostState st = make_state();
        expect_branch(st, tensors, "[ghost_has_storage]");
    }
    // ghost_on_backend: ghost with a backend buffer attached.
    {
        ghost->data = nullptr;
        ghost->buffer = reinterpret_cast<ggml_backend_buffer *>(&dummy);
        real->data = &dummy;
        ff::GhostState st = make_state();
        expect_branch(st, tensors, "[ghost_on_backend]");
    }
    // nonghost_missing_storage: real weight without any storage.
    {
        ghost->data = nullptr; ghost->buffer = nullptr;
        real->data = nullptr;  real->buffer = nullptr;
        ff::GhostState st = make_state();
        expect_branch(st, tensors, "[nonghost_missing_storage]");
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact-dir>\n", argv[0]); return 2; }
    ART = argv[1];
    LogCapture::off(); // silence loader logs during unit routes

    test_classifier();
    test_mtp_positive_unit();
    test_post_load_internal_errors();

    if (g_failures) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::fprintf(stderr, "PASS\n");
    return 0;
}
