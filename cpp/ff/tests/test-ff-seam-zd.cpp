// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam ZERO-DRIFT direct end-to-end test (todo-8 / T6, test-plan
// §ZD seam_zd_all_decline_e2e). Lands the reviewer's transcribed all-decline harness
// as a self-checking ctest.
//
// The guarantee (arch.md back-compat / seam §6): installing a placement plan whose
// modes are ALL DECLINE, with the FF eval hook LIVE, must perturb generation by
// exactly zero bytes vs a stock (no-seam) load of the same head. All-decline means
// every layer's §6 decision is LOCAL_STOCK, so no seam node ever enters the graph and
// the hook (installed because seam_state is present) never fires — but the whole FF
// machinery (state registry, hook trampoline, allow_reuse pass key, PP3 sweep) is
// engaged. This is the direct evidence review-1 asked to land.
//
// Method (the reviewer's driver, reproduced): greedy BOS-seeded 8-step generation;
// per step record the argmax token AND an FNV-1a hash over the FULL logits buffer.
// Leg A = flag-on all-decline + live hook. Leg B = a NO-PLAN reference load in the
// SAME binary (no seam_install -> seam_state null -> the §6 decision is LOCAL_STOCK
// everywhere -> stock graph). Note: head_prefill_local carries an active-but-empty
// ghost state (zero ghost tensors), so the FF hook is present on BOTH legs but fires
// on nothing; the comparison therefore isolates exactly the effect of installing an
// all-decline PLAN. Byte-identity of the two transcripts (tokens AND logits hashes)
// is the zero-drift proof.
//
// Cross-build note: flag-on-stock == flag-off-stock is separately pinned byte-for-byte
// by ci.sh stage-5b F3 (toy_source flag-on vs flag-off) + F2; composing that with this
// in-process all-decline-vs-stock identity gives the full flag-on-all-decline ==
// flag-off transitive chain the reviewer accepted (review-1 zero-drift ruling). The
// ff test dir is not configured in the flag-off build, so the reference leg is the
// in-process stock load rather than a second binary — recorded as a deviation.

#include "ff/seam.h"
#include "ff_test_util.h"

#include "ggml.h"
#include "llama.h"
#include "llama-ext.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace fftest;
LogCapture * LogCapture::active = nullptr;

struct Step { llama_token tok; uint64_t fnv; };

// FNV-1a over the raw bytes of the full logits buffer (n_vocab floats).
static uint64_t fnv1a(const void * data, size_t nbytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = 1469598103934665603ull;              // FNV offset basis
    for (size_t i = 0; i < nbytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }  // FNV prime
    return h;
}

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    return llama_init_from_model(m, cp);
}

// Greedy BOS-seeded generation. `steps` decode calls; each records argmax + logits FNV.
static bool generate_transcript(llama_context * ctx, const llama_model * m, int steps,
                                std::vector<Step> * out) {
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token tok = llama_vocab_bos(vocab);
    if (tok < 0) { tok = 0; }   // toy vocab fallback
    for (int s = 0; s < steps; ++s) {
        llama_batch b = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b) != 0) { return false; }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { return false; }
        llama_token argmax = 0;
        float best = logits[0];
        for (int i = 1; i < n_vocab; ++i) { if (logits[i] > best) { best = logits[i]; argmax = i; } }
        Step st;
        st.tok = argmax;
        st.fnv = fnv1a(logits, (size_t) n_vocab * sizeof(float));
        out->push_back(st);
        tok = argmax;   // greedy feedback
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact_dir>\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const std::string head = dir + "/head_prefill_local.gguf_ff";
    const int STEPS = 8;

    llama_log_set(&LogCapture::silence, nullptr);
    llama_backend_init();

    // --- can-fail self-test: the comparator must be able to DISTINGUISH transcripts
    // (lesson-7 — a byte-comparison that can't fail pins nothing). Two different
    // logits buffers must produce different FNV hashes and be caught by the compare.
    {
        float a[4] = {0.0f, 1.0f, 2.0f, 3.0f};
        float b[4] = {0.0f, 1.0f, 2.0f, 3.5f};
        FF_CHECK(fnv1a(a, sizeof(a)) != fnv1a(b, sizeof(b)),
                 "ZD can-fail: FNV distinguishes differing logits buffers");
        FF_CHECK(fnv1a(a, sizeof(a)) == fnv1a(a, sizeof(a)),
                 "ZD can-fail: FNV is deterministic for identical buffers");
    }

    // --- Leg A: flag-on, all-DECLINE plan installed + FF hook live -------------
    std::vector<Step> leg_a;
    {
        llama_model * m = load_model(head, true);
        if (!m) { FF_CHECK(false, "ZD: load head_prefill_local (all-decline leg)"); }
        else {
            const int nl = llama_model_n_layer(m);
            ff::SeamPlan plan; plan.modes.assign(nl, ff::LayerMode::DECLINE);
            ff::seam_install(*m, plan, {}, ff::FileKind::HEAD_PREFILL_LOCAL, nullptr);
            FF_CHECK(ff::seam_hook_needed(*m),
                     "ZD: hook is live under an installed all-decline plan");
            llama_context * ctx = make_ctx(m);
            FF_CHECK(ctx != nullptr, "ZD: all-decline ctx");
            if (ctx) {
                llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
                FF_CHECK(generate_transcript(ctx, m, STEPS, &leg_a),
                         "ZD: all-decline generation completes");
                llama_free(ctx);
            }
            llama_model_free(m);
        }
    }

    // --- Leg B: stock reference (no seam install; pure stock path) -------------
    std::vector<Step> leg_b;
    {
        llama_model * m = load_model(head, true);
        if (!m) { FF_CHECK(false, "ZD: load head_prefill_local (stock leg)"); }
        else {
            FF_CHECK(ff::seam_state(*m) == nullptr,
                     "ZD: reference leg has NO seam plan installed (stock graph)");
            llama_context * ctx = make_ctx(m);
            FF_CHECK(ctx != nullptr, "ZD: stock ctx");
            if (ctx) {
                llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
                FF_CHECK(generate_transcript(ctx, m, STEPS, &leg_b),
                         "ZD: stock generation completes");
                llama_free(ctx);
            }
            llama_model_free(m);
        }
    }

    // --- Byte-comparison: tokens AND logits FNV, per step ----------------------
    bool identical = (leg_a.size() == leg_b.size()) && !leg_a.empty();
    FF_CHECK(leg_a.size() == (size_t) STEPS && leg_b.size() == (size_t) STEPS,
             "ZD: both legs produced STEPS steps");
    for (size_t i = 0; i < leg_a.size() && i < leg_b.size(); ++i) {
        // Emit the transcript (deterministic; ci.sh can grep the verdict).
        std::printf("ZD step %zu  all_decline{tok=%d fnv=%016llx}  stock{tok=%d fnv=%016llx}\n",
                    i, leg_a[i].tok, (unsigned long long) leg_a[i].fnv,
                    leg_b[i].tok, (unsigned long long) leg_b[i].fnv);
        if (leg_a[i].tok != leg_b[i].tok || leg_a[i].fnv != leg_b[i].fnv) { identical = false; }
    }
    FF_CHECK(identical,
             "seam_zd_all_decline_e2e: all-decline+hook generation is byte-identical to stock "
             "(argmax tokens AND full-logits FNV over 8 greedy steps)");

    llama_backend_free();
    if (g_failures == 0 && identical) {
        std::printf("ZD-MATCH: all-decline == stock (byte-identical over %d steps)\n", STEPS);
        std::printf("test-ff-seam-zd: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test-ff-seam-zd: %d FAILURES\n", g_failures);
    return 1;
}
