// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam execution tests (todo-8 / T6, test-plan §C). Real
// llama_decode with mock Schedulers. Covers 4.3.5/4.3.6/4.3.7(exec)/4.3.8/4.3.9,
// the planless abort, hook-missing, dispatch-failure, zero-output, telemetry, and
// the SEAM-G6 reuse pass transition.

#include "ff/seam.h"
#include "ff_test_util.h"
#include "ff_seam_mock.h"

#include "ggml.h"
#include "llama.h"
#include "llama-ext.h"

#include <string>
#include <thread>
#include <vector>

using namespace fftest;
LogCapture * LogCapture::active = nullptr;

static ff::SeamPlan plan_ghost_intercept(const llama_model * m, int nl, uint32_t max_tok = 8192) {
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::DECLINE);
    const ff::FFMetadata * meta = ff::ff_metadata(*m);
    if (meta) for (uint32_t il : meta->ghost_tensor_layers) if ((int)il<nl) p.modes[il]=ff::LayerMode::INTERCEPT;
    p.max_tokens_per_request = max_tok;
    return p;
}
static int count_intercept(const ff::SeamPlan & p) {
    int n = 0; for (auto m : p.modes) if (m == ff::LayerMode::INTERCEPT) ++n; return n;
}
static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    return llama_init_from_model(m, cp);
}
// decode n consecutive tokens starting at the context's current position.
static int decode_tokens(llama_context * ctx, int n, int base = 0) {
    std::vector<llama_token> toks(n);
    for (int i = 0; i < n; ++i) { toks[i] = (base + i) % 64; }
    llama_batch b = llama_batch_get_one(toks.data(), n);
    return llama_decode(ctx, b);
}

// ---- 4.3.8 echo round-trip + hit count + SoA-on-wire + telemetry -----------
static void test_echo_roundtrip(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (echo)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan plan = plan_ghost_intercept(m, nl);
    const int n_int = count_intercept(plan);
    EchoScheduler echo;
    RecordingScheduler rec(&echo);
    ff::seam_install(*m, plan, {}, ff::FileKind::HEAD_GHOST, &rec);
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "echo: ctx");
    if (ctx) {
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc = decode_tokens(ctx, 4, 0);
        FF_CHECK(rc == 0, "4.3.8 echo: llama_decode succeeds");
        FF_CHECK((int) rec.calls.size() == n_int,
                 "4.3.8 echo: hit-count == n_intercepted x 1 ubatch");
        // seam_exec_soa_on_wire_shape (seam §4 step 6): per call n_assignments correct,
        // token-major, ids in range — on REAL routing outputs.
        bool soa_ok = !rec.calls.empty();
        for (auto & c : rec.calls) {
            if ((int) c.assignments.size() != (int)(c.n_tokens * 2)) soa_ok = false; // top_k=2
            for (size_t i = 1; i < c.assignments.token_idx.size(); ++i)
                if (c.assignments.token_idx[i] < c.assignments.token_idx[i-1]) soa_ok = false;
            for (auto e : c.assignments.expert_id) if (e >= 4) soa_ok = false; // n_experts=4
        }
        FF_CHECK(soa_ok, "soa_on_wire: n_assignments=n_tokens*top_k, token-major, ids in range");
        // a second decode step keeps hitting the callback (generation continues)
        rc = decode_tokens(ctx, 1, 4);
        FF_CHECK(rc == 0, "echo: second decode step succeeds");
        FF_CHECK((int) rec.calls.size() == 2 * n_int, "echo: hits accumulate over steps");
        // telemetry assembly (seam §8): Seam-owned + passthrough fields
        bool tel_ok = !rec.telemetry.empty();
        for (auto & t : rec.telemetry) {
            if (t.intercept_end_ns < t.intercept_start_ns) tel_ok = false;
            if (t.n_assignments != t.n_tokens * 2) tel_ok = false;
            if (t.n_unique_experts_in_assignment <= 0) tel_ok = false;
        }
        FF_CHECK(tel_ok, "telemetry: monotonic clocks, n_assignments, unique experts");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- 4.3.5 wrong-pass abort (hld D9 doctored-state route) ------------------
static void test_wrong_pass(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_prefill_local (wrong-pass)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::INTERCEPT);
    EchoScheduler echo; RecordingScheduler rec(&echo);
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &rec);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        // build+run the DECODE graph (seam node present), live_pass=DECODE — succeeds.
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc1 = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc1 == 0, "wrong-pass setup: decode graph builds+runs");
        const size_t calls_before = rec.calls.size();
        // doctor the live pass to PREFILL (session now claims prefill) WITHOUT rebuild,
        // then re-decode same shape so the DECODE graph (seam node) is reused.
        FF_CHECK(ff::seam_debug_set_live_pass(*m, ff::ff_pass_type::PREFILL), "doctor live pass");
        int rc2 = decode_tokens(ctx, 1, 1);
        FF_CHECK(rc2 != 0, "4.3.5 wrong-pass: reused seam graph under PREFILL aborts");
        FF_CHECK(log.has("[seam_wrong_pass]"), "4.3.5: [seam_wrong_pass] token logged");
        FF_CHECK(rec.calls.size() == calls_before, "4.3.5: zero dispatch after abort");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
    // can-fail: without the doctor step the reused decode completes.
    llama_model * m2 = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (m2) {
        const int nl2 = llama_model_n_layer(m2);
        ff::SeamPlan p2; p2.modes.assign(nl2, ff::LayerMode::INTERCEPT);
        EchoScheduler e2; ff::seam_install(*m2, p2, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &e2);
        llama_context * ctx2 = make_ctx(m2);
        if (ctx2) {
            llama_ff_set_pass(ctx2, (int) ff::ff_pass_type::DECODE);
            FF_CHECK(decode_tokens(ctx2, 1, 0) == 0, "can-fail: decode ok");
            FF_CHECK(decode_tokens(ctx2, 1, 1) == 0, "can-fail: reused decode completes w/o doctor");
            llama_free(ctx2);
        }
        llama_model_free(m2);
    }
}

// ---- SEAM-G6: the REAL graph-reuse pass transition (hld D4 / D-051 (graph-reuse fix)) --
// The blocking gap from review-1: the D4 allow_reuse ff_pass key had no test that
// could fail. This exercises the ACTUAL back-to-back llama_decode reuse path (NOT
// llama_graph_reserve, which bypasses process_ubatch's reuse branch). On
// head_prefill_local with an all-INTERCEPT plan the §6 decision is pass-dependent:
// PREFILL builds the LOCAL routed-expert FFN (no seam node, ZERO dispatches), DECODE
// builds the seam node (≥1 dispatch). A same-shape PREFILL-then-DECODE sequence must
// therefore REBUILD (the pass changed) — never silently reuse the prefill LOCAL graph
// for the decode pass. Under the reviewer's M1 mutation (delete the ff_pass comparison
// in allow_reuse) the prefill LOCAL graph IS reused for the decode pass: 0 dispatches,
// rc=0 — seam §6's forbidden silent-local-compute-on-decode. The DECODE assertion
// below then fails with exactly that signature (the recorded can-fail proof).
static void test_reuse_pass_transition(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_prefill_local (reuse-transition)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::INTERCEPT);
    EchoScheduler echo;
    RecordingScheduler rec(&echo);
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &rec);
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "reuse-transition: ctx");
    if (ctx) {
        // (1) PREFILL decode: head_prefill_local + intercept + prefill -> LOCAL_STOCK,
        //     so the graph has NO seam node and the Scheduler is never called.
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::PREFILL);
        int rc0 = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc0 == 0, "SEAM-G6: prefill decode succeeds (local FFN)");
        FF_CHECK(rec.calls.size() == 0,
                 "SEAM-G6: prefill pass dispatches nothing (local routed-expert FFN)");

        // (2) DECODE decode, SAME shape (1 token): the pass changed, so allow_reuse
        //     must return false -> REBUILD -> seam node -> >=1 dispatch. This is the
        //     assertion that FAILS under M1 (prefill LOCAL graph silently reused -> 0
        //     dispatches, the §6-forbidden case).
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc1 = decode_tokens(ctx, 1, 1);
        FF_CHECK(rc1 == 0, "SEAM-G6: decode pass succeeds (seam dispatch)");
        const size_t after_decode1 = rec.calls.size();
        FF_CHECK(after_decode1 >= 1,
                 "SEAM-G6: pass change rebuilds -> seam node dispatches (>=1) "
                 "[FAILS under M1: silent prefill-graph reuse => 0]");

        // (3) DECODE decode again, SAME shape: now the pass is unchanged, so reuse is
        //     legal (test_wrong_pass proves decode->decode reuse triggers) and the
        //     working seam context keeps dispatching -> hits accumulate.
        int rc2 = decode_tokens(ctx, 1, 2);
        FF_CHECK(rc2 == 0, "SEAM-G6: second decode succeeds");
        FF_CHECK(rec.calls.size() == 2 * after_decode1,
                 "SEAM-G6: decode->decode same-shape reuse keeps dispatching (hits accumulate)");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- intercept-set re-check (seam §4 step 1 bullet 1; Gap B) ----------------
// A reused seam node must re-check that its layer is STILL intercept in the live plan.
// Build a decode graph under an all-INTERCEPT plan (seam nodes present, dispatching),
// then seam_install an all-DECLINE plan (public overwrite path) WITHOUT rebuilding.
// A same-shape decode reuses the seam graph; the node now sits on a decline-mode layer
// and must abort [seam_layer_not_intercept] with ZERO further dispatch — before any
// allocation. Can-fail: the identical sequence WITHOUT the re-install completes.
static void test_intercept_set_recheck(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_prefill_local (recheck)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan p; p.modes.assign(nl, ff::LayerMode::INTERCEPT);
    EchoScheduler echo;
    RecordingScheduler rec(&echo);
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &rec);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc1 = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc1 == 0, "recheck setup: decode graph builds+dispatches");
        const size_t calls_before = rec.calls.size();
        FF_CHECK(calls_before >= 1, "recheck setup: seam dispatched at least once");
        // Overwrite the plan: same layer count, all DECLINE, SAME scheduler (so the
        // ONLY reason to abort is the intercept-set re-check, not a null Scheduler).
        ff::SeamPlan decline; decline.modes.assign(nl, ff::LayerMode::DECLINE);
        ff::seam_install(*m, decline, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &rec);
        int rc2 = decode_tokens(ctx, 1, 1);   // reuses the seam graph
        FF_CHECK(rc2 != 0, "Gap B: reused seam node on a now-decline layer aborts");
        FF_CHECK(log.has("[seam_layer_not_intercept]"),
                 "Gap B: [seam_layer_not_intercept] token logged");
        FF_CHECK(rec.calls.size() == calls_before,
                 "Gap B: zero dispatch after the intercept-set abort");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
    // can-fail: identical setup WITHOUT the decline re-install — the reused decode
    // completes and dispatches again (proves the abort is caused by the re-check).
    llama_model * m2 = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (m2) {
        const int nl2 = llama_model_n_layer(m2);
        ff::SeamPlan p2; p2.modes.assign(nl2, ff::LayerMode::INTERCEPT);
        EchoScheduler e2; RecordingScheduler rec2(&e2);
        ff::seam_install(*m2, p2, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &rec2);
        llama_context * c2 = make_ctx(m2);
        if (c2) {
            llama_ff_set_pass(c2, (int) ff::ff_pass_type::DECODE);
            FF_CHECK(decode_tokens(c2, 1, 0) == 0, "recheck can-fail: first decode ok");
            const size_t cb2 = rec2.calls.size();
            FF_CHECK(decode_tokens(c2, 1, 1) == 0, "recheck can-fail: reused decode completes w/o re-install");
            FF_CHECK(rec2.calls.size() > cb2, "recheck can-fail: still dispatching (no abort)");
            llama_free(c2);
        }
        llama_model_free(m2);
    }
}

// ---- 4.3.6 ghost misconfig build abort -------------------------------------
static void test_ghost_build_abort(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (build-abort)"); return; }
    const int nl = llama_model_n_layer(m);
    const ff::FFMetadata * meta = ff::ff_metadata(*m);
    int gl = (meta && !meta->ghost_tensor_layers.empty()) ? (int) meta->ghost_tensor_layers[0] : -1;
    // doctor: mark a GHOST layer decline (should be intercept) — the misconfiguration.
    ff::SeamPlan p = plan_ghost_intercept(m, nl);
    if (gl >= 0) p.modes[gl] = ff::LayerMode::DECLINE;
    AbortSentinelScheduler sentinel;
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_GHOST, &sentinel);
    LogCapture log; log.install();
    llama_context * ctx = make_ctx(m); // build hits build_lora_mm_id on a ghost -> throws
    FF_CHECK(ctx == nullptr, "4.3.6: context build fails (guard fired at build time)");
    FF_CHECK(log.has("[seam_ghost_consumed_build]"), "4.3.6: [seam_ghost_consumed_build] logged");
    FF_CHECK(sentinel.called.load() == 0, "4.3.6: no dispatch — died at build, not a kernel");
    LogCapture::off();
    if (ctx) llama_free(ctx);
    llama_model_free(m);

    // can-fail: the SAME doctored-decline plan on head_prefill_local (real weights)
    // builds fine — proving the guard detects the ghost specifically.
    llama_model * mp = load_model(dir + "/head_prefill_local.gguf_ff", true);
    if (mp) {
        const int nlp = llama_model_n_layer(mp);
        ff::SeamPlan pp; pp.modes.assign(nlp, ff::LayerMode::INTERCEPT);
        if (nlp > 0) pp.modes[0] = ff::LayerMode::DECLINE;
        EchoScheduler e; ff::seam_install(*mp, pp, {}, ff::FileKind::HEAD_PREFILL_LOCAL, &e);
        llama_context * cp = make_ctx(mp);
        FF_CHECK(cp != nullptr, "4.3.6 can-fail: decline on real-weights layer builds fine");
        if (cp) llama_free(cp);
        llama_model_free(mp);
    }
}

// ---- 4.3.6 runtime sweep unit (doctored graph) -----------------------------
static void test_ghost_sweep_unit(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (sweep)"); return; }
    const auto & gset = ff::ghost_set(*m);
    FF_CHECK(!gset.empty(), "sweep: ghost set non-empty");
    const ggml_tensor * ghost = gset.empty() ? nullptr : ff::ghost_tensor(*m, *gset.begin());
    FF_CHECK(ghost != nullptr, "sweep: got a ghost descriptor");

    ggml_init_params ip{ (size_t)1*1024*1024, nullptr, true /*no_alloc*/ };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * y = ggml_scale(ctx, x, 2.0f);   // node with src[0]=x
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    std::string tok;
    // can-fail direction first: non-ghost src passes
    FF_CHECK(ff::seam_sweep_graph(*m, g, &tok), "sweep can-fail: clean graph passes");
    // doctor: point the node's src at the ghost descriptor
    y->src[0] = const_cast<ggml_tensor *>(ghost);
    FF_CHECK(!ff::seam_sweep_graph(*m, g, &tok) &&
             tok.find("[seam_ghost_consumed_exec]") != std::string::npos,
             "4.3.6 sweep: ghost src -> [seam_ghost_consumed_exec]");
    ggml_free(ctx);
    llama_model_free(m);
}

// ---- planless abort (hld D5) -----------------------------------------------
static void test_planless_abort(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (planless)"); return; }
    // NO seam_install — planless. Ghost set drives the structural seam node; executing
    // it aborts loudly.
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "planless: ctx builds");
    if (ctx) {
        LogCapture log; log.install();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc != 0, "planless: real decode aborts");
        FF_CHECK(log.has("[seam_no_plan]"), "planless: [seam_no_plan] token logged");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- hook-missing abort (hld D1 hazard) ------------------------------------
static void test_hook_missing(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (hook-missing)"); return; }
    const int nl = llama_model_n_layer(m);
    EchoScheduler echo;
    ff::seam_install(*m, plan_ghost_intercept(m, nl), {}, ff::FileKind::HEAD_GHOST, &echo);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        ff::seam_debug_skip_next_hook_install(*m, true); // bypass the install site once
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc != 0, "hook-missing: decode aborts before graph_compute");
        FF_CHECK(log.has("[seam_hook_missing]"), "hook-missing: [seam_hook_missing] logged");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
    // can-fail: identical setup WITHOUT the skip — the hook installs, decode runs.
    llama_model * m2 = load_model(dir + "/head_ghost.gguf_ff", true);
    if (m2) {
        const int nl2 = llama_model_n_layer(m2);
        EchoScheduler e2;
        ff::seam_install(*m2, plan_ghost_intercept(m2, nl2), {}, ff::FileKind::HEAD_GHOST, &e2);
        llama_context * c2 = make_ctx(m2);
        if (c2) {
            llama_ff_set_pass(c2, (int) ff::ff_pass_type::DECODE);
            FF_CHECK(decode_tokens(c2, 1, 0) == 0, "hook-missing can-fail: with hook installed, decode runs");
            llama_free(c2);
        }
        llama_model_free(m2);
    }
}

// ---- 4.3.7 exec bounds (SEAM-E5) -------------------------------------------
static void test_bounds_live(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (bounds)"); return; }
    const int nl = llama_model_n_layer(m);
    ff::SeamPlan p = plan_ghost_intercept(m, nl, /*max_tok*/2);
    AbortSentinelScheduler sentinel;
    ff::seam_install(*m, p, {}, ff::FileKind::HEAD_GHOST, &sentinel);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::PREFILL);
        int rc = decode_tokens(ctx, 4, 0); // 4 > max_tokens_per_request(2)
        FF_CHECK(rc != 0, "SEAM-E5: over-bound batch aborts");
        FF_CHECK(log.has("[seam_bounds]"), "SEAM-E5: [seam_bounds] token logged");
        FF_CHECK(sentinel.called.load() == 0, "SEAM-E5: abort precedes dispatch");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- dispatch failure fatal (seam §4 error handling) -----------------------
static void test_dispatch_failure(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (err)"); return; }
    const int nl = llama_model_n_layer(m);
    ErrorScheduler err;
    ff::seam_install(*m, plan_ghost_intercept(m, nl), {}, ff::FileKind::HEAD_GHOST, &err);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc != 0, "dispatch-failure: no local fallback, decode fails");
        FF_CHECK(log.has("[seam_dispatch_failed]"), "dispatch-failure: token logged");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- zero output legal (seam §4 step 8) ------------------------------------
static void test_zero_output(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (zero)"); return; }
    const int nl = llama_model_n_layer(m);
    ZeroScheduler zero;
    ff::seam_install(*m, plan_ghost_intercept(m, nl), {}, ff::FileKind::HEAD_GHOST, &zero);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        FF_CHECK(decode_tokens(ctx, 1, 0) == 0, "zero-output: all-zero rows are legal");
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- T-22: bytes_written tightening now fatal (hld D11.1; ADR-003 (3)) -----
// A success DispatchResult that reports bytes_written==0 used to be tolerated as
// "unreported". A real Dispatcher always reports, so the step-8 check is now
// unconditional: success+0 must abort [seam_validate]. PN-6 defeat: restore the
// `!= 0` leniency in callback.cpp -> this stops aborting -> T-22 fails.
static void test_bytes_written_zero_fatal(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (bytes_written)"); return; }
    const int nl = llama_model_n_layer(m);
    BytesUnreportedScheduler bz;
    ff::seam_install(*m, plan_ghost_intercept(m, nl), {}, ff::FileKind::HEAD_GHOST, &bz);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        int rc = decode_tokens(ctx, 1, 0);
        FF_CHECK(rc != 0, "T-22: success + bytes_written==0 now aborts the decode");
        FF_CHECK(log.has("[seam_validate]"), "T-22: [seam_validate] step-8 token logged");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
    // can-fail: an Echo mock reporting capacity (bytes_written==expected) still decodes.
    llama_model * m2 = load_model(dir + "/head_ghost.gguf_ff", true);
    if (m2) {
        const int nl2 = llama_model_n_layer(m2);
        EchoScheduler e2;
        ff::seam_install(*m2, plan_ghost_intercept(m2, nl2), {}, ff::FileKind::HEAD_GHOST, &e2);
        llama_context * c2 = make_ctx(m2);
        if (c2) {
            llama_ff_set_pass(c2, (int) ff::ff_pass_type::DECODE);
            FF_CHECK(decode_tokens(c2, 1, 0) == 0,
                     "T-22 can-fail: bytes_written==expected (Echo) still decodes");
            llama_free(c2);
        }
        llama_model_free(m2);
    }
}

// ---- 4.3.9 blocking-safe context -------------------------------------------
static void test_blocking_context(const std::string & dir) {
    llama_model * m = load_model(dir + "/head_ghost.gguf_ff", true);
    if (!m) { FF_CHECK(false, "load head_ghost (blocking)"); return; }
    const int nl = llama_model_n_layer(m);
    SlowEchoScheduler slow; slow.sleep_ms = 20;
    RecordingScheduler rec(&slow);
    ff::seam_install(*m, plan_ghost_intercept(m, nl), {}, ff::FileKind::HEAD_GHOST, &rec);
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        LogCapture log; log.install();
        const std::thread::id main_id = std::this_thread::get_id();
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        bool all_ok = true;
        for (int step = 0; step < 8; ++step) { if (decode_tokens(ctx, 1, step) != 0) all_ok = false; }
        FF_CHECK(all_ok, "4.3.9: 8 decode steps x intercept layers complete, no deadlock");
        bool same_thread = !rec.calls.empty();
        for (auto & c : rec.calls) if (c.thread_id != main_id) same_thread = false;
        FF_CHECK(same_thread, "4.3.9: hook runs on the llama_decode caller thread (blocking-safe)");
        FF_CHECK(!log.has("warn") && !log.has("WARN"),
                 "4.3.9: no backend scheduler warnings during blocking dispatch");
        LogCapture::off();
        llama_free(ctx);
    }
    llama_model_free(m);
}

// ---- zero-drift: stock-model neutrality (test-plan §D seam_zd_stock_neutrality) --
static void test_stock_neutrality(const std::string & dir) {
    llama_model * m = load_model(dir + "/toy_source.gguf", true);
    if (!m) { FF_CHECK(false, "load toy_source (stock)"); return; }
    // A stock load gets NO seam state and NO ghost set -> the FF hook is never needed
    // (arch.md back-compat / F3 canary invariant): zero flag-on footprint.
    FF_CHECK(!ff::seam_hook_needed(*m), "stock model: FF hook predicate false (no seam footprint)");
    FF_CHECK(ff::seam_state(*m) == nullptr, "stock model: no seam state installed");
    llama_context * ctx = make_ctx(m);
    if (ctx) {
        llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
        FF_CHECK(decode_tokens(ctx, 4, 0) == 0, "stock model: decode runs with flag on (no intercept)");
        llama_free(ctx);
    }
    llama_model_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact_dir>\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    llama_log_set(&LogCapture::silence, nullptr);
    llama_backend_init();
    test_stock_neutrality(dir);
    test_echo_roundtrip(dir);
    test_reuse_pass_transition(dir);
    test_intercept_set_recheck(dir);
    test_wrong_pass(dir);
    test_ghost_build_abort(dir);
    test_ghost_sweep_unit(dir);
    test_planless_abort(dir);
    test_hook_missing(dir);
    test_bounds_live(dir);
    test_dispatch_failure(dir);
    test_zero_output(dir);
    test_bytes_written_zero_fatal(dir);
    test_blocking_context(dir);
    llama_backend_free();
    if (g_failures == 0) { std::printf("test-ff-seam-exec: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-seam-exec: %d FAILURES\n", g_failures);
    return 1;
}
