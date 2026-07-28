// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-2-5 live-load synthesis + fifth-disposition unit tier.
// ctest: ff-2-5-ghost-live (labels ff, ff-4.2). Fixtures: .ff42-artifacts.
//
// Proves the Gate-0 zero-fork-edit channel and the head-side synthesis legs
// WITHOUT loading a model (ff_ghost + gguf only, no libllama):
//   * GATE-0.1 — an armed one-shot override drives ff::parse_and_validate to the
//     synthesized-ghost disposition via the UNCHANGED (meta, fname, arch)
//     signature the fork call sites (llama-model-loader.cpp:566/:710) already use.
//   * L-SYNTH   — synthesize_live_ghost_state on toy_source.gguf + the toy swarm
//     placement == the baked head_ghost.gguf_ff speedwagon.* set (identity leg).
//   * L-INTENT  — one-shot, path-bound, fail-closed lifecycle (mismatch, consume,
//     nested-arm, clear).
//   * L-STOCK-UNCHANGED — unarmed stock `.gguf` still returns ff_path=false.
//   * L-MMAP    — synthesized HEAD_GHOST records force_non_mmap; PREFILL_LOCAL does not.
//   * L-PREFILL — prefill_local placement => HEAD_PREFILL_LOCAL, empty ghost set.
//   * PN-6      — mutation self-audit: defeat the override (wrong path / unarmed)
//     and confirm the fall-back to the stock disposition.
#include "ff/ghost.h"

#include "gguf.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
    else         { std::fprintf(stderr, "  ok:   %s\n", (msg)); } \
} while (0)

static std::string ART;
static std::string P(const char * f) { return ART + "/" + f; }

// --- independent (test-side) reads of the baked head, gguf-only ---------------
static std::set<std::string> baked_str_array(const std::string & path, const char * key) {
    std::set<std::string> out;
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return out; }
    int64_t kid = gguf_find_key(g, key);
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(g, kid) == GGUF_TYPE_STRING) {
        size_t n = gguf_get_arr_n(g, kid);
        for (size_t i = 0; i < n; ++i) { out.insert(gguf_get_arr_str(g, kid, i)); }
    }
    gguf_free(g);
    return out;
}

static std::vector<uint32_t> baked_u32_array(const std::string & path, const char * key) {
    std::vector<uint32_t> out;
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return out; }
    int64_t kid = gguf_find_key(g, key);
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(g, kid) == GGUF_TYPE_UINT32) {
        size_t n = gguf_get_arr_n(g, kid);
        const auto * d = static_cast<const uint32_t *>(gguf_get_arr_data(g, kid));
        out.assign(d, d + n);
    }
    gguf_free(g);
    std::sort(out.begin(), out.end());
    return out;
}

static std::string baked_str(const std::string & path, const char * key) {
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return ""; }
    std::string out;
    int64_t kid = gguf_find_key(g, key);
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_STRING) { out = gguf_get_val_str(g, kid); }
    gguf_free(g);
    return out;
}

// Canonical toy placement: every routed main-stack layer intercepts. Live-load
// synthesis is not itself an artifact writer, but this makes its ghost boundary
// equal the source-only canonical head.
static ff::LivePlacement toy_placement(const std::string & source_path, bool prefill_local) {
    ff::LivePlacement pl;
    pl.arch          = "qwen3moe";
    pl.source_path   = source_path;
    pl.n_layers      = 3;
    pl.prefill_local = prefill_local;
    pl.layer_modes[0] = ff::FF_LAYER_INTERCEPT;
    pl.layer_modes[1] = ff::FF_LAYER_INTERCEPT;
    pl.layer_modes[2] = ff::FF_LAYER_INTERCEPT;
    // Canonical artifact metadata deliberately has no baked swarm hash.
    pl.swarm_yaml_sha256 = "";
    return pl;
}

static gguf_context * open_meta(const std::string & path) {
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    return gguf_init_from_file(path.c_str(), gp);
}

// L-SYNTH + L-MMAP: the metadata-identity leg.
static void test_synth_identity() {
    std::fprintf(stderr, "[L-SYNTH metadata identity + L-MMAP]\n");
    const std::string src  = P("toy_source.gguf");
    const std::string head = P("head_ghost.gguf_ff");
    gguf_context * meta = open_meta(src);
    CHECK(meta != nullptr, "toy_source.gguf opens");
    if (!meta) { return; }

    ff::GhostState st = ff::synthesize_live_ghost_state(meta, toy_placement(src, /*prefill*/ false));

    CHECK(st.meta.ff_path, "synth ff_path=true");
    CHECK(st.meta.live_synthesized, "synth marked live_synthesized");
    CHECK(st.meta.file_kind == "head_ghost", "synth file_kind=head_ghost");
    CHECK(st.meta.force_non_mmap, "L-MMAP: HEAD_GHOST forces non-mmap (§C2)");
    CHECK(st.meta.n_layers == 3, "synth n_layers=3");

    // ghost names == baked set.
    std::set<std::string> synth_names(st.ghost_names.begin(), st.ghost_names.end());
    std::set<std::string> baked_names = baked_str_array(head, "speedwagon.ghost_tensor_names");
    CHECK(!baked_names.empty(), "baked ghost_tensor_names present");
    CHECK(synth_names == baked_names, "L-SYNTH: synthesized ghost set == baked ghost set");

    // ghost layers, declined, n_layers, swarm sha == baked.
    std::vector<uint32_t> synth_gl = st.meta.ghost_tensor_layers;
    std::sort(synth_gl.begin(), synth_gl.end());
    CHECK(synth_gl == baked_u32_array(head, "speedwagon.ghost_tensor_layers"),
          "L-SYNTH: ghost_tensor_layers == baked [0,1,2]");
    std::vector<uint32_t> synth_decl = st.meta.declined_layers;
    std::sort(synth_decl.begin(), synth_decl.end());
    CHECK(synth_decl == baked_u32_array(head, "speedwagon.declined_layers"),
          "L-SYNTH: declined_layers == baked (empty canonical boundary)");
    // dense + mtp equality too (complete the L-SYNTH field set — the toy baked head has
    // neither dense_layers nor mtp_layers, so both must synthesize empty).
    std::vector<uint32_t> synth_dense = st.meta.dense_layers;
    std::sort(synth_dense.begin(), synth_dense.end());
    CHECK(synth_dense == baked_u32_array(head, "speedwagon.dense_layers"),
          "L-SYNTH: dense_layers == baked (empty)");
    CHECK(st.meta.mtp_layers == baked_u32_array(head, "speedwagon.mtp_layers"),
          "L-SYNTH: mtp_layers == baked (empty for v0)");
    CHECK(st.meta.swarm_yaml_sha256 == baked_str(head, "speedwagon.swarm_yaml_sha256"),
          "L-SHA: canonical baked swarm hash is not applicable");

    gguf_free(meta);
}

// GATE-0.1: the armed override drives parse_and_validate via the UNCHANGED
// 3-arg fork signature. Also the PN-6 defeat leg.
static void test_gate0_fifth_disposition() {
    std::fprintf(stderr, "[GATE-0.1 fifth disposition via unchanged parse_and_validate signature]\n");
    const std::string src = P("toy_source.gguf");
    gguf_context * meta = open_meta(src);
    CHECK(meta != nullptr, "toy_source.gguf opens");
    if (!meta) { return; }

    // PN-6 (baseline, unarmed): the SAME call the fork makes falls through to stock.
    ff::clear_live_ghost_override();
    {
        ff::GhostState stock = ff::parse_and_validate(meta, src, "qwen3moe");
        CHECK(!stock.meta.ff_path, "PN-6 defeat: unarmed stock .gguf -> ff_path=false (stock)");
        CHECK(stock.ghost_names.empty(), "PN-6 defeat: no ghosts on the stock path");
    }

    // ARM, then the fork-signature call returns the synthesized ghost path.
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
    CHECK(ff::live_ghost_override_armed(), "override armed");
    {
        ff::GhostState live = ff::parse_and_validate(meta, src, "qwen3moe");
        CHECK(live.meta.ff_path, "GATE-0.1: armed override -> parse_and_validate ff_path=true");
        CHECK(live.meta.file_kind == "head_ghost", "GATE-0.1: file_kind=head_ghost");
        CHECK(live.meta.live_synthesized, "GATE-0.1: live_synthesized set");
        CHECK(!live.ghost_names.empty(), "GATE-0.1: synthesized ghost set present");
    }
    CHECK(!ff::live_ghost_override_armed(), "override consumed one-shot (disarmed after use)");

    // Consumed: a second call with no re-arm is stock again (single-consumer).
    {
        ff::GhostState again = ff::parse_and_validate(meta, src, "qwen3moe");
        CHECK(!again.meta.ff_path, "one-shot: second call without re-arm is stock");
    }
    gguf_free(meta);
}

// L-INTENT: path-bound mismatch, fail-closed nesting, idempotent clear.
static void test_intent_lifecycle() {
    std::fprintf(stderr, "[L-INTENT one-shot/path-bound/fail-closed lifecycle]\n");
    const std::string src = P("toy_source.gguf");
    gguf_context * meta = open_meta(src);
    if (!meta) { CHECK(false, "toy_source opens"); return; }

    ff::clear_live_ghost_override();
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));

    // Path mismatch: a DIFFERENT path does not consume, override stays armed.
    ff::GhostState out;
    CHECK(!ff::take_live_ghost_override("/some/other/model.gguf", out),
          "path mismatch does not consume");
    CHECK(ff::live_ghost_override_armed(), "override still armed after mismatch");

    // Exact path consumes.
    CHECK(ff::take_live_ghost_override(src, out), "exact path consumes");
    CHECK(!ff::live_ghost_override_armed(), "disarmed after consume");
    CHECK(out.meta.file_kind == "head_ghost", "consumed state carries the synthesized kind");

    // Nested arm is fail-closed.
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
    bool nested_threw = false;
    try {
        ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
    } catch (const std::exception & e) {
        if (std::string(e.what()).find("[live_override_nested]") != std::string::npos) { nested_threw = true; }
    }
    CHECK(nested_threw, "nested arm fails closed [live_override_nested]");

    // Cross-thread consume of the EXACT armed path is a lifecycle error: fails closed
    // with a DISTINCT stable branch token (L-INTENT), the override stays armed for its
    // owner, and the owner still consumes it. A path MISMATCH on another thread is NOT a
    // misuse (returns false, no token) — covered above. (Clear first: the nested-arm
    // block above left arm #1 armed.)
    ff::clear_live_ghost_override();
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
    bool cross_thread_token = false;
    std::thread th([&] {
        ff::GhostState o;
        try { (void) ff::take_live_ghost_override(src, o); }   // exact path, WRONG thread
        catch (const std::exception & e) {
            if (std::string(e.what()).find("[live_override_cross_thread]") != std::string::npos) {
                cross_thread_token = true;
            }
        }
    });
    th.join();
    CHECK(cross_thread_token, "cross-thread same-path take fails closed [live_override_cross_thread]");
    CHECK(ff::live_ghost_override_armed(), "override still armed after cross-thread attempt");
    // A DIFFERENT path from another thread is not a misuse: no token, no consume.
    bool other_path_token = false, other_path_consumed = true;
    std::thread th2([&] {
        ff::GhostState o;
        try { other_path_consumed = ff::take_live_ghost_override("/some/other/model.gguf", o); }
        catch (const std::exception &) { other_path_token = true; }
    });
    th2.join();
    CHECK(!other_path_token && !other_path_consumed, "cross-thread DIFFERENT path: no token, no consume");
    CHECK(ff::take_live_ghost_override(src, out), "owner thread still consumes it");
    CHECK(!ff::live_ghost_override_armed(), "disarmed after owner consume");

    // Failed synthesis (empty HEAD_GHOST placement) throws BEFORE any arm -> nothing armed.
    ff::LivePlacement bad = toy_placement(src, false);
    bad.layer_modes.clear();                 // no intercept layer -> empty ghost set -> throw
    bool synth_threw = false;
    try { (void) ff::synthesize_live_ghost_state(meta, bad); }
    catch (const std::exception & e) {
        if (std::string(e.what()).find("[live_synth_no_ghosts]") != std::string::npos) { synth_threw = true; }
    }
    CHECK(synth_threw, "empty HEAD_GHOST synthesis throws [live_synth_no_ghosts]");
    CHECK(!ff::live_ghost_override_armed(), "a throwing synthesis leaves NO override armed");

    // THE M1 FIX (gap-fix-2): the RAII guard clears an ARMED override if the guarded
    // window (the model load) throws before the override is consumed. This is the real
    // leak the earlier "exception cleanup" test missed (it threw BEFORE arming).
    CHECK(!ff::live_ghost_override_armed(), "precondition: unarmed before guard");
    bool guard_cleared = false;
    try {
        ff::LiveGhostOverrideGuard guard(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
        CHECK(ff::live_ghost_override_armed(), "guard armed the override");
        // simulate load_head throwing AFTER arm, BEFORE consume/disarm:
        throw std::runtime_error("simulated load failure in the guarded window");
        // (unreached) guard.disarm();
    } catch (const std::exception &) {
        guard_cleared = !ff::live_ghost_override_armed();
    }
    CHECK(guard_cleared, "RAII guard CLEARS the armed override when the guarded window throws (M1)");
    // And a guard that reaches disarm() (successful consume) does NOT clear a later arm:
    {
        ff::LiveGhostOverrideGuard g2(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
        CHECK(ff::take_live_ghost_override(src, out), "owner consumes inside the guard scope");
        g2.disarm();                                  // success path
    }
    CHECK(!ff::live_ghost_override_armed(), "post-consume+disarm: nothing armed (no double-clear hazard)");

    // THE GENERATION FIX (gap-fix-3): the exact Codex interleaving — a guard whose window
    // FAILS (no disarm) after its own override was consumed must NOT clear a NEWER override
    // armed in between. arm A (guard, NO disarm) -> consume A -> arm B (new generation) ->
    // A's guard destructs -> B MUST SURVIVE.
    ff::clear_live_ghost_override();
    {
        ff::LiveGhostOverrideGuard guardA(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
        CHECK(ff::take_live_ghost_override(src, out), "A consumed inside guardA's scope");
        CHECK(!ff::live_ghost_override_armed(), "disarmed after A consume");
        // thread B arms a NEW override (different generation) before guardA destructs.
        ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, toy_placement(src, false)));
        CHECK(ff::live_ghost_override_armed(), "B armed while guardA still in scope (no disarm on A)");
        // guardA destructs here (end of block) WITHOUT disarm — must leave B alone.
    }
    CHECK(ff::live_ghost_override_armed(), "B SURVIVES guardA's destruction (generation-scoped clear)");
    CHECK(ff::take_live_ghost_override(src, out), "B is still consumable (not clobbered)");
    ff::clear_live_ghost_override();

    // Clear is idempotent.
    ff::clear_live_ghost_override();
    ff::clear_live_ghost_override();
    CHECK(!ff::live_ghost_override_armed(), "clear disarms (idempotent)");
    gguf_free(meta);
}

// L-STOCK-UNCHANGED: an unarmed stock `.gguf` is byte-preserved stock behavior.
static void test_stock_unchanged() {
    std::fprintf(stderr, "[L-STOCK-UNCHANGED]\n");
    const std::string src = P("toy_source.gguf");
    gguf_context * meta = open_meta(src);
    if (!meta) { CHECK(false, "toy_source opens"); return; }
    ff::clear_live_ghost_override();
    ff::GhostState st = ff::parse_and_validate(meta, src, "qwen3moe");
    CHECK(!st.meta.ff_path, "unarmed stock -> ff_path=false");
    CHECK(!st.meta.live_synthesized, "unarmed stock -> not live_synthesized");
    CHECK(st.ghost_names.empty(), "unarmed stock -> no ghosts");
    gguf_free(meta);
}

// L-PREFILL: prefill_local placement => HEAD_PREFILL_LOCAL, empty ghost set, may mmap.
static void test_prefill_local() {
    std::fprintf(stderr, "[L-PREFILL prefill_local synthesis]\n");
    const std::string src  = P("toy_source.gguf");
    const std::string head = P("head_prefill_local.gguf_ff");
    gguf_context * meta = open_meta(src);
    if (!meta) { CHECK(false, "toy_source opens"); return; }
    ff::GhostState st = ff::synthesize_live_ghost_state(meta, toy_placement(src, /*prefill*/ true));
    CHECK(st.meta.ff_path, "prefill synth ff_path=true");
    CHECK(st.meta.file_kind == "head_prefill_local", "prefill -> head_prefill_local");
    CHECK(st.ghost_names.empty(), "prefill -> empty ghost set");
    CHECK(!st.meta.force_non_mmap, "L-MMAP: prefill_local may mmap (force_non_mmap=false)");
    // declined derives from placement even under prefill (matches baked).
    std::vector<uint32_t> synth_decl = st.meta.declined_layers;
    std::sort(synth_decl.begin(), synth_decl.end());
    CHECK(synth_decl == baked_u32_array(head, "speedwagon.declined_layers"),
          "L-PREFILL legacy reader fixture has empty declined_layers");
    gguf_free(meta);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact-dir>\n", argv[0]); return 2; }
    ART = argv[1];

    test_synth_identity();
    test_gate0_fifth_disposition();
    test_intent_lifecycle();
    test_stock_unchanged();
    test_prefill_local();

    if (g_failures) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::fprintf(stderr, "PASS\n");
    return 0;
}
