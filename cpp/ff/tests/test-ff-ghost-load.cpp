// SPDX-License-Identifier: MIT
// Speedwagon v0 — group 4.2 POSITIVE loads (todo-7 / T5). ctest labels ff, ff-4.2.
//
// Loads real `ff split` heads through the patched libllama loader and asserts the
// ghost contract via the public ff:: query surface + INDEPENDENT file reads (not
// the loader's own echo — acceptance criteria 4.2.1/4.2.2). See test-plan §B.
#include "ff_test_util.h"
#include "ff/ghost.h"

using namespace fftest;

LogCapture * LogCapture::active = nullptr;

static std::string ART;
static std::string P(const char * f) { return ART + "/" + f; }

static void test_head_ghost_loads(bool mmap) {
    std::fprintf(stderr, "[4.2.1 head_ghost loads, mmap=%d]\n", (int) mmap);
    const std::string path = P("head_ghost.gguf_ff");
    std::vector<std::string> names = read_ghost_names(path); // independent
    FF_CHECK(!names.empty(), "file declares ghost names");

    llama_model * m = load_model(path, mmap);
    FF_CHECK(m != nullptr, "head_ghost load succeeds");
    if (!m) { return; }

    // ghost_state present; count matches the file's declared list.
    FF_CHECK(ff::ghost_state(*m) != nullptr, "ghost_state non-null for FF load");
    FF_CHECK(ff::ghost_stats(*m).ghost_count == names.size(), "ghost_count == declared");

    for (const auto & n : names) {
        FF_CHECK(ff::is_ghost_tensor(*m, n), "is_ghost_tensor(name) true for ghost");
        const ggml_tensor * t = ff::ghost_tensor(*m, n);
        FF_CHECK(t != nullptr, "ghost descriptor present");
        if (t) {
            FF_CHECK(t->data == nullptr, "ghost data == nullptr");
            FF_CHECK(t->buffer == nullptr, "ghost has no backend buffer");
            FF_CHECK(ff::is_ghost_tensor(*m, t), "is_ghost_tensor(ptr) true for ghost");
            // strides consistent with ggml row-size logic from ne/type.
            FF_CHECK(t->nb[0] == ggml_type_size(t->type), "ghost stride nb[0] correct");
        }
    }
    // negatives for the query: a non-ghost and a nonexistent name.
    FF_CHECK(!ff::is_ghost_tensor(*m, "token_embd.weight"), "non-ghost weight not a ghost");
    FF_CHECK(!ff::is_ghost_tensor(*m, "no.such.tensor"), "nonexistent name not a ghost");

    // ghost_set == exactly the declared names (roundtrip, §10 integration 9).
    const auto & gs = ff::ghost_set(*m);
    FF_CHECK(gs.size() == names.size(), "ghost_set size matches");
    for (const auto & n : names) { FF_CHECK(gs.count(n) == 1, "ghost_set contains declared name"); }

    llama_model_free(m);
}

// Deterministic in-process pin for review-2 Bug 3 (ghost-ctx use-after-free on the
// no_alloc fit-probe path). No llama_context / graph is built — this exercises the
// LOADER alone, so it cannot regress into the §4 MoE-graph territory. Under the
// pre-fix loader (register_ghost_state sits AFTER stock's `if (ml.no_alloc) return
// true;`) the registry is empty after this load and every assertion below FAILS
// (proven can-fail, lesson-7). With the fix (registration published across the early
// return) the ghost ctx outlives the loader and the descriptors are walkable.
static void test_head_ghost_no_alloc_registers() {
    std::fprintf(stderr, "[4.2.1b head_ghost no_alloc fit-probe publishes ghost state]\n");
    const std::string path = P("head_ghost.gguf_ff");
    std::vector<std::string> names = read_ghost_names(path); // independent
    FF_CHECK(!names.empty(), "file declares ghost names");

    llama_model * m = load_model_no_alloc(path);
    FF_CHECK(m != nullptr, "head_ghost no_alloc (fit-probe) load succeeds");
    if (!m) { return; }

    // Registry populated even though stock early-returned before the normal publish.
    FF_CHECK(ff::ghost_state(*m) != nullptr, "ghost_state non-null after no_alloc load");
    FF_CHECK(ff::ghost_stats(*m).ghost_count == names.size(),
             "no_alloc ghost_count == declared (registry populated)");

    // Descriptors walkable/readable through the registry: the ghost ggml_context
    // must have OUTLIVED the model loader (else this is a use-after-free read).
    for (const auto & n : names) {
        FF_CHECK(ff::is_ghost_tensor(*m, n), "no_alloc: is_ghost_tensor(name) true");
        const ggml_tensor * t = ff::ghost_tensor(*m, n);
        FF_CHECK(t != nullptr, "no_alloc: ghost descriptor present");
        if (t) {
            FF_CHECK(t->data == nullptr, "no_alloc: ghost data == nullptr");
            FF_CHECK(std::string(ggml_get_name(t)) == n, "no_alloc: ghost name matches");
        }
    }
    llama_model_free(m);
}

static void test_extent_real_data_only() {
    std::fprintf(stderr, "[4.2.2 extent excludes ghosts]\n");
    const std::string path = P("head_ghost.gguf_ff");
    size_t expect = read_real_data_extent(path); // independent
    llama_model * m = load_model(path, true);
    FF_CHECK(m != nullptr, "load for extent");
    if (!m) { return; }
    size_t got = ff::ghost_stats(*m).real_data_extent;
    FF_CHECK(got == expect, "real_data_extent == independently computed non-ghost extent");
    llama_model_free(m);
}

static void test_prefill_local_loads(bool mmap) {
    std::fprintf(stderr, "[4.2.x head_prefill_local loads, mmap=%d]\n", (int) mmap);
    llama_model * m = load_model(P("head_prefill_local.gguf_ff"), mmap);
    FF_CHECK(m != nullptr, "prefill_local load succeeds");
    if (!m) { return; }
    FF_CHECK(ff::ghost_state(*m) != nullptr, "prefill_local is an FF-path load");
    FF_CHECK(ff::ghost_stats(*m).ghost_count == 0, "prefill_local has zero ghosts");
    FF_CHECK(ff::ghost_set(*m).empty(), "prefill_local ghost_set empty");
    llama_model_free(m);
}

static void test_stock_gguf_unaffected() {
    std::fprintf(stderr, "[4.2.x stock .gguf unaffected]\n");
    llama_model * m = load_model(P("toy_source.gguf"), true);
    FF_CHECK(m != nullptr, "stock toy loads");
    if (!m) { return; }
    FF_CHECK(ff::ghost_state(*m) == nullptr, "stock load registers no ghost state");
    FF_CHECK(!ff::is_ghost_tensor(*m, "token_embd.weight"), "stock: nothing is a ghost");
    llama_model_free(m);
}

static void test_stray_ff_keys_stock_path() {
    std::fprintf(stderr, "[4.2.9 stray ff keys -> stock path]\n");
    LogCapture cap; cap.install();
    llama_model * m = load_model(P("stray_keys.gguf"), true);
    LogCapture::off();
    FF_CHECK(m != nullptr, "stray-keys stock file loads");
    if (!m) { return; }
    FF_CHECK(ff::ghost_state(*m) == nullptr, "stray keys ignored (no ghost state)");
    llama_model_free(m);
}

static void test_gguf_ext_valid_kind_warns() {
    std::fprintf(stderr, "[4.2.x .gguf ext + valid file_kind -> FF path + warn]\n");
    LogCapture cap; cap.install();
    llama_model * m = load_model(P("prefill_local_named.gguf"), true);
    LogCapture::off();
    FF_CHECK(m != nullptr, ".gguf-named prefill_local head loads via FF path");
    FF_CHECK(cap.has("[stock_extension_ff_kind]"), "warns about stock extension on FF file");
    if (m) {
        FF_CHECK(ff::ghost_state(*m) != nullptr, "loaded via FF path (state present)");
        llama_model_free(m);
    }
}

static void test_shexp_head_ghost_loads() {
    std::fprintf(stderr, "[4.2.1 shexp head_ghost loads]\n");
    const std::string path = P("head_ghost_shexp.gguf_ff");
    std::vector<std::string> names = read_ghost_names(path);
    llama_model * m = load_model(path, true);
    FF_CHECK(m != nullptr, "shexp head_ghost loads");
    if (!m) { return; }
    FF_CHECK(ff::ghost_stats(*m).ghost_count == names.size(), "shexp ghost_count == declared");
    // classifier exclusions hold in a real load: no _shexp / gate_inp is a ghost.
    for (const auto & n : ff::ghost_set(*m)) {
        FF_CHECK(n.find("_shexp") == std::string::npos, "no _shexp ghost");
        FF_CHECK(n.find("gate_inp") == std::string::npos, "no router ghost");
    }
    llama_model_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <artifact-dir>\n", argv[0]); return 2; }
    ART = argv[1];
    llama_backend_init();

    test_head_ghost_loads(true);
    test_head_ghost_loads(false);
    test_head_ghost_no_alloc_registers();
    test_extent_real_data_only();
    test_prefill_local_loads(true);
    test_prefill_local_loads(false);
    test_stock_gguf_unaffected();
    test_stray_ff_keys_stock_path();
    test_gguf_ext_valid_kind_warns();
    test_shexp_head_ghost_loads();

    llama_backend_free();
    if (g_failures) { std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures); return 1; }
    std::fprintf(stderr, "PASS\n");
    return 0;
}
