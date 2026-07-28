// SPDX-License-Identifier: MIT
// Speedwagon v0 — shared helpers for the group-4.2 C++ tests (todo-7 / D-005 (C++ test framework)).
#pragma once

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace fftest {

inline int g_failures = 0;

#define FF_CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++fftest::g_failures; } \
} while (0)

// A minimal log sink that captures llama's log output so branch-id tokens can be
// asserted (never full literal messages — lesson-1).
struct LogCapture {
    std::string text;
    static LogCapture * active;
    static void cb(enum ggml_log_level, const char * s, void *) {
        if (active && s) { active->text += s; }
    }
    void install() { active = this; text.clear(); llama_log_set(&LogCapture::cb, nullptr); }
    static void silence(enum ggml_log_level, const char *, void *) {}
    static void off() { active = nullptr; llama_log_set(&LogCapture::silence, nullptr); }
    bool has(const std::string & needle) const { return text.find(needle) != std::string::npos; }
};

// Independent (test-side) read of a GGUF's speedwagon.ghost_tensor_names.
inline std::vector<std::string> read_ghost_names(const std::string & path) {
    std::vector<std::string> names;
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return names; }
    int64_t kid = gguf_find_key(g, "speedwagon.ghost_tensor_names");
    if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(g, kid) == GGUF_TYPE_STRING) {
        size_t n = gguf_get_arr_n(g, kid);
        for (size_t i = 0; i < n; ++i) { names.emplace_back(gguf_get_arr_str(g, kid, i)); }
    }
    gguf_free(g);
    return names;
}

// Independent real-data extent = max(data_offset + tensor_offset + nbytes) over
// NON-ghost tensors (4.2.2). Uses a ggml context so ggml_nbytes is exact.
inline size_t read_real_data_extent(const std::string & path) {
    std::vector<std::string> ghosts = read_ghost_names(path);
    ggml_context * ctx = nullptr;
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ &ctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return 0; }
    const size_t data_off = gguf_get_data_offset(g);
    size_t extent = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        std::string name = ggml_get_name(t);
        bool is_ghost = false;
        for (auto & gn : ghosts) { if (gn == name) { is_ghost = true; break; } }
        if (is_ghost) { continue; }
        int64_t tid = gguf_find_tensor(g, name.c_str());
        size_t offs = data_off + gguf_get_tensor_offset(g, tid);
        extent = std::max(extent, offs + ggml_nbytes(t));
    }
    gguf_free(g);
    ggml_free(ctx);
    return extent;
}

inline llama_model * load_model(const std::string & path, bool use_mmap) {
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = use_mmap;
    mp.n_gpu_layers = 0;
    return llama_model_load_from_file(path.c_str(), mp);
}

// Fit-probe load shape: params.no_alloc = true is exactly what common_fit_params'
// memory probe drives (metadata + simulated allocation, no tensor data, no graph).
// The stock loader early-returns on this path before the normal ghost publish, so
// it is the isolation pin for the ghost-ctx use-after-free (review-2 Bug 3).
inline llama_model * load_model_no_alloc(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    // no_alloc routes weights to a dummy zero-size buffer; the mmap-from-host-ptr
    // buffer path is incompatible with it (stock GGML_ASSERT(!ml.no_alloc)), so the
    // probe loads WITHOUT mmap — matching common_fit_params' simulate-allocation shape.
    mp.use_mmap = false;
    mp.n_gpu_layers = 0;
    mp.no_alloc = true;
    return llama_model_load_from_file(path.c_str(), mp);
}

} // namespace fftest
