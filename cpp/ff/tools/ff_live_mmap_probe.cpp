// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-2-5 Gate-0.2 mmap-residency experiment (§C2).
//
// Quantifies the RAM penalty the non-mmap ruling avoids: live-load a stock `.gguf`
// as HEAD_GHOST (routed experts on every MoE layer ghosted) TWICE — once forced
// non-mmap (the committed baseline: ghosts storage-less, their bytes never read),
// once with mmap forced ON (the experiment: whole-file prefetch=-1 faults the
// interspersed ghost pages resident; unmap_fragment trims edges only). Reports
// resident-set size after each load. Not a ctest (needs the 21 GB source, the
// bench-ff-kggml precedent). Usage: ff-live-mmap-probe <source.gguf> <arch>
#include "ff/ghost.h"
#include "llama.h"
#include "gguf.h"
#include "ggml.h"

#include <cstdio>
#include <cstdint>
#include <string>
#include <unistd.h>

// Current resident set size (bytes) from /proc/self/statm (field 2 = resident pages).
static size_t rss_bytes() {
    FILE * f = std::fopen("/proc/self/statm", "r");
    if (!f) { return 0; }
    long total = 0, resident = 0;
    if (std::fscanf(f, "%ld %ld", &total, &resident) != 2) { resident = 0; }
    std::fclose(f);
    return (size_t) resident * (size_t) sysconf(_SC_PAGESIZE);
}
static double gib(size_t b) { return (double) b / (1024.0 * 1024.0 * 1024.0); }

static llama_model * load(const std::string & path, bool use_mmap) {
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = use_mmap;
    mp.n_gpu_layers = 0;
    return llama_model_load_from_file(path.c_str(), mp);
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <source.gguf> <arch>\n", argv[0]); return 2; }
    const std::string src = argv[1];
    const std::string arch = argv[2];
    llama_backend_init();
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);

    // Pre-scan: block_count -> intercept EVERY MoE layer (maximize ghost bytes).
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * meta = gguf_init_from_file(src.c_str(), gp);
    if (!meta) { std::fprintf(stderr, "cannot open %s\n", src.c_str()); return 1; }
    uint32_t n_layers = 0;
    { int64_t kid = gguf_find_key(meta, (arch + ".block_count").c_str());
      if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_UINT32) n_layers = gguf_get_val_u32(meta, kid); }
    if (n_layers == 0) { std::fprintf(stderr, "no %s.block_count\n", arch.c_str()); return 1; }

    auto make_placement = [&]() {
        ff::LivePlacement pl;
        pl.arch = arch; pl.source_path = src; pl.n_layers = n_layers;
        for (uint32_t L = 0; L < n_layers; ++L) { pl.layer_modes[L] = ff::FF_LAYER_INTERCEPT; }
        return pl;
    };

    const size_t rss0 = rss_bytes();
    std::fprintf(stdout, "gate0.2-probe source=%s arch=%s n_layers=%u rss_start=%.2fGiB\n",
                 src.c_str(), arch.c_str(), n_layers, gib(rss0));

    // --- BASELINE: forced non-mmap (the committed HEAD_GHOST path). --------------
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, make_placement()));
    llama_model * m_off = load(src, /*use_mmap*/ false);
    const size_t rss_off = rss_bytes();
    size_t ghost_off = 0;
    if (m_off) { ghost_off = ff::ghost_set(*m_off).size(); }
    std::fprintf(stdout, "non_mmap: loaded=%d ghosts=%zu rss_after=%.2fGiB delta=%.2fGiB\n",
                 m_off != nullptr, ghost_off, gib(rss_off), gib(rss_off - rss0));
    if (m_off) llama_model_free(m_off);

    const size_t rss_mid = rss_bytes();

    // --- EXPERIMENT: mmap forced ON over the same live HEAD_GHOST source. --------
    ff::set_live_ghost_override(src, ff::synthesize_live_ghost_state(meta, make_placement()));
    llama_model * m_on = load(src, /*use_mmap*/ true);
    const size_t rss_on = rss_bytes();
    size_t ghost_on = 0;
    if (m_on) { ghost_on = ff::ghost_set(*m_on).size(); }
    std::fprintf(stdout, "mmap_on:  loaded=%d ghosts=%zu rss_after=%.2fGiB delta=%.2fGiB\n",
                 m_on != nullptr, ghost_on, gib(rss_on), gib(rss_on - rss_mid));
    if (m_on) llama_model_free(m_on);

    std::fprintf(stdout, "VERDICT: mmap_on resident - non_mmap resident = %.2fGiB "
                 "(the interspersed-ghost residency penalty; >0 confirms the ruling)\n",
                 gib(rss_on) - gib(rss_off));

    gguf_free(meta);
    ff::clear_live_ghost_override();
    llama_backend_free();
    return 0;
}
