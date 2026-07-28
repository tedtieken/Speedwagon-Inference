// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_ppl_kld.cpp : the seam-engaged PPL/KLD eval LOOP (todo-2-22).
//
// D-1. The fork's own llama-perplexity CANNOT run seam-engaged (spec §2.2, verified
// at the patch-point level: dispatch needs a Scheduler installed via ff::seam_install,
// whose only production call sites are ff_head's facts/wire modes; the tool never sets
// the DECODE pass, so a head_prefill_local head measures pure-local compute). So this
// is the eval mode in OUR driver: the caller (run_facts_mode/run_wire_mode) has already
// provisioned the seam; run_decode dispatches here when --kld-base is set. We create a
// context on the seam-installed model, set pass=DECODE (D-3, so head_prefill_local's
// intercept layers fire), and drive the upstream-identical window loop (n_seq=1,
// num_batches=1 — the multi-seq packing upstream uses is a throughput optimization, not
// semantics), computing stats via the lifted (equivalent-with-renames, see the
// ff_ppl_kld.h header note) helpers.
//
// Zero fork edits: this TU lives in cpp/ff/ and links libllama from ABOVE the line.

#include "ff_ppl_kld.h"

#include "ggml.h"
#include "llama.h"
#include "llama-ext.h"        // llama_ff_set_pass (PRIVATE to libllama; ff-head has the include dir)
#include "ff/seam.h"          // ff::ff_pass_type
#include "ff/dispatch.h"      // ff::TelemetryPublisher (hello())

#include <chrono>
#include <cstdio>

namespace ff {
namespace pplkld {

int run_eval(llama_model * model, const RunParams & p, ff::TelemetryPublisher * pub, std::string * err) {
    // ---- open + validate the stock base file (fail-fast, D-10) -------------
    std::ifstream in(p.base_path, std::ios::binary);
    if (!in) { *err = "[kld_base_open] cannot open --kld-base " + p.base_path; return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int model_n_vocab = llama_vocab_n_tokens(vocab);

    BaseHeader h;
    // ctx_limit is checked AFTER we know n_ctx (we size the context to the base's n_ctx),
    // so pass ctx_limit=0 here and let context creation honor the base n_ctx directly.
    std::string herr = read_base_header(in, &h, model_n_vocab, 0, p.base_path);
    if (!herr.empty()) { *err = herr; return 1; }

    const int n_vocab = h.n_vocab;
    const int nv      = nv_of(n_vocab);
    const int first   = h.first();
    const int n_token = h.scored_per_chunk();   // 255 @ n_ctx=512
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    if (llama_vocab_get_add_eos(vocab)) { *err = "[kld_add_eos] base-file eval assumes no add_eos vocab"; return 1; }

    int max_chunks = h.n_chunk;
    if (p.max_chunks > 0 && p.max_chunks < max_chunks) { max_chunks = p.max_chunks; }

    // ---- context sized to the base file's window (n_ctx), single-batch -----
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = h.n_ctx;
    cp.n_batch         = h.n_ctx;     // num_batches == 1
    cp.n_ubatch        = h.n_ctx;     // one ubatch per window
    cp.n_threads       = p.n_threads > 0 ? p.n_threads : (int) std::thread::hardware_concurrency();
    cp.n_threads_batch = cp.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { *err = "[kld_ctx] llama_init_from_model failed (raise memory / lower n_ctx)"; return 1; }

    // D-3: DECODE pass so head_prefill_local's intercept layers dispatch on EVERY window
    // position. --kld-pass prefill flips this to the pure-local control (LOCAL_STOCK).
    llama_ff_set_pass(ctx, (int) (p.pass_decode ? ff::ff_pass_type::DECODE : ff::ff_pass_type::PREFILL));
    if (pub) { pub->hello(); }   // after provisioning, before the first intercept (D4/D5)

    std::fprintf(stderr,
        "kld-eval: base=%s n_ctx=%u n_vocab=%d n_chunk=%d (using %d) first=%d scored/chunk=%d pass=%s\n",
        p.base_path.c_str(), h.n_ctx, n_vocab, h.n_chunk, max_chunks, first, n_token,
        p.pass_decode ? "DECODE" : "PREFILL");

    // optional candidate-side base writer (S-off cmp witness). Its header must carry the
    // SAME n_chunk we actually process (cmp is only valid at equal chunk counts).
    BaseWriter writer;
    if (!p.write_base_out.empty()) {
        BaseHeader hw = h; hw.n_chunk = max_chunks;
        hw.tokens.assign(h.tokens.begin(), h.tokens.begin() + size_t(h.n_ctx) * max_chunks);
        if (!writer.open(p.write_base_out, hw)) { *err = "[kld_write_base] cannot open " + p.write_base_out; llama_free(ctx); return 1; }
    }

    // ---- the eval loop (perplexity.cpp:1794 shape, n_seq=1) ----------------
    lifted::Kld kld;
    std::vector<float> kv(size_t(n_token) * max_chunks);
    std::vector<float> pv(size_t(n_token) * max_chunks);
    float * kv_ptr = kv.data();
    float * pv_ptr = pv.data();
    std::vector<uint16_t> base_rows(size_t(n_token) * nv);
    std::vector<std::thread> workers(cp.n_threads > 1 ? cp.n_threads - 1 : 0);

    llama_batch batch = llama_batch_init(h.n_ctx, 0, 1);
    const llama_token bos = llama_vocab_bos(vocab);

    double eta_min = -1;
    for (int c = 0; c < max_chunks; ++c) {
        const int start = c * (int) h.n_ctx;
        const auto t0 = std::chrono::high_resolution_clock::now();

        llama_memory_clear(llama_get_memory(ctx), true);

        // build the single window batch (BOS at position 0 if the vocab wants it).
        batch.n_tokens = (int) h.n_ctx;
        for (int k = 0; k < (int) h.n_ctx; ++k) {
            llama_token t = h.tokens[start + k];
            if (add_bos && k == 0) { t = bos; }
            batch.token[k]       = t;
            batch.pos[k]         = k;
            batch.n_seq_id[k]    = 1;
            batch.seq_id[k][0]   = 0;
            batch.logits[k]      = (int8_t) (k >= first ? 1 : 0);
        }
        if (llama_decode(ctx, batch)) {
            *err = "[kld_decode] llama_decode failed on chunk " + std::to_string(c);
            llama_batch_free(batch); llama_free(ctx); return 1;
        }

        // read the stock base rows for this chunk (in file order).
        if (in.read((char *) base_rows.data(), base_rows.size() * sizeof(uint16_t)).fail()) {
            *err = "[kld_base_truncated] short read of base rows at chunk " + std::to_string(c);
            llama_batch_free(batch); llama_free(ctx); return 1;
        }

        const float * logits = llama_get_logits_ith(ctx, first);
        if (!logits) { *err = "[kld_logits] no logits at first for chunk " + std::to_string(c); llama_batch_free(batch); llama_free(ctx); return 1; }

        lifted::process_logits(n_vocab, logits, h.tokens.data() + start + first, n_token,
                               workers, base_rows, kld, kv_ptr, pv_ptr);
        if (writer.out.is_open()) { writer.write_chunk(logits, h.tokens.data() + start + first, n_token); }
        kv_ptr += n_token; pv_ptr += n_token;

        const auto t1 = std::chrono::high_resolution_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        if (c == 0) { eta_min = sec * max_chunks / 60.0; }
        // running same-top for a live sanity read (directive 8 anomaly watch).
        const double st = kld.count ? 100.0 * kld.n_same_top / kld.count : 0.0;
        std::fprintf(stderr, "kld-eval: chunk %d/%d  %.2fs%s  n=%zu  same-top=%.3f%%\n",
                     c + 1, max_chunks, sec, c == 0 ? "" : "", kld.count, st);
        if (c == 0) { std::fprintf(stderr, "kld-eval: ETA ~%.1f min for %d chunks\n", eta_min, max_chunks); }
    }
    llama_batch_free(batch);

    // ---- distill + report + emit ------------------------------------------
    BaseHeader hused = h; hused.n_chunk = max_chunks;
    Stats s = compute_stats(kld, kv, pv, hused);
    print_report(stderr, s);
    if (!p.json_out.empty()) {
        if (!write_json(p.json_out, s, p.candidate_label, p.base_label,
                        p.pass_decode ? "DECODE" : "PREFILL")) {
            *err = "[kld_json] cannot write " + p.json_out; llama_free(ctx); return 1;
        }
        std::fprintf(stderr, "kld-eval: wrote %s\n", p.json_out.c_str());
    }
    if (writer.out.is_open()) { writer.out.close(); std::fprintf(stderr, "kld-eval: wrote candidate base %s\n", p.write_base_out.c_str()); }

    llama_free(ctx);
    return 0;
}

} // namespace pplkld
} // namespace ff
