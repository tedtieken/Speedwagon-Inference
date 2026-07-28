// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_ppl_kld.h : the perplexity + KL-divergence math (todo-2-22).
//
// D-2 (LIFT, not reimplementation). Every function in namespace
// ff::pplkld::lifted below is lifted from the upstream MIT tool
// `cpp/ff_llama.cpp/tools/perplexity/perplexity.cpp` at pin
// 152d337fadb93c2a099653c4072d5512c92c5bfd (b9867), **equivalent-with-renames**:
// bodies unchanged except namespacing, static→inline, and std:: qualification of
// libm calls (expf→std::exp etc. — numerically identical; independently verified
// by both review-1 lanes). The D-133 (ngram-simple lift) precedent: we lift the
// upstream helper so our numbers are the SAME arithmetic (including the uint16
// base-side codec asymmetry — base decoded from uint16, candidate kept fp32) and
// are therefore directly comparable to community KLD tables. DO NOT "improve"
// these — divergence from upstream is the bug.
//
//   source symbol (perplexity.cpp)                     -> here
//   -----------------------------------------------------------------------
//   static double log_softmax(nv, logits, u16*, tok)   -> encode()      (:79)
//   static pair log_softmax(nv, logits, cu16*, tok,&)  -> compare()     (:191)
//   struct kl_divergence_result                        -> Kld           (:175)
//   nv = 2*((n_vocab+1)/2)+4                            -> nv_of()       (:147)
//   mean_and_uncertainty / covariance / percentile     -> same names    (:1770)
//   the `====== ... statistics ======` print block     -> print_report  (:1915)
//
// The header is deliberately llama-FREE (only <cstdint>/<vector>/<thread>/
// <cmath>/<fstream>/<string>) so the V-1 ctest unit tier links it WITHOUT
// libllama. The llama_decode eval loop that feeds these helpers lives in the
// sibling ff_ppl_kld.cpp (declared at the bottom; defined only there).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ff {
namespace pplkld {

// base-file token type == llama_token == int32_t (kept llama-free in the header).
using tok32 = int32_t;

// per-scored-position uint16 row width (perplexity.cpp:147/526). 2 leading floats
// (scale,min) live in the +4 int16 slots; the +4 also carries the packed nll pair
// on the write path per upstream (the header's d[0]/d[1] aliasing).
inline int nv_of(int n_vocab) { return 2 * ((n_vocab + 1) / 2) + 4; }

// ---------------------------------------------------------------------------
// VERBATIM lifts (perplexity.cpp). Namespaced + `inline` (upstream `static`);
// bodies unchanged.
// ---------------------------------------------------------------------------
namespace lifted {

inline int nearest_int(float fval) {
    //assert(fval <= 4194303.f);
    float val = fval + 12582912.f;
    int i; std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// perplexity.cpp:79 — the WRITE-side codec (base production / --kld-write-base).
// Returns the fp32 nll of `tok`; fills a uint16 row (scale,min in d[0..1] + codes).
inline double encode(int n_vocab, const float * logits, uint16_t * log_prob, int tok) {
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
        min_logit = std::min(min_logit, logits[i]);
    }
    min_logit = std::max(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(logits[i] - max_logit);
    }
    const float log_sum_exp = std::log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    float * d = (float *) log_prob;
    d[0] = scale;
    d[1] = min_log_prob;
    log_prob += 4;
    if (scale) {
        const float inv_scale = 1 / scale;
        for (int i = 0; i < n_vocab; ++i) {
            log_prob[i] = logits[i] > min_logit ? nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
        }
    } else {
        std::memset(log_prob, 0, n_vocab * sizeof(uint16_t));
    }
    return max_logit + log_sum_exp - logits[tok];
}

// perplexity.cpp:175 — the KLD accumulator.
struct Kld {
    double sum_nll          = 0.0;
    double sum_nll2         = 0.0;
    double sum_nll_base     = 0.0;
    double sum_nll_base2    = 0.0;
    double sum_nll_nll_base = 0.0;
    double sum_kld          = 0.0;
    double sum_kld2         = 0.0;
    double sum_p_diff       = 0.0;
    double sum_p_diff2      = 0.0;
    double sum_p_diff4      = 0.0;
    float  max_p_diff       = 0.0f;
    size_t n_same_top       = 0;
    size_t count            = 0;
};

// perplexity.cpp:191 — the COMPARE-side per-position accumulation (candidate fp32
// logits vs the uint16-decoded base row). Returns (kld, p_diff) for the histograms.
inline std::pair<double, float> compare(int n_vocab, const float * logits,
                                        const uint16_t * base_log_prob, int tok, Kld & kld) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(logits[i] - max_logit);
    }
    const float log_sum_exp = std::log(sum_exp);
    const float * d = (const float *) base_log_prob;
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    kld.sum_nll  += nll;
    kld.sum_nll2 += nll * nll;

    const float nll_base = -(scale * base_log_prob[tok] + min_log_prob);
    kld.sum_nll_base  += nll_base;
    kld.sum_nll_base2 += nll_base * nll_base;

    kld.sum_nll_nll_base += nll * nll_base;

    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = std::exp(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    kld.sum_kld  += sum;
    kld.sum_kld2 += sum * sum;
    ++kld.count;
    if (imax == imax_base) {
        ++kld.n_same_top;
    }

    const float p_base = std::exp(-nll_base);
    const float p = std::exp(-nll);
    const float p_diff = p - p_base;
    kld.sum_p_diff  += p_diff;
    const double p_diff2 = p_diff * p_diff;
    kld.sum_p_diff2 += p_diff2;
    kld.sum_p_diff4 += p_diff2 * p_diff2;
    kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));

    return std::make_pair(sum, p_diff);
}

// perplexity.cpp:1770 statistics helpers (equivalent-with-renames, see the header note).
inline std::pair<double, double> mean_and_uncertainty(double sum, double sum2, size_t count) {
    if (count < 1) {
        return std::make_pair(0., 0.);
    }
    double f = sum / count;
    double df = sum2 / count - f * f;
    df = df > 0 && count > 10 ? std::sqrt(df / (count - 1)) : 0.;
    return std::make_pair(f, df);
}
inline double covariance(double suma, double sumb, double sumab, size_t count) {
    if (count < 10) {
        return 0.0;
    }
    double var = sumab / count - (suma / count) * (sumb / count);
    var /= count - 1;
    return var;
}
inline float percentile(std::vector<float> values, float fraction) {
    if (fraction <= 0) return values.front();
    if (fraction >= 1) return values.back();
    float p = fraction * (values.size() - 1);
    size_t ip = size_t(p); p -= ip;
    return (1 - p) * values[ip] + p * values[std::min(ip + 1, values.size() - 1)];
}

// perplexity.cpp:254 — threaded per-chunk accumulation over one window's scored
// positions. n_token = n_ctx - 1 - first; tokens points at &tokens[chunk_start+first].
inline void process_logits(int n_vocab, const float * logits, const int * tokens, int n_token,
        std::vector<std::thread> & workers, const std::vector<uint16_t> & base_log_probs, Kld & kld,
        float * kld_values, float * p_diff_values) {
    std::mutex mutex;
    const int nv = nv_of(n_vocab);
    int counter = 0;
    auto compute = [&mutex, &counter, &base_log_probs, &kld, n_vocab, logits, tokens, n_token, nv, kld_values, p_diff_values] () {
        Kld local_kld;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                kld.sum_nll          += local_kld.sum_nll;
                kld.sum_nll2         += local_kld.sum_nll2;
                kld.sum_nll_base     += local_kld.sum_nll_base;
                kld.sum_nll_base2    += local_kld.sum_nll_base2;
                kld.sum_nll_nll_base += local_kld.sum_nll_nll_base;
                kld.sum_kld          += local_kld.sum_kld;
                kld.sum_kld2         += local_kld.sum_kld2;
                kld.sum_p_diff       += local_kld.sum_p_diff;
                kld.sum_p_diff2      += local_kld.sum_p_diff2;
                kld.sum_p_diff4      += local_kld.sum_p_diff4;
                kld.n_same_top       += local_kld.n_same_top;
                kld.max_p_diff        = std::max(kld.max_p_diff, local_kld.max_p_diff);
                kld.count            += local_kld.count;
                break;
            }
            lock.unlock();
            std::pair<double, float> v = compare(n_vocab, logits + size_t(i) * n_vocab,
                                                 base_log_probs.data() + size_t(i) * nv, tokens[i + 1], local_kld);
            kld_values[i]    = (float) v.first;
            p_diff_values[i] = v.second;
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
}

} // namespace lifted

// ---------------------------------------------------------------------------
// Base-file (`_logits_`) IO — the format saved by upstream `--kl-divergence-base`
// (perplexity.cpp:468/523). Reader is fail-fast (D-10) — upstream only warns on a
// n_vocab mismatch, but our surface keeps the strict-validation-everywhere rule
// (CLAUDE.md; the callable check is `expect_n_vocab`/`ctx_limit` args).
// ---------------------------------------------------------------------------
struct BaseHeader {
    uint32_t n_ctx   = 0;
    int      n_vocab = 0;
    int      n_chunk = 0;
    std::vector<tok32> tokens;      // n_ctx * n_chunk
    int first() const { return (int) n_ctx / 2; }
    int scored_per_chunk() const { return (int) n_ctx - 1 - first(); } // 255 @ 512
};

// Reads + validates the `_logits_` header (magic/n_ctx/n_vocab/n_chunk/tokens),
// leaving `in` positioned at the first uint16 row. Returns "" on success, else a
// named fail-fast reason (the callers turn it into a [kld_base_*] error).
inline std::string read_base_header(std::ifstream & in, BaseHeader * out,
                                    int expect_n_vocab = -1, uint32_t ctx_limit = 0,
                                    const std::string & path = "base") {
    char check[9]; check[8] = 0;
    in.read(check, 8);
    if (in.fail() || std::strncmp("_logits_", check, 8) != 0) {
        return "[kld_base_bad_magic] " + path + " does not begin with the _logits_ base-file magic";
    }
    in.read((char *) &out->n_ctx, sizeof(out->n_ctx));
    if (in.fail()) { return "[kld_base_truncated] failed reading n_ctx from " + path; }
    if (ctx_limit && out->n_ctx > ctx_limit) {
        return "[kld_base_n_ctx_exceeds_context] base n_ctx=" + std::to_string(out->n_ctx) +
               " exceeds the eval context " + std::to_string(ctx_limit) + " (raise --kld-n-ctx)";
    }
    in.read((char *) &out->n_vocab, sizeof(out->n_vocab));
    in.read((char *) &out->n_chunk, sizeof(out->n_chunk));
    if (in.fail()) { return "[kld_base_truncated] failed reading n_vocab/n_chunk from " + path; }
    if (out->n_vocab <= 0 || out->n_chunk <= 0 || out->n_ctx == 0) {
        return "[kld_base_bad_dims] non-positive dims in " + path;
    }
    if (expect_n_vocab >= 0 && out->n_vocab != expect_n_vocab) {
        return "[kld_base_n_vocab_mismatch] base n_vocab=" + std::to_string(out->n_vocab) +
               " != model n_vocab=" + std::to_string(expect_n_vocab);
    }
    out->tokens.resize(size_t(out->n_ctx) * out->n_chunk);
    if (in.read((char *) out->tokens.data(), out->tokens.size() * sizeof(tok32)).fail()) {
        return "[kld_base_truncated] failed reading the token array from " + path;
    }
    // Whole-file size validation (gap-fix-1 G-4 / review-1 M4, D-163 (base-file fail-fast) rider): the file's
    // remaining bytes must equal the header-declared row payload — n_chunk blocks of
    // scored_per_chunk rows of nv uint16s — REGARDLESS of how many chunks the caller
    // later consumes (--kld-max-chunks clamps the read loop, so without this check a
    // file declaring 32 chunks but truncated after chunk 1 passed silently under
    // --kld-max-chunks 1). Fail-fast BEFORE any decode.
    {
        const std::streampos cur = in.tellg();
        in.seekg(0, std::ios::end);
        const std::streampos end = in.tellg();
        in.seekg(cur, std::ios::beg);
        if (cur < 0 || end < 0 || in.fail()) {
            return "[kld_base_truncated] cannot determine file size of " + path;
        }
        const uint64_t remaining = (uint64_t) (end - cur);
        const uint64_t expected  = (uint64_t) out->n_chunk * (uint64_t) out->scored_per_chunk()
                                 * (uint64_t) nv_of(out->n_vocab) * sizeof(uint16_t);
        if (remaining != expected) {
            return "[kld_base_truncated] " + path + " row payload is " + std::to_string(remaining) +
                   " bytes, header declares " + std::to_string(out->n_chunk) + " chunks = " +
                   std::to_string(expected) + " bytes";
        }
    }
    return "";
}

// Streaming writer for --kld-write-base: emits an `_logits_` file byte-compatible
// with the stock base (same header + same per-position uint16 rows) so the S-off
// `cmp` witness (V-5) can byte-compare engine==engine.
struct BaseWriter {
    std::ofstream out;
    int n_vocab = 0;
    bool open(const std::string & path, const BaseHeader & h) {
        out.open(path, std::ios::binary);
        if (!out) return false;
        n_vocab = h.n_vocab;
        out.write("_logits_", 8);
        out.write((const char *) &h.n_ctx, sizeof(h.n_ctx));
        out.write((const char *) &h.n_vocab, sizeof(h.n_vocab));
        out.write((const char *) &h.n_chunk, sizeof(h.n_chunk));
        out.write((const char *) h.tokens.data(), h.tokens.size() * sizeof(tok32));
        return (bool) out;
    }
    // encode one window's scored rows (positions first..n_ctx-2) and append them.
    void write_chunk(const float * logits, const int * tokens, int n_token) {
        const int nv = nv_of(n_vocab);
        std::vector<uint16_t> rows(size_t(n_token) * nv);
        for (int i = 0; i < n_token; ++i) {
            lifted::encode(n_vocab, logits + size_t(i) * n_vocab, rows.data() + size_t(i) * nv, tokens[i + 1]);
        }
        out.write((const char *) rows.data(), rows.size() * sizeof(uint16_t));
    }
};

// ---------------------------------------------------------------------------
// Distilled statistics (the machine-readable carrier + the human report). Mirrors
// perplexity.cpp:1915-2006 exactly; adds the JSON emitter (§7: a future gate
// composes on files, not prose).
// ---------------------------------------------------------------------------
struct Stats {
    // config
    int    n_ctx = 0, n_vocab = 0, n_chunk = 0, first = 0, scored_per_chunk = 0;
    size_t count = 0;            // n scored positions (the denominator, directive 7)
    bool   below_floor = false;  // count < 100 (upstream stats-suppress threshold)
    // perplexity
    double ppl_q = 0, ppl_q_err = 0, ppl_base = 0, ppl_base_err = 0;
    double cor_ln_pct = 0;
    double ln_ratio = 0, ln_ratio_err = 0, ppl_ratio = 0, ppl_ratio_err = 0;
    double ppl_diff = 0, ppl_diff_err = 0;
    // kld
    double kld_mean = 0, kld_err = 0, kld_max = 0, kld_min = 0, kld_median = 0;
    double kld_p999 = 0, kld_p99 = 0, kld_p95 = 0, kld_p90 = 0, kld_p10 = 0, kld_p5 = 0, kld_p1 = 0, kld_p01 = 0;
    // token-prob
    double dp_mean = 0, dp_mean_err = 0, dp_rms = 0, dp_rms_err = 0;
    double dp_max = 0, dp_min = 0, dp_median = 0;
    double dp_p999 = 0, dp_p99 = 0, dp_p95 = 0, dp_p90 = 0, dp_p75 = 0, dp_p25 = 0, dp_p10 = 0, dp_p5 = 0, dp_p1 = 0, dp_p01 = 0;
    double same_top_pct = 0, same_top_err = 0;
};

// Compute the distilled Stats from the accumulator + the (pre-sort) value vectors.
// `kv`/`pv` are consumed by value-copy sort (as upstream does).
inline Stats compute_stats(const lifted::Kld & kld, std::vector<float> kv, std::vector<float> pv,
                           const BaseHeader & h) {
    using namespace lifted;
    Stats s;
    s.n_ctx = (int) h.n_ctx; s.n_vocab = h.n_vocab; s.n_chunk = h.n_chunk;
    s.first = h.first(); s.scored_per_chunk = h.scored_per_chunk();
    s.count = kld.count;
    if (kld.count < 100) { s.below_floor = true; return s; }

    std::sort(kv.begin(), kv.end());
    std::sort(pv.begin(), pv.end());

    auto log_ppl = mean_and_uncertainty(kld.sum_nll, kld.sum_nll2, kld.count);
    s.ppl_q = std::exp(log_ppl.first); s.ppl_q_err = s.ppl_q * log_ppl.second;
    auto log_ppl_base = mean_and_uncertainty(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
    s.ppl_base = std::exp(log_ppl_base.first); s.ppl_base_err = s.ppl_base * log_ppl_base.second;
    const double log_ppl_cov = covariance(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
    s.cor_ln_pct = 100.0 * (log_ppl_cov / (log_ppl.second * log_ppl_base.second));
    s.ln_ratio = log_ppl.first - log_ppl_base.first;
    s.ln_ratio_err = std::sqrt(log_ppl.second * log_ppl.second + log_ppl_base.second * log_ppl_base.second - 2.0 * log_ppl_cov);
    s.ppl_ratio = std::exp(s.ln_ratio); s.ppl_ratio_err = s.ppl_ratio * s.ln_ratio_err;
    const double ppl_cov = s.ppl_q * s.ppl_base * log_ppl_cov;
    s.ppl_diff = s.ppl_q - s.ppl_base;
    s.ppl_diff_err = std::sqrt(s.ppl_q_err * s.ppl_q_err + s.ppl_base_err * s.ppl_base_err - 2.0 * ppl_cov);

    auto kl_div = mean_and_uncertainty(kld.sum_kld, kld.sum_kld2, kld.count);
    s.kld_mean = kl_div.first; s.kld_err = kl_div.second;
    s.kld_median = kv.size() % 2 == 0 ? 0.5f * (kv[kv.size() / 2] + kv[kv.size() / 2 - 1]) : kv[kv.size() / 2];
    s.kld_max = kv.back(); s.kld_min = kv.front();
    s.kld_p999 = percentile(kv, 0.999f); s.kld_p99 = percentile(kv, 0.990f);
    s.kld_p95 = percentile(kv, 0.950f); s.kld_p90 = percentile(kv, 0.900f);
    s.kld_p10 = percentile(kv, 0.100f); s.kld_p5 = percentile(kv, 0.050f);
    s.kld_p1 = percentile(kv, 0.010f); s.kld_p01 = percentile(kv, 0.001f);

    auto p_diff = mean_and_uncertainty(kld.sum_p_diff, kld.sum_p_diff2, kld.count);
    s.dp_mean = 100.0 * p_diff.first; s.dp_mean_err = 100.0 * p_diff.second;
    auto p_diff_mse = mean_and_uncertainty(kld.sum_p_diff2, kld.sum_p_diff4, kld.count);
    const double rms = std::sqrt(p_diff_mse.first);
    s.dp_rms = 100.0 * rms; s.dp_rms_err = 100.0 * (0.5 / rms * p_diff_mse.second);
    s.dp_median = 100.0 * (pv.size() % 2 == 0 ? 0.5f * (pv[pv.size() / 2] + pv[pv.size() / 2 - 1]) : pv[pv.size() / 2]);
    s.dp_max = 100.0 * pv.back(); s.dp_min = 100.0 * pv.front();
    s.dp_p999 = 100.0 * percentile(pv, 0.999f); s.dp_p99 = 100.0 * percentile(pv, 0.990f);
    s.dp_p95 = 100.0 * percentile(pv, 0.950f); s.dp_p90 = 100.0 * percentile(pv, 0.900f);
    s.dp_p75 = 100.0 * percentile(pv, 0.750f); s.dp_p25 = 100.0 * percentile(pv, 0.250f);
    s.dp_p10 = 100.0 * percentile(pv, 0.100f); s.dp_p5 = 100.0 * percentile(pv, 0.050f);
    s.dp_p1 = 100.0 * percentile(pv, 0.010f); s.dp_p01 = 100.0 * percentile(pv, 0.001f);

    const double same_top_p = 1.0 * kld.n_same_top / kld.count;
    s.same_top_pct = 100.0 * same_top_p;
    s.same_top_err = 100.0 * std::sqrt(same_top_p * (1.0 - same_top_p) / (kld.count - 1));
    return s;
}

// The upstream stdout report block (perplexity.cpp:1915-2006): verbatim wording for
// the lines printed; DISTILLED SUBSET — the Δp percentile rows (99.9/99/95/90/75/25/
// 10/5/1/0.1%) are omitted from stdout; ALL values, including those rows, are emitted
// to kld-stats.json by write_json below.
inline void print_report(std::FILE * f, const Stats & s) {
    if (s.below_floor) {
        std::fprintf(f, "kld: only %zu scored values (<100) — statistics suppressed (upstream floor)\n", s.count);
        return;
    }
    std::fprintf(f, "====== Perplexity statistics ====== (n=%zu scored positions)\n", s.count);
    std::fprintf(f, "Mean PPL(Q)                   : %10.6lf ± %10.6lf\n", s.ppl_q, s.ppl_q_err);
    std::fprintf(f, "Mean PPL(base)                : %10.6lf ± %10.6lf\n", s.ppl_base, s.ppl_base_err);
    std::fprintf(f, "Cor(ln(PPL(Q)), ln(PPL(base))): %6.2lf%%\n", s.cor_ln_pct);
    std::fprintf(f, "Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", s.ln_ratio, s.ln_ratio_err);
    std::fprintf(f, "Mean PPL(Q)/PPL(base)         : %10.6lf ± %10.6lf\n", s.ppl_ratio, s.ppl_ratio_err);
    std::fprintf(f, "Mean PPL(Q)-PPL(base)         : %10.6lf ± %10.6lf\n\n", s.ppl_diff, s.ppl_diff_err);
    std::fprintf(f, "====== KL divergence statistics ======\n");
    std::fprintf(f, "Mean    KLD: %10.6lf ± %10.6lf\n", s.kld_mean, s.kld_err);
    std::fprintf(f, "Maximum KLD: %10.6f\n", s.kld_max);
    std::fprintf(f, "99.9%%   KLD: %10.6f\n", s.kld_p999);
    std::fprintf(f, "99.0%%   KLD: %10.6f\n", s.kld_p99);
    std::fprintf(f, "95.0%%   KLD: %10.6f\n", s.kld_p95);
    std::fprintf(f, "90.0%%   KLD: %10.6f\n", s.kld_p90);
    std::fprintf(f, "Median  KLD: %10.6f\n", s.kld_median);
    std::fprintf(f, "10.0%%   KLD: %10.6f\n", s.kld_p10);
    std::fprintf(f, " 5.0%%   KLD: %10.6f\n", s.kld_p5);
    std::fprintf(f, " 1.0%%   KLD: %10.6f\n", s.kld_p1);
    std::fprintf(f, " 0.1%%   KLD: %10.6f\n", s.kld_p01);
    std::fprintf(f, "Minimum KLD: %10.6f\n\n", s.kld_min);
    std::fprintf(f, "====== Token probability statistics ======\n");
    std::fprintf(f, "Mean    Δp: %6.3lf ± %5.3lf %%\n", s.dp_mean, s.dp_mean_err);
    std::fprintf(f, "Maximum Δp: %6.3lf%%\n", s.dp_max);
    std::fprintf(f, "Median  Δp: %6.3lf%%\n", s.dp_median);
    std::fprintf(f, "Minimum Δp: %6.3lf%%\n", s.dp_min);
    std::fprintf(f, "RMS Δp    : %6.3lf ± %5.3lf %%\n", s.dp_rms, s.dp_rms_err);
    std::fprintf(f, "Same top p: %6.3lf ± %5.3lf %%\n", s.same_top_pct, s.same_top_err);
}

// The machine-readable carrier (kld-stats.json). Flat, stable keys so the generator
// and a future human-ruled gate compose on files, not prose (§7).
inline bool write_json(const std::string & path, const Stats & s,
                       const std::string & candidate_label, const std::string & base_label,
                       const std::string & pass_label) {
    std::ofstream o(path);
    if (!o) return false;
    auto n = [](double v) { char b[64]; std::snprintf(b, sizeof b, "%.10g", v); return std::string(b); };
    o << "{\n";
    o << "  \"schema\": \"ff-kld-stats/v1\",\n";
    o << "  \"candidate\": \"" << candidate_label << "\",\n";
    o << "  \"base\": \"" << base_label << "\",\n";
    o << "  \"pass\": \"" << pass_label << "\",\n";
    o << "  \"n_ctx\": " << s.n_ctx << ", \"n_vocab\": " << s.n_vocab
      << ", \"n_chunk\": " << s.n_chunk << ", \"first\": " << s.first
      << ", \"scored_per_chunk\": " << s.scored_per_chunk << ",\n";
    o << "  \"n\": " << s.count << ", \"below_floor\": " << (s.below_floor ? "true" : "false") << ",\n";
    if (s.below_floor) { o << "  \"note\": \"count<100 — statistics suppressed\"\n}\n"; return (bool) o; }
    o << "  \"ppl\": { \"q\": " << n(s.ppl_q) << ", \"q_err\": " << n(s.ppl_q_err)
      << ", \"base\": " << n(s.ppl_base) << ", \"base_err\": " << n(s.ppl_base_err)
      << ", \"cor_ln_pct\": " << n(s.cor_ln_pct)
      << ", \"ln_ratio\": " << n(s.ln_ratio) << ", \"ln_ratio_err\": " << n(s.ln_ratio_err)
      << ", \"ratio\": " << n(s.ppl_ratio) << ", \"ratio_err\": " << n(s.ppl_ratio_err)
      << ", \"diff\": " << n(s.ppl_diff) << ", \"diff_err\": " << n(s.ppl_diff_err) << " },\n";
    o << "  \"kld\": { \"mean\": " << n(s.kld_mean) << ", \"err\": " << n(s.kld_err)
      << ", \"max\": " << n(s.kld_max) << ", \"min\": " << n(s.kld_min) << ", \"median\": " << n(s.kld_median)
      << ", \"p999\": " << n(s.kld_p999) << ", \"p99\": " << n(s.kld_p99) << ", \"p95\": " << n(s.kld_p95)
      << ", \"p90\": " << n(s.kld_p90) << ", \"p10\": " << n(s.kld_p10) << ", \"p5\": " << n(s.kld_p5)
      << ", \"p1\": " << n(s.kld_p1) << ", \"p01\": " << n(s.kld_p01) << " },\n";
    o << "  \"dp\": { \"mean\": " << n(s.dp_mean) << ", \"mean_err\": " << n(s.dp_mean_err)
      << ", \"rms\": " << n(s.dp_rms) << ", \"rms_err\": " << n(s.dp_rms_err)
      << ", \"max\": " << n(s.dp_max) << ", \"min\": " << n(s.dp_min) << ", \"median\": " << n(s.dp_median)
      << ", \"p999\": " << n(s.dp_p999) << ", \"p99\": " << n(s.dp_p99) << ", \"p95\": " << n(s.dp_p95)
      << ", \"p90\": " << n(s.dp_p90) << ", \"p75\": " << n(s.dp_p75) << ", \"p25\": " << n(s.dp_p25)
      << ", \"p10\": " << n(s.dp_p10) << ", \"p5\": " << n(s.dp_p5) << ", \"p1\": " << n(s.dp_p1)
      << ", \"p01\": " << n(s.dp_p01) << " },\n";
    o << "  \"same_top_pct\": " << n(s.same_top_pct) << ", \"same_top_err\": " << n(s.same_top_err) << "\n";
    o << "}\n";
    return (bool) o;
}

} // namespace pplkld
} // namespace ff

// ---------------------------------------------------------------------------
// The llama_decode eval loop (defined in ff_ppl_kld.cpp, linked into ff-head only;
// the V-1 unit tier does NOT need it and so does not pull in libllama).
// ---------------------------------------------------------------------------
struct llama_model;
namespace ff { class TelemetryPublisher; }

namespace ff {
namespace pplkld {

struct RunParams {
    std::string base_path;        // --kld-base : the stock-produced _logits_ file
    std::string json_out;         // --kld-json : distilled kld-stats.json
    std::string write_base_out;   // --kld-write-base : candidate-side base (S-off cmp)
    bool  pass_decode = true;     // D-3 : DECODE by default (intercepts fire); prefill = local control
    int   n_threads = 0;          // 0 => hardware_concurrency
    int   max_chunks = 0;         // 0 => all chunks in the base file
    std::string candidate_label, base_label;  // provenance for the JSON/report
};

// Returns process exit code (0 ok). Drives the upstream-identical window loop
// through the already-seam-installed model at pass=DECODE.
int run_eval(llama_model * model, const RunParams & p, ff::TelemetryPublisher * pub, std::string * err);

} // namespace pplkld
} // namespace ff
