// SPDX-License-Identifier: MIT
// Speedwagon v0 — test-ff-ppl-kld : V-1 unit tier for the lifted PPL/KLD math (todo-2-22).
//
// HERMETIC: synthetic logit rows + a toy `_logits_` base file in a scratch tmpdir. NO model,
// NO shards, NO corpus, NO libllama (links only tools/ff_ppl_kld.h + Threads). Covers
// test-plan §2:
//   V-1.1 codec round-trip (encode -> decode; flat/one-hot/denormal-adjacent edges)
//   V-1.2 base-file format round-trip + truncated + bad-magic fail-fast (D-10)
//   V-1.3 stats-block invariants on a self-comparison fixture (KLD>=0, same-top 100%,
//         PPL(Q)==PPL(base) at the codec floor, percentiles monotone)
//   V-1.4 fail-fast cells: n_vocab mismatch, n_ctx-exceeds-context, <100-value floor
// The bad-magic assertion is ALSO the PN-6 defeat target: delete the magic check in
// read_base_header and this test goes RED with the named signature.

#include "ff_ppl_kld.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace ff::pplkld;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stderr, "ok: %s\n", msg); } } while (0)

// self-comparison: encode a logit row to a base row, then compare the SAME fp32 logits
// against it. KLD must be >=0 and small (codec floor), same-top must increment.
static void selfcompare_row(int n_vocab, const std::vector<float> & logits, int tok, lifted::Kld & kld) {
    const int nv = nv_of(n_vocab);
    std::vector<uint16_t> row(nv);
    lifted::encode(n_vocab, logits.data(), row.data(), tok);
    lifted::compare(n_vocab, logits.data(), row.data(), tok, kld);
}

int main(int argc, char ** argv) {
    const std::string scratch = argc > 1 ? argv[1] : ".";
    std::string mk = "mkdir -p '" + scratch + "'"; (void) !std::system(mk.c_str());

    // ---------------- V-1.1 codec round-trip + edges ----------------
    {
        const int n_vocab = 257;   // odd => exercises the (n_vocab+1)/2 padding
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.f, 3.f);
        std::vector<float> logits(n_vocab);
        for (auto & x : logits) x = nd(rng);
        int argmax = 0; for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[argmax]) argmax = i;

        std::vector<uint16_t> row(nv_of(n_vocab));
        lifted::encode(n_vocab, logits.data(), row.data(), argmax);
        // decode: reconstructed log-prob = scale*code + min_log_prob; the argmax token's
        // reconstruction error must be within one quant step (scale).
        const float * d = (const float *) row.data();
        const float scale = d[0], min_log_prob = d[1];
        // reference log-prob of argmax
        float maxl = logits[0]; for (float v : logits) maxl = std::max(maxl, v);
        double se = 0; for (float v : logits) se += std::exp(v - maxl);
        float ref_lp = logits[argmax] - maxl - (float) std::log(se);
        float rec_lp = scale * row[4 + argmax] + min_log_prob;
        CHECK(std::fabs(rec_lp - ref_lp) <= scale + 1e-4f, "V-1.1 codec argmax reconstruction within one quant step");

        lifted::Kld kld; selfcompare_row(n_vocab, logits, argmax, kld);
        CHECK(kld.count == 1 && kld.n_same_top == 1, "V-1.1 self-compare: count=1, same-top hit");
        CHECK(kld.sum_kld >= 0.0 && kld.sum_kld < 1e-2, "V-1.1 self-compare KLD at codec floor (>=0, tiny)");

        // edge: flat distribution -> encode's scale==0 branch (all codes 0).
        std::vector<float> flat(n_vocab, 1.5f);
        std::vector<uint16_t> frow(nv_of(n_vocab));
        lifted::encode(n_vocab, flat.data(), frow.data(), 3);
        const float fscale = ((const float *) frow.data())[0];
        CHECK(fscale == 0.f, "V-1.1 flat distribution -> scale==0 codec branch");
        lifted::Kld fkld; lifted::compare(n_vocab, flat.data(), frow.data(), 3, fkld);
        CHECK(fkld.count == 1 && std::isfinite(fkld.sum_kld), "V-1.1 flat compare finite");

        // edge: one-hot (huge spike) — same-top must still hit self.
        std::vector<float> onehot(n_vocab, -20.f); onehot[100] = 40.f;
        lifted::Kld okld; selfcompare_row(n_vocab, onehot, 100, okld);
        CHECK(okld.n_same_top == 1, "V-1.1 one-hot self-compare same-top hit");
    }

    // ---------------- V-1.2 base-file format round-trip ----------------
    {
        BaseHeader h; h.n_ctx = 8; h.n_vocab = 33; h.n_chunk = 2;
        h.tokens.resize(size_t(h.n_ctx) * h.n_chunk);
        for (size_t i = 0; i < h.tokens.size(); ++i) h.tokens[i] = (tok32) (i * 7 % h.n_vocab);
        const int nt = h.scored_per_chunk();   // 8 - 1 - 4 = 3

        std::string path = scratch + "/toy_base.bin";
        BaseWriter w; CHECK(w.open(path, h), "V-1.2 base writer opened");
        std::mt19937 rng(999); std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<std::vector<float>> saved;
        for (int c = 0; c < h.n_chunk; ++c) {
            std::vector<float> chunk_logits(size_t(nt) * h.n_vocab);
            for (auto & x : chunk_logits) x = nd(rng);
            saved.push_back(chunk_logits);
            w.write_chunk(chunk_logits.data(), h.tokens.data() + size_t(c) * h.n_ctx + h.first(), nt);
        }
        w.out.close();

        std::ifstream in(path, std::ios::binary);
        BaseHeader r; std::string e = read_base_header(in, &r, h.n_vocab, 0, path);
        CHECK(e.empty(), "V-1.2 header re-read ok");
        CHECK(r.n_ctx == h.n_ctx && r.n_vocab == h.n_vocab && r.n_chunk == h.n_chunk, "V-1.2 header dims round-trip");
        CHECK(r.tokens == h.tokens, "V-1.2 token array round-trips byte-exact");
        // rows follow the header; read one chunk block and confirm it decodes.
        std::vector<uint16_t> rows(size_t(nt) * nv_of(r.n_vocab));
        CHECK(!in.read((char *) rows.data(), rows.size() * sizeof(uint16_t)).fail(), "V-1.2 first chunk rows readable");

        // bad magic (PN-6 defeat target) — MUST fail-fast with the named signature.
        std::string badp = scratch + "/bad_magic.bin";
        { std::ofstream o(badp, std::ios::binary); o.write("XXXXXXXX", 8); o.write((char*)&h.n_ctx, 4); }
        std::ifstream bin(badp, std::ios::binary); BaseHeader b;
        std::string be = read_base_header(bin, &b, h.n_vocab, 0, badp);
        CHECK(be.find("[kld_base_bad_magic]") != std::string::npos, "V-1.2 bad magic -> [kld_base_bad_magic] fail-fast");

        // truncated (magic + n_ctx only, no vocab/chunk/tokens).
        std::string trp = scratch + "/trunc.bin";
        { std::ofstream o(trp, std::ios::binary); o.write("_logits_", 8); o.write((char*)&h.n_ctx, 4); }
        std::ifstream tin(trp, std::ios::binary); BaseHeader t;
        std::string te = read_base_header(tin, &t, h.n_vocab, 0, trp);
        CHECK(te.find("[kld_base_truncated]") != std::string::npos, "V-1.2 truncated -> [kld_base_truncated] fail-fast");
    }

    // ---------------- V-1.3 stats invariants (self-comparison fixture) ----------------
    {
        const int n_vocab = 129;
        const int n_pos = 300;   // >100 so the stats block runs
        std::mt19937 rng(2024); std::normal_distribution<float> nd(0.f, 4.f);
        lifted::Kld kld;
        std::vector<float> kv(n_pos), pv(n_pos);
        for (int i = 0; i < n_pos; ++i) {
            std::vector<float> logits(n_vocab);
            for (auto & x : logits) x = nd(rng);
            int am = 0; for (int j = 1; j < n_vocab; ++j) if (logits[j] > logits[am]) am = j;
            std::vector<uint16_t> row(nv_of(n_vocab));
            lifted::encode(n_vocab, logits.data(), row.data(), am);
            auto v = lifted::compare(n_vocab, logits.data(), row.data(), am, kld);
            kv[i] = (float) v.first; pv[i] = v.second;
        }
        BaseHeader h; h.n_ctx = 512; h.n_vocab = n_vocab; h.n_chunk = 1;   // scored_per_chunk unused here
        Stats s = compute_stats(kld, kv, pv, h);
        CHECK(!s.below_floor && s.count == (size_t) n_pos, "V-1.3 stats computed, n reported");
        CHECK(s.same_top_pct == 100.0, "V-1.3 self-comparison same-top == 100%");
        CHECK(s.kld_mean >= 0.0 && s.kld_mean < 1e-2, "V-1.3 self-comparison mean KLD at codec floor");
        CHECK(std::fabs(s.ppl_q - s.ppl_base) < 0.05 * s.ppl_base, "V-1.3 PPL(Q)==PPL(base) at codec floor");
        CHECK(s.kld_min <= s.kld_median && s.kld_median <= s.kld_max, "V-1.3 KLD percentiles monotone");
        CHECK(s.kld_p1 <= s.kld_p95 && s.kld_p95 <= s.kld_p999, "V-1.3 KLD tail percentiles ordered");
    }

    // ---------------- V-1.4 fail-fast cells ----------------
    {
        // n_vocab mismatch: header says 33, model expects 999.
        BaseHeader h; h.n_ctx = 8; h.n_vocab = 33; h.n_chunk = 2;
        h.tokens.assign(size_t(h.n_ctx) * h.n_chunk, 1);
        std::string path = "";  // reuse writer-less header: hand-write a header only
        std::string p = std::string(argc > 1 ? argv[1] : ".") + "/vmiss.bin";
        { std::ofstream o(p, std::ios::binary); o.write("_logits_", 8);
          o.write((char*)&h.n_ctx,4); o.write((char*)&h.n_vocab,4); o.write((char*)&h.n_chunk,4);
          o.write((char*)h.tokens.data(), h.tokens.size()*sizeof(tok32)); }
        std::ifstream in(p, std::ios::binary); BaseHeader r;
        std::string e = read_base_header(in, &r, 999, 0, p);
        CHECK(e.find("[kld_base_n_vocab_mismatch]") != std::string::npos, "V-1.4 n_vocab mismatch fail-fast");

        // n_ctx exceeds the eval context (ctx_limit=4 < n_ctx=8).
        std::ifstream in2(p, std::ios::binary); BaseHeader r2;
        std::string e2 = read_base_header(in2, &r2, 33, 4, p);
        CHECK(e2.find("[kld_base_n_ctx_exceeds_context]") != std::string::npos, "V-1.4 n_ctx-exceeds-context fail-fast");

        // <100-value stats floor honored (upstream way: below_floor set, no stats).
        lifted::Kld kld; std::vector<float> kv(50, 0.001f), pv(50, 0.f);
        for (int i = 0; i < 50; ++i) { kld.count++; }
        BaseHeader hh; hh.n_ctx = 512; hh.n_vocab = 129; hh.n_chunk = 1;
        Stats s = compute_stats(kld, kv, pv, hh);
        CHECK(s.below_floor && s.count == 50, "V-1.4 <100 values -> stats suppressed (floor honored)");
    }

    // ---------------- V-1.2G (gap-fix-1 G-4): declared-chunks vs actual-rows size check ----------------
    // THE EXACT REVIEW-1 M4 HOLE: a base file whose header declares 2 chunks but carries rows
    // for only 1 must fail-fast at header read — BEFORE any consumer (incl. --kld-max-chunks 1,
    // which clamps the read loop and would otherwise never notice). This leg is ALSO the PN-6
    // defeat target for the new whole-file size guard.
    {
        BaseHeader h; h.n_ctx = 8; h.n_vocab = 33; h.n_chunk = 2;
        h.tokens.resize(size_t(h.n_ctx) * h.n_chunk);
        for (size_t i = 0; i < h.tokens.size(); ++i) h.tokens[i] = (tok32) (i % h.n_vocab);
        const int nt = h.scored_per_chunk();
        std::string p = scratch + "/short_rows.bin";
        {
            BaseWriter w; w.open(p, h);   // header says 2 chunks...
            std::vector<float> chunk(size_t(nt) * h.n_vocab, 0.5f);
            w.write_chunk(chunk.data(), h.tokens.data() + h.first(), nt);  // ...rows for ONE
            w.out.close();
        }
        std::ifstream in(p, std::ios::binary); BaseHeader r;
        std::string e = read_base_header(in, &r, h.n_vocab, 0, p);
        CHECK(e.find("[kld_base_truncated]") != std::string::npos,
              "V-1.2G G-4: header declares 2 chunks, rows for 1 -> [kld_base_truncated] fail-fast (the --kld-max-chunks hole)");
        // and a CORRECT payload still passes the size check (non-regression):
        std::string p2 = scratch + "/full_rows.bin";
        {
            BaseWriter w; w.open(p2, h);
            std::vector<float> chunk(size_t(nt) * h.n_vocab, 0.5f);
            w.write_chunk(chunk.data(), h.tokens.data() + h.first(), nt);
            w.write_chunk(chunk.data(), h.tokens.data() + h.n_ctx + h.first(), nt);
            w.out.close();
        }
        std::ifstream in2(p2, std::ios::binary); BaseHeader r2;
        std::string e2 = read_base_header(in2, &r2, h.n_vocab, 0, p2);
        CHECK(e2.empty(), "V-1.2G G-4: declared==actual payload passes the size check");
    }

    // ---------------- V-1.1G/V-1.3G (gap-fix-1 G-6): committed exact goldens ----------------
    // Independently derived by cpp/ff/tests/gen_ppl_kld_golden.py (numpy float32/float64
    // emulation of the upstream arithmetic — NOT the C++ code under test); the generator's
    // output is committed at cpp/ff/tests/vectors/ppl_kld_golden.txt. ONE tolerance scheme,
    // stated in the generator header and used identically here (gap-fix-2 G2-2):
    //   EXACT       bit-exact (libm-free fp32);
    //   LIBM-TIGHT  TRUE relative 1e-4 (no magnitude floor — the review-2 loophole fixed);
    //   ABS-BUDGET  absolute, from the derived libm ulp budget (~1e-6/row; see generator):
    //               G2 kld abs 2e-6, G2 p_diff abs 1e-6, G4 sum_kld abs 1.2e-5 (6 rows);
    //   LIBM-D      TRUE relative 1e-12 (double libm).
    {
        const int n_vocab = 17;
        std::vector<float> lg(n_vocab);
        for (int i = 0; i < n_vocab; ++i) lg[i] = (float) (((i * 7) % 23 - 11)) * 0.25f;
        const int tok = 13;   // argmax (from the generator)
        std::vector<uint16_t> row(nv_of(n_vocab));
        const double nll = lifted::encode(n_vocab, lg.data(), row.data(), tok);

        // G1 EXACT: scale bit pattern + every uint16 code (libm-free fp32 arithmetic).
        const float * d = (const float *) row.data();
        uint32_t scale_bits; std::memcpy(&scale_bits, &d[0], 4);
        CHECK(scale_bits == 0x38b000b0u, "V-1.1G G1 EXACT: scale bits == 0x38b000b0");
        static const uint16_t want_codes[17] = {0, 20852, 41704, 62556, 14894, 35746, 56598, 8937,
                                                29789, 50641, 2979, 23831, 44683, 65535, 17873, 38725, 59577};
        bool codes_ok = true;
        for (int i = 0; i < n_vocab; ++i) { if (row[4 + i] != want_codes[i]) codes_ok = false; }
        CHECK(codes_ok, "V-1.1G G1 EXACT: all 17 uint16 codes bit-exact vs the committed golden");

        // TRUE relative (gap-fix-2 G2-2: NO max(1,|want|) floor — small-magnitude goldens
        // must be genuinely relative or explicitly ABS-BUDGET) + the absolute helper.
        auto rel_ok = [](double got, double want, double tol) {
            return std::fabs(got - want) <= tol * std::fabs(want);
        };
        auto abs_ok = [](double got, double want, double tol) {
            return std::fabs(got - want) <= tol;
        };
        // G1 LIBM-TIGHT: min_log_prob + returned nll (float expf/log path; labeled tolerance).
        CHECK(rel_ok(d[1], -6.83364868, 1e-4), "V-1.1G G1 LIBM-TIGHT: min_log_prob (true-rel 1e-4)");
        CHECK(rel_ok(nll, 1.333648681640625, 1e-4), "V-1.1G G1 LIBM-TIGHT: encode nll (true-rel 1e-4)");

        // G2 (small-magnitude): perturbed candidate (lg2[5]+=0.5) vs the G1 base row.
        // nll/nll_base true-relative; kld + p_diff are near-cancellation values asserted
        // ABS-BUDGET per the generator-header ulp derivation.
        std::vector<float> lg2 = lg; lg2[5] += 0.5f;
        lifted::Kld k2;
        auto v2 = lifted::compare(n_vocab, lg2.data(), row.data(), tok, k2);
        CHECK(rel_ok(k2.sum_nll, 1.3475832939147949, 1e-4), "V-1.1G G2 LIBM-TIGHT: compare nll (true-rel)");
        CHECK(rel_ok(k2.sum_nll_base, 1.333648681640625, 1e-4), "V-1.1G G2 LIBM-TIGHT: compare nll_base (true-rel)");
        CHECK(abs_ok(v2.first, 0.0031103449464353616, 2e-6), "V-1.1G G2 ABS-BUDGET: compare kld (abs 2e-6, derived)");
        CHECK(abs_ok(v2.second, -0.0036464929580688477, 1e-6), "V-1.1G G2 ABS-BUDGET: compare p_diff (abs 1e-6, derived)");
        CHECK(k2.n_same_top == 1, "V-1.1G G2 EXACT: same_top hit");

        // G2B (gap-fix-2): LARGE-magnitude compare golden — TRUE-relative 1e-4 is meaningful
        // here (KLD ~1.1 >> the ~1e-6 noise floor); a real compare-arithmetic deviation
        // cannot hide under an absolute floor.
        std::vector<float> lg2b = lg; lg2b[5] += 4.0f; lg2b[13] -= 2.0f;
        lifted::Kld k2b;
        auto v2b = lifted::compare(n_vocab, lg2b.data(), row.data(), tok, k2b);
        CHECK(rel_ok(k2b.sum_nll, 3.9919486045837402, 1e-4), "V-1.1G G2B LIBM-TIGHT: compare nll (true-rel)");
        CHECK(rel_ok(v2b.first, 1.0987931279814802, 1e-4), "V-1.1G G2B LIBM-TIGHT: compare kld (true-rel 1e-4)");
        CHECK(rel_ok(v2b.second, -0.24505031108856201, 1e-4), "V-1.1G G2B LIBM-TIGHT: compare p_diff (true-rel)");
        CHECK(k2b.n_same_top == 0, "V-1.1G G2B EXACT: same_top miss (argmax flipped)");

        // G4 (gap-fix-2, accumulation-path golden): encode+compare over 6 raw-logits rows
        // accumulating ONE Kld — guards the accumulation itself, not just single rows.
        {
            lifted::Kld ka;
            for (int r = 0; r < 6; ++r) {
                std::vector<float> lgr(n_vocab);
                for (int i = 0; i < n_vocab; ++i) lgr[i] = (float) (((i * 7 + r * 13) % 23) - 11) * 0.25f;
                int tokr = 0; for (int i = 1; i < n_vocab; ++i) if (lgr[i] > lgr[tokr]) tokr = i;
                std::vector<uint16_t> rrow(nv_of(n_vocab));
                lifted::encode(n_vocab, lgr.data(), rrow.data(), tokr);
                std::vector<float> cand = lgr; cand[(r * 3) % 17] += 0.5f;
                lifted::compare(n_vocab, cand.data(), rrow.data(), tokr, ka);
            }
            CHECK(ka.count == 6 && ka.n_same_top == 6, "V-1.1G G4 EXACT: count=6, same_top=6");
            CHECK(rel_ok(ka.sum_nll, 6.9690778255462646, 1e-4), "V-1.1G G4 LIBM-TIGHT: sum_nll (true-rel)");
            CHECK(rel_ok(ka.sum_nll2, 8.3406609296798706, 1e-4), "V-1.1G G4 LIBM-TIGHT: sum_nll2 (true-rel)");
            CHECK(rel_ok(ka.sum_nll_base, 7.5846619606018066, 1e-4), "V-1.1G G4 LIBM-TIGHT: sum_nll_base (true-rel)");
            CHECK(abs_ok(ka.sum_kld, 0.062125020562234567, 1.2e-5), "V-1.1G G4 ABS-BUDGET: sum_kld (abs 1.2e-5 = 6 rows x 2e-6)");
            CHECK(rel_ok(ka.sum_p_diff, 0.21738326549530029, 1e-4), "V-1.1G G4 LIBM-TIGHT: sum_p_diff (true-rel)");
            CHECK(rel_ok(ka.sum_p_diff2, 0.025612920546027595, 1e-4), "V-1.1G G4 LIBM-TIGHT: sum_p_diff2 (true-rel)");
        }

        // G3 LIBM-D: hand-specified accumulator sums -> exact Stats fields (double arithmetic;
        // exp/log/sqrt in double, rel 1e-12 labeled).
        lifted::Kld ks;
        ks.count = 200; ks.n_same_top = 195;
        ks.sum_nll = 250.0; ks.sum_nll2 = 320.0; ks.sum_nll_base = 248.0; ks.sum_nll_base2 = 316.0;
        ks.sum_nll_nll_base = 317.0; ks.sum_kld = 0.5; ks.sum_kld2 = 0.005;
        ks.sum_p_diff = 0.25; ks.sum_p_diff2 = 0.0125; ks.sum_p_diff4 = 0.000625;
        std::vector<float> kv(200, 0.0025f), pv(200, 0.00125f);
        BaseHeader hh; hh.n_ctx = 512; hh.n_vocab = 17; hh.n_chunk = 1;
        Stats st = compute_stats(ks, kv, pv, hh);
        auto rd = [&](double got, double want, const char * m) {
            CHECK(rel_ok(got, want, 1e-12), m);
        };
        rd(st.ppl_q,        3.4903429574618414,   "V-1.3G G3 LIBM-D: ppl_q");
        rd(st.ppl_q_err,    0.047913422943080569, "V-1.3G G3 LIBM-D: ppl_q_err");
        rd(st.ppl_base,     3.4556134647626755,   "V-1.3G G3 LIBM-D: ppl_base");
        rd(st.ppl_base_err, 0.050440751417896418, "V-1.3G G3 LIBM-D: ppl_base_err");
        rd(st.cor_ln_pct,   87.774725950715549,   "V-1.3G G3 LIBM-D: cor_ln_pct");
        rd(st.ln_ratio,     0.010000000000000009, "V-1.3G G3 LIBM-D: ln_ratio");
        rd(st.ln_ratio_err, 0.0070532789338430503,"V-1.3G G3 LIBM-D: ln_ratio_err");
        rd(st.ppl_ratio,    1.0100501670841682,   "V-1.3G G3 LIBM-D: ppl_ratio");
        rd(st.kld_mean,     0.0025000000000000001,"V-1.3G G3 LIBM-D: kld_mean");
        rd(st.kld_err,      0.00030695456590127177,"V-1.3G G3 LIBM-D: kld_err");
        rd(st.dp_mean,      0.125,                "V-1.3G G3 LIBM-D: dp_mean");
        rd(st.dp_mean_err,  0.055337021329741276, "V-1.3G G3 LIBM-D: dp_mean_err");
        rd(st.dp_rms,       0.79056941504209477,  "V-1.3G G3 LIBM-D: dp_rms");
        rd(st.dp_rms_err,   0.79205778049217546,  "V-1.3G G3 LIBM-D: dp_rms_err");
        rd(st.same_top_pct, 97.5,                 "V-1.3G G3 LIBM-D: same_top_pct");
        rd(st.same_top_err, 1.106740426594826,    "V-1.3G G3 LIBM-D: same_top_err");
    }

    std::fprintf(stderr, "\n%s: %d failures\n", argv[0], g_fail);
    return g_fail == 0 ? 0 : 1;
}
