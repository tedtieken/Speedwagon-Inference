#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# gen_ppl_kld_golden.py — the INDEPENDENT double-precision golden derivation for the
# V-1 lifted-math unit tier (todo-2-22 gap-fix-1 G-6; test-plan V-1.1/V-1.3).
#
# Re-derives, WITHOUT the C++ code, the expected outputs of the lifted codec/compare/stats
# surfaces on fixed fixtures, emulating the upstream arithmetic (float32 where upstream is
# float32, float64 where upstream is double). Output is the golden block embedded as
# constants in test-ff-ppl-kld.cpp (and committed alongside as ppl_kld_golden.txt for
# audit — re-run this script and diff to verify the constants).
#
# Determinism labels (test-plan V-1.1: "tolerance only where a golden is
# platform-sensitive — then labeled"; ONE scheme, stated here and used identically by the
# C++ assertions — gap-fix-2 G2-2 label sync):
#   EXACT      — libm-free float32 arithmetic (the uint16 codes, scale): IEEE-deterministic,
#                asserted bit-exact.
#   LIBM-TIGHT — involves expf/logf/log (float32 exp/log <=1 ulp across glibc/numpy):
#                asserted to TRUE RELATIVE 1e-4 (no magnitude floor; a formula error moves
#                these by orders more, libm variance by ~1e-7 relative).
#   ABS-BUDGET — small-magnitude / near-cancellation goldens where a true-relative 1e-4
#                check would demand an absolute bound BELOW the libm noise floor.
#                Derivation of the per-row budget: the dominant error is the float32
#                log_sum_exp (1 ulp of ~2.2 ~= 2.4e-7) entering every term via
#                ml = max_logit + log_sum_exp with weight sum(p_base) ~= 1, plus per-term
#                expf variance (<=1 ulp rel, sum(|term|) <~ 0.5 -> ~3e-8), doubled for
#                numpy-vs-glibc disagreement -> <~ 1e-6 per compared row. Assertions:
#                the G2 small kld (|v|~3e-3) ABSOLUTE 2e-6 (~2x safety); the G2 p_diff
#                (|v|~3.6e-3, a p - p_base cancellation, error <~ 2.4e-7) ABSOLUTE 1e-6
#                (~4x); the G4 accumulated sum_kld over 6 rows ABSOLUTE 1.2e-5 (6 x 2e-6).
#   LIBM-D     — double libm (exp/log/sqrt in compute_stats): asserted to rel 1e-12.
import numpy as np

f32 = np.float32


def nearest_int(fval_f32):
    # upstream perplexity.cpp:72 magic-number rounding, float32-exact
    val = f32(fval_f32) + f32(12582912.0)
    i = val.view(np.int32)
    return int((i & 0x007FFFFF) - 0x00400000)


def encode(logits_f32, tok):
    """upstream :79 write-side codec, float32/float64 exactly as upstream."""
    lg = logits_f32.astype(f32)
    max_logit = f32(lg.max())
    min_logit = f32(lg.min())
    min_logit = f32(max(min_logit, f32(max_logit - f32(16.0))))
    # sum_exp: double accumulation of float32 exp terms (expf)
    sum_exp = np.float64(0.0)
    for v in lg:
        sum_exp += np.float64(f32(np.exp(f32(v - max_logit), dtype=f32)))
    log_sum_exp = f32(np.log(sum_exp))          # upstream: const float log_sum_exp = log(sum_exp)
    min_log_prob = f32(f32(min_logit - max_logit) - log_sum_exp)
    scale = f32(f32(max_logit - min_logit) / f32(65535.0))
    codes = []
    if scale != 0:
        inv_scale = f32(f32(1.0) / scale)
        for v in lg:
            codes.append(nearest_int(f32(inv_scale * f32(v - min_logit))) if v > min_logit else 0)
    else:
        codes = [0] * len(lg)
    nll = np.float64(f32(max_logit + log_sum_exp) - lg[tok])  # returned double of float expr
    return scale, min_log_prob, codes, nll


def compare(logits_f32, scale, min_log_prob, codes, tok):
    """upstream :191 compare-side accumulation for ONE row (float32/float64 as upstream)."""
    lg = logits_f32.astype(f32)
    n = len(lg)
    imax = int(np.argmax(lg))
    max_logit = f32(lg.max())
    sum_exp = np.float64(0.0)
    for v in lg:
        sum_exp += np.float64(f32(np.exp(f32(v - max_logit), dtype=f32)))
    log_sum_exp = f32(np.log(sum_exp))
    nll = f32(f32(max_logit + log_sum_exp) - lg[tok])
    nll_base = f32(-(f32(scale * f32(codes[tok])) + min_log_prob))
    ml = f32(max_logit + log_sum_exp)
    kld_sum = np.float64(0.0)
    imax_base = -1
    p_log_base_max = f32(0.0)
    for i, v in enumerate(lg):
        p_log_base = f32(f32(scale * f32(codes[i])) + min_log_prob)
        if i == 0 or p_log_base > p_log_base_max:
            p_log_base_max = p_log_base
            imax_base = i
        if p_log_base > f32(-16.0):
            p_base = f32(np.exp(p_log_base, dtype=f32))
            kld_sum += np.float64(f32(p_base) * f32(f32(p_log_base - v) + ml))
    p_base = f32(np.exp(f32(-nll_base), dtype=f32))
    p = f32(np.exp(f32(-nll), dtype=f32))
    p_diff = f32(p - p_base)
    return dict(nll=float(nll), nll_base=float(nll_base), kld=float(kld_sum),
                p_diff=float(p_diff), same_top=(imax == imax_base))


def fixture_logits(n_vocab=17):
    """Exactly-representable quarter-step logits from an integer formula (libm-free)."""
    return np.array([((i * 7) % 23 - 11) * 0.25 for i in range(n_vocab)], dtype=f32)


def stats_fixture():
    """V-1.3 exact stats fixture: hand-specified accumulator sums (exact decimals) +
    simple kv/pv vectors -> expected Stats fields in double (LIBM-D)."""
    import math
    count = 200
    sums = dict(
        sum_nll=250.0, sum_nll2=320.0, sum_nll_base=248.0, sum_nll_base2=316.0,
        sum_nll_nll_base=317.0, sum_kld=0.5, sum_kld2=0.005,
        sum_p_diff=0.25, sum_p_diff2=0.0125, sum_p_diff4=0.000625,
        n_same_top=195,
    )
    def mu(s, s2, c):
        f = s / c
        df = s2 / c - f * f
        df = math.sqrt(df / (c - 1)) if (df > 0 and c > 10) else 0.0
        return f, df
    def cov(sa, sb, sab, c):
        if c < 10:
            return 0.0
        return (sab / c - (sa / c) * (sb / c)) / (c - 1)
    lp, lpe = mu(sums["sum_nll"], sums["sum_nll2"], count)
    lb, lbe = mu(sums["sum_nll_base"], sums["sum_nll_base2"], count)
    c = cov(sums["sum_nll"], sums["sum_nll_base"], sums["sum_nll_nll_base"], count)
    out = dict(
        ppl_q=math.exp(lp), ppl_q_err=math.exp(lp) * lpe,
        ppl_base=math.exp(lb), ppl_base_err=math.exp(lb) * lbe,
        cor_ln_pct=100.0 * (c / (lpe * lbe)),
        ln_ratio=lp - lb,
        ln_ratio_err=math.sqrt(lpe * lpe + lbe * lbe - 2.0 * c),
    )
    out["ppl_ratio"] = math.exp(out["ln_ratio"])
    km, ke = mu(sums["sum_kld"], sums["sum_kld2"], count)
    out["kld_mean"], out["kld_err"] = km, ke
    dpm, dpme = mu(sums["sum_p_diff"], sums["sum_p_diff2"], count)
    out["dp_mean"], out["dp_mean_err"] = 100.0 * dpm, 100.0 * dpme
    mse, msee = mu(sums["sum_p_diff2"], sums["sum_p_diff4"], count)
    rms = math.sqrt(mse)
    out["dp_rms"] = 100.0 * rms
    out["dp_rms_err"] = 100.0 * (0.5 / rms * msee)
    st = sums["n_same_top"] / count
    out["same_top_pct"] = 100.0 * st
    out["same_top_err"] = 100.0 * math.sqrt(st * (1 - st) / (count - 1))
    return sums, count, out


def main():
    lg = fixture_logits()
    tok = int(np.argmax(lg))
    scale, mlp, codes, nll = encode(lg, tok)
    print("# ppl_kld goldens — generated by gen_ppl_kld_golden.py (independent numpy derivation)")
    print("# fixture: logits[i] = ((i*7) mod 23 - 11)*0.25, n_vocab=17, tok=argmax=%d" % tok)
    print("G1_ENCODE_EXACT scale_bits=0x%08x" % scale.view(np.uint32))
    print("G1_ENCODE_EXACT codes=%s" % ",".join(str(c) for c in codes))
    print("G1_ENCODE_LIBM_TIGHT min_log_prob=%.9g nll=%.17g" % (mlp, nll))
    # G2: compare a PERTURBED candidate (lg2[5] += 0.5, exactly representable) against the
    # G1 base row. The KLD here is small-magnitude (~3e-3): asserted ABS-BUDGET 2e-6 (see
    # the header derivation); nll/nll_base/p_diff are asserted TRUE-relative LIBM-TIGHT.
    lg2 = lg.copy()
    lg2[5] = f32(lg2[5] + f32(0.5))
    cmp_ = compare(lg2, scale, mlp, codes, tok)
    print("G2_COMPARE_SMALL nll=%.17g nll_base=%.17g kld=%.17g p_diff=%.17g same_top=%d"
          % (cmp_["nll"], cmp_["nll_base"], cmp_["kld"], cmp_["p_diff"], int(cmp_["same_top"])))
    # G2b (gap-fix-2 G2-2): a LARGE-magnitude compare golden where TRUE-relative 1e-4 is
    # meaningful (KLD O(0.1+) >> the ~1e-6 libm noise floor). Perturbation exactly
    # representable: +4.0 at index 5, -2.0 at the argmax index 13.
    lg2b = lg.copy()
    lg2b[5] = f32(lg2b[5] + f32(4.0))
    lg2b[13] = f32(lg2b[13] - f32(2.0))
    cmp2 = compare(lg2b, scale, mlp, codes, tok)
    print("G2B_COMPARE_LIBM_TIGHT nll=%.17g nll_base=%.17g kld=%.17g p_diff=%.17g same_top=%d"
          % (cmp2["nll"], cmp2["nll_base"], cmp2["kld"], cmp2["p_diff"], int(cmp2["same_top"])))
    # G4 (gap-fix-2 G2-2 optional strengthening): the ACCUMULATION-path golden — run
    # encode+compare over 6 raw-logits rows (per-row integer formula; candidate = row with
    # one exactly-representable +0.5 bump at a row-dependent index) accumulating one Kld;
    # the C++ test replays the identical accumulation via lifted::compare and asserts the
    # SUMS, so the accumulation path itself (not just one row) is guarded.
    acc = dict(sum_nll=np.float64(0), sum_nll2=np.float64(0), sum_nll_base=np.float64(0),
               sum_kld=np.float64(0), sum_p_diff=np.float64(0), sum_p_diff2=np.float64(0),
               n_same_top=0, count=0)
    for r in range(6):
        lgr = np.array([(((i * 7 + r * 13) % 23) - 11) * 0.25 for i in range(17)], dtype=f32)
        tokr = int(np.argmax(lgr))
        sc, mp, cds, _ = encode(lgr, tokr)
        cand = lgr.copy()
        cand[(r * 3) % 17] = f32(cand[(r * 3) % 17] + f32(0.5))
        cr = compare(cand, sc, mp, cds, tokr)
        # accumulation EXACTLY as lifted::compare does it: nll/nll_base/p_diff are float32;
        # the squares are float32 MULTIPLIES (rounded to f32) before the double add.
        nllf = f32(cr["nll"]); nbf = f32(cr["nll_base"]); pdf = f32(cr["p_diff"])
        acc["sum_nll"] += np.float64(nllf)
        acc["sum_nll2"] += np.float64(f32(nllf * nllf))
        acc["sum_nll_base"] += np.float64(nbf)
        acc["sum_kld"] += cr["kld"]
        acc["sum_p_diff"] += np.float64(pdf)
        acc["sum_p_diff2"] += np.float64(f32(pdf * pdf))
        acc["n_same_top"] += int(cr["same_top"])
        acc["count"] += 1
    print("G4_ACCUM_LIBM_TIGHT sum_nll=%.17g sum_nll2=%.17g sum_nll_base=%.17g" %
          (acc["sum_nll"], acc["sum_nll2"], acc["sum_nll_base"]))
    print("G4_ACCUM_MIXED sum_kld=%.17g sum_p_diff=%.17g sum_p_diff2=%.17g same_top=%d count=%d" %
          (acc["sum_kld"], acc["sum_p_diff"], acc["sum_p_diff2"], acc["n_same_top"], acc["count"]))
    sums, count, st = stats_fixture()
    print("G3_STATS_LIBM_D count=%d" % count)
    for k, v in st.items():
        print("G3_STATS_LIBM_D %s=%.17g" % (k, v))


if __name__ == "__main__":
    main()
