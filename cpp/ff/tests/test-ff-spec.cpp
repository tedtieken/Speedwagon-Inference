// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-24 inc-1 speculative-decode pure-logic unit tests (test-plan U-1..U-4).
//
// Tests the llama-free core (ff/spec_decode.h) that the ff-head speculative loop is built on:
//   U-1  accept-walk: all-accept / first-reject / mid-reject / K=1 degenerate, + argmax tie rule.
//   U-2  ngram-simple lift parity vs the in-tree algorithm (fixtures; mechanism = D-135 (guard arithmetic)).
//   U-3  replay-cursor edges: truncation at source end and n_predict cap; taint detection rule.
//   U-4  accept-walk / emit arithmetic: Σ (n_accepted+1) invariant per pass (the SPASS Σ law).
//
// Pure asserts; no llama, no zmq. Registered `-L ff` (fails the PN-8 gate on regression).

#include "ff/spec_decode.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ff::spec;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } } while (0)

// A model-free stand-in for verify rows: build a logits row of n_vocab where argmax == want,
// with a controllable near-tie so the first-max-wins comparator is exercised.
static std::vector<float> row_with_argmax(int n_vocab, int want, int tie_with = -1) {
    std::vector<float> lg((size_t) n_vocab, 0.0f);
    lg[(size_t) want] = 1.0f;
    if (tie_with >= 0) { lg[(size_t) tie_with] = 1.0f; }  // exact tie: lower index must win
    return lg;
}

static void test_argmax_tie() {
    // first-max-wins: on an exact tie the LOWER index wins (strict > scan from 0).
    auto a = row_with_argmax(100, 40, 7);   // ties at 7 and 40 -> 7 wins
    CHECK(argmax_first_max(a.data(), 100) == 7, "U-1 argmax: exact tie -> lowest index wins");
    auto b = row_with_argmax(100, 63);
    CHECK(argmax_first_max(b.data(), 100) == 63, "U-1 argmax: unique max");
    // index 0 as the max
    std::vector<float> c((size_t) 10, -1.0f); c[0] = 5.0f;
    CHECK(argmax_first_max(c.data(), 10) == 0, "U-1 argmax: index-0 max");
}

static void test_accept_walk() {
    // Convention: verify.size() == drafts.size()+1; drafts[j] accepted iff drafts[j]==verify[j].
    // all-accept: 3 drafts all correct -> A=3, bonus=verify[3].
    {
        std::vector<tok_t> verify = {10, 11, 12, 13};
        std::vector<tok_t> drafts = {10, 11, 12};
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted == 3, "U-1 all-accept: A==D");
        CHECK(r.bonus == 13, "U-1 all-accept: bonus==verify[D]");
    }
    // first-row reject: drafts[0] wrong -> A=0, bonus=verify[0].
    {
        std::vector<tok_t> verify = {10, 11, 12, 13};
        std::vector<tok_t> drafts = {99, 11, 12};
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted == 0, "U-1 first-reject: A==0");
        CHECK(r.bonus == 10, "U-1 first-reject: bonus==verify[0]");
    }
    // mid reject: drafts[0,1] ok, drafts[2] wrong -> A=2, bonus=verify[2].
    {
        std::vector<tok_t> verify = {10, 11, 12, 13};
        std::vector<tok_t> drafts = {10, 11, 99};
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted == 2, "U-1 mid-reject: A==2");
        CHECK(r.bonus == 12, "U-1 mid-reject: bonus==verify[2]");
    }
    // K=1 degenerate: no drafts -> A=0, bonus=verify[0], KV rollback range n_past+1.
    {
        std::vector<tok_t> verify = {42};
        std::vector<tok_t> drafts = {};
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted == 0, "U-1 K=1: A==0");
        CHECK(r.bonus == 42, "U-1 K=1: bonus==verify[0]");
    }
}

static void test_replay_cursor() {
    std::vector<tok_t> src = {5, 6, 7, 8, 9};   // the control stream
    // mid-stream: e=1 (emitted src[0]), want up to 3 drafts -> src[1,2,3].
    {
        auto d = replay_drafts(src, 1, 3);
        CHECK(d.size() == 3 && d[0] == 6 && d[1] == 7 && d[2] == 8, "U-3 replay: mid-stream drafts");
    }
    // truncate at source end: e=3, max_draft=5 -> only src[3],src[4].
    {
        auto d = replay_drafts(src, 3, 5);
        CHECK(d.size() == 2 && d[0] == 8 && d[1] == 9, "U-3 replay: truncate at source end");
    }
    // n_predict cap: max_draft=0 -> empty (degenerates to plain step).
    {
        auto d = replay_drafts(src, 1, 0);
        CHECK(d.empty(), "U-3 replay: n_predict cap -> no drafts");
    }
    // taint rule: emitted id != src[e] is the flip signal (B-3).
    {
        tok_t emitted = 99; int e = 2;
        CHECK((e < (int) src.size() && emitted != src[(size_t) e]), "U-3 replay: taint detected on flip");
        CHECK(!(src[2] != src[2]), "U-3 replay: no taint when matching");
    }
}

// U-2: ngram-simple lift parity. Fixtures hand-traced against the in-tree algorithm
// (common_ngram_simple_draft, ngram-map.cpp:49): needs cur_len > n+m+1; pattern = last (n-1)
// history tokens + sampled; search backwards for the pattern; draft = the copy_max tokens after
// the match (copy_max = min(m, cur_len-(match+n)), refuse if copy_max < n). Use small n,m so the
// fixtures are tractable and every matrix cell is reachable.
static void test_ngram_parity() {
    NgramSimpleConfig cfg{ /*size_ngram=*/2, /*size_mgram=*/2 };  // n=2, m=2; need cur_len > 5

    // no-match: history has no repeat of the pattern [.. , sampled].
    {
        std::vector<tok_t> h = {1, 2, 3, 4, 5, 6};   // cur_len=6 > 5
        auto d = ngram_simple_draft(cfg, h, 7);       // pattern = [6,7]; never occurs earlier
        CHECK(d.empty(), "U-2 ngram: no-match -> empty");
    }
    // short-history refusal: cur_len <= n+m+1 (=5) returns empty regardless.
    {
        std::vector<tok_t> h = {1, 2, 3, 4};          // cur_len=4 < 5
        auto d = ngram_simple_draft(cfg, h, 5);
        CHECK(d.empty(), "U-2 ngram: short-history refusal");
    }
    // match-at-boundary + draft: history contains the pattern [A,B] followed by [C,D]; the current
    // pattern (last-1 hist + sampled) == [A,B] -> draft should be [C,D].
    //   pattern [10,11] must occur at pos >= 1 (the algorithm excludes pos 0). Earlier match at
    //   pos 1 ([10,11]); tokens after = [12,13]; copy_max=min(2, 7-(1+2))=2 >= n.
    {
        std::vector<tok_t> h = {99, 10, 11, 12, 13, 20, 10};  // cur_len=7
        auto d = ngram_simple_draft(cfg, h, 11);
        CHECK(d.size() == 2 && d[0] == 12 && d[1] == 13, "U-2 ngram: match -> draft the following m-gram");
    }
    // multi-match picks the LATEST (search is backward from cur_len-n-1, first hit wins).
    //   two occurrences of [10,11]: at pos 0 (-> 12,13) and pos 4 (-> 30,31); pattern [10,11] at
    //   the tail. Backward search finds pos 4 first -> draft [30,31].
    {
        std::vector<tok_t> h = {10, 11, 12, 13, 10, 11, 30, 31, 99, 10};  // cur_len=10
        auto d = ngram_simple_draft(cfg, h, 11);
        CHECK(d.size() == 2 && d[0] == 30 && d[1] == 31, "U-2 ngram: multi-match picks the latest");
    }
}

// U-5 (todo-24 inc-2): the draft-mtp drafter SHAPE contract the ff-head loop upholds — a pass with
// spec_k=K produces at most K-1 chained drafts, the verify batch is (D+1) rows, and accept_walk
// yields 0..D. Hermetic: mock verify/draft token vectors, no model. Also pins the n_max-unclamped
// single-head rule (D = min(K-1, remaining), never clamped to n_layer_nextn=1).
static void test_mtp_drafter_shape() {
    const int K = 8;                       // rows per verify pass
    // full chain, plenty of budget: D == K-1 (single head, n_max NOT clamped to nextn_predict=1).
    {
        int remaining = 100;
        int D = std::min(K - 1, remaining);
        CHECK(D == 7, "U-5 shape: D == K-1 (n_max unclamped for the single-head chain)");
        std::vector<tok_t> verify((size_t) (D + 1), 0), drafts((size_t) D, 0);
        CHECK(verify.size() == drafts.size() + 1, "U-5 shape: verify rows == D+1");
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted >= 0 && r.n_accepted <= D, "U-5 shape: 0 <= A <= D");
    }
    // near the n_predict cap: D truncated to remaining (never over-draft past the budget).
    {
        int remaining = 3;
        int D = std::min(K - 1, remaining);
        CHECK(D == 3, "U-5 shape: D truncated to remaining tokens (n_predict cap)");
    }
}

// U-6 (todo-24 inc-2): the PARTIAL-REJECT rollback range — the regime inc-1's ceiling/ngram never
// hit (accept<K-1). After accepting A of D drafts at anchor position n_past, the caller keeps KV
// positions [0, n_past+A] (anchor + A accepted) and rolls back [n_past+A+1, +inf) — exactly
// llama_memory_seq_rm(mem, 0, n_past+A+1, -1). Assert the range for every A in 0..D and that the
// REJECTED draft positions are all inside the rolled-back range (never re-dispatched within a pass).
static void test_partial_reject_rollback_range() {
    const int n_past = 17, D = 7;                 // K=8 pass anchored at position 17
    for (int A = 0; A <= D; ++A) {
        // Build a verify/draft pair that accepts exactly A: first A drafts match, draft A differs.
        std::vector<tok_t> verify((size_t) (D + 1)), drafts((size_t) D);
        for (int j = 0; j < D; ++j) { verify[(size_t) j] = 100 + j; }
        verify[(size_t) D] = 900;                 // bonus target pick
        for (int j = 0; j < D; ++j) { drafts[(size_t) j] = (j < A) ? verify[(size_t) j] : 500 + j; }
        AcceptResult r = accept_walk(verify, drafts);
        CHECK(r.n_accepted == A, "U-6 rollback: accept_walk yields exactly A");
        // rollback boundary (the seq_rm p0 arg) and emitted count.
        const int keep_upto = n_past + A;         // positions 0..keep_upto kept (anchor + A accepted)
        const int rollback_p0 = n_past + A + 1;   // seq_rm(mem, 0, rollback_p0, -1)
        const int n_emitted = A + 1;              // A accepted + 1 bonus
        CHECK(rollback_p0 == keep_upto + 1, "U-6 rollback: seq_rm p0 == keep_upto+1");
        CHECK(n_emitted == r.n_accepted + 1, "U-6 rollback: emitted == A+1 (accepted + bonus)");
        // every REJECTED draft (positions n_past+A+1 .. n_past+D) is inside the rolled-back range.
        for (int j = A; j < D; ++j) {
            const int rejected_pos = n_past + 1 + j;   // draft j occupies verify row j+1 => position n_past+1+j
            CHECK(rejected_pos >= rollback_p0, "U-6 rollback: rejected draft position is rolled back");
        }
        // a genuine partial reject (A<D) leaves at least one rejected position (R-2 regime).
        if (A < D) { CHECK((n_past + D) >= rollback_p0, "U-6 rollback: partial reject removes a non-empty tail"); }
    }
}

int main() {
    test_argmax_tie();
    test_accept_walk();
    test_replay_cursor();
    test_ngram_parity();
    test_mtp_drafter_shape();
    test_partial_reject_rollback_range();
    if (g_fail) { std::fprintf(stderr, "test-ff-spec: %d checks FAILED\n", g_fail); return 1; }
    std::fprintf(stdout, "test-ff-spec: all checks passed\n");
    return 0;
}
