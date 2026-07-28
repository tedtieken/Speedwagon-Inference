// SPDX-License-Identifier: MIT
// Speedwagon v0 — head-side speculative-decode pure logic (todo-24 inc-1, arch C-2).
//
// This header holds the numerics-free, llama-free core of the ff-head speculative loop so it
// can be unit-tested (cpp/ff/tests/test-ff-spec, ctest -L ff) in isolation from libllama:
//
//   * argmax_first_max  — the greedy argmax with first-max-wins tie behavior, BYTE-IDENTICAL
//     comparator to ff_head's oracle sampler (temperature 0 / top_k 1). Shared so the unit
//     test asserts the same tie rule the live loop uses (test-plan U-1).
//   * accept_walk       — greedy speculative accept: given the per-row verify argmaxes and the
//     draft tokens, return the longest accepted prefix length A and the bonus token. Pure over
//     token ids; the KV-rollback range is derived from A by the caller (test-plan U-1).
//   * ngram_simple_draft — a VERBATIM lift of common_ngram_simple_draft
//     (cpp/ff_llama.cpp/common/ngram-map.cpp:49-112 at the pin b9867): a self-contained pure
//     function over token vectors, no model/sampler/common-linkage (D-133 (ngram-simple lift)). LOG_DBG stripped;
//     logic byte-faithful. Parity vs the in-tree function is asserted by test-ff-spec U-2.
//
// Tokens are int32_t here (== llama_token) to keep the header llama-free.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ff {
namespace spec {

using tok_t = int32_t;

// Greedy argmax, first-max-wins on ties (strict >, scanning ascending from index 0 — the lowest
// index among tied maxima wins). Identical to ff_head's oracle argmax lambda.
inline tok_t argmax_first_max(const float * logits, int n_vocab) {
    tok_t am = 0;
    float best = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best) { best = logits[i]; am = i; }
    }
    return am;
}

// Result of one accept walk.
struct AcceptResult {
    int   n_accepted = 0;  // number of drafts accepted (0..drafts.size())
    tok_t bonus      = 0;  // the bonus/target token = verify[n_accepted]
};

// Greedy speculative accept walk.
//
//   verify[j]  = argmax of verify-batch row j, j = 0..D   (D = drafts.size())
//                verify[0] is the target's true next token after the anchor `last`;
//                verify[j] (j>=1) is the true token following draft j, valid only if draft j
//                was itself accepted.
//   drafts[i]  = the i-th draft token (1-indexed conceptually: drafts[0] guesses verify[0]).
//
// Accept the longest prefix where each draft equals the target's pick at the prior row; the
// bonus is the target's own pick at the first unaccepted row (== verify[n_accepted]). By greedy
// target-invariance the emitted stream [verify[0], verify[1], ..., verify[n_accepted]] equals
// what non-speculative greedy decode would have produced.
//
// Precondition: verify.size() == drafts.size() + 1 (one target pick per row, D+1 rows).
inline AcceptResult accept_walk(const std::vector<tok_t> & verify,
                                const std::vector<tok_t> & drafts) {
    AcceptResult r;
    const int D = (int) drafts.size();
    int A = 0;
    for (int j = 0; j < D; ++j) {
        // draft j (0-indexed) is accepted iff it equals the target pick at row j (verify[j]).
        if (drafts[(size_t) j] == verify[(size_t) j]) { A = j + 1; }
        else { break; }
    }
    r.n_accepted = A;
    r.bonus      = verify[(size_t) A];   // A <= D, verify has D+1 entries — always in range
    return r;
}

// Replay (forced-draft) cursor: drafts guess src[e..], where e = tokens emitted so far and the
// anchor `last` == src[e-1]. Truncates at the source end and at max_draft (the n_predict cap).
// A replay leg with a correct target produces drafts == the target's own picks ⇒ accept ≡ 1.
inline std::vector<tok_t> replay_drafts(const std::vector<tok_t> & src, int e, int max_draft) {
    std::vector<tok_t> drafts;
    for (int j = 0; j < max_draft && e + j < (int) src.size(); ++j) { drafts.push_back(src[(size_t) (e + j)]); }
    return drafts;
}

// -----------------------------------------------------------------------------------------------
// VERBATIM lift of common_ngram_simple_draft (cpp/ff_llama.cpp/common/ngram-map.cpp:49-112, pin
// b9867). Self-contained pure function; LOG_DBG removed; every other line logic-faithful (D-133 (ngram-simple lift)).
// -----------------------------------------------------------------------------------------------
struct NgramSimpleConfig {
    std::size_t size_ngram;   // size of n-gram to lookup in token history (upstream size_n)
    std::size_t size_mgram;   // the m-gram following the found n-gram is used for draft (size_m)
};

inline std::vector<tok_t> ngram_simple_draft(
        const NgramSimpleConfig & config,
        const std::vector<tok_t> & tokens, tok_t sampled) {

    // Simple implementation of self-speculative decoding without a draft model.
    const std::size_t cur_len = tokens.size();

    const std::size_t n_draft_min = config.size_ngram; // size of n-gram to lookup in token history
    const std::size_t n_draft_max = config.size_mgram; // the m-gram following the found n-gram

    // vector for tokens we want to verify. return empty vector if there is no match.
    std::vector<tok_t> draft_tokens;

    // We need at least n_draft_min + n_draft_max + 1 tokens.
    if (cur_len <= static_cast<std::size_t>(n_draft_min + n_draft_max + 1)) {
        return draft_tokens;
    }

    // pattern search
    std::vector<tok_t> pattern;
    pattern.reserve(n_draft_min);
    for (std::size_t j = cur_len - n_draft_min + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled); // add the last token to the pattern

    std::size_t match_pos = 0; // we ignore position 0, position 0 == no match
                               // search backwards, but skip the current match (we are currently there)
    for (std::size_t j = cur_len - n_draft_min - 1; j > 0; --j) {
        bool match = true;
        for (std::size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft_tokens;
    }

    const std::size_t copy_max = std::min(
            n_draft_max,
            cur_len - (match_pos + n_draft_min)
            );
    if (copy_max < n_draft_min) {
        return draft_tokens;
    }

    draft_tokens.reserve(copy_max);
    for (std::size_t j = 0; j < copy_max; ++j) {
        draft_tokens.push_back(tokens[match_pos + n_draft_min + j]);
    }
    return draft_tokens;
}

} // namespace spec
} // namespace ff
