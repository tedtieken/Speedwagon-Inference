// SPDX-License-Identifier: MIT
// Dual-read metadata namespace helpers (SI-056).
//
// The GGUF metadata namespace was renamed frankenfence.* -> speedwagon.* (human
// ruling 2026-07-25). WRITERS emit ONLY the new namespace; READERS accept BOTH,
// preferring speedwagon. and falling back to legacy frankenfence.*. A single
// artifact must use exactly ONE namespace — a file carrying both is fatal
// (one-namespace-per-artifact). RESTAMP NOTHING: every existing artifact set keeps
// its legacy keys and must keep loading through this dual reader.
//
// TODO(v0.2): retire the legacy (frankenfence.*) namespace reader once every in-use
// artifact set has been re-cut on speedwagon.* keys (SI-056; D-337 (metadata namespace dual-read window)).
#pragma once

#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <string>

namespace ff {

inline const char * NS_META_NEW = "speedwagon.";
inline const char * NS_META_OLD = "frankenfence.";

// Detect a GGUF's single metadata-namespace prefix. Prefers speedwagon.*, falls
// back to legacy frankenfence.*, and returns speedwagon. when neither is present
// (a stock file — namespaced lookups then simply miss). Sets `mixed` when BOTH
// namespaces appear (the fail-loud one-namespace-per-artifact condition).
inline std::string ff_meta_ns(const gguf_context * g, bool & mixed) {
    const int64_t n = gguf_get_n_kv(g);
    const size_t nlen = std::strlen(NS_META_NEW);
    const size_t olen = std::strlen(NS_META_OLD);
    bool has_new = false, has_old = false;
    for (int64_t i = 0; i < n; ++i) {
        const char * k = gguf_get_key(g, i);
        if (!k) { continue; }
        if (std::strncmp(k, NS_META_NEW, nlen) == 0)      { has_new = true; }
        else if (std::strncmp(k, NS_META_OLD, olen) == 0) { has_old = true; }
    }
    mixed = has_new && has_old;
    return (has_old && !has_new) ? std::string(NS_META_OLD) : std::string(NS_META_NEW);
}

} // namespace ff
