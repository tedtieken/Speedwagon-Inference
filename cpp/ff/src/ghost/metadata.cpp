// SPDX-License-Identifier: MIT
// Speedwagon v0 — ghost metadata parse + validation (todo-7 / T5).
//
// Implements the ghost §3 normative validation ORDER (2a-2g, 3a) plus the
// early, deterministically-reachable §5 checks (name-resolves-to-tensor §5.4,
// offset alignment §5.8, bidirectional layer cross-check §5.9). Every fatal
// carries a greppable branch-id token (hld D5) so tests assert the branch, not
// a literal message (lesson-1/lesson-13). See ffseam _sahltt/IMPLEMENTATION_DECISIONS.md
// D-040 (branch-id error convention).
#include "ff/ghost.h"
#include "ff/metadata_ns.h"   // shared dual-read detector (ff::ff_meta_ns) — SI-056

#include "gguf.h"
#include "ggml.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ff {

namespace {

// ff_fatal(branch, msg) -> throws "ff: [<branch>] <msg>". The token is
// the stable contract; the human text follows ghost §6 information content.
[[noreturn]] void ff_fatal(const char * branch, const std::string & msg) {
    throw std::runtime_error(std::string("ff: [") + branch + "] " + msg);
}

// Minimal, standards-correct UTF-8 validator (ghost §2.10 / §6 bad-utf8 row).
bool is_valid_utf8(const char * s) {
    const auto * p = reinterpret_cast<const unsigned char *>(s);
    while (*p) {
        unsigned char c = *p;
        int n;
        if (c < 0x80)               { n = 0; }
        else if ((c >> 5) == 0x6)   { n = 1; }
        else if ((c >> 4) == 0xE)   { n = 2; }
        else if ((c >> 3) == 0x1E)  { n = 3; }
        else                        { return false; }
        for (int i = 0; i < n; ++i) {
            if ((p[1 + i] & 0xC0) != 0x80) { return false; }
        }
        p += n + 1;
    }
    return true;
}

std::string extension_of(const std::string & fname) {
    // Longest-suffix match so ".gguf_ff" is distinguished from ".gguf".
    if (fname.size() >= 8 && fname.compare(fname.size() - 8, 8, ".gguf_ff") == 0) {
        return ".gguf_ff";
    }
    if (fname.size() >= 5 && fname.compare(fname.size() - 5, 5, ".gguf") == 0) {
        return ".gguf";
    }
    return ""; // unknown / file* entry (spec OQ3): treated as the ".gguf" rows below
}

int64_t find_key(const gguf_context * m, const char * key) {
    return gguf_find_key(m, key);
}

// Read a u32 scalar; kv_present tells the caller absent vs wrong-type.
bool read_u32(const gguf_context * m, const char * key, uint32_t & out, bool & present) {
    int64_t kid = find_key(m, key);
    present = (kid >= 0);
    if (!present) { return false; }
    if (gguf_get_kv_type(m, kid) != GGUF_TYPE_UINT32) { return false; }
    out = gguf_get_val_u32(m, kid);
    return true;
}

bool read_string(const gguf_context * m, const char * key, std::string & out, bool & present) {
    const int64_t kid = find_key(m, key);
    present = (kid >= 0);
    if (!present || gguf_get_kv_type(m, kid) != GGUF_TYPE_STRING) { return false; }
    out = gguf_get_val_str(m, kid);
    return true;
}

bool valid_role_id(const std::string & value) {
    if (value.size() != 71 || value.compare(0, 7, "sha256:") != 0) { return false; }
    for (size_t i = 7; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        if (!std::isdigit(c) && !(c >= 'a' && c <= 'f')) { return false; }
    }
    return true;
}

// Read an array<u32> into out. Returns false on wrong type (present-but-not-u32-array).
bool read_u32_array(const gguf_context * m, const char * key,
                    std::vector<uint32_t> & out, bool & present) {
    int64_t kid = find_key(m, key);
    present = (kid >= 0);
    if (!present) { return true; } // absent == empty (D-032 (absent-when-empty list metadata keys))
    if (gguf_get_kv_type(m, kid) != GGUF_TYPE_ARRAY) { return false; }
    if (gguf_get_arr_type(m, kid) != GGUF_TYPE_UINT32) { return false; }
    const size_t n = gguf_get_arr_n(m, kid);
    const auto * data = static_cast<const uint32_t *>(gguf_get_arr_data(m, kid));
    out.assign(data, data + n);
    return true;
}

// ff-split ghost-name layer convention == stock weight_name_comparer:
// sscanf(name, "blk.%d.", &il). Returns -1 if no layer index parses.
int layer_of(const std::string & name) {
    int il = -1;
    sscanf(name.c_str(), "blk.%d.", &il);
    return il;
}

// Metadata namespace — dual-read window (SI-056). WRITERS emit ONLY the new
// namespace; this loader accepts BOTH, preferring speedwagon.* and falling back to
// legacy frankenfence.*. A single artifact must use exactly one namespace (mixing is
// fatal — one-namespace-per-artifact). The K_* constants are the canonical
// (new-namespace) key spellings; the file's ACTUAL keys are resolved through
// remap() with the prefix detected from the file's own KV section.
// TODO(v0.2): retire the legacy (frankenfence.*) namespace reader once every in-use
// artifact set has been re-cut on speedwagon.* keys (SI-056; D-337 (metadata namespace dual-read window)).
// SI-056 minor (rename-ff gap-fix): the DETECTION is the shared ff::ff_meta_ns; the
// namespace literals are single-sourced from metadata_ns.h so this TU cannot drift from it.
const char * NS_NEW = ff::NS_META_NEW;
const char * NS_OLD = ff::NS_META_OLD;

const char * K_FILE_KIND      = "speedwagon.file_kind";
const char * K_SCHEMA_VERSION = "speedwagon.schema_version";
const char * K_CONTRACT       = "speedwagon.artifact_contract";
const char * K_DENSE_HEAD_ID  = "speedwagon.dense_head_id";
const char * K_EXPERT_BANK_ID = "speedwagon.expert_bank_id";
const char * K_GHOST_NAMES    = "speedwagon.ghost_tensor_names";
const char * K_GHOST_LAYERS   = "speedwagon.ghost_tensor_layers";
const char * K_N_LAYERS       = "speedwagon.n_layers";
const char * K_MTP_LAYERS     = "speedwagon.mtp_layers";
const char * K_DECLINED       = "speedwagon.declined_layers";
const char * K_DENSE          = "speedwagon.dense_layers";

// Resolve a canonical (speedwagon.) key to the file's detected namespace. Uses the
// literal prefix lengths (no magic numbers): a legacy file gets frankenfence.*.
std::string remap(const char * canonical, const std::string & pfx) {
    std::string k = canonical;
    const size_t nlen = std::strlen(NS_NEW);
    if (pfx != NS_NEW && k.compare(0, nlen, NS_NEW) == 0) {
        return pfx + k.substr(nlen);
    }
    return k;
}

// Detection lives in the shared helper ff::ff_meta_ns (metadata_ns.h) — SI-056 minor
// (rename-ff gap-fix): the previously-duplicated local detect_namespace was byte-for-byte
// equivalent and is now deleted; call sites use ff::ff_meta_ns directly.

bool has_any_ff_key(const gguf_context * m) {
    const int64_t nkv = gguf_get_n_kv(m);
    const size_t nlen = std::strlen(NS_NEW);
    const size_t olen = std::strlen(NS_OLD);
    for (int64_t i = 0; i < nkv; ++i) {
        const char * k = gguf_get_key(m, i);
        if (k && (strncmp(k, NS_NEW, nlen) == 0 || strncmp(k, NS_OLD, olen) == 0)) { return true; }
    }
    return false;
}

} // namespace

GhostState parse_and_validate(const gguf_context * meta,
                              const std::string & fname,
                              const std::string & arch) {
    GhostState st;
    st.meta.arch        = arch;
    st.meta.source_path = fname;

    const std::string ext  = extension_of(fname);
    const bool is_gguf_ff  = (ext == ".gguf_ff");
    const std::string path = fname.empty() ? "(file*)" : fname;

    // Dual-read namespace (SI-056): resolve this file's ONE metadata namespace, then
    // look up every canonical (speedwagon.) key through it via the FK/RU32/RSTR/RARR
    // lambdas. A file carrying BOTH namespaces is fatal (one-namespace-per-artifact).
    bool ns_mixed = false;
    const std::string pfx = ff::ff_meta_ns(meta, ns_mixed);
    if (ns_mixed) {
        ff_fatal("namespace_mixed",
                 path + " carries BOTH 'speedwagon.*' and 'frankenfence.*' metadata "
                 "namespaces; a canonical artifact must use exactly one namespace "
                 "(one-namespace-per-artifact).");
    }
    auto FK   = [&](const char * k) { return find_key(meta, remap(k, pfx).c_str()); };
    auto RU32 = [&](const char * k, uint32_t & o, bool & p) {
        return read_u32(meta, remap(k, pfx).c_str(), o, p); };
    auto RSTR = [&](const char * k, std::string & o, bool & p) {
        return read_string(meta, remap(k, pfx).c_str(), o, p); };
    auto RARR = [&](const char * k, std::vector<uint32_t> & o, bool & p) {
        return read_u32_array(meta, remap(k, pfx).c_str(), o, p); };

    // --- 2a: resolve file kind by (extension, file_kind) -------------------
    const int64_t kid_kind = FK(K_FILE_KIND);
    const bool kind_present = (kid_kind >= 0);

    if (!kind_present) {
        if (is_gguf_ff) {
            ff_fatal("file_kind_missing",
                     path + " has extension .gguf_ff but is missing required metadata key '" +
                     (pfx + "file_kind") + "'; the file may be malformed or produced by an "
                     "incompatible ff-split.");
        }
        // --- FIFTH DISPOSITION (todo-2-5, SI-1): a stock `.gguf` with absent
        // file_kind BUT an armed live-ghost override bound to this exact path
        // returns the SYNTHESIZED ghost state (ff_path=true) instead of the stock
        // fall-through. One-shot, path-bound, consumed here (single-consumer). The
        // (meta, fname, arch) signature is unchanged and the fork call sites at
        // llama-model-loader.cpp:566/:710 consume it verbatim — the Gate-0
        // zero-fork-edit channel. An empty fname (file* path) never matches an
        // armed override (live-load always binds a real source path). §C2:
        // synthesized HEAD_GHOST carries force_non_mmap; the enforcing caller
        // (ff_head) loads with use_mmap=false.
        {
            GhostState live;
            if (take_live_ghost_override(fname, live)) {
                return live;
            }
        }
        // .gguf (or file*) + absent file_kind -> stock load path (§3.1).
        st.meta.ff_path = false;
        st.meta.stray_keys_ignored = has_any_ff_key(meta);
        if (st.meta.stray_keys_ignored) {
            st.meta.notices.push_back(
                "ff: [stray_ff_keys_ignored] " + path + " contains " + pfx + "* "
                "metadata keys but file_kind is absent; loading through the stock path and "
                "ignoring the Speedwagon keys.");
        }
        return st;
    }

    // file_kind present -> Speedwagon load path is intended; type-check first.
    if (gguf_get_kv_type(meta, kid_kind) != GGUF_TYPE_STRING) {
        ff_fatal("file_kind_wrong_type",
                 (pfx + "file_kind") + " in " + path + " is not a GGUF string.");
    }
    const std::string file_kind = gguf_get_val_str(meta, kid_kind);

    if (file_kind == "expert_shard") {
        ff_fatal("file_kind_expert_shard",
                 path + " is an expert shard file (file_kind=expert_shard); ff_llama.cpp "
                 "loads head files only. Shards belong to ff-worker.");
    }
    if (file_kind != "head_ghost" && file_kind != "head_prefill_local") {
        ff_fatal("file_kind_unknown",
                 path + " has file_kind='" + file_kind + "' which is not recognized "
                 "by this ff_llama.cpp build. Recognized values: head_ghost, head_prefill_local.");
    }

    // Speedwagon load path active.
    st.meta.ff_path   = true;
    st.meta.file_kind = file_kind;
    const bool is_head_ghost = (file_kind == "head_ghost");

    if (!is_gguf_ff) {
        // Stock extension carrying a valid Speedwagon kind: warn, proceed (§3.1).
        st.meta.warnings.push_back(
            "ff: [stock_extension_ff_kind] " + path + " has a stock extension but "
            "valid " + pfx + "file_kind='" + file_kind + "'; loading through the Speedwagon "
            "path. Consider renaming to .gguf_ff for clarity.");
    }

    // --- 2b: schema_version (u32, in {1,2}) BEFORE any other FF key ---------
    // ff-split v0v9: the schema bumped 1->2 (unconditional). Readers accept EXACTLY
    // {1, 2} and reject every other value including 0 (not merely >2); v1 head files
    // remain loadable indefinitely. The head-side FFN-layout axes (fused/ungated,
    // sidecars) are shard-side concerns; the head loader's ghost interception is
    // layout-agnostic (it intercepts routed-expert tensor NAMES either way), so v2
    // is accepted here without a per-layout branch.
    {
        uint32_t sv = 0; bool present = false;
        const bool ok = RU32(K_SCHEMA_VERSION, sv, present);
        if (!present || !ok) {
            ff_fatal("schema_version_wrong_type",
                     (pfx + "schema_version") + " in " + path + " is missing or not a GGUF u32.");
        }
        if (sv != 1 && sv != 2) {
            ff_fatal("schema_version_unsupported",
                     pfx + "schema_version=" + std::to_string(sv) + " in " + path +
                     " is not supported by this ff_llama.cpp build (accepted: {1, 2}).");
        }
        st.meta.schema_version = sv;
    }

    // Canonical semantics are explicit and all-or-nothing.  Legacy schema-1/2 heads
    // have none of these three keys; any partial mixture is malformed rather than a
    // reason to silently select the legacy branch.
    {
        std::string contract, dense_id, bank_id;
        bool contract_present = false, dense_present = false, bank_present = false;
        const bool contract_ok = RSTR(K_CONTRACT, contract, contract_present);
        const bool dense_ok = RSTR(K_DENSE_HEAD_ID, dense_id, dense_present);
        const bool bank_ok = RSTR(K_EXPERT_BANK_ID, bank_id, bank_present);
        if (contract_present) {
            if (!contract_ok) {
                ff_fatal("canonical_contract_wrong_type",
                         (pfx + "artifact_contract") + " in " + path + " must be a string.");
            }
            if (contract != "ff-canonical-cut-v1") {
                ff_fatal("canonical_contract_unknown",
                         "unknown " + pfx + "artifact_contract='" + contract + "' in " + path + ".");
            }
            if (!is_head_ghost) {
                ff_fatal("canonical_role_mismatch",
                         "canonical artifact contract in " + path + " requires file_kind=head_ghost.");
            }
            if (st.meta.schema_version != 2) {
                ff_fatal("canonical_schema_mismatch",
                         "canonical artifact contract in " + path + " requires schema_version=2.");
            }
            if (!dense_present || !dense_ok || !valid_role_id(dense_id)) {
                ff_fatal("canonical_dense_head_id",
                         "canonical head " + path + " has a missing, wrong-type, or malformed dense_head_id.");
            }
            if (!bank_present || !bank_ok || !valid_role_id(bank_id)) {
                ff_fatal("canonical_expert_bank_id",
                         "canonical head " + path + " has a missing, wrong-type, or malformed expert_bank_id.");
            }
            st.meta.artifact_contract = contract;
            st.meta.dense_head_id = dense_id;
            st.meta.expert_bank_id = bank_id;
        } else if (dense_present || bank_present) {
            ff_fatal("canonical_legacy_mixed",
                     "canonical role IDs are present without artifact_contract in " + path + ".");
        }
    }

    // --- 2c: metadata types (names/layers/other) ---------------------------
    // ghost_tensor_names: array<string>, UTF-8, no duplicates.
    std::vector<std::string> names;
    {
        int64_t kid = FK(K_GHOST_NAMES);
        if (kid >= 0) {
            if (gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(meta, kid) != GGUF_TYPE_STRING) {
                ff_fatal("ghost_names_wrong_type",
                         (pfx + "ghost_tensor_names") + " in " + path +
                         " has the wrong GGUF type; expected array<string>.");
            }
            const size_t n = gguf_get_arr_n(meta, kid);
            for (size_t i = 0; i < n; ++i) {
                const char * s = gguf_get_arr_str(meta, kid, i);
                if (!is_valid_utf8(s)) {
                    ff_fatal("ghost_names_bad_utf8",
                             (pfx + "ghost_tensor_names") + " in " + path +
                             " has a non-UTF-8 element at index " + std::to_string(i) + ".");
                }
                std::string name = s;
                if (st.ghost_names.count(name)) {
                    ff_fatal("ghost_names_duplicate",
                             "duplicate ghost tensor name '" + name +
                             "' in " + pfx + "ghost_tensor_names in " + path +
                             "; each ghost name must appear exactly once.");
                }
                st.ghost_names.insert(name);
                names.push_back(std::move(name));
            }
        }
    }

    // ghost_tensor_layers: array<u32>, range [0, n_layers) ∪ mtp_layers.
    {
        bool layers_present = false;
        if (!RARR(K_GHOST_LAYERS, st.meta.ghost_tensor_layers, layers_present)) {
            ff_fatal("ghost_layers_wrong_type",
                     (pfx + "ghost_tensor_layers") + " in " + path +
                     " has the wrong GGUF type; expected array<u32>.");
        }
        // mtp_layers (absent/empty for every v0 file) — part of the namespace.
        bool mtp_present = false;
        if (!RARR(K_MTP_LAYERS, st.meta.mtp_layers, mtp_present)) {
            ff_fatal("ghost_layers_wrong_type",
                     (pfx + "mtp_layers") + " in " + path + " has the wrong GGUF type; "
                     "expected array<u32>.");
        }
        if (!st.meta.ghost_tensor_layers.empty()) {
            // Range check consults ONLY the file's own metadata (ghost §3 2c).
            bool nl_present = false;
            if (!RU32(K_N_LAYERS, st.meta.n_layers, nl_present) || !nl_present) {
                ff_fatal("n_layers_missing",
                         (pfx + "ghost_tensor_layers") + " in " + path + " is non-empty but " +
                         pfx + "n_layers is absent or not a GGUF u32; the namespace range "
                         "check cannot be performed.");
            }
            st.meta.has_n_layers = true;
            for (uint32_t v : st.meta.ghost_tensor_layers) {
                bool in_range = (v < st.meta.n_layers);
                if (!in_range) {
                    for (uint32_t mv : st.meta.mtp_layers) { if (mv == v) { in_range = true; break; } }
                }
                if (!in_range) {
                    ff_fatal("ghost_layers_out_of_range",
                             (pfx + "ghost_tensor_layers") + " in " + path + " contains index " +
                             std::to_string(v) + ", outside [0, n_layers=" +
                             std::to_string(st.meta.n_layers) + ") and not declared in " +
                             pfx + "mtp_layers.");
                }
            }
        }
    }

    // Other FF keys for T6 (declined/dense) — validated as array<u32> if present.
    { bool p = false; if (!RARR(K_DECLINED, st.meta.declined_layers, p)) {
          ff_fatal("ghost_layers_wrong_type", (pfx + "declined_layers") + " in " + path +
                   " has the wrong GGUF type; expected array<u32>."); } }
    { bool p = false; if (!RARR(K_DENSE, st.meta.dense_layers, p)) {
          ff_fatal("ghost_layers_wrong_type", (pfx + "dense_layers") + " in " + path +
                   " has the wrong GGUF type; expected array<u32>."); } }

    // --- 2d: ghost_tensor_names presence by kind ---------------------------
    if (is_head_ghost) {
        if (st.ghost_names.empty()) {
            ff_fatal("ghost_names_required",
                     path + " declares file_kind=head_ghost but " + pfx + "ghost_tensor_names "
                     "is absent or empty; the file is internally inconsistent.");
        }
    } else { // head_prefill_local
        if (!st.ghost_names.empty()) {
            ff_fatal("ghost_names_forbidden",
                     path + " declares file_kind=head_prefill_local but has " +
                     std::to_string(st.ghost_names.size()) + " ghost tensor(s); prefill_local "
                     "heads must carry full weights for everything.");
        }
    }

    // --- 2e: classifier over every ghost name ------------------------------
    for (const auto & name : names) {
        if (!is_routed_expert_tensor_name(arch, name)) {
            ff_fatal("ghost_name_not_routed_expert",
                     "ghost tensor name '" + name + "' in " + path + " does not match a "
                     "routed-expert tensor pattern for architecture '" + arch + "'. Ghosting "
                     "attention, embedding, shared-expert, or router tensors is not supported.");
        }
    }

    // --- 2f: ghost_tensor_layers presence by kind --------------------------
    if (is_head_ghost) {
        if (st.meta.ghost_tensor_layers.empty()) {
            ff_fatal("ghost_layers_required",
                     path + " declares file_kind=head_ghost but " + pfx + "ghost_tensor_layers "
                     "is absent or empty; the file is internally inconsistent.");
        }
    } else {
        if (!st.meta.ghost_tensor_layers.empty()) {
            ff_fatal("ghost_layers_forbidden",
                     path + " declares file_kind=head_prefill_local but " +
                     pfx + "ghost_tensor_layers is non-empty.");
        }
    }

    // --- effective alignment (general.alignment or 32) ---------------------
    {
        uint32_t align = 0; bool present = false;
        if (read_u32(meta, "general.alignment", align, present) && present && align != 0) {
            st.meta.alignment = align;
        } else {
            st.meta.alignment = 32;
        }
    }

    // --- 3a + early §5.4: for each ghost name, resolve the tensor-info entry,
    //     then alignment-check its offset (NO range check). ------------------
    const size_t data_off = gguf_get_data_offset(meta);
    for (const auto & name : names) {
        const int64_t tid = gguf_find_tensor(meta, name.c_str());
        if (tid < 0) {
            ff_fatal("ghost_name_not_in_tensor_info",
                     "ghost tensor name '" + name + "' from " + pfx + "ghost_tensor_names "
                     "does not match any tensor in " + path + "'s tensor-info table; the file is "
                     "corrupt or was produced by an incompatible ff-split.");
        }
        const size_t offs = data_off + gguf_get_tensor_offset(meta, tid);
        // SHADOWED (§5.8): under Option-B virtual/contiguous ghost offsets this check
        // is dead for any loadable file (a contiguous file can't present a misaligned
        // ghost offset here). Kept as defense-in-depth pending the human-5 spec patch,
        // which is the trigger to decide drop-vs-respecify (todo-7 review-3 §5.8
        // disposition; todo-8 rider (d) correction — no such at-site note existed
        // before, so the iteration-1 "verified intact" claim was inaccurate).
        if (st.meta.alignment != 0 && (offs % st.meta.alignment) != 0) {
            ff_fatal("ghost_offset_misaligned",
                     "ghost tensor '" + name + "' in " + path + " has offset " +
                     std::to_string(offs) + " not aligned to effective alignment " +
                     std::to_string(st.meta.alignment) + " bytes; file integrity violation.");
        }
    }

    // --- §5.9: bidirectional ghost-layer cross-check -----------------------
    // Forward: every declared ghost layer has ≥1 ghost name mapping to it.
    for (uint32_t L : st.meta.ghost_tensor_layers) {
        bool found = false;
        for (const auto & name : names) {
            if (layer_of(name) == (int) L) { found = true; break; }
        }
        if (!found) {
            ff_fatal("ghost_layer_bidirectional",
                     (pfx + "ghost_tensor_layers") + " in " + path + " declares layer " +
                     std::to_string(L) + " but no ghost tensor name maps to it; metadata "
                     "disagrees with itself.");
        }
    }
    // Backward: every ghost name whose layer parses appears in ghost_tensor_layers.
    for (const auto & name : names) {
        const int il = layer_of(name);
        if (il < 0) { continue; }
        bool declared = false;
        for (uint32_t L : st.meta.ghost_tensor_layers) { if ((int) L == il) { declared = true; break; } }
        if (!declared) {
            ff_fatal("ghost_layer_bidirectional",
                     "ghost tensor name '" + name + "' in " + path + " refers to layer " +
                     std::to_string(il) + " but that layer is not in " +
                     pfx + "ghost_tensor_layers.");
        }
    }

    return st;
}

} // namespace ff
