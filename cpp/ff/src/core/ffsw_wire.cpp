// SPDX-License-Identifier: MIT
// Speedwagon v0 — FFSW codec + validate_plan (§3.2 matrix). todo-11 / T10.
//
// Byte authority ff_seam_wire_v0_v1 §2/§3/§4 (transcribed verbatim; the Python codec
// python/ff/seam_wire.py holds the same tables). The validate_plan check ORDER is the hld
// D7 PINNED order — every negative test mutates ONE field from a canonical valid plan and
// must trip ITS row (lesson-13). First-failure; each token is greppable frankenfence:[..].

#include "ff/ffsw_wire.h"

#include <cstring>
#include <set>

namespace ff {

// ---------------------------------------------------------------------------
// Shared UTF-8 validator (rider hld D11 §3). Rejects overlong forms and truncated
// multibyte sequences; accepts the full well-formed set. Used by S11 + the Dispatcher.
// ---------------------------------------------------------------------------
bool utf8_valid(const char * s, size_t n) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(s);
    size_t i = 0;
    while (i < n) {
        uint8_t c = p[i];
        size_t extra;
        uint32_t cp;
        if (c < 0x80)                { extra = 0; cp = c; }
        else if ((c & 0xE0) == 0xC0) { extra = 1; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { extra = 2; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { extra = 3; cp = c & 0x07; }
        else                         { return false; }         // 0x80-0xBF lead / 0xF8+
        if (i + extra >= n) { return false; }                  // truncated tail
        for (size_t k = 1; k <= extra; ++k) {
            uint8_t cc = p[i + k];
            if ((cc & 0xC0) != 0x80) { return false; }         // bad continuation
            cp = (cp << 6) | (cc & 0x3F);
        }
        // reject overlong encodings + surrogates + > U+10FFFF
        if (extra == 1 && cp < 0x80)   { return false; }
        if (extra == 2 && cp < 0x800)  { return false; }
        if (extra == 3 && cp < 0x10000) { return false; }
        if (cp > 0x10FFFF)             { return false; }
        if (cp >= 0xD800 && cp <= 0xDFFF) { return false; }
        i += extra + 1;
    }
    return true;
}

namespace ffsw {

// --- little-endian read/write helpers ---------------------------------------
namespace {

void put_u16(std::vector<uint8_t> & b, uint16_t v) { b.push_back(v & 0xFF); b.push_back((v >> 8) & 0xFF); }
void put_u32(std::vector<uint8_t> & b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((v >> (8 * i)) & 0xFF); }
void put_u64(std::vector<uint8_t> & b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t)((v >> (8 * i)) & 0xFF)); }

uint16_t rd_u16(const uint8_t * p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t rd_u32(const uint8_t * p) { return (uint32_t)(p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24)); }
uint64_t rd_u64(const uint8_t * p) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i); return v; }

void put_header(std::vector<uint8_t> & b, uint8_t verb, uint8_t flags = 0) {
    b.insert(b.end(), MAGIC, MAGIC + 4);
    put_u16(b, VERSION);
    b.push_back(verb);
    b.push_back(flags);
}

void put_str(std::vector<uint8_t> & b, const std::string & s) {
    put_u16(b, (uint16_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}

} // namespace

// ---------------------------------------------------------------------------
// pack_plan_push
// ---------------------------------------------------------------------------
std::vector<std::vector<uint8_t>> pack_plan_push(const ParsedPlan & p) {
    std::vector<uint8_t> f0;
    put_header(f0, VERB_PLAN_PUSH);
    put_u64(f0, p.plan_epoch);
    put_u16(f0, (uint16_t) p.receivers.size());
    put_u16(f0, 0);                               // reserved0
    put_u32(f0, (uint32_t) p.modes.size());
    put_u32(f0, (uint32_t) p.assignments.size());
    put_u32(f0, p.n_layers);
    put_u16(f0, (uint16_t) p.mtp_block_idx.size());
    put_u16(f0, 0);                               // reserved1
    put_u32(f0, p.n_routed_experts);
    put_u32(f0, p.router_top_k);
    put_u32(f0, p.hidden_size);
    f0.push_back(p.activation_dtype);
    f0.push_back(0); f0.push_back(0); f0.push_back(0);   // reserved2[3]
    f0.insert(f0.end(), p.swarm_yaml_sha256.begin(), p.swarm_yaml_sha256.end());
    for (uint32_t m : p.mtp_block_idx) { put_u32(f0, m); }

    std::vector<uint8_t> f1;
    for (const auto & r : p.receivers) {
        put_u16(f1, r.id);
        put_str(f1, r.management);
        put_str(f1, r.reop);
        put_str(f1, r.preload);
    }

    std::vector<uint8_t> f2;
    for (const auto & m : p.modes) { put_u32(f2, m.first); }
    for (const auto & m : p.modes) { f2.push_back(m.second); }

    std::vector<uint8_t> f3;
    for (const auto & a : p.assignments) { put_u32(f3, a.layer); }
    for (const auto & a : p.assignments) { put_u32(f3, a.expert); }
    for (const auto & a : p.assignments) { put_u16(f3, a.receiver_id); }

    return { f0, f1, f2, f3 };
}

// ---------------------------------------------------------------------------
// unpack_plan_push — the structural parser (S1..S12). Sets *token/*reason on failure.
// ---------------------------------------------------------------------------
namespace {
bool fail(std::string * token, std::string * reason, const char * t, std::string r) {
    if (token) { *token = t; }
    if (reason) { *reason = std::move(r); }
    return false;
}
} // namespace

bool unpack_plan_push(const std::vector<Frame> & frames, ParsedPlan * out,
                      std::string * token, std::string * reason) {
    // S1 — frame count exactly 4.
    if (frames.size() != 4) {
        return fail(token, reason, "[ffsw_frame_count]",
                    "expected 4 frames, got " + std::to_string(frames.size()));
    }
    const Frame & f0 = frames[0];
    const Frame & f1 = frames[1];
    const Frame & f2 = frames[2];
    const Frame & f3 = frames[3];

    // S2 — frame 0 >= 8 B and magic == "FFSW" (a "REOP" magic MUST trip this row).
    if (f0.size < HEADER_SIZE || std::memcmp(f0.data, MAGIC, 4) != 0) {
        std::string got(reinterpret_cast<const char *>(f0.data),
                        f0.size >= 4 ? 4 : f0.size);
        return fail(token, reason, "[ffsw_bad_magic]", "frame-0 magic is not \"FFSW\" (got \"" + got + "\")");
    }
    // S3 — ffsw_version == 1.
    uint16_t ver = rd_u16(f0.data + 4);
    if (ver != VERSION) {
        return fail(token, reason, "[ffsw_bad_version]", "ffsw_version " + std::to_string(ver) + " != 1");
    }
    // S4 — verb == 1 (plan_push) on this channel.
    uint8_t verb = f0.data[6];
    if (verb != VERB_PLAN_PUSH) {
        return fail(token, reason, "[ffsw_bad_verb]", "verb " + std::to_string(verb) + " != plan_push(1)");
    }
    // S5 — flags == 0.
    uint8_t flags = f0.data[7];
    if (flags != 0) {
        return fail(token, reason, "[ffsw_bad_flags]", "flags " + std::to_string(flags) + " nonzero (strict channel)");
    }

    // Reading reserved (S6) and the field block requires the full fixed header. If f0 is
    // shorter than 84 we cannot read n_mtp — that is a length problem, routed to S7 (the
    // canonical S6 negative always has full length, so its row still fires — lesson-13).
    if (f0.size < PLAN_F0_FIXED) {
        return fail(token, reason, "[ffsw_f0_len]",
                    "frame-0 length " + std::to_string(f0.size) + " < 84 (fixed header)");
    }
    const uint8_t * d = f0.data;
    uint64_t plan_epoch  = rd_u64(d + 8);
    uint16_t n_receivers = rd_u16(d + 16);
    uint16_t reserved0   = rd_u16(d + 18);
    uint32_t n_mode      = rd_u32(d + 20);
    uint32_t n_ass       = rd_u32(d + 24);
    uint32_t n_layers    = rd_u32(d + 28);
    uint16_t n_mtp       = rd_u16(d + 32);
    uint16_t reserved1   = rd_u16(d + 34);
    uint32_t n_experts   = rd_u32(d + 36);
    uint32_t top_k       = rd_u32(d + 40);
    uint32_t hidden      = rd_u32(d + 44);
    uint8_t  adt         = d[48];
    // S6 — reserved0/reserved1/reserved2[3] all zero.
    if (reserved0 != 0 || reserved1 != 0 || d[49] != 0 || d[50] != 0 || d[51] != 0) {
        return fail(token, reason, "[ffsw_reserved_nonzero]", "a reserved field is nonzero");
    }
    // S7 — frame-0 length == 84 + 4 * n_mtp_layers.
    if (f0.size != PLAN_F0_FIXED + 4ull * n_mtp) {
        return fail(token, reason, "[ffsw_f0_len]",
                    "frame-0 length " + std::to_string(f0.size) + " != 84 + 4*" + std::to_string(n_mtp));
    }

    ParsedPlan pp;
    pp.plan_epoch = plan_epoch;
    pp.n_layers = n_layers;
    pp.n_routed_experts = n_experts;
    pp.router_top_k = top_k;
    pp.hidden_size = hidden;
    pp.activation_dtype = adt;
    std::memcpy(pp.swarm_yaml_sha256.data(), d + 52, 32);
    pp.mtp_block_idx.reserve(n_mtp);
    for (uint16_t i = 0; i < n_mtp; ++i) { pp.mtp_block_idx.push_back(rd_u32(d + PLAN_F0_FIXED + 4ull * i)); }

    // S8 — frame 1 parses as exactly n_receivers records, no trailing bytes, no truncation.
    {
        size_t off = 0;
        pp.receivers.reserve(n_receivers);
        for (uint16_t i = 0; i < n_receivers; ++i) {
            if (off + 2 > f1.size) { return fail(token, reason, "[ffsw_f1_len]", "frame 1 truncated (receiver_id)"); }
            ParsedPlan::Recv rec;
            rec.id = rd_u16(f1.data + off); off += 2;
            std::string * dst[3] = { &rec.management, &rec.reop, &rec.preload };
            for (int k = 0; k < 3; ++k) {
                if (off + 2 > f1.size) { return fail(token, reason, "[ffsw_f1_len]", "frame 1 truncated (str len)"); }
                uint16_t slen = rd_u16(f1.data + off); off += 2;
                if (off + slen > f1.size) { return fail(token, reason, "[ffsw_f1_len]", "frame 1 truncated (str body)"); }
                dst[k]->assign(reinterpret_cast<const char *>(f1.data + off), slen);
                off += slen;
            }
            pp.receivers.push_back(std::move(rec));
        }
        if (off != f1.size) {
            return fail(token, reason, "[ffsw_f1_len]",
                        "frame 1 has " + std::to_string(f1.size - off) + " trailing bytes");
        }
    }
    // S9 — frame-2 length == 5 * n_mode_entries.
    if (f2.size != 5ull * n_mode) {
        return fail(token, reason, "[ffsw_f2_len]",
                    "frame-2 length " + std::to_string(f2.size) + " != 5*" + std::to_string(n_mode));
    }
    pp.modes.reserve(n_mode);
    for (uint32_t i = 0; i < n_mode; ++i) {
        pp.modes.emplace_back(rd_u32(f2.data + 4ull * i), f2.data[4ull * n_mode + i]);
    }
    // S10 — frame-3 length == 10 * n_assignments.
    if (f3.size != 10ull * n_ass) {
        return fail(token, reason, "[ffsw_f3_len]",
                    "frame-3 length " + std::to_string(f3.size) + " != 10*" + std::to_string(n_ass));
    }
    pp.assignments.reserve(n_ass);
    for (uint32_t i = 0; i < n_ass; ++i) {
        ParsedPlan::Assign a;
        a.layer  = rd_u32(f3.data + 4ull * i);
        a.expert = rd_u32(f3.data + 4ull * n_ass + 4ull * i);
        a.receiver_id = rd_u16(f3.data + 8ull * n_ass + 2ull * i);
        pp.assignments.push_back(a);
    }
    // S11 — every endpoint string non-empty AND valid UTF-8 (shared ff::utf8_valid).
    for (const auto & r : pp.receivers) {
        const std::string * eps[3] = { &r.management, &r.reop, &r.preload };
        for (const std::string * ep : eps) {
            if (ep->empty()) {
                return fail(token, reason, "[ffsw_endpoint_invalid]",
                            "receiver " + std::to_string(r.id) + " has an empty endpoint");
            }
            if (!utf8_valid(ep->data(), ep->size())) {
                return fail(token, reason, "[ffsw_endpoint_invalid]",
                            "receiver " + std::to_string(r.id) + " endpoint is not valid UTF-8");
            }
        }
    }
    // S12 — mtp_block_idx[] ascending, disjoint from [0, n_layers).
    for (size_t i = 0; i < pp.mtp_block_idx.size(); ++i) {
        uint32_t m = pp.mtp_block_idx[i];
        if (i > 0 && m <= pp.mtp_block_idx[i - 1]) {
            return fail(token, reason, "[ffsw_mtp_list_invalid]", "mtp_block_idx not strictly ascending");
        }
        if (m < pp.n_layers) {
            return fail(token, reason, "[ffsw_mtp_list_invalid]",
                        "mtp block " + std::to_string(m) + " overlaps [0, n_layers=" + std::to_string(pp.n_layers) + ")");
        }
    }
    if (out) { *out = std::move(pp); }
    return true;
}

// ---------------------------------------------------------------------------
// validate_plan — structural (via unpack) then consistency C1a..C9.
// ---------------------------------------------------------------------------
ValidateResult validate_plan(const std::vector<Frame> & frames, const ModelFacts & facts,
                             ParsedPlan * out) {
    ValidateResult r;
    ParsedPlan pp;
    if (!unpack_plan_push(frames, &pp, &r.token, &r.reason)) {
        return r;   // ok stays false; frame 0 unparseable -> no epoch to echo
    }
    // §3.3: plan_ack echoes plan_epoch. Once frame 0 parsed, surface the pushed epoch even
    // on a consistency failure so the REP handler can echo it on the reject ack (was 0).
    if (out) { out->plan_epoch = pp.plan_epoch; }

    // The block namespace = [0, n_layers) ∪ mtp_block_idx[].
    std::set<uint32_t> namespace_set;
    for (uint32_t L = 0; L < pp.n_layers; ++L) { namespace_set.insert(L); }
    for (uint32_t m : pp.mtp_block_idx) { namespace_set.insert(m); }

    auto set_fail = [&](const char * tok, std::string detail) {
        r.token = tok; r.reason = std::move(detail); r.ok = false; return r;
    };

    // Build the mode map while checking C1b (dup) / C1c (stray) / C2 (dynamic).
    std::vector<uint8_t> mode_of;   // per block idx present -> mode (via map)
    std::set<uint32_t> seen_modes;
    for (const auto & m : pp.modes) {
        uint32_t bi = m.first;
        uint8_t mode = m.second;
        // C2 — dynamic present -> reject (checked as we encounter it; order is fine since
        // a dynamic mode is a distinct mutation from a dup/stray in the lesson-13 tests).
        if (mode == MODE_DYNAMIC) {
            return set_fail("[ffsw_mode_dynamic]", "block " + std::to_string(bi) + " has mode 3 (dynamic) — reserved in v0");
        }
        // C2b — any mode value outside the v0 enum {0,1,2,3} is an "unknown field value";
        // wire §2's strict channel makes that a fatal session error. The hld D7 matrix's C2
        // row was packet-narrow (mode 3 only), so this row closes the escape the reviewer's
        // mode-4 probe found. D7 amendment routed to the planner (see lab-notes). C2 (dynamic)
        // is pinned ahead of C2b: a 3 anywhere fires [ffsw_mode_dynamic] first.
        if (mode > MODE_DYNAMIC) {
            return set_fail("[ffsw_mode_unknown]",
                            "block " + std::to_string(bi) + " has unknown mode value " +
                            std::to_string((unsigned) mode) + " (v0 modes are 0..3)");
        }
        if (seen_modes.count(bi)) {
            return set_fail("[ffsw_mode_dup]", "block index " + std::to_string(bi) + " appears twice in the mode table");
        }
        if (!namespace_set.count(bi)) {
            return set_fail("[ffsw_mode_stray]", "mode-table block " + std::to_string(bi) + " is outside the block namespace");
        }
        seen_modes.insert(bi);
    }
    // C1a — mode table covers every index in the namespace (none missing).
    for (uint32_t bi : namespace_set) {
        if (!seen_modes.count(bi)) {
            return set_fail("[ffsw_mode_missing]", "block " + std::to_string(bi) + " has no mode-table entry");
        }
    }
    // Block -> mode lookup (small tables; a linear scan is fine).
    auto mode_lookup = [&](uint32_t bi) -> int {
        for (const auto & m : pp.modes) { if (m.first == bi) { return m.second; } }
        return -1;
    };

    // --- Consistency rows in the hld D7 PINNED order: C3a/b, C4, C5a, C5b, C6, C7-C9. ---

    // C3a / C3b — every intercept block owns every expert in [0, n_routed_experts), exactly once.
    {
        std::set<std::pair<uint32_t, uint32_t>> seen;   // (layer, expert)
        std::vector<uint32_t> intercept_layers;
        for (const auto & m : pp.modes) {
            if (m.second == MODE_INTERCEPT) { intercept_layers.push_back(m.first); }
        }
        for (const auto & a : pp.assignments) {
            if (a.expert >= pp.n_routed_experts) {
                // an out-of-range expert is a missing-coverage symptom; report as expert_missing
                return set_fail("[ffsw_expert_missing]",
                                "block " + std::to_string(a.layer) + " expert " + std::to_string(a.expert) +
                                " outside [0, " + std::to_string(pp.n_routed_experts) + ")");
            }
            if (!seen.insert({ a.layer, a.expert }).second) {
                return set_fail("[ffsw_expert_dup]",
                                "block " + std::to_string(a.layer) + " expert " + std::to_string(a.expert) + " assigned twice");
            }
        }
        for (uint32_t L : intercept_layers) {
            for (uint32_t e = 0; e < pp.n_routed_experts; ++e) {
                if (!seen.count({ L, e })) {
                    return set_fail("[ffsw_expert_missing]",
                                    "intercept block " + std::to_string(L) + " missing expert " + std::to_string(e));
                }
            }
        }
    }

    // C4 — no frame-3 entry for a non-intercept block.
    for (const auto & a : pp.assignments) {
        int md = mode_lookup(a.layer);
        if (md != MODE_INTERCEPT) {
            return set_fail("[ffsw_assign_noninter]",
                            "assignment on block " + std::to_string(a.layer) + " which is not intercept mode");
        }
    }

    // C5a — frame-1 receiver_ids unique and dense 0..n_receivers-1.
    {
        std::set<uint16_t> ids;
        for (const auto & rec : pp.receivers) {
            if (!ids.insert(rec.id).second) {
                return set_fail("[ffsw_recv_ids]", "duplicate receiver_id " + std::to_string(rec.id));
            }
        }
        for (uint16_t i = 0; i < pp.receivers.size(); ++i) {
            if (!ids.count(i)) {
                return set_fail("[ffsw_recv_ids]", "receiver_ids not dense 0.." + std::to_string(pp.receivers.size() - 1));
            }
        }
    }

    // C5b — every frame-3 receiver_id appears in frame 1.
    {
        std::set<uint16_t> known;
        for (const auto & rec : pp.receivers) { known.insert(rec.id); }
        for (const auto & a : pp.assignments) {
            if (!known.count(a.receiver_id)) {
                return set_fail("[ffsw_recv_unknown]",
                                "assignment references unknown receiver_id " + std::to_string(a.receiver_id));
            }
        }
    }

    // C6 — frame 3 sorted ascending by (layer_idx, expert_id).
    for (size_t i = 1; i < pp.assignments.size(); ++i) {
        const auto & a = pp.assignments[i - 1];
        const auto & b = pp.assignments[i];
        if (b.layer < a.layer || (b.layer == a.layer && b.expert <= a.expert)) {
            return set_fail("[ffsw_assign_unsorted]",
                            "assignment " + std::to_string(i) + " not ascending by (layer, expert)");
        }
    }

    // C7 — scalar cross-check vs ModelFacts (reason names the FIELD and both values).
    auto scalar_mismatch = [&](const char * fld, uint64_t plan_v, uint64_t model_v) {
        return set_fail("[ffsw_scalar_mismatch]",
                        std::string(fld) + ": plan=" + std::to_string(plan_v) + " model=" + std::to_string(model_v));
    };
    if (pp.n_layers != facts.n_layers)                 { return scalar_mismatch("n_layers", pp.n_layers, facts.n_layers); }
    if (pp.n_routed_experts != facts.n_routed_experts) { return scalar_mismatch("n_routed_experts", pp.n_routed_experts, facts.n_routed_experts); }
    if (pp.router_top_k != facts.router_top_k)         { return scalar_mismatch("router_top_k", pp.router_top_k, facts.router_top_k); }
    if (pp.hidden_size != facts.hidden_size)           { return scalar_mismatch("hidden_size", pp.hidden_size, facts.hidden_size); }
    if (pp.activation_dtype != facts.activation_dtype) { return scalar_mismatch("activation_dtype", pp.activation_dtype, facts.activation_dtype); }
    if (pp.mtp_block_idx.size() != facts.mtp_layers.size()) {
        return scalar_mismatch("n_mtp_layers", pp.mtp_block_idx.size(), facts.mtp_layers.size());
    }
    for (size_t i = 0; i < pp.mtp_block_idx.size(); ++i) {
        if (pp.mtp_block_idx[i] != facts.mtp_layers[i]) {
            return scalar_mismatch("mtp_block_idx", pp.mtp_block_idx[i], facts.mtp_layers[i]);
        }
    }

    // C8 — swarm_yaml_sha256 == head key when present.
    if (facts.has_sha && pp.swarm_yaml_sha256 != facts.swarm_yaml_sha256) {
        return set_fail("[ffsw_sha_mismatch]", "swarm_yaml_sha256 does not match the head file's swarm_yaml_sha256 metadata");
    }

    // C9 — plan_epoch == 0 in v0.
    if (pp.plan_epoch != 0) {
        return set_fail("[ffsw_epoch_nonzero]", "plan_epoch " + std::to_string(pp.plan_epoch) + " != 0 (v1 feature arriving early)");
    }

    r.ok = true;
    if (out) { *out = std::move(pp); }
    return r;
}

std::string reject_reason(const ValidateResult & r) {
    return "ff: " + r.token + " " + r.reason;
}

// ---------------------------------------------------------------------------
// to_placement_plan — parsed plan -> dispatch-stack PlacementPlan.
// receivers order == frame-1 order == recombine order (reo-p §7 / hld D9).
// ---------------------------------------------------------------------------
ff::PlacementPlan to_placement_plan(const ParsedPlan & p) {
    ff::PlacementPlan plan;
    // receiver_id -> index into the (frame-1-ordered) receivers vector.
    std::vector<size_t> id_to_index(p.receivers.size(), 0);
    plan.receivers.reserve(p.receivers.size());
    for (size_t i = 0; i < p.receivers.size(); ++i) {
        const auto & r = p.receivers[i];
        ff::ReceiverEndpoints ep;
        ep.name = "receiver-" + std::to_string(r.id);
        ep.management = r.management;
        ep.reop = r.reop;
        ep.preload = r.preload;
        plan.receivers.push_back(std::move(ep));
        if (r.id < id_to_index.size()) { id_to_index[r.id] = i; }
    }
    // modes sized n_layers (main stack); default DECLINE for any gap (there are none post-C1a).
    plan.modes.assign(p.n_layers, ff::LayerMode::DECLINE);
    for (const auto & m : p.modes) {
        if (m.first < p.n_layers) { plan.modes[m.first] = (ff::LayerMode) m.second; }
    }
    // expert_owner[layer][expert] = receiver index (into `receivers`).
    plan.expert_owner.assign(p.n_layers, {});
    for (const auto & a : p.assignments) {
        if (a.layer < p.n_layers) {
            size_t idx = (a.receiver_id < id_to_index.size()) ? id_to_index[a.receiver_id] : 0;
            plan.expert_owner[a.layer][a.expert] = idx;
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// plan_ack (verb 2)
// ---------------------------------------------------------------------------
std::vector<std::vector<uint8_t>> pack_plan_ack(const Ack & a) {
    std::vector<uint8_t> f0;
    put_header(f0, VERB_PLAN_ACK);
    f0.push_back(a.status);
    f0.push_back(0); f0.push_back(0); f0.push_back(0);   // reserved[3]
    put_u64(f0, a.plan_epoch);
    if (a.status == 1) {
        std::string reason = a.reason;
        if (reason.size() > MAX_REASON) { reason.resize(MAX_REASON); }
        return { f0, std::vector<uint8_t>(reason.begin(), reason.end()) };
    }
    return { f0 };
}

bool unpack_plan_ack(const std::vector<Frame> & frames, Ack * out, std::string * err) {
    auto bad = [&](std::string m) { if (err) { *err = std::move(m); } return false; };
    if (frames.empty() || frames.size() > 2) { return bad("plan_ack must be 1 or 2 frames"); }
    const Frame & f0 = frames[0];
    if (f0.size != ACK_SIZE) { return bad("plan_ack frame 0 wrong size"); }
    if (std::memcmp(f0.data, MAGIC, 4) != 0) { return bad("plan_ack bad magic"); }
    if (rd_u16(f0.data + 4) != VERSION) { return bad("plan_ack bad version"); }
    if (f0.data[6] != VERB_PLAN_ACK) { return bad("plan_ack bad verb"); }
    if (f0.data[7] != 0) { return bad("plan_ack nonzero flags"); }
    uint8_t status = f0.data[8];
    if (f0.data[9] || f0.data[10] || f0.data[11]) { return bad("plan_ack reserved nonzero"); }
    if (status != 0 && status != 1) { return bad("plan_ack bad status"); }
    Ack a;
    a.status = status;
    a.plan_epoch = rd_u64(f0.data + 12);
    if (status == 1) {
        if (frames.size() != 2) { return bad("rejected ack needs a reason frame"); }
        a.reason.assign(reinterpret_cast<const char *>(frames[1].data), frames[1].size);
    } else if (frames.size() != 1) {
        return bad("accepted ack must be 1 frame");
    }
    if (out) { *out = std::move(a); }
    return true;
}

// ---------------------------------------------------------------------------
// telemetry (verbs 3, 4)
// ---------------------------------------------------------------------------
std::vector<uint8_t> pack_telemetry_hello(uint64_t seq, uint64_t timestamp_ns) {
    std::vector<uint8_t> b;
    put_header(b, VERB_TELEMETRY_HELLO);
    put_u64(b, seq);
    put_u64(b, timestamp_ns);
    return b;
}

std::vector<std::vector<uint8_t>> pack_telemetry_event(const EventWire & e) {
    std::vector<uint8_t> f0;
    put_header(f0, VERB_TELEMETRY_EVENT);
    put_u64(f0, e.seq);
    put_u64(f0, e.timestamp_ns);
    put_u64(f0, e.intercept_start_ns);
    put_u64(f0, e.intercept_end_ns);
    put_u64(f0, e.dispatcher_request_id);
    put_u32(f0, e.layer_idx);
    put_u32(f0, e.n_tokens);
    put_u32(f0, e.n_assignments);
    put_u16(f0, e.retry_count);
    f0.push_back(e.success);
    f0.push_back(0);                       // reserved
    put_u16(f0, (uint16_t) e.expert_ids.size());
    put_u16(f0, 0);                        // reserved
    for (uint32_t x : e.expert_ids) { put_u32(f0, x); }
    if (e.success == 0) {
        std::string reason = e.failure_reason;
        if (reason.size() > MAX_STRING) { reason.resize(MAX_STRING); }
        return { f0, std::vector<uint8_t>(reason.begin(), reason.end()) };
    }
    return { f0 };
}

bool unpack_telemetry(const std::vector<Frame> & frames, EventWire * out, bool * is_hello) {
    if (frames.empty()) { return false; }
    const Frame & f0 = frames[0];
    if (f0.size < HEADER_SIZE || std::memcmp(f0.data, MAGIC, 4) != 0) { return false; }
    if (rd_u16(f0.data + 4) != VERSION) { return false; }
    if (f0.data[7] != 0) { return false; }
    uint8_t verb = f0.data[6];
    if (verb == VERB_TELEMETRY_HELLO) {
        if (f0.size != HELLO_SIZE || frames.size() != 1) { return false; }
        if (is_hello) { *is_hello = true; }
        if (out) { out->seq = rd_u64(f0.data + 8); out->timestamp_ns = rd_u64(f0.data + 16); }
        return true;
    }
    if (verb == VERB_TELEMETRY_EVENT) {
        if (f0.size < TEL_FIXED) { return false; }
        uint16_t n_ex = rd_u16(f0.data + 64);
        if (f0.size != TEL_FIXED + 4ull * n_ex) { return false; }
        EventWire e;
        e.seq = rd_u64(f0.data + 8);
        e.timestamp_ns = rd_u64(f0.data + 16);
        e.intercept_start_ns = rd_u64(f0.data + 24);
        e.intercept_end_ns = rd_u64(f0.data + 32);
        e.dispatcher_request_id = rd_u64(f0.data + 40);
        e.layer_idx = rd_u32(f0.data + 48);
        e.n_tokens = rd_u32(f0.data + 52);
        e.n_assignments = rd_u32(f0.data + 56);
        e.retry_count = rd_u16(f0.data + 60);
        e.success = f0.data[62];
        e.expert_ids.reserve(n_ex);
        for (uint16_t i = 0; i < n_ex; ++i) { e.expert_ids.push_back(rd_u32(f0.data + TEL_FIXED + 4ull * i)); }
        if (e.success == 0) {
            if (frames.size() != 2) { return false; }
            e.failure_reason.assign(reinterpret_cast<const char *>(frames[1].data), frames[1].size);
        } else if (frames.size() != 1) {
            return false;
        }
        if (is_hello) { *is_hello = false; }
        if (out) { *out = std::move(e); }
        return true;
    }
    return false;
}

} // namespace ffsw
} // namespace ff
