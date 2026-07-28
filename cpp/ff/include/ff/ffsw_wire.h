// SPDX-License-Identifier: MIT
// Speedwagon v0 — FFSW control-plane wire codec + plan validation (C++ side). todo-11 / T10.
//
// Byte authority: ff_seam_wire_v0_v1 §2/§3/§4 (the Python codec python/ff/seam_wire.py
// transcribes the SAME tables — "implementations that disagree are wrong"). Little-endian,
// packed, no implicit padding; magic "FFSW", version 1. Pure functions only (NO ZeroMQ):
// this header is the parsing/validation idiom, matching reop_wire.h's discipline. Lives in
// ff_core (executable-side, zmq-linked lib) because ff-head + the plan-sync REP consume it.
//
// The §3.2 validation matrix (validate_plan) runs the hld D7 PINNED check order S1..S12,
// C1a..C9 — first-failure, each token greppable as `ff: [ffsw_*]`.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"          // ggml_type (wire dtype for activation cross-check)
#include "ff/dispatch.h"   // ff::PlacementPlan, ff::ReceiverEndpoints, ff::LayerMode

namespace ff {

// Shared UTF-8 validator (rider, hld D11 §3): used by the FFSW endpoint check (S11), the
// Dispatcher's inbound REOP error-frame path (R8a), and ack-reason handling. One
// acceptance set for well-formed UTF-8. Rejects overlong forms and truncated sequences.
bool utf8_valid(const char * s, size_t n);

namespace ffsw {

// --- constants (wire §2) ----------------------------------------------------
constexpr char     MAGIC[4]     = { 'F', 'F', 'S', 'W' };   // 0x46 0x46 0x53 0x57
constexpr uint16_t VERSION      = 1;
constexpr size_t   HEADER_SIZE  = 8;
constexpr size_t   PLAN_F0_FIXED = 84;   // frame-0 length before the MTP list
constexpr size_t   ACK_SIZE     = 20;
constexpr size_t   HELLO_SIZE   = 24;
constexpr size_t   TEL_FIXED    = 68;    // telemetry_event frame-0 length before expert ids
constexpr size_t   MAX_STRING   = 4096;
constexpr size_t   MAX_REASON   = 65535;

enum Verb : uint8_t {
    VERB_PLAN_PUSH = 1, VERB_PLAN_ACK = 2, VERB_TELEMETRY_EVENT = 3, VERB_TELEMETRY_HELLO = 4
};
enum Mode : uint8_t { MODE_DENSE = 0, MODE_DECLINE = 1, MODE_INTERCEPT = 2, MODE_DYNAMIC = 3 };
enum Dtype : uint8_t { DTYPE_BF16 = 0, DTYPE_FP16 = 1, DTYPE_FP32 = 2 };

// A borrowed view of one wire frame (ZMQ carries the length).
struct Frame {
    const uint8_t * data = nullptr;
    size_t          size = 0;
};

// --- parsed plan_push (1:1 with python PlanWire) ----------------------------
struct ParsedPlan {
    uint64_t              plan_epoch = 0;
    uint32_t              n_layers = 0;
    uint32_t              n_routed_experts = 0;
    uint32_t              router_top_k = 0;
    uint32_t              hidden_size = 0;
    uint8_t               activation_dtype = DTYPE_FP32;
    std::array<uint8_t, 32> swarm_yaml_sha256{};
    std::vector<uint32_t> mtp_block_idx;
    struct Recv { uint16_t id = 0; std::string management, reop, preload; };
    std::vector<Recv>     receivers;                         // frame-1 declaration order
    std::vector<std::pair<uint32_t, uint8_t>> modes;         // (block_idx, mode)
    struct Assign { uint32_t layer = 0; uint32_t expert = 0; uint16_t receiver_id = 0; };
    std::vector<Assign>   assignments;
};

// --- ModelFacts: evidence sources for the §3.2 scalar cross-check (hld D6) ---
struct ModelFacts {
    uint32_t              n_layers = 0;
    std::vector<uint32_t> mtp_layers;         // ascending; empty for every v0 artifact
    uint32_t              n_routed_experts = 0;
    uint32_t              router_top_k = 0;
    uint32_t              hidden_size = 0;
    uint8_t               activation_dtype = DTYPE_FP32;  // engine wire dtype (fp32 in v0)
    bool                  has_sha = false;    // head key present
    std::array<uint8_t, 32> swarm_yaml_sha256{};
};

// --- codec (pack/unpack) — for cross-impl vectors + the REP handler ---------
// Pack a ParsedPlan into exactly 4 FFSW frames (returns a vector of byte buffers).
std::vector<std::vector<uint8_t>> pack_plan_push(const ParsedPlan & p);

// STRUCTURAL-only unpack (no ModelFacts cross-check): runs S1..S12, fills *out on success.
// Returns true iff structurally valid; on false *token/*reason are set. This is the
// shared parser validate_plan calls before the consistency rows.
bool unpack_plan_push(const std::vector<Frame> & frames, ParsedPlan * out,
                      std::string * token, std::string * reason);

// --- plan validation: the full §3.2 matrix in the hld D7 pinned order -------
struct ValidateResult {
    bool        ok = false;
    std::string token;    // "[ffsw_*]" of the FIRST failed row (empty on ok)
    std::string reason;   // human detail naming the offending value(s)
};

// Runs structural (S1..S12) then consistency (C1a..C9). First-failure. On ok, *out (if
// non-null) is the parsed plan ready for to_placement_plan().
ValidateResult validate_plan(const std::vector<Frame> & frames, const ModelFacts & facts,
                             ParsedPlan * out = nullptr);

// The REP handler's reason string: "ff: [<token>] <detail>".
std::string reject_reason(const ValidateResult & r);

// --- provisioning: parsed plan -> the dispatch-stack PlacementPlan ----------
// receivers order == frame-1 order == recombine order (reo-p §7 / hld D9). expert_owner
// maps (layer, expert) -> index into `receivers` (via receiver_id). modes sized n_layers.
ff::PlacementPlan to_placement_plan(const ParsedPlan & p);

// --- plan_ack (verb 2) ------------------------------------------------------
struct Ack { uint8_t status = 0; uint64_t plan_epoch = 0; std::string reason; };
std::vector<std::vector<uint8_t>> pack_plan_ack(const Ack & a);
bool unpack_plan_ack(const std::vector<Frame> & frames, Ack * out,
                     std::string * err);  // STRICT; false + *err on malformity

// --- telemetry (verbs 3, 4) -------------------------------------------------
std::vector<uint8_t> pack_telemetry_hello(uint64_t seq, uint64_t timestamp_ns);

struct EventWire {
    uint64_t seq = 0, timestamp_ns = 0, intercept_start_ns = 0, intercept_end_ns = 0;
    uint64_t dispatcher_request_id = 0;
    uint32_t layer_idx = 0, n_tokens = 0, n_assignments = 0;
    uint16_t retry_count = 0;
    uint8_t  success = 1;
    std::vector<uint32_t> expert_ids;      // ascending, distinct
    std::string failure_reason;            // frame 1, iff success == 0
};
std::vector<std::vector<uint8_t>> pack_telemetry_event(const EventWire & e);
// LENIENT unpack (never fails hard): returns true + fills *out on a well-formed event/hello.
// *is_hello distinguishes. On any malformity returns false (the caller drop-and-counts).
bool unpack_telemetry(const std::vector<Frame> & frames, EventWire * out, bool * is_hello);

} // namespace ffsw
} // namespace ff
