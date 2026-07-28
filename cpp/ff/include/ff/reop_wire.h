// SPDX-License-Identifier: MIT
// Speedwagon v0 — REOP wire codec (C++ side). todo-9 / T8.
//
// Byte authority is reo-p_v0_v8 §2/§3/§12: "Implementations that disagree with this
// document are wrong." The 40-byte header layout below is transcribed VERBATIM from
// reo-p §3 (hld D4) and is pinned byte-for-byte against the Python codec's golden
// vector (python/tests/test_reop_wire.py::test_header_golden_bytes — READ-ONLY
// authority; the C++ test carries the SAME literal). Little-endian, packed, no padding.
//
// Pure functions only — NO ZeroMQ here. Lives in ff_core because ff_core is its only
// consumer (the Dispatcher), and ff_core is the executable-side zmq-linked lib.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "ggml.h"   // ggml_type (wire_dtype_from_ggml)

namespace ff {
namespace reop {

// --- constants (reo-p §3) ---------------------------------------------------
constexpr char     MAGIC[4]    = { 'R', 'E', 'O', 'P' };   // 0x52 0x45 0x4F 0x50
constexpr uint16_t VERSION     = 1;
constexpr uint16_t HEADER_SIZE = 40;
constexpr uint16_t WIRE_QUANT_NONE = 0;
constexpr uint16_t FLAG_ERROR  = 0x0001;   // bit 0, response-only

enum Verb : uint16_t { VERB_DESCRIBE = 1, VERB_EXPERT_COMPUTE = 2, VERB_PRELOAD = 3 };
enum Dtype : uint16_t { DTYPE_BF16 = 0, DTYPE_FP16 = 1, DTYPE_FP32 = 2 };

// The 40-byte common header, wire field order (reo-p §3 table, VERBATIM offsets):
//   0  4 magic            char[4]  "REOP"
//   4  2 reop_version     u16
//   6  2 header_size      u16      40 in v0
//   8  2 verb             u16      1=describe 2=expert_compute 3=preload
//  10  2 flags            u16      bit0=error (response only)
//  12  2 wire_quant_scheme u16     0=none (v0)
//  14  2 activation_dtype u16      0=bf16 1=fp16 2=fp32
//  16  8 request_id       u64
//  24  4 layer_idx        u32
//  28  4 n_tokens         u32
//  32  4 hidden_dim       u32
//  36  4 n_assignments    u32
struct Header {
    char     magic[4]         = { 'R', 'E', 'O', 'P' };
    uint16_t reop_version     = VERSION;
    uint16_t header_size      = HEADER_SIZE;
    uint16_t verb             = VERB_EXPERT_COMPUTE;
    uint16_t flags            = 0;
    uint16_t wire_quant_scheme = WIRE_QUANT_NONE;
    uint16_t activation_dtype = DTYPE_FP32;
    uint64_t request_id       = 0;
    uint32_t layer_idx        = 0;
    uint32_t n_tokens         = 0;
    uint32_t hidden_dim       = 0;
    uint32_t n_assignments    = 0;
};

// Pack `h` into exactly 40 little-endian, packed bytes. Endianness-explicit (byte
// shifts) so the layout is host-endianness-independent — the golden vector holds on
// any target.
void pack_header(const Header & h, uint8_t out[HEADER_SIZE]);

// Unpack 40 bytes into *h. Returns false (never throws) on: len != 40, magic != "REOP",
// reop_version != 1, header_size != 40 — each sets *token to a distinct branch id
// (branch-routed negatives, lesson-13). `token` may be null. On the magic/len/version/
// size failures the fields are still filled best-effort for diagnostics.
bool unpack_header(const uint8_t * p, size_t len, Header * h, std::string * token);

// Element size in bytes for a wire dtype (2/2/4). Returns 0 for an unknown code.
size_t element_size(uint16_t dtype);

// Map a ggml_type to a wire Dtype. Only F32/F16/BF16 are representable; anything else
// (quantized, etc.) returns false + *token = "[disp_unsupported_dtype]".
bool wire_dtype_from_ggml(ggml_type t, uint16_t * dtype, std::string * token);

} // namespace reop
} // namespace ff
