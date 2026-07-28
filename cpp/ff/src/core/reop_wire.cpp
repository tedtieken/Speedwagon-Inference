// SPDX-License-Identifier: MIT
// Speedwagon v0 — REOP wire codec implementation (C++ side). todo-9 / T8.
// See ff/reop_wire.h. Byte authority reo-p_v0_v8 §3; golden vector pinned against the
// Python codec (hld D4).

#include "ff/reop_wire.h"

#include <cstring>

namespace ff {
namespace reop {

// --- explicit little-endian byte packers (host-endianness-independent) ------
static void put_u16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) ((v >> 8) & 0xFF);
}
static void put_u32(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) ((v >> 8) & 0xFF);
    p[2] = (uint8_t) ((v >> 16) & 0xFF);
    p[3] = (uint8_t) ((v >> 24) & 0xFF);
}
static void put_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) { p[i] = (uint8_t) ((v >> (8 * i)) & 0xFF); }
}
static uint16_t get_u16(const uint8_t * p) {
    return (uint16_t) (p[0] | (p[1] << 8));
}
static uint32_t get_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
static uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) { v |= (uint64_t) p[i] << (8 * i); }
    return v;
}

void pack_header(const Header & h, uint8_t out[HEADER_SIZE]) {
    std::memcpy(out + 0, h.magic, 4);
    put_u16(out + 4,  h.reop_version);
    put_u16(out + 6,  h.header_size);
    put_u16(out + 8,  h.verb);
    put_u16(out + 10, h.flags);
    put_u16(out + 12, h.wire_quant_scheme);
    put_u16(out + 14, h.activation_dtype);
    put_u64(out + 16, h.request_id);
    put_u32(out + 24, h.layer_idx);
    put_u32(out + 28, h.n_tokens);
    put_u32(out + 32, h.hidden_dim);
    put_u32(out + 36, h.n_assignments);
}

bool unpack_header(const uint8_t * p, size_t len, Header * h, std::string * token) {
    auto fail = [&](const char * t) {
        if (token) { *token = t; }
        return false;
    };
    if (len != HEADER_SIZE) {
        // Length is the codec's own H2 leg — never partial-read (reo-p §10).
        return fail("[disp_resp_header_len]");
    }
    if (h) {
        std::memcpy(h->magic, p + 0, 4);
        h->reop_version     = get_u16(p + 4);
        h->header_size      = get_u16(p + 6);
        h->verb             = get_u16(p + 8);
        h->flags            = get_u16(p + 10);
        h->wire_quant_scheme = get_u16(p + 12);
        h->activation_dtype = get_u16(p + 14);
        h->request_id       = get_u64(p + 16);
        h->layer_idx        = get_u32(p + 24);
        h->n_tokens         = get_u32(p + 28);
        h->hidden_dim       = get_u32(p + 32);
        h->n_assignments    = get_u32(p + 36);
    }
    // Evaluation order per reo-p §10: R2 magic, R3 header_size, R4 version.
    if (std::memcmp(p, MAGIC, 4) != 0)                 { return fail("[disp_resp_bad_magic]"); }
    if (h && h->header_size != HEADER_SIZE)            { return fail("[disp_resp_bad_header_size]"); }
    if (h && h->reop_version != VERSION)               { return fail("[disp_resp_bad_version]"); }
    return true;
}

size_t element_size(uint16_t dtype) {
    switch (dtype) {
        case DTYPE_BF16: return 2;
        case DTYPE_FP16: return 2;
        case DTYPE_FP32: return 4;
        default:         return 0;
    }
}

bool wire_dtype_from_ggml(ggml_type t, uint16_t * dtype, std::string * token) {
    uint16_t d;
    switch (t) {
        case GGML_TYPE_F32:  d = DTYPE_FP32; break;
        case GGML_TYPE_F16:  d = DTYPE_FP16; break;
        case GGML_TYPE_BF16: d = DTYPE_BF16; break;
        default:
            if (token) {
                *token = std::string("[disp_unsupported_dtype] ggml_type ") +
                         std::to_string((int) t) + " is not F32/F16/BF16";
            }
            return false;
    }
    if (dtype) { *dtype = d; }
    return true;
}

} // namespace reop
} // namespace ff
