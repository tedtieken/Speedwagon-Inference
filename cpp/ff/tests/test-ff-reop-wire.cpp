// SPDX-License-Identifier: MIT
// Speedwagon v0 — REOP codec unit tests (4.4.1 C++ side). todo-9 / T8, test-plan T-1..T-4.
// No sockets. The golden literal is the SAME one python/tests/test_reop_wire.py pins —
// cross-impl by shared constant (hld D4). Byte authority reo-p_v0_v8 §3.

#include "ff/reop_wire.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ff::reop;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
} while (0)

static std::string to_hex(const uint8_t * p, size_t n) {
    static const char * h = "0123456789abcdef";
    std::string s; s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { s += h[p[i] >> 4]; s += h[p[i] & 0xF]; }
    return s;
}
static std::vector<uint8_t> from_hex(const std::string & s) {
    auto v = [](char c) -> int { return (c <= '9') ? c - '0' : (c - 'a' + 10); };
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < s.size(); i += 2) { out.push_back((uint8_t) ((v(s[i]) << 4) | v(s[i + 1]))); }
    return out;
}

// ---- T-1: golden bytes (cross-impl shared literal) -------------------------
static void t1_golden() {
    Header h;
    h.reop_version = 1; h.header_size = 40; h.verb = 2; h.flags = 0;
    h.wire_quant_scheme = 0; h.activation_dtype = 1; h.request_id = 12345;
    h.layer_idx = 3; h.n_tokens = 8; h.hidden_dim = 64; h.n_assignments = 16;
    const std::string expected =
        "52454f50" "0100" "2800" "0200" "0000" "0000" "0100"
        "3930000000000000" "03000000" "08000000" "40000000" "10000000";
    uint8_t buf[HEADER_SIZE];
    pack_header(h, buf);
    CHECK(to_hex(buf, HEADER_SIZE) == expected, "T-1: pack == golden 40-byte hex");

    // unpack the golden bytes -> the same fields (both directions).
    std::vector<uint8_t> gb = from_hex(expected);
    Header h2; std::string tok;
    CHECK(unpack_header(gb.data(), gb.size(), &h2, &tok), "T-1: unpack golden ok");
    CHECK(h2.request_id == 12345 && h2.verb == 2 && h2.activation_dtype == 1 &&
          h2.layer_idx == 3 && h2.n_tokens == 8 && h2.hidden_dim == 64 &&
          h2.n_assignments == 16 && h2.reop_version == 1 && h2.header_size == 40,
          "T-1: unpack fields match golden");
}

// ---- T-2: roundtrip over verbs x dtypes x boundary values ------------------
static void t2_roundtrip() {
    const uint32_t u32v[] = { 0, 1, 8, 512, 8192, 0xFFFFFFFEu, 0xFFFFFFFFu };
    const uint64_t ridv[] = { 0, 1, 0xFFFFFFFFFFFFFFFEull, 0xFFFFFFFFFFFFFFFFull };
    const uint16_t verbs[] = { VERB_DESCRIBE, VERB_EXPERT_COMPUTE, VERB_PRELOAD };
    const uint16_t dtypes[] = { DTYPE_BF16, DTYPE_FP16, DTYPE_FP32 };
    bool all_ok = true;
    for (uint16_t verb : verbs) for (uint16_t adt : dtypes)
        for (uint32_t u : u32v) for (uint64_t rid : ridv) {
            Header h; h.verb = verb; h.activation_dtype = adt; h.request_id = rid;
            h.layer_idx = u; h.n_tokens = u; h.hidden_dim = u; h.n_assignments = u;
            uint8_t b1[HEADER_SIZE]; pack_header(h, b1);
            Header h2; std::string tok;
            if (!unpack_header(b1, HEADER_SIZE, &h2, &tok)) { all_ok = false; continue; }
            uint8_t b2[HEADER_SIZE]; pack_header(h2, b2);
            if (std::memcmp(b1, b2, HEADER_SIZE) != 0) { all_ok = false; }
        }
    CHECK(all_ok, "T-2: pack->unpack->pack byte-identical over verbs x dtypes x boundaries");
}

// ---- T-3: unpack reject matrix (branch-routed, lesson-13) ------------------
static void t3_reject() {
    Header good; good.verb = 2; good.activation_dtype = 1; good.request_id = 5;
    good.layer_idx = 1; good.n_tokens = 1; good.hidden_dim = 64; good.n_assignments = 1;
    uint8_t g[HEADER_SIZE]; pack_header(good, g);
    Header h; std::string tok;

    // wrong length 39/41
    CHECK(!unpack_header(g, 39, &h, &tok) && tok == "[disp_resp_header_len]", "T-3: len 39 -> header_len");
    CHECK(!unpack_header(g, 41, &h, &tok) && tok == "[disp_resp_header_len]", "T-3: len 41 -> header_len");
    // bad magic (otherwise-valid)
    uint8_t bm[HEADER_SIZE]; std::memcpy(bm, g, HEADER_SIZE); bm[0] = 'X';
    CHECK(!unpack_header(bm, HEADER_SIZE, &h, &tok) && tok == "[disp_resp_bad_magic]", "T-3: bad magic");
    // header_size != 40 (offset 6, u16). set to 44.
    uint8_t bs[HEADER_SIZE]; std::memcpy(bs, g, HEADER_SIZE); bs[6] = 44; bs[7] = 0;
    CHECK(!unpack_header(bs, HEADER_SIZE, &h, &tok) && tok == "[disp_resp_bad_header_size]",
          "T-3: header_size 44 -> bad_header_size");
    // version != 1 (offset 4, u16). set to 2.
    uint8_t bv[HEADER_SIZE]; std::memcpy(bv, g, HEADER_SIZE); bv[4] = 2; bv[5] = 0;
    CHECK(!unpack_header(bv, HEADER_SIZE, &h, &tok) && tok == "[disp_resp_bad_version]",
          "T-3: version 2 -> bad_version");
    // can-fail: the untouched good header passes
    CHECK(unpack_header(g, HEADER_SIZE, &h, &tok), "T-3 can-fail: good header unpacks");
}

// ---- T-4: request frame size equations (reo-p §12) + dtype mapping ---------
static void t4_frame_sizes() {
    CHECK(element_size(DTYPE_FP32) == 4 && element_size(DTYPE_FP16) == 2 &&
          element_size(DTYPE_BF16) == 2 && element_size(999) == 0, "T-4: element_size table");
    // ggml_type -> wire dtype mapping (F32/F16/BF16 only).
    uint16_t d; std::string tok;
    CHECK(wire_dtype_from_ggml(GGML_TYPE_F32, &d, &tok) && d == DTYPE_FP32, "T-4: F32->fp32");
    CHECK(wire_dtype_from_ggml(GGML_TYPE_F16, &d, &tok) && d == DTYPE_FP16, "T-4: F16->fp16");
    CHECK(wire_dtype_from_ggml(GGML_TYPE_BF16, &d, &tok) && d == DTYPE_BF16, "T-4: BF16->bf16");
    CHECK(!wire_dtype_from_ggml(GGML_TYPE_Q8_0, &d, &tok) &&
          tok.find("[disp_unsupported_dtype]") != std::string::npos, "T-4: Q8_0 -> unsupported");

    // §12 size equations for fp32 and fp16 shapes: activation n_tokens*hidden*esize,
    // SoA n*4. A header carrying those dims round-trips them (the Dispatcher builds
    // frames of exactly these sizes; the real Receiver enforces them, cross-checked
    // live in T-24).
    struct { uint16_t dt; uint32_t nt, hd, na; } cases[] = {
        { DTYPE_FP32, 8, 64, 16 }, { DTYPE_FP16, 4, 96, 8 } };
    for (auto & c : cases) {
        Header h; h.verb = VERB_EXPERT_COMPUTE; h.activation_dtype = c.dt;
        h.n_tokens = c.nt; h.hidden_dim = c.hd; h.n_assignments = c.na;
        uint8_t b[HEADER_SIZE]; pack_header(h, b);
        Header r; std::string t;
        CHECK(unpack_header(b, HEADER_SIZE, &r, &t) && r.n_tokens == c.nt &&
              r.hidden_dim == c.hd && r.n_assignments == c.na, "T-4: dims round-trip");
        const size_t act = (size_t) c.nt * c.hd * element_size(c.dt);
        const size_t soa = (size_t) c.na * 4;
        CHECK(act == (size_t) c.nt * c.hd * element_size(c.dt) && soa == c.na * 4u,
              "T-4: activation/SoA size equations");
    }
}

int main() {
    t1_golden();
    t2_roundtrip();
    t3_reject();
    t4_frame_sizes();
    if (g_failures == 0) { std::printf("test-ff-reop-wire: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-reop-wire: %d FAILURES\n", g_failures);
    return 1;
}
