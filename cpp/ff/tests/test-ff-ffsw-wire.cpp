// SPDX-License-Identifier: MIT
// Speedwagon v0 — FFSW codec cross-implementation + golden vectors (todo-11 / T10, Phase B).
//
// Reads the committed python/tests/ff47_gen.py output (cpp/ff/tests/vectors/ffsw_vectors.txt):
// for every Python-produced vector, the C++ codec PARSES it and RE-PACKS it, then byte-
// compares against the committed bytes. Byte-reproduction of the other implementation's wire
// is symmetric agreement (the C++ packer AND unpacker both match Python). Plus FFSW-B1 (the
// golden frame-0 hex literal, shared with the pytest) and C++-constructed round-trips.

#include "ff_ffsw_test_util.h"

#include <cstring>
#include <string>

using namespace fftest;
using namespace ff::ffsw;

// FFSW-B1 — the 84-byte no-MTP canonical frame-0, literal hex (SAME literal the pytest
// test_ffsw_golden_frame0 asserts — the cross-impl witness for the header).
static const char * GOLDEN_F0 =
    "46465357010001000000000000000000020000000300000008000000030000000000000004000000"
    "020000004000000002000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

static bool frames_equal(const std::vector<std::vector<uint8_t>> & a,
                         const std::vector<std::vector<uint8_t>> & b) {
    if (a.size() != b.size()) { return false; }
    for (size_t i = 0; i < a.size(); ++i) { if (a[i] != b[i]) { return false; } }
    return true;
}

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : FF_VECTORS_FILE;
    std::vector<Vector> vecs = load_vectors(path);
    FF_CHECK(!vecs.empty(), "vectors file loaded and non-empty");

    int checked_plan = 0, checked_ack = 0, checked_tel = 0;
    for (const Vector & v : vecs) {
        auto fv = views(v.frames);
        if (v.verb == VERB_PLAN_PUSH) {
            ParsedPlan pp; std::string tok, rsn;
            bool ok = unpack_plan_push(fv, &pp, &tok, &rsn);
            FF_CHECK(ok, ("plan_push structural parse: " + v.name + " " + tok + " " + rsn).c_str());
            if (ok) {
                auto re = pack_plan_push(pp);
                FF_CHECK(frames_equal(re, v.frames), ("plan_push re-pack byte-identical: " + v.name).c_str());
            }
            ++checked_plan;
        } else if (v.verb == VERB_PLAN_ACK) {
            Ack a; std::string err;
            bool ok = unpack_plan_ack(fv, &a, &err);
            FF_CHECK(ok, ("plan_ack parse: " + v.name + " " + err).c_str());
            if (ok) {
                auto re = pack_plan_ack(a);
                FF_CHECK(frames_equal(re, v.frames), ("plan_ack re-pack byte-identical: " + v.name).c_str());
            }
            ++checked_ack;
        } else if (v.verb == VERB_TELEMETRY_EVENT || v.verb == VERB_TELEMETRY_HELLO) {
            EventWire e; bool is_hello = false;
            bool ok = unpack_telemetry(fv, &e, &is_hello);
            FF_CHECK(ok, ("telemetry parse: " + v.name).c_str());
            if (ok) {
                std::vector<std::vector<uint8_t>> re;
                if (is_hello) { re.push_back(pack_telemetry_hello(e.seq, e.timestamp_ns)); }
                else { re = pack_telemetry_event(e); }
                FF_CHECK(frames_equal(re, v.frames), ("telemetry re-pack byte-identical: " + v.name).c_str());
            }
            ++checked_tel;
        }
    }
    std::fprintf(stderr, "cross-impl: %d plan_push, %d ack, %d telemetry vectors round-tripped\n",
                 checked_plan, checked_ack, checked_tel);

    // FFSW-B1 golden frame-0 hex pin — the canonical vector is the first record.
    {
        const Vector * canon = nullptr;
        for (const Vector & v : vecs) { if (v.name == "canonical") { canon = &v; break; } }
        FF_CHECK(canon != nullptr, "canonical vector present");
        if (canon) {
            std::string got = hex_encode(canon->frames[0]);
            FF_CHECK(got == GOLDEN_F0, ("FFSW-B1 golden frame-0 hex matches literal (got " + got + ")").c_str());
        }
    }

    // C++-constructed round-trip (independent of the committed file).
    {
        ParsedPlan pp;
        pp.n_layers = 4; pp.n_routed_experts = 8; pp.router_top_k = 2; pp.hidden_size = 128;
        pp.activation_dtype = DTYPE_FP32;
        for (int i = 0; i < 32; ++i) { pp.swarm_yaml_sha256[i] = (uint8_t) (200 - i); }
        pp.mtp_block_idx = { 4, 7 };
        pp.receivers.push_back({ 0, "ipc:///a", "ipc:///b", "ipc:///c" });
        pp.modes = { {0, MODE_DECLINE}, {1, MODE_DECLINE}, {2, MODE_DECLINE}, {3, MODE_DECLINE},
                     {4, MODE_DECLINE}, {7, MODE_DECLINE} };
        auto packed = pack_plan_push(pp);
        auto fv = views(packed);
        ParsedPlan back; std::string tok, rsn;
        FF_CHECK(unpack_plan_push(fv, &back, &tok, &rsn), "C++ round-trip parse");
        FF_CHECK(frames_equal(pack_plan_push(back), packed), "C++ round-trip byte-identical");
    }

    if (g_failures == 0) { std::printf("test-ff-ffsw-wire: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-ffsw-wire: %d FAILURES\n", g_failures);
    return 1;
}
