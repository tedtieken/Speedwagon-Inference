// SPDX-License-Identifier: MIT
// T21 U-7 (test-plan) — the ε_inproc microbench. ε_inproc is the cost of the zmq inproc hop
// (queue + receiver-thread handoff) that an in-process point (P5/P2i) pays but a direct in-thread
// kernel call does not. It is expected ≪ 0.1 ms/tok; the algebra (hld §1/§3) carries it explicitly
// rather than folding it into C, so it must be MEASURED, not assumed. This bench measures:
//   direct : Handler.handle_expert_compute(frames) called in-thread, no sockets           (N reps)
//   inproc : the same request round-tripped REQ→InprocReceiver(REP)→REQ over inproc://     (N reps)
// ε = median(inproc) − median(direct). Emits ff-t21-inproc-bench.yaml (argv[1] = out dir) with
// p50/p95 of both legs + ε; the ctest PASS is only that every inproc round-trip returned a
// full-size (n_tokens×hidden×4) response — the numbers are advisory (measurement, not a guard).

#include "ff/worker_cpp.h"
#include "ff/profile_handlers.h"
#include "ff/reop_wire.h"

#include <zmq.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using ff::profile::Frame;
using ff::profile::Frames;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } \
} while (0)

static Frames make_request(uint32_t layer, uint32_t nt, uint32_t hid, uint32_t na) {
    ff::reop::Header h; std::memcpy(h.magic, ff::reop::MAGIC, 4);
    h.verb = ff::reop::VERB_EXPERT_COMPUTE; h.flags = 0;
    h.activation_dtype = ff::reop::DTYPE_FP32;
    h.request_id = 1; h.layer_idx = layer; h.n_tokens = nt; h.hidden_dim = hid; h.n_assignments = na;
    Frame hdr(ff::reop::HEADER_SIZE); ff::reop::pack_header(h, hdr.data());
    Frame act((size_t) nt * hid * 4, 0);
    Frame tf(na * 4, 0), ef(na * 4, 0), wf(na * 4, 0);
    // one valid assignment (token 0, expert 0, weight 1.0) — null handler ignores values, but
    // keeps the request well-formed so validation-equivalent work is on the critical path.
    return { hdr, act, tf, ef, wf };
}

static double pct(std::vector<double> xs, double p) {
    if (xs.empty()) { return 0.0; }
    std::sort(xs.begin(), xs.end());
    return xs[std::min(xs.size() - 1, (size_t) (p * (xs.size() - 1)))];
}

int main(int argc, char ** argv) {
    std::string outdir = (argc >= 2) ? argv[1] : ".";
    const uint32_t layer = 10, nt = 1, hid = 2048, na = 8;   // decode-shaped (n_tokens=1, top_k*2)
    const int N = 2000, WARM = 200;
    const size_t full_bytes = (size_t) nt * hid * 4;

    // --- direct leg: an in-thread Handler call (no sockets) ---
    ff::profile::Handler direct = ff::profile::Handler::make_null(hid, "bench-direct");
    Frames req = make_request(layer, nt, hid, na);
    std::vector<double> direct_us;
    for (int i = 0; i < WARM + N; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ff::profile::HandlerResult r = direct.handle_expert_compute(req);
        auto t1 = std::chrono::steady_clock::now();
        if (i >= WARM) {
            direct_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            CHECK(r.frames.size() == 2 && r.frames[1].size() == full_bytes, "direct: full-size resp");
        }
    }

    // --- inproc leg: REQ → InprocReceiver(REP) → REQ over inproc:// on ONE process context ---
    zmq::context_t ctx{ 1 };
    ff::profile::WorkerCppConfig wc{ "inproc://ffbench-m", "inproc://ffbench-r", "inproc://ffbench-p" };
    ff::profile::InprocReceiver rx(ctx, wc, ff::profile::Handler::make_null(hid, "bench-inproc"));
    rx.start(); rx.wait_bound();

    zmq::socket_t reqs(ctx, zmq::socket_type::req);
    reqs.set(zmq::sockopt::linger, 0);
    reqs.set(zmq::sockopt::rcvtimeo, 3000);
    reqs.set(zmq::sockopt::sndtimeo, 3000);
    reqs.connect("inproc://ffbench-r");

    std::vector<double> inproc_us;
    int roundtrips_ok = 0;
    for (int i = 0; i < WARM + N; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t f = 0; f < req.size(); ++f) {
            zmq::message_t m(req[f].data(), req[f].size());
            auto fl = (f + 1 < req.size()) ? zmq::send_flags::sndmore : zmq::send_flags::none;
            reqs.send(m, fl);
        }
        Frames rep;
        for (;;) {
            zmq::message_t m;
            if (!reqs.recv(m, zmq::recv_flags::none).has_value()) { break; }
            rep.emplace_back((const uint8_t *) m.data(), (const uint8_t *) m.data() + m.size());
            if (!m.more()) { break; }
        }
        auto t1 = std::chrono::steady_clock::now();
        bool ok = (rep.size() == 2 && rep[1].size() == full_bytes);
        if (i >= WARM) {
            inproc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            if (ok) { ++roundtrips_ok; }
            CHECK(ok, "inproc: full-size round-trip response");
        }
    }
    reqs.close();
    rx.stop();
    ctx.close();

    const double d50 = pct(direct_us, 0.5), d95 = pct(direct_us, 0.95);
    const double i50 = pct(inproc_us, 0.5), i95 = pct(inproc_us, 0.95);
    const double eps_us = i50 - d50;

    // Emit the advisory yaml (JSON body — matches the repo's yaml-is-json convention).
    std::string path = outdir + "/ff-t21-inproc-bench.yaml";
    std::ofstream out(path);
    out << "{\n"
        << "  \"schema\": \"t21-inproc-bench/v1\",\n"
        << "  \"unit\": \"microseconds\",\n"
        << "  \"shape\": {\"n_tokens\": " << nt << ", \"hidden\": " << hid
        << ", \"n_assignments\": " << na << ", \"reps\": " << N << "},\n"
        << "  \"direct_handler_us\": {\"p50\": " << d50 << ", \"p95\": " << d95 << "},\n"
        << "  \"inproc_roundtrip_us\": {\"p50\": " << i50 << ", \"p95\": " << i95 << "},\n"
        << "  \"epsilon_inproc_us\": {\"p50\": " << eps_us
        << ", \"note\": \"inproc p50 - direct p50; the zmq inproc hop over an in-thread call. "
        << "Per decode token = 2 intercepts (double this for the per-token epsilon).\"},\n"
        << "  \"roundtrips_full_size\": " << roundtrips_ok << "/" << N << "\n"
        << "}\n";
    out.close();

    std::fprintf(stdout, "test-ff-inproc-bench: direct_p50=%.2fus inproc_p50=%.2fus eps=%.2fus -> %s\n",
                 d50, i50, eps_us, path.c_str());

    if (g_fail == 0) { std::fprintf(stdout, "test-ff-inproc-bench: PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-inproc-bench: %d failure(s)\n", g_fail);
    return 1;
}
