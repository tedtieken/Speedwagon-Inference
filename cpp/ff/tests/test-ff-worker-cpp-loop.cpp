// SPDX-License-Identifier: MIT
// T21 U-4 — ff-worker-cpp over ipc: describe_probe round-trip, expert_compute (null) round-trip,
// and REP reset + recovery on bad magic. The worker runs in a background thread; a REQ client
// drives it over ipc endpoints in a tmp dir.

#include "ff/worker_cpp.h"
#include "ff/reop_wire.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } \
} while (0)

using ff::profile::Frame;
using ff::profile::Frames;

static Frame header(uint16_t verb, uint32_t layer, uint32_t nt, uint32_t hid, uint32_t na,
                    uint64_t rid, const char magic[4]) {
    ff::reop::Header h; std::memcpy(h.magic, magic, 4);
    h.verb = verb; h.flags = 0; h.activation_dtype = ff::reop::DTYPE_FP32;
    h.request_id = rid; h.layer_idx = layer; h.n_tokens = nt; h.hidden_dim = hid; h.n_assignments = na;
    Frame f(ff::reop::HEADER_SIZE); ff::reop::pack_header(h, f.data()); return f;
}

static bool req_reply(zmq::socket_t & req, const Frames & parts, Frames * out) {
    for (size_t i = 0; i < parts.size(); ++i) {
        zmq::message_t m(parts[i].data(), parts[i].size());
        auto fl = (i + 1 < parts.size()) ? zmq::send_flags::sndmore : zmq::send_flags::none;
        if (!req.send(m, fl).has_value()) { return false; }
    }
    out->clear();
    for (;;) {
        zmq::message_t m;
        if (!req.recv(m, zmq::recv_flags::none).has_value()) { return false; }  // RCVTIMEO
        out->emplace_back((const uint8_t *) m.data(), (const uint8_t *) m.data() + m.size());
        if (!m.more()) { break; }
    }
    return true;
}

static bool resp_ok(const Frame & hdr) {
    ff::reop::Header h; std::string t;
    if (!ff::reop::unpack_header(hdr.data(), hdr.size(), &h, &t)) { return false; }
    return (h.flags & ff::reop::FLAG_ERROR) == 0;
}

int main(int argc, char ** argv) {
    std::string tmp = (argc >= 2) ? argv[1] : "/tmp";
    std::string mgmt = "ipc://" + tmp + "/u4-mgmt.ipc";
    std::string reop = "ipc://" + tmp + "/u4-reop.ipc";
    std::string preload = "ipc://" + tmp + "/u4-preload.ipc";
    const uint32_t hidden = 16, layer = 10;

    std::atomic<bool> stop{false}, ready{false};
    std::thread worker_thread([&] {
        zmq::context_t ctx{ 1 };
        ff::profile::WorkerCppConfig cfg{ mgmt, reop, preload };
        ff::profile::WorkerCpp w(ctx, cfg, ff::profile::Handler::make_null(hidden, "u4"));
        w.bind();
        ready.store(true);
        w.serve_forever(&stop);
        w.close();
    });
    while (!ready.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    zmq::context_t cctx{ 1 };

    // --- describe round-trip (management REP) ---
    {
        zmq::socket_t req(cctx, zmq::socket_type::req);
        req.set(zmq::sockopt::linger, 0); req.set(zmq::sockopt::rcvtimeo, 3000);
        req.set(zmq::sockopt::sndtimeo, 3000);
        req.connect(mgmt);
        Frames rep;
        bool ok = req_reply(req, { header(ff::reop::VERB_DESCRIBE, 0, 0, 0, 0, 1, "REOP") }, &rep);
        CHECK(ok, "describe: no reply");
        CHECK(rep.size() == 2, "describe reply frame count != 2");
        if (rep.size() == 2) {
            CHECK(resp_ok(rep[0]), "describe reply header bit0 set");
            std::string body((const char *) rep[1].data(), rep[1].size());
            CHECK(body.find("ff-worker-cpp") != std::string::npos, "describe body missing backend_kind");
        }
    }

    // --- expert_compute (null) round-trip (reop REP) ---
    {
        zmq::socket_t req(cctx, zmq::socket_type::req);
        req.set(zmq::sockopt::linger, 0); req.set(zmq::sockopt::rcvtimeo, 3000);
        req.set(zmq::sockopt::sndtimeo, 3000);
        req.connect(reop);
        const uint32_t nt = 4, na = 8;
        Frame af(nt * hidden * 4, 0); Frame tf(na * 4, 0); Frame ef(na * 4, 0); Frame wf(na * 4, 0);
        Frames rep;
        bool ok = req_reply(req, { header(ff::reop::VERB_EXPERT_COMPUTE, layer, nt, hidden, na, 2, "REOP"),
                                   af, tf, ef, wf }, &rep);
        CHECK(ok, "expert_compute: no reply");
        CHECK(rep.size() == 2, "compute reply frame count != 2");
        if (rep.size() == 2) {
            CHECK(resp_ok(rep[0]), "compute reply header bit0 set");
            CHECK(rep[1].size() == (size_t) nt * hidden * 4, "compute payload != full size");
        }
    }

    // --- REP reset on bad magic, then recovery (reo-p §7) ---
    {
        zmq::socket_t req(cctx, zmq::socket_type::req);
        req.set(zmq::sockopt::linger, 0); req.set(zmq::sockopt::rcvtimeo, 600);
        req.set(zmq::sockopt::sndtimeo, 3000);
        req.connect(reop);
        Frame bad = header(ff::reop::VERB_EXPERT_COMPUTE, layer, 1, hidden, 1, 3, "XXXX");
        Frames rep;
        bool got = req_reply(req, { bad }, &rep);
        CHECK(!got, "bad magic must get NO reply (worker resets REP silently)");
        req.close();  // our REQ is now stuck; drop it
    }
    // recovery: a fresh REQ still gets served (proves the worker's REP rebound).
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        zmq::socket_t req(cctx, zmq::socket_type::req);
        req.set(zmq::sockopt::linger, 0); req.set(zmq::sockopt::rcvtimeo, 3000);
        req.set(zmq::sockopt::sndtimeo, 3000);
        req.connect(reop);
        const uint32_t nt = 2, na = 2;
        Frame af(nt * hidden * 4, 0); Frame tf(na * 4, 0); Frame ef(na * 4, 0); Frame wf(na * 4, 0);
        Frames rep;
        bool ok = req_reply(req, { header(ff::reop::VERB_EXPERT_COMPUTE, layer, nt, hidden, na, 4, "REOP"),
                                   af, tf, ef, wf }, &rep);
        CHECK(ok, "worker did not recover after bad-magic REP reset");
        CHECK(rep.size() == 2 && rep[1].size() == (size_t) nt * hidden * 4, "post-reset payload wrong");
    }

    stop.store(true);
    worker_thread.join();

    if (g_fail == 0) { std::fprintf(stdout, "test-ff-worker-cpp-loop: PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-worker-cpp-loop: %d failure(s)\n", g_fail);
    return 1;
}
