// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. Declared "scaffolding not product surface"
// at the todo-20 closeout (parkinglot T20 proposal 4, 2026-07-06; built by todo-21). The v0
// product worker is python/ff_worker; this profiling apparatus is banked, not a deployed path.
// (tech-debt C-7/C-8, 2026-07-08.)
// ff-worker-cpp core — see ff/worker_cpp.h. Mirrors python/ff_worker/receiver.py's socket model.

#include "ff/worker_cpp.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <unistd.h>

namespace ff {
namespace profile {

namespace {
constexpr int SNDTIMEO_MS = 100;
constexpr int HWM_REP = 1000;
constexpr int HWM_PULL = 100;

Frames recv_multipart(zmq::socket_t & s) {
    Frames frames;
    for (;;) {
        zmq::message_t m;
        auto r = s.recv(m, zmq::recv_flags::none);
        (void) r;
        frames.emplace_back((const uint8_t *) m.data(), (const uint8_t *) m.data() + m.size());
        if (!m.more()) { break; }
    }
    return frames;
}

// Returns false on a send timeout (dead peer) — the caller resets the REP.
bool send_multipart(zmq::socket_t & s, const Frames & parts) {
    for (size_t i = 0; i < parts.size(); ++i) {
        zmq::message_t m(parts[i].data(), parts[i].size());
        auto flags = (i + 1 < parts.size()) ? zmq::send_flags::sndmore : zmq::send_flags::none;
        try {
            auto r = s.send(m, flags);
            if (!r.has_value()) { return false; }   // EAGAIN (SNDTIMEO)
        } catch (const zmq::error_t &) { return false; }
    }
    return true;
}
} // namespace

WorkerCpp::WorkerCpp(zmq::context_t & ctx, WorkerCppConfig cfg, Handler handler)
    : ctx_(ctx), cfg_(std::move(cfg)), handler_(std::move(handler)),
      management_(ctx_, zmq::socket_type::rep),
      reop_(ctx_, zmq::socket_type::rep),
      preload_(ctx_, zmq::socket_type::pull) {}

void WorkerCpp::unlink_stale(const std::string & endpoint) {
    const std::string pfx = "ipc://";
    if (endpoint.rfind(pfx, 0) == 0) {
        std::string path = endpoint.substr(pfx.size());
        ::unlink(path.c_str());   // ENOENT is fine
    }
}

zmq::socket_t WorkerCpp::make_rep(const std::string & endpoint) {
    zmq::socket_t s(ctx_, zmq::socket_type::rep);
    s.set(zmq::sockopt::linger, 0);
    s.set(zmq::sockopt::rcvhwm, HWM_REP);
    s.set(zmq::sockopt::sndhwm, HWM_REP);
    s.set(zmq::sockopt::rcvtimeo, -1);
    s.set(zmq::sockopt::sndtimeo, SNDTIMEO_MS);
    unlink_stale(endpoint);
    s.bind(endpoint);            // options BEFORE bind (reo-p §7)
    return s;
}

zmq::socket_t WorkerCpp::make_pull(const std::string & endpoint) {
    zmq::socket_t s(ctx_, zmq::socket_type::pull);
    s.set(zmq::sockopt::linger, 0);
    s.set(zmq::sockopt::rcvhwm, HWM_PULL);
    unlink_stale(endpoint);
    s.bind(endpoint);
    return s;
}

void WorkerCpp::bind() {
    management_ = make_rep(cfg_.management_endpoint);
    reop_ = make_rep(cfg_.reop_endpoint);
    preload_ = make_pull(cfg_.preload_endpoint);
    bound_ = true;
}

void WorkerCpp::on_rep(zmq::socket_t & sock, const std::string & endpoint) {
    Frames req = recv_multipart(sock);
    bool bad_magic = false;
    HandlerResult res = handler_.handle(req, &bad_magic);
    // REP reset (bad magic → no reply; or a send timeout → dead peer): close + recreate +
    // reapply options + rebind (reo-p §7). `sock` aliases the member being reset.
    if (bad_magic) {
        sock.close();
        sock = make_rep(endpoint);
        return;
    }
    if (!send_multipart(sock, res.frames)) {
        sock.close();
        sock = make_rep(endpoint);
    }
}

void WorkerCpp::on_preload() {
    // PULL, no reply (reo-p §6). v0 no-op: drain + discard.
    (void) recv_multipart(preload_);
}

bool WorkerCpp::poll_once(int timeout_ms) {
    std::array<zmq::pollitem_t, 3> items = {{
        { (void *) management_.handle(), 0, ZMQ_POLLIN, 0 },
        { (void *) reop_.handle(), 0, ZMQ_POLLIN, 0 },
        { (void *) preload_.handle(), 0, ZMQ_POLLIN, 0 },
    }};
    try {
        zmq::poll(items.data(), items.size(), std::chrono::milliseconds(timeout_ms));
    } catch (const zmq::error_t & e) {
        // A signal (e.g. SIGTERM from the harness teardown) interrupts the poll syscall with
        // EINTR; cppzmq throws. Treat it as "no events" so serve_forever re-checks the stop flag
        // and exits cleanly instead of terminate()-ing through libggml's uncaught handler.
        if (e.num() == EINTR) { return true; }
        throw;
    }
    if (items[0].revents & ZMQ_POLLIN) { on_rep(management_, cfg_.management_endpoint); }
    if (items[1].revents & ZMQ_POLLIN) { on_rep(reop_, cfg_.reop_endpoint); }
    if (items[2].revents & ZMQ_POLLIN) { on_preload(); }
    return true;
}

void WorkerCpp::serve_forever(std::atomic<bool> * stop) {
    while (!stop || !stop->load()) {
        poll_once(250);
    }
}

void WorkerCpp::close() {
    if (!bound_) { return; }
    management_.close();
    reop_.close();
    preload_.close();
    unlink_stale(cfg_.management_endpoint);
    unlink_stale(cfg_.reop_endpoint);
    unlink_stale(cfg_.preload_endpoint);
    bound_ = false;
}

// -------------------- InprocReceiver (P5/P2i in-head thread) --------------------

InprocReceiver::InprocReceiver(zmq::context_t & ctx, WorkerCppConfig cfg, Handler handler)
    : ctx_(ctx), cfg_(std::move(cfg)), handler_(std::move(handler)) {}

InprocReceiver::~InprocReceiver() { stop(); }

void InprocReceiver::start() {
    if (started_) { return; }
    started_ = true;
    thread_ = std::thread([this] {
        // WorkerCpp created + bound + served + closed all ON THIS THREAD (sockets thread-affine).
        WorkerCpp w(ctx_, cfg_, std::move(handler_));
        w.bind();
        bound_.store(true);
        w.serve_forever(&stop_);
        w.close();
    });
}

void InprocReceiver::wait_bound() {
    while (!bound_.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
}

void InprocReceiver::stop() {
    if (!started_) { return; }
    stop_.store(true);
    if (thread_.joinable()) { thread_.join(); }
    started_ = false;
}

} // namespace profile
} // namespace ff
