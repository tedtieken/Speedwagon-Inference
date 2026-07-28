// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. Declared "scaffolding not product surface"
// at the todo-20 closeout (parkinglot T20 proposal 4, 2026-07-06; built by todo-21). The v0
// product worker is python/ff_worker; this profiling apparatus is banked, not a deployed path.
// (tech-debt C-7/C-8, 2026-07-08.)
// Speedwagon — ff-worker-cpp: a C++ REOP worker (the T21 P2/P4 transport instrument + a
// C++-ff-worker backlog prototype). Single-thread poller over three sockets mirroring the Python
// Receiver's socket model (management REP / reop REP / preload PULL; options-before-bind, reo-p
// §7). Wraps a ff::profile::Handler (null or kcpp). NOT a spec-complete Receiver (documented
// non-goal: no Builder/describe schema completeness / preload semantics beyond discard).
#pragma once

#include "ff/profile_handlers.h"

#include <zmq.hpp>

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace ff {
namespace profile {

struct WorkerCppConfig {
    std::string management_endpoint;
    std::string reop_endpoint;
    std::string preload_endpoint;
};

class WorkerCpp {
public:
    WorkerCpp(zmq::context_t & ctx, WorkerCppConfig cfg, Handler handler);

    // Options-before-bind on all three sockets; unlink stale ipc paths first (reo-p §7).
    void bind();

    // Poll the three sockets once (timeout_ms). Dispatches any ready socket to the handler.
    // Returns true (always) — the caller decides when to stop.
    bool poll_once(int timeout_ms);

    // Serve until *stop becomes true (250 ms poll tick honors the flag promptly).
    void serve_forever(std::atomic<bool> * stop);

    void close();

private:
    void on_rep(zmq::socket_t & sock, const std::string & endpoint);  // mgmt/reop
    void on_preload();
    zmq::socket_t make_rep(const std::string & endpoint);
    zmq::socket_t make_pull(const std::string & endpoint);
    static void unlink_stale(const std::string & endpoint);

    zmq::context_t & ctx_;
    WorkerCppConfig cfg_;
    Handler handler_;
    zmq::socket_t management_;
    zmq::socket_t reop_;
    zmq::socket_t preload_;
    bool bound_ = false;
};

// InprocReceiver — the T21 P5/P2i in-head receiver thread (hld D-b). Owns a WorkerCpp on a
// std::thread; bind()+serve()+close() all run on that ONE thread (zmq sockets are thread-affine).
// The SAME WorkerCpp / Handler code as ff-worker-cpp serves the leg — "same worker code on both
// legs" holds by construction (D-b). For the inproc:// scheme the ctx MUST be the process context
// the Dispatcher uses (ff::net::process_context()); ipc:// works on any ctx. Bind happens before
// the Dispatcher connects (inproc requires bind-before-connect): start() then wait_bound().
//
// The Dispatcher / Seam / Scheduler hot path is UNTOUCHED — this is a bare endpoint the facts file
// points a receiver at; ε (the inproc hop) is bounded by the U-7 microbench and carried in the
// algebra, never folded into a dispatch-path branch.
class InprocReceiver {
public:
    InprocReceiver(zmq::context_t & ctx, WorkerCppConfig cfg, Handler handler);
    ~InprocReceiver();

    void start();        // spawn the thread: bind → set bound → serve_forever(&stop_)
    void wait_bound();   // block until the WorkerCpp has bound its three sockets
    void stop();         // set stop, join (idempotent)

private:
    zmq::context_t &  ctx_;
    WorkerCppConfig   cfg_;
    Handler           handler_;
    std::thread       thread_;
    std::atomic<bool> stop_{ false };
    std::atomic<bool> bound_{ false };
    bool              started_ = false;
};

} // namespace profile
} // namespace ff
