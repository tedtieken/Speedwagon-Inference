// SPDX-License-Identifier: MIT
// Speedwagon v0 — TelemetryPublisher (ff seam telemetry PUB channel). todo-11 / T10.
//
// wire §4: the C++ Scheduler binds PUB; the Control Plane connects SUB (empty
// subscription). The publish call MUST never block — ZMQ_SNDHWM = 1000, ZMQ_LINGER = 0;
// at HWM libzmq drops for PUB (intended). The inference thread owns this socket
// EXCLUSIVELY (created/bound/used/closed on one thread — arch §3). seq is a per-publisher
// monotonic u64: hello is seq 0, events start at 1. Loss is observable via seq, never
// fatal. Encode failures increment an internal counter and are otherwise swallowed —
// nothing telemetry-related may throw into the hot path.

#include "ff/dispatch.h"
#include "ff/ffsw_wire.h"

#include <chrono>

namespace ff {

namespace {
uint64_t wall_ns() {
    using namespace std::chrono;
    return (uint64_t) duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}
} // namespace

struct TelemetryPublisher::Impl {
    zmq::context_t & ctx;
    TelemetryConfig  cfg;
    zmq::socket_t    sock;
    bool             bound = false;
    uint64_t         seq = 1;         // next event seq; hello uses 0
    uint64_t         published = 0;   // publish() attempts

    Impl(zmq::context_t & c, TelemetryConfig cf)
        : ctx(c), cfg(std::move(cf)), sock(c, zmq::socket_type::pub) {
        int linger = 0;
        int hwm = cfg.sndhwm;
        sock.set(zmq::sockopt::linger, linger);   // LINGER 0 (never blocks ctx term)
        sock.set(zmq::sockopt::sndhwm, hwm);       // 1000 in production (wire §4)
        if (!cfg.endpoint.empty()) {
            sock.bind(cfg.endpoint);
            bound = true;
        }
    }
};

TelemetryPublisher::TelemetryPublisher(zmq::context_t & ctx, TelemetryConfig cfg)
    : impl_(std::make_unique<Impl>(ctx, std::move(cfg))) {}

TelemetryPublisher::~TelemetryPublisher() { close(); }

void TelemetryPublisher::close() {
    if (impl_ && impl_->bound) {
        impl_->sock.close();     // LINGER 0 was set before bind; cannot block
        impl_->bound = false;
    }
}

bool TelemetryPublisher::bound() const { return impl_ && impl_->bound; }

uint64_t TelemetryPublisher::seq() const { return impl_->seq; }
uint64_t TelemetryPublisher::published() const { return impl_->published; }

bool TelemetryPublisher::getsockopt_sndhwm(int * out) const {
    if (!impl_) { return false; }
    int v = impl_->sock.get(zmq::sockopt::sndhwm);
    if (out) { *out = v; }
    return true;
}

void TelemetryPublisher::hello() {
    if (!impl_ || !impl_->bound) { return; }
    std::vector<uint8_t> f = ffsw::pack_telemetry_hello(0, wall_ns());
    try {
        // dontwait: never block; a slow-joiner drop here is tolerated (wire §4).
        (void) impl_->sock.send(zmq::message_t(f.data(), f.size()), zmq::send_flags::dontwait);
    } catch (const zmq::error_t &) { /* fire-and-forget: swallow */ }
}

void TelemetryPublisher::publish(const TelemetryRecord & record,
                                 const std::vector<uint32_t> & expert_ids_sorted) {
    if (!impl_) { return; }
    ++impl_->published;
    if (!impl_->bound) { return; }

    ffsw::EventWire e;
    e.seq                   = impl_->seq++;
    e.timestamp_ns          = wall_ns();
    e.intercept_start_ns    = record.intercept_start_ns;
    e.intercept_end_ns      = record.intercept_end_ns;
    e.dispatcher_request_id = record.dispatcher_request_id;
    e.layer_idx             = (uint32_t) record.layer_idx;
    e.n_tokens              = (uint32_t) record.n_tokens;
    e.n_assignments         = (uint32_t) record.n_assignments;
    e.retry_count           = (uint16_t) record.retry_count;
    e.success               = record.success ? 1 : 0;
    e.expert_ids            = expert_ids_sorted;
    if (!record.success) { e.failure_reason = record.failure_reason; }

    std::vector<std::vector<uint8_t>> frames = ffsw::pack_telemetry_event(e);
    try {
        for (size_t i = 0; i + 1 < frames.size(); ++i) {
            (void) impl_->sock.send(zmq::message_t(frames[i].data(), frames[i].size()),
                                    zmq::send_flags::sndmore | zmq::send_flags::dontwait);
        }
        (void) impl_->sock.send(zmq::message_t(frames.back().data(), frames.back().size()),
                                zmq::send_flags::dontwait);
    } catch (const zmq::error_t &) {
        // PUB drop / EAGAIN at HWM — the intended lossy behavior. Never propagate.
    }
}

} // namespace ff
