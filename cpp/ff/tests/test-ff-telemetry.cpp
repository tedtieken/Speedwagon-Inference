// SPDX-License-Identifier: MIT
// Speedwagon v0 — TelemetryPublisher structure + loss observability (todo-11 / T10, Phase D).
//
// FFSW-D1 production-ctor getsockopt (SNDHWM 1000, bound, PUB functional).
// FFSW-D2 hello-then-events ordering + seq monotonic from 1; success + failure events.
// FFSW-D3 forced HWM (sndhwm=8): publish never blocks (time-boxed), gaps observed, the
//         publisher-side count is unaffected by drops.
// FFSW-D4 malformed-event session impact: publish is fire-and-forget with no feedback path.

#include "ff_ffsw_test_util.h"
#include "ff/dispatch.h"

#include <zmq.hpp>

#include <chrono>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace fftest;
using namespace ff::ffsw;

static std::string short_ipc(const std::string & leaf) {
    return "ipc:///tmp/fftel-" + std::to_string(getpid()) + "-" + leaf + ".sock";
}

// Receive all currently-available multipart messages on a SUB into decoded events.
static std::vector<EventWire> drain_sub(zmq::socket_t & sub, int idle_ms) {
    std::vector<EventWire> out;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(idle_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        zmq::pollitem_t item{ (void *) sub.handle(), 0, ZMQ_POLLIN, 0 };
        zmq::poll(&item, 1, std::chrono::milliseconds(20));
        if (!(item.revents & ZMQ_POLLIN)) { continue; }
        std::vector<std::vector<uint8_t>> frames;
        zmq::message_t f0; (void) sub.recv(f0, zmq::recv_flags::none);
        frames.emplace_back((const uint8_t *) f0.data(), (const uint8_t *) f0.data() + f0.size());
        while (f0.more()) { (void) sub.recv(f0, zmq::recv_flags::none);
            frames.emplace_back((const uint8_t *) f0.data(), (const uint8_t *) f0.data() + f0.size()); }
        EventWire e; bool is_hello = false;
        if (unpack_telemetry(views(frames), &e, &is_hello)) {
            if (!is_hello) { out.push_back(e); }
        }
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(idle_ms);
    }
    return out;
}

static ff::TelemetryRecord rec(int layer, uint64_t rid, bool ok, const char * reason = "") {
    ff::TelemetryRecord r;
    r.layer_idx = layer; r.n_tokens = 1; r.n_assignments = 4; r.n_unique_experts_in_assignment = 4;
    r.dispatcher_request_id = rid; r.success = ok; r.failure_reason = reason;
    return r;
}

int main() {
    zmq::context_t & ctx = ff::net::process_context();

    // -------------------- FFSW-D1: production ctor structure --------------------
    {
        ff::TelemetryConfig cfg; cfg.endpoint = short_ipc("d1");   // default sndhwm=1000
        ff::TelemetryPublisher pub(ctx, cfg);
        FF_CHECK(pub.bound(), "FFSW-D1: publisher bound");
        int hwm = -1;
        FF_CHECK(pub.getsockopt_sndhwm(&hwm) && hwm == 1000, "FFSW-D1: SNDHWM == 1000 on production path");
        FF_CHECK(pub.seq() == 1, "FFSW-D1: first event seq starts at 1");
        pub.close();
    }

    // -------------------- FFSW-D2: hello-then-events, seq monotonic, success+failure --------------------
    {
        std::string ep = short_ipc("d2");
        ff::TelemetryConfig cfg; cfg.endpoint = ep;
        ff::TelemetryPublisher pub(ctx, cfg);
        zmq::socket_t sub(ctx, zmq::socket_type::sub);
        sub.set(zmq::sockopt::subscribe, "");
        sub.connect(ep);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));  // slow-joiner settle

        pub.hello();
        std::vector<uint32_t> ids = { 0, 1, 2, 3 };
        pub.publish(rec(1, 100, true), ids);
        pub.publish(rec(2, 101, false, "ff: [disp_panic_timeout]"), {});
        std::vector<uint32_t> maxids; for (uint32_t i = 0; i < 4096; ++i) maxids.push_back(i);
        pub.publish(rec(1, 102, true), maxids);
        pub.publish(rec(1, 103, true), {});   // zero expert tail

        // receive hello + events
        std::vector<uint32_t> got_seq; std::vector<EventWire> events;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
        bool saw_hello = false; bool hello_first = false; bool any_event = false;
        while (std::chrono::steady_clock::now() < deadline && events.size() < 4) {
            zmq::pollitem_t item{ (void *) sub.handle(), 0, ZMQ_POLLIN, 0 };
            zmq::poll(&item, 1, std::chrono::milliseconds(50));
            if (!(item.revents & ZMQ_POLLIN)) { continue; }
            std::vector<std::vector<uint8_t>> frames;
            zmq::message_t f0; (void) sub.recv(f0, zmq::recv_flags::none);
            frames.emplace_back((const uint8_t *) f0.data(), (const uint8_t *) f0.data() + f0.size());
            while (f0.more()) { (void) sub.recv(f0, zmq::recv_flags::none);
                frames.emplace_back((const uint8_t *) f0.data(), (const uint8_t *) f0.data() + f0.size()); }
            EventWire e; bool is_hello = false;
            if (unpack_telemetry(views(frames), &e, &is_hello)) {
                if (is_hello) { saw_hello = true; if (!any_event) { hello_first = true; } }
                else { any_event = true; events.push_back(e); got_seq.push_back((uint32_t) e.seq); }
            }
        }
        FF_CHECK(saw_hello, "FFSW-D2: hello observed (seq 0) on a fresh session");
        FF_CHECK(hello_first, "FFSW-D2: hello precedes the first event");
        FF_CHECK(events.size() == 4, "FFSW-D2: all 4 events received (no HWM pressure)");
        bool mono = true; for (size_t i = 1; i < got_seq.size(); ++i) if (got_seq[i] <= got_seq[i - 1]) mono = false;
        FF_CHECK(mono && !got_seq.empty() && got_seq[0] == 1, "FFSW-D2: seq monotonic starting at 1");
        // success/failure frame-1 presence
        bool ok_fields = true;
        for (const EventWire & e : events) {
            if (e.dispatcher_request_id == 101) {
                if (e.success != 0 || e.failure_reason.empty()) ok_fields = false;   // failure has reason
            } else if (e.success != 1 || !e.failure_reason.empty()) {
                ok_fields = false;   // success has no reason
            }
            if (e.dispatcher_request_id == 102 && e.expert_ids.size() != 4096) ok_fields = false;
            if (e.dispatcher_request_id == 103 && !e.expert_ids.empty()) ok_fields = false;
        }
        FF_CHECK(ok_fields, "FFSW-D2: failure event carries reason iff success==0; zero/max expert tails intact");
        sub.close();
        pub.close();
    }

    // -------------------- FFSW-D3: forced HWM -> observable gaps, never blocks --------------------
    {
        std::string ep = short_ipc("d3");
        ff::TelemetryConfig cfg; cfg.endpoint = ep; cfg.sndhwm = 8;   // test knob (production never overrides)
        ff::TelemetryPublisher pub(ctx, cfg);
        zmq::socket_t sub(ctx, zmq::socket_type::sub);
        sub.set(zmq::sockopt::subscribe, "");
        sub.set(zmq::sockopt::rcvhwm, 8);
        sub.connect(ep);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));

        const int ROUNDS = 8, PER = 50, N = ROUNDS * PER;   // 400 publishes
        std::vector<uint32_t> ids = { 0, 1 };
        std::vector<EventWire> got;
        auto t0 = std::chrono::steady_clock::now();
        uint64_t rid = 200;
        // Each round publishes a burst LARGER than the HWM without draining (so the tail of
        // the burst drops), then drains only the buffered head. Across rounds the received
        // seqs jump -> the stream is gappy (loss genuinely engaged, lesson-20(a)). Every
        // publish is non-blocking.
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < PER; ++j) { pub.publish(rec(1, rid++, true), ids); }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));  // let the IO thread settle
            for (const EventWire & e : drain_sub(sub, 60)) { got.push_back(e); }
        }
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        FF_CHECK(elapsed < 4000, "FFSW-D3: bursty non-blocking publishes complete quickly (never blocks)");
        FF_CHECK(pub.published() == (uint64_t) N, "FFSW-D3: publisher-side count == N regardless of drops");

        bool gap = false, incr = true;
        for (size_t i = 1; i < got.size(); ++i) {
            if (got[i].seq <= got[i - 1].seq) incr = false;
            if (got[i].seq > got[i - 1].seq + 1) gap = true;
        }
        std::fprintf(stderr, "FFSW-D3: received %zu of %d events (HWM 8); gap_observed=%d\n",
                     got.size(), N, (int) gap);
        FF_CHECK(got.size() < (size_t) N, "FFSW-D3: HWM pressure dropped some events (loss engaged)");
        FF_CHECK(incr, "FFSW-D3: received seqs strictly increasing (gappy but ordered)");
        FF_CHECK(gap, "FFSW-D3: >=1 seq gap observed (the default drop behavior IS reached)");
        sub.close();
        pub.close();
    }

    // -------------------- FFSW-D4: malformed-event has no session-side feedback --------------------
    {
        // Structural: publish returns void and cannot propagate a failure into a
        // DispatchResult (fire-and-forget). Publishing to a bound PUB with no subscriber
        // simply drops; the call still increments the internal count and returns.
        std::string ep = short_ipc("d4");
        ff::TelemetryConfig cfg; cfg.endpoint = ep;
        ff::TelemetryPublisher pub(ctx, cfg);
        for (int i = 0; i < 10; ++i) { pub.publish(rec(1, (uint64_t) i, true), { 0 }); }
        FF_CHECK(pub.published() == 10, "FFSW-D4: publish is fire-and-forget (no feedback path)");
        pub.close();
    }

    if (g_failures == 0) { std::printf("test-ff-telemetry: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-telemetry: %d FAILURES\n", g_failures);
    return 1;
}
