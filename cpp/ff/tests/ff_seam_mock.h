// SPDX-License-Identifier: MIT
// Speedwagon v0 — test-side mock Schedulers implementing ff::SchedulerIface
// (todo-8 / T6, test-plan §C). zmq-free test infrastructure; the real Scheduler/
// Dispatcher is T8 (lesson-16 — this side only). NOT part of the ff_seam library.
#pragma once

#include "ff/seam.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace fftest {

// Records everything the Seam handed the Scheduler for a single dispatch_layer call.
struct DispatchCapture {
    int                   layer_idx = 0;
    int64_t               n_tokens = 0;
    int64_t               hidden_dim = 0;
    ggml_type             dtype = GGML_TYPE_F32;
    bool                  zero_copy = false;
    ff::AssignmentArrays  assignments;
    std::thread::id       thread_id;
    size_t                out_capacity = 0;
};

// EchoScheduler — copies the activation bytes into the output buffer (mock Dispatcher
// that echoes activations back as output; test-plan 4.3.8). Writes DIRECTLY into the
// graph tensor's storage (zero-copy receive — hld D7), so it exercises T8's write path.
struct EchoScheduler : ff::SchedulerIface {
    uint64_t next_request_id = 1;
    ff::DispatchResult dispatch_layer(int layer_idx, const ff::ActivationView & act,
                                      const ff::AssignmentArrays &,
                                      ff::ActivationBuffer & out) override {
        (void) layer_idx;
        ff::DispatchResult r;
        const size_t n = act.nbytes < out.capacity ? act.nbytes : out.capacity;
        if (out.data && act.data) { std::memcpy(out.data, act.data, n); }
        r.success = true;
        r.bytes_written = out.capacity;   // full output tensor written
        r.dispatcher_request_id = next_request_id++;
        r.retry_count = 0;
        return r;
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

// ZeroScheduler — all-zero output (legal; seam §4 step 8). Tests that zero rows are
// not treated as an error.
struct ZeroScheduler : ff::SchedulerIface {
    ff::DispatchResult dispatch_layer(int, const ff::ActivationView &,
                                      const ff::AssignmentArrays &,
                                      ff::ActivationBuffer & out) override {
        if (out.data) { std::memset(out.data, 0, out.capacity); }
        ff::DispatchResult r;
        r.success = true;
        r.bytes_written = out.capacity;
        r.dispatcher_request_id = 7;
        return r;
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

// ErrorScheduler — signals a fatal dispatch failure (success=false; seam §4 error
// handling). v0 has NO local-compute fallback.
struct ErrorScheduler : ff::SchedulerIface {
    ff::DispatchResult dispatch_layer(int, const ff::ActivationView &,
                                      const ff::AssignmentArrays &,
                                      ff::ActivationBuffer &) override {
        ff::DispatchResult r;
        r.success = false;
        r.failure_reason = "mock injected dispatch failure";
        return r;
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

// BytesUnreportedScheduler — writes a correct (echoed) output but reports
// bytes_written == 0 (the pre-T8 "unreported" convention). Under the todo-9 step-8
// tightening (a real Dispatcher always reports) this must now abort [seam_validate]
// (test-plan T-22). Its PN-6 defeat: restore the `!= 0` leniency in callback.cpp and
// this stops aborting.
struct BytesUnreportedScheduler : ff::SchedulerIface {
    ff::DispatchResult dispatch_layer(int, const ff::ActivationView & act,
                                      const ff::AssignmentArrays &,
                                      ff::ActivationBuffer & out) override {
        const size_t n = act.nbytes < out.capacity ? act.nbytes : out.capacity;
        if (out.data && act.data) { std::memcpy(out.data, act.data, n); }
        if (out.data && n < out.capacity) {
            std::memset((char *) out.data + n, 0, out.capacity - n);
        }
        ff::DispatchResult r;
        r.success = true;
        r.bytes_written = 0;              // the pre-T8 "unreported" report
        r.dispatcher_request_id = 1;
        return r;
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

// SlowEchoScheduler — injects latency (blocking-safe-context demonstration; 4.3.9).
struct SlowEchoScheduler : ff::SchedulerIface {
    int sleep_ms = 50;
    EchoScheduler echo;
    ff::DispatchResult dispatch_layer(int layer_idx, const ff::ActivationView & act,
                                      const ff::AssignmentArrays & as,
                                      ff::ActivationBuffer & out) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        return echo.dispatch_layer(layer_idx, act, as, out);
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

// RecordingScheduler — wraps any inner Scheduler; captures per-call metadata + the
// telemetry stream. The hot-path fields (layer_idx, shapes, SoA, thread id) are what
// the exec-level tests assert against live routing outputs.
struct RecordingScheduler : ff::SchedulerIface {
    ff::SchedulerIface *          inner = nullptr;
    std::vector<DispatchCapture>  calls;
    std::vector<ff::TelemetryRecord> telemetry;
    explicit RecordingScheduler(ff::SchedulerIface * in) : inner(in) {}
    ff::DispatchResult dispatch_layer(int layer_idx, const ff::ActivationView & act,
                                      const ff::AssignmentArrays & as,
                                      ff::ActivationBuffer & out) override {
        DispatchCapture c;
        c.layer_idx = layer_idx;
        c.n_tokens = act.n_tokens;
        c.hidden_dim = act.hidden_dim;
        c.dtype = act.dtype;
        c.zero_copy = act.contiguous_zero_copy;
        c.assignments = as;
        c.thread_id = std::this_thread::get_id();
        c.out_capacity = out.capacity;
        calls.push_back(c);
        return inner ? inner->dispatch_layer(layer_idx, act, as, out)
                     : ff::DispatchResult{};
    }
    void publish_telemetry(const ff::TelemetryRecord & r) override {
        telemetry.push_back(r);
        if (inner) { inner->publish_telemetry(r); }
    }
    ff::LayerMode get_layer_mode(int i) const override {
        return inner ? inner->get_layer_mode(i) : ff::LayerMode::INTERCEPT;
    }
};

// AbortSentinelScheduler — any dispatch_layer call is a test failure (proves an
// abort-before-dispatch path never reached the Scheduler). `called` is checked by the
// test after the run.
struct AbortSentinelScheduler : ff::SchedulerIface {
    std::atomic<int> called{0};
    ff::DispatchResult dispatch_layer(int, const ff::ActivationView &,
                                      const ff::AssignmentArrays &,
                                      ff::ActivationBuffer &) override {
        called.fetch_add(1);
        ff::DispatchResult r;
        r.success = true;  // still return a value; the test asserts called==0
        return r;
    }
    void publish_telemetry(const ff::TelemetryRecord &) override {}
    ff::LayerMode get_layer_mode(int) const override { return ff::LayerMode::INTERCEPT; }
};

} // namespace fftest
