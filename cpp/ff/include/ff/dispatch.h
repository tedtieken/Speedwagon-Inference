// SPDX-License-Identifier: MIT
// Speedwagon v0 — the REOP dispatch stack (Planner + Dispatcher + Scheduler). todo-9 / T8.
//
// This is the "above the libllama line" side of the ff dispatch boundary (ADR-004
// material, arch §1): it lives in ff_core (executable-side, zmq-linked) and is injected
// into the Seam through the shipped ff::seam_install(..., SchedulerIface*) borrowed
// pointer. libllama never sees a zmq symbol.
//
// Owner spec: v0spec §7 (Scheduler), §8 (Dispatcher), §9 (Planner); wire authority
// reo-p_v0_v8 §5/§7/§8/§10 (hld D5–D10, transcribed verbatim in the .cpp comments).
//
// Threading (arch §3): the Dispatcher's sockets are THREAD-AFFINE — connect(),
// execute(), and close() are all called by the SAME thread (the llama_decode caller,
// which runs the Seam callback post-synchronize; one intercept in flight, v0 concurrency
// model). connect() must be called on the thread that will call execute()/close().
// T10's plan-sync REP thread must NOT provision these sockets — that hand-off is T10's
// design (lesson-16: this header states OUR rule; it does not design T10's wiring).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>

#include "ff/seam.h"      // LayerMode, DispatchResult, TelemetryRecord, ActivationView,
                          // AssignmentArrays, ActivationBuffer, SchedulerIface
#include <zmq.hpp>        // zmq::context_t (ff_core publishes the cppzmq include dir)

namespace ff {

// A Receiver's three bind endpoints (reo-p §1). `name` is the Receiver's identity for
// panic messages / logs.
struct ReceiverEndpoints {
    std::string name;
    std::string management;   // describe (REQ<->REP)
    std::string reop;         // expert_compute (REQ<->REP)
    std::string preload;      // preload (PUSH->PULL); opened but unused in v0
};

// The static placement plan (injected by tests now; T10's Builder later). The receiver
// vector's ORDER IS the recombine order (reo-p §7 mandate — hld D9).
struct PlacementPlan {
    std::vector<ReceiverEndpoints> receivers;      // order == recombine order
    std::vector<LayerMode>         modes;          // size n_layers (get_layer_mode)
    // layer_idx -> (expert_id -> receiver index into `receivers`)
    std::vector<std::unordered_map<uint32_t, size_t>> expert_owner;
};

// ---------------------------------------------------------------------------
// Planner (v0spec §9): static lookup, no synchronization. Construction validates.
// ---------------------------------------------------------------------------
class Planner {
public:
    // Validates the plan; throws std::runtime_error(token) on: a `dynamic`/`DYNAMIC`
    // mode, an expert owned by an out-of-range receiver index, or a modes/expert_owner
    // size disagreement — token "[plan_invalid] ...".
    explicit Planner(PlacementPlan plan);

    struct Part {
        size_t              receiver;             // index into plan.receivers
        std::vector<size_t> assignment_indices;   // rows of AssignmentArrays, WIRE order
    };

    // Partition the assignment SoA rows by owning receiver for `layer_idx`, preserving
    // wire order within each receiver (index-filter, never re-sort). The three SoA lengths
    // must agree; a mismatch fails before ownership lookup. Returns only receivers with >= 1
    // assignment, in plan-receiver order. Every expert must resolve; an unowned expert -> false
    // + "[disp_no_receiver_for_expert]".
    bool lookup(int layer_idx, const AssignmentArrays & a,
                std::vector<Part> * out, std::string * token) const;

    LayerMode layer_mode(int layer_idx) const;    // O(1); DECLINE-ish default OOR
    const PlacementPlan & plan() const { return plan_; }
    size_t n_receivers() const { return plan_.receivers.size(); }

private:
    PlacementPlan plan_;
};

// ---------------------------------------------------------------------------
// Dispatcher (v0spec §8; reo-p §7/§8/§10): REOP client, wire mechanics only.
// ---------------------------------------------------------------------------
struct DispatcherConfig {
    int intercept_timeout_ms = 5000;   // per-intercept deadline budget (spec OQ1)
    int sndtimeo_ms          = 100;    // ZMQ_SNDTIMEO (reo-p §7 lower bound 10ms)
    int rcvtimeo_ms          = 5000;   // ZMQ_RCVTIMEO per-socket backstop
};

class Dispatcher {
public:
    Dispatcher(zmq::context_t & ctx, std::vector<ReceiverEndpoints> receivers,
               DispatcherConfig cfg);
    ~Dispatcher();

    // Open REQ/REQ/PUSH per receiver, ALL options set BEFORE connect (reo-p §7).
    // Thread-affine: call on the thread that will call execute()/close().
    void connect();

    // Execute one intercept: zero-fill `out`, build+send per-receiver requests
    // (zero-copy activation), deadline-poll, validate, retry-once-on-timeout,
    // recombine in plan-receiver order. Never abort()s — a panic returns
    // DispatchResult{success=false, failure_reason="ff: [token] ..."}.
    // `request_id` is stamped into every header; reused verbatim on the retry.
    DispatchResult execute(uint64_t request_id, int layer_idx,
                           const ActivationView & activation,
                           const AssignmentArrays & assignments,
                           const std::vector<Planner::Part> & parts,
                           ActivationBuffer & out);

    // Readiness probe (live harness): one describe REQ on a receiver's MANAGEMENT
    // socket; validates header + frame shape + UTF-8 decodability only (spec OQ3, no
    // YAML parse). Returns true on a well-formed non-error describe response.
    bool describe_probe(size_t receiver, int timeout_ms, std::string * err);

    // Readiness with tolerance (SI-039/D-262 (tolerant describe readiness probe)): describe_probe in a loop bounded by a TOTAL
    // `deadline_ms`, each attempt using `probe_timeout_ms` as its recv window. A describe reply
    // slower than any single window (large loaded-expert inventories cost seconds) is caught as
    // long as it arrives before the deadline. Returns true once a well-formed describe returns;
    // false if the deadline elapses.
    bool describe_probe_ready(size_t receiver, int probe_timeout_ms,
                              long long deadline_ms, std::string * err);

    void close();                       // idempotent; LINGER=0, owning thread
    bool connected() const;

    // Test-only observability (4.4.9): each per-receiver part that execute() builds+sends
    // is appended to `sink` as (receiver index, request_id), in send order — borrowed;
    // nullptr disables (zero hot-path cost when unused; not set on the production path).
    // Lets the live split-lane leg (T-26) witness per-receiver hotness AND the single
    // shared request_id across a fan-out at the wire-build level, no wire instrumentation.
    struct PartObservation { size_t receiver; uint64_t request_id; };
    void observe_parts(std::vector<PartObservation> * sink);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// TelemetryPublisher (wire §4 / hld D8): PUB socket, never blocks. Created + bound +
// used + closed on ONE thread (the inference/decode thread — arch §3). Defined in
// telemetry.cpp. The Scheduler borrows it (nullptr = the todo-9 in-process-only stub).
// ---------------------------------------------------------------------------
struct TelemetryConfig {
    std::string endpoint;
    int         sndhwm = 1000;   // wire §4 normative HWM (production never overrides)
};

class TelemetryPublisher {
public:
    TelemetryPublisher(zmq::context_t & ctx, TelemetryConfig cfg);
    ~TelemetryPublisher();

    void     hello();                                   // seq 0 + wall clock
    void     publish(const TelemetryRecord & record,
                     const std::vector<uint32_t> & expert_ids_sorted);
    uint64_t seq() const;                               // next seq to assign; starts 1
    uint64_t published() const;                         // count of publish() calls attempted
    void     close();                                   // idempotent, LINGER=0, own thread
    bool     getsockopt_sndhwm(int * out) const;        // structural test surface (FFSW-D1)
    bool     bound() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Scheduler (v0spec §7; seam §5): identity + partition + telemetry.
// ---------------------------------------------------------------------------
class Scheduler final : public SchedulerIface {
public:
    // pub is borrowed (nullptr default = todo-9 in-process-only stub behavior).
    Scheduler(Planner & planner, Dispatcher & dispatcher, TelemetryPublisher * pub = nullptr);

    DispatchResult dispatch_layer(int layer_idx,
                                  const ActivationView & activation,
                                  const AssignmentArrays & assignments,
                                  ActivationBuffer & output_buffer) override;
    void      publish_telemetry(const TelemetryRecord & record) override;  // PUB (when pub_ set)
    LayerMode get_layer_mode(int layer_idx) const override;

    // Observability surface (4.4.9 / 4.4.7 stub):
    uint64_t last_request_id() const { return last_request_id_; }
    const std::vector<TelemetryRecord> & telemetry_log() const { return telemetry_; }

private:
    Planner &                    planner_;
    Dispatcher &                 dispatcher_;
    TelemetryPublisher *         pub_ = nullptr;   // borrowed
    std::vector<uint32_t>        last_expert_ids_; // distinct ascending set of last dispatch
    uint64_t                     counter_ = 0;   // monotonic; 0 == "never assigned"
    uint64_t                     last_request_id_ = 0;
    std::vector<TelemetryRecord> telemetry_;
};

// Socket configuration (reo-p §7 "Required socket options"), applied BEFORE connect.
// Exposed so the structural options test (T-19) getsockopt-asserts the exact function
// the Dispatcher uses — not a re-implementation.
void configure_dispatcher_req(zmq::socket_t & s, const DispatcherConfig & cfg);
void configure_dispatcher_push(zmq::socket_t & s);

// Build the zero-copy activation frame (reo-p §8): a zmq::message_t wrapping `data`
// with a NON-freeing deallocator (the ggml tensor / staging buffer owns the memory,
// and outlives the synchronous callback by construction). The deallocator captures
// nothing (Trap 7). Exposed for the structural zero-copy test (T-18).
zmq::message_t make_activation_frame(const void * data, size_t nbytes);

// One zmq context per process (arch §3). Lazy singleton; the Dispatcher borrows it.
namespace net { zmq::context_t & process_context(); }

} // namespace ff
