// SPDX-License-Identifier: MIT
// Speedwagon v0 — the real Scheduler (v0spec §7; seam §5). todo-9 / T8.
//
// Behind the shipped ff::SchedulerIface (todo-8's boundary). Owns request-id identity
// and the partition; hands wire mechanics to the Dispatcher and placement to the
// Planner. request_id is a monotonic u64 assigned once per intercepted MoE op, shared
// across the intercept's fan-out, reused on the Dispatcher's timeout-retry (reo-p §5
// normative — the Dispatcher stamps it into every header). publish_telemetry is a
// fire-and-forget STUB in v0: it records in-process; the PUB channel is T10 (lesson-16:
// nothing here asserts T10 behavior).

#include "ff/dispatch.h"

#include <chrono>
#include <set>
#include <string>

namespace ff {

Scheduler::Scheduler(Planner & planner, Dispatcher & dispatcher, TelemetryPublisher * pub)
    : planner_(planner), dispatcher_(dispatcher), pub_(pub) {}

namespace {
uint64_t now_ns() {
    using namespace std::chrono;
    return (uint64_t) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
} // namespace

DispatchResult Scheduler::dispatch_layer(int layer_idx,
                                         const ActivationView & activation,
                                         const AssignmentArrays & assignments,
                                         ActivationBuffer & output_buffer) {
    // request_id: monotonic per session, one per intercept (counter starts at 1; 0 stays
    // "never assigned"). Assigned HERE (v0spec §7); the Dispatcher stamps it into every
    // fan-out header and reuses it verbatim on the retry.
    const uint64_t request_id = ++counter_;
    last_request_id_ = request_id;

    // Distinct ascending expert set for this intercept (hld D8: the Scheduler computes it
    // from the SoA and hands it to the publisher — the TelemetryRecord carries only the
    // count). Stashed so publish_telemetry (called by the Seam on the SUCCESS path) has it.
    {
        std::set<uint32_t> s(assignments.expert_id.begin(), assignments.expert_id.end());
        last_expert_ids_.assign(s.begin(), s.end());
    }

    std::vector<Planner::Part> parts;
    std::string token;
    DispatchResult dr;
    if (!planner_.lookup(layer_idx, assignments, &parts, &token)) {
        dr.success = false;
        dr.dispatcher_request_id = request_id;
        dr.failure_reason = "ff: " + token;
    } else {
        dr = dispatcher_.execute(request_id, layer_idx, activation, assignments, parts,
                                 output_buffer);
    }

    // Failure telemetry (hld D8/D12): the Seam aborts at step 8 on !dr.success and never
    // calls publish_telemetry, so the Scheduler emits the failure event itself (success=0
    // + failure_reason as frame 1). Success events flow through publish_telemetry below.
    if (pub_ && !dr.success) {
        TelemetryRecord rec;
        rec.layer_idx = layer_idx;
        rec.n_tokens = (int) activation.n_tokens;
        rec.n_assignments = (int) assignments.size();
        rec.n_unique_experts_in_assignment = (int) last_expert_ids_.size();
        rec.intercept_start_ns = now_ns();
        rec.intercept_end_ns = rec.intercept_start_ns;
        rec.dispatcher_request_id = dr.dispatcher_request_id;
        rec.retry_count = dr.retry_count;
        rec.success = false;
        rec.failure_reason = dr.failure_reason;
        pub_->publish(rec, last_expert_ids_);
    }
    return dr;
}

void Scheduler::publish_telemetry(const TelemetryRecord & record) {
    // In-process record (todo-8/9 observability surface) retained unconditionally.
    telemetry_.push_back(record);
    // The ff seam PUB channel (T10): fire-and-forget, borrowed publisher.
    if (pub_) { pub_->publish(record, last_expert_ids_); }
}

LayerMode Scheduler::get_layer_mode(int layer_idx) const {
    return planner_.layer_mode(layer_idx);
}

} // namespace ff
