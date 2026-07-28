// SPDX-License-Identifier: MIT
// Speedwagon v0 — reason-prefix PRODUCER test (rename-ff gap-fix, Opus M1).
//
// The FFSW/REOP failure-reason token prefix is normatively "ff: [token] ..."
// (D-337 (metadata namespace dual-read window),
// "our local wire vocabulary"). The golden wire vectors (ffsw_vectors.txt) and the
// telemetry test previously pinned that string as a HARD-CODED fixture value — nothing
// ever called the real reason CONSTRUCTORS, so a producer that emitted a different prefix
// (e.g. a stale "frankenfence: ") would ship undetected while every round-trip/codec test
// stayed green. This test closes that blind spot: it invokes each of the three live
// concatenation-built reason producers and asserts the emitted prefix directly.
//
//   1. ff::ffsw::reject_reason()            — the FFSW plan_ack REP reject reason.
//   2. Dispatcher::execute() panic path     — the REOP DispatchResult failure_reason.
//   3. Scheduler::dispatch_layer() miss     — the REOP DispatchResult failure_reason.
//
// Mutation audit: reverting any one producer to "frankenfence: " REDs exactly its case.
// Plain-assert binary; links ff_core only (no llama, no live sockets).

#include "ff/ffsw_wire.h"
#include "ff/dispatch.h"

#include "ggml.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace ff;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
} while (0)

// The one normative prefix. Kept as a single literal so the assertion cannot drift.
static const char * kReasonPrefix = "ff: ";

static bool has_prefix(const std::string & s, const char * pfx) {
    return s.rfind(pfx, 0) == 0;
}

// -- Producer 1: ff::ffsw::reject_reason (ffsw_wire.cpp) ----------------------
static void p1_reject_reason() {
    ffsw::ValidateResult r;
    r.ok = false;
    r.token = "[ffsw_bad_magic]";
    r.reason = "nope";
    std::string out = ffsw::reject_reason(r);
    CHECK(has_prefix(out, kReasonPrefix),
          "P1: reject_reason() emits the 'ff: ' prefix");
    CHECK(out == "ff: [ffsw_bad_magic] nope",
          "P1: reject_reason() full string matches the committed ack_rej wire vector");
}

// -- Producer 2: Dispatcher::execute panic (dispatcher.cpp) -------------------
// execute() before connect() hits the panic lambda's very first branch
// ([disp_not_connected]) — the same lambda that builds every dispatcher failure_reason.
static void p2_dispatcher_panic() {
    zmq::context_t ctx(1);
    std::vector<ReceiverEndpoints> recv(1);
    recv[0].name = "R0";
    recv[0].management = "ipc:///tmp/ffrp_m0";
    recv[0].reop       = "ipc:///tmp/ffrp_r0";
    recv[0].preload    = "ipc:///tmp/ffrp_p0";
    Dispatcher disp(ctx, recv, DispatcherConfig{});

    std::vector<float> act(4, 0.0f);
    ActivationView v;
    v.data = act.data(); v.nbytes = act.size() * 4;
    v.dtype = GGML_TYPE_F32; v.n_tokens = 1; v.hidden_dim = 4;
    v.contiguous_zero_copy = true;

    AssignmentArrays a;   // empty is fine — the !connected branch fires first.
    std::vector<Planner::Part> parts;
    ActivationBuffer out;

    DispatchResult dr = disp.execute(1, 1, v, a, parts, out);
    CHECK(!dr.success, "P2: execute()-before-connect panics");
    CHECK(has_prefix(dr.failure_reason, kReasonPrefix),
          "P2: Dispatcher panic failure_reason emits the 'ff: ' prefix");
}

// -- Producer 3: Scheduler::dispatch_layer planner-miss (scheduler.cpp) -------
// An assignment referencing an expert no receiver owns -> planner.lookup() returns false ->
// the Scheduler builds failure_reason directly (never touching the Dispatcher), so no
// sockets/connect are needed.
static void p3_scheduler_miss() {
    zmq::context_t ctx(1);
    std::vector<ReceiverEndpoints> recv(1);
    recv[0].name = "R0";
    recv[0].management = "ipc:///tmp/ffrp_sm0";
    recv[0].reop       = "ipc:///tmp/ffrp_sr0";
    recv[0].preload    = "ipc:///tmp/ffrp_sp0";

    PlacementPlan plan;
    plan.receivers = recv;
    plan.modes = { LayerMode::DECLINE, LayerMode::INTERCEPT };
    plan.expert_owner.assign(2, {});
    plan.expert_owner[1] = {{0, 0}};   // layer 1 intercept; only expert 0 owned.

    Planner planner(plan);
    Dispatcher disp(ctx, recv, DispatcherConfig{});   // never connected — miss path skips it
    Scheduler sched(planner, disp, nullptr);

    // expert 9 is unowned -> lookup miss -> "[disp_no_receiver_for_expert]".
    std::vector<float> act(4, 0.0f);
    ActivationView v;
    v.data = act.data(); v.nbytes = act.size() * 4;
    v.dtype = GGML_TYPE_F32; v.n_tokens = 1; v.hidden_dim = 4;
    v.contiguous_zero_copy = true;

    AssignmentArrays a;
    a.token_idx.push_back(0);
    a.expert_id.push_back(9);
    a.weight.push_back(1.0f);

    ActivationBuffer out;
    DispatchResult dr = sched.dispatch_layer(1, v, a, out);
    CHECK(!dr.success, "P3: scheduler planner-miss fails");
    CHECK(has_prefix(dr.failure_reason, kReasonPrefix),
          "P3: Scheduler failure_reason emits the 'ff: ' prefix");
}

int main() {
    p1_reject_reason();
    p2_dispatcher_panic();
    p3_scheduler_miss();
    if (g_failures == 0) {
        std::printf("test-ff-reason-prefix: ALL PASS (3 producers pinned to 'ff: ')\n");
        return 0;
    }
    std::fprintf(stderr, "test-ff-reason-prefix: %d FAILURE(S)\n", g_failures);
    return 1;
}
