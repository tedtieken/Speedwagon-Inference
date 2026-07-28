// SPDX-License-Identifier: MIT
// Speedwagon v0 — T15 §6.3 micro-overhead bench (ADVISORY perf baseline; not a ship gate).
//
// 6.3.1 seam per-intercept machinery: the CPU work the Seam callback performs per intercept,
//       EXCLUDING the remote wait — SoA assignment build (seam_build_assignments) + activation
//       view (seam_make_activation_view) + an in-process dispatch through a mock Scheduler that
//       returns immediately (EchoScheduler, ff_seam_mock.h). Reported p50/p95/max µs vs the
//       ~50 µs advisory framing.
// 6.3.2 telemetry publish: Scheduler::publish_telemetry over N calls with a LIVE bound PUB
//       socket (TelemetryPublisher, fire-and-forget, no subscriber). Reported p50/p95/max µs vs
//       the ~5 µs advisory framing.
//
// Distributions are reported, not just means; the targets are advisory framing, NEVER pass/fail.
//
//   test-ff-seam-bench   -> RESULT lines on stdout (always exit 0 unless the harness itself breaks)

#include "ff/dispatch.h"
#include "ff/seam.h"
#include "ff_seam_mock.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ff;

static uint64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static void report(const char * id, std::vector<double> & us, double advisory) {
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) { return us[(size_t)(p * (us.size() - 1))]; };
    std::printf("RESULT %s_n %zu\n", id, us.size());
    std::printf("RESULT %s_p50_us %.3f\n", id, pct(0.50));
    std::printf("RESULT %s_p95_us %.3f\n", id, pct(0.95));
    std::printf("RESULT %s_max_us %.3f\n", id, us.back());
    std::printf("RESULT %s_advisory_us %.1f\n", id, advisory);
}

int main() {
    // ---- 6.3.1: seam per-intercept machinery ----
    const int64_t n_tokens = 32, hidden = 64, top_k = 8;
    const int     n_experts = 256;
    SeamArchParams arch;
    arch.n_layers = 4; arch.n_routed_experts = n_experts; arch.router_top_k = (int) top_k;
    arch.hidden_dim = (int) hidden; arch.activation_dtype = GGML_TYPE_F32;

    ggml_init_params ip{ (size_t) 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, n_tokens);
    ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, top_k, n_tokens);
    for (int64_t i = 0; i < hidden * n_tokens; ++i) ((float *) act->data)[i] = 0.01f * (float) i;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < top_k; ++k) {
            ((int32_t *) topk->data)[t * top_k + k] = (int32_t) ((t + k) % n_experts);
            ((float *)   w->data)[t * top_k + k]    = 1.0f / (float) top_k;
        }
    }
    fftest::EchoScheduler echo;
    std::vector<float> out((size_t) n_tokens * hidden, 0.0f);

    // warm-up (JIT page faults / first-touch) then measure.
    {
        AssignmentArrays a; std::string tk; std::vector<uint8_t> st;
        for (int i = 0; i < 200; ++i) {
            seam_build_assignments(topk, w, arch, &a, &tk);
            ActivationView v = seam_make_activation_view(act, arch, st);
            ActivationBuffer ob; ob.data = out.data(); ob.capacity = out.size() * 4;
            echo.dispatch_layer(1, v, a, ob);
        }
    }
    const int N = 20000;
    std::vector<double> seam_us; seam_us.reserve(N);
    std::string tok;
    for (int i = 0; i < N; ++i) {
        AssignmentArrays a; std::vector<uint8_t> st;
        uint64_t t0 = now_ns();
        seam_validate_bounds(n_tokens, top_k, hidden, arch, &tok);
        seam_build_assignments(topk, w, arch, &a, &tok);
        ActivationView v = seam_make_activation_view(act, arch, st);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = out.size() * 4;
        echo.dispatch_layer(1, v, a, ob);
        uint64_t t1 = now_ns();
        seam_us.push_back((double) (t1 - t0) / 1000.0);
    }
    report("seam_per_intercept", seam_us, 50.0);
    ggml_free(ctx);

    // ---- 6.3.2: Scheduler::publish_telemetry over a live PUB socket ----
    zmq::context_t & zctx = net::process_context();
    // minimal valid plan (Planner ctor validates): 1 layer, no receivers, no assignments.
    PlacementPlan plan;
    plan.modes.assign(1, LayerMode::DECLINE);
    plan.expert_owner.assign(1, {});
    Planner planner(plan);
    DispatcherConfig dcfg;
    Dispatcher disp(zctx, {}, dcfg);        // empty receivers; never connect()ed
    TelemetryConfig tc; tc.endpoint = "ipc:///tmp/ff-t15-tel.sock";
    TelemetryPublisher pub(zctx, tc);
    pub.hello();
    Scheduler sched(planner, disp, &pub);

    TelemetryRecord rec;
    rec.layer_idx = 10; rec.n_tokens = (int) n_tokens; rec.n_assignments = (int) (n_tokens * top_k);
    rec.n_unique_experts_in_assignment = 24; rec.dispatcher_request_id = 1; rec.success = true;

    for (int i = 0; i < 2000; ++i) sched.publish_telemetry(rec);   // warm-up
    const int M = 20000;
    std::vector<double> tel_us; tel_us.reserve(M);
    for (int i = 0; i < M; ++i) {
        uint64_t t0 = now_ns();
        sched.publish_telemetry(rec);
        uint64_t t1 = now_ns();
        tel_us.push_back((double) (t1 - t0) / 1000.0);
    }
    report("telemetry_publish", tel_us, 5.0);
    pub.close();
    disp.close();

    std::printf("ALL PASS\n");
    return 0;
}
