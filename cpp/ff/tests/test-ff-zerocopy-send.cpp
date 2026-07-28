// SPDX-License-Identifier: MIT
// Speedwagon v0 — T15 §6.1 zero-copy SEND verification (advisory perf baseline).
//
// reo-p §8: the Dispatcher's send path wraps the activation with a NON-freeing deallocator
// (the ggml tensor / staging buffer owns the bytes and outlives the synchronous callback), so
// NO copy of the activation payload happens on the send. T-18 (test-ff-dispatch) already pins
// pointer identity; this adds the piece T-18 and the T14 ASan run do NOT cover — an ACTUAL
// allocation counter, via test-target-only link wrapping (-Wl,--wrap=malloc,...), proving the
// SEND WINDOW makes ZERO payload-sized heap allocations. §6.1.2 (precondition-failure arm) is
// CITED from the existing ff-4.3-unit test_view_preconditions (v0 satisfies the STAGING arm:
// a non-contiguous / dtype-mismatched activation MATERIALIZES into a staging buffer, it does
// NOT fail-fast) — recorded in report.yaml; not re-implemented here.
//
// fp32-not-bf16 substitution: §6.1's premise is "BF16 zero-copy"; the v0 wire is fp32
// (D-060 (fp32 wire)/SI-008). The zero-copy CONTRACT is dtype-agnostic (a byte wrap), so the fp32 proof is
// the faithful v0 realization. Recorded in report.yaml + SI (SI-010 fp32-wire family).
//
//   test-ff-zerocopy-send            -> RESULT lines on stdout, exit 0 iff all hard checks pass

#include "ff/dispatch.h"
#include "ff/reop_wire.h"
#include "ff_mock_receiver.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// -------------------- test-target-only malloc wrapping (--wrap on THIS executable) --------------------
extern "C" {
void * __real_malloc(size_t);
void * __real_calloc(size_t, size_t);
void * __real_realloc(void *, size_t);
int    __real_posix_memalign(void **, size_t, size_t);
}
static std::atomic<bool>   g_armed{false};
static size_t              g_watch = 0;     // exact byte size to count (a distinctive payload size)
static pthread_t           g_thr;           // count only on the arming (dispatcher) thread
static std::atomic<long>   g_count{0};
static inline void tick(size_t sz) {
    if (g_armed.load(std::memory_order_relaxed) && sz == g_watch && pthread_equal(pthread_self(), g_thr)) {
        g_count.fetch_add(1, std::memory_order_relaxed);
    }
}
extern "C" void * __wrap_malloc(size_t s) { tick(s); return __real_malloc(s); }
extern "C" void * __wrap_calloc(size_t n, size_t s) { tick(n * s); return __real_calloc(n, s); }
extern "C" void * __wrap_realloc(void * p, size_t s) { tick(s); return __real_realloc(p, s); }
extern "C" int __wrap_posix_memalign(void ** m, size_t a, size_t s) { tick(s); return __real_posix_memalign(m, a, s); }

static void arm(size_t sz) { g_watch = sz; g_thr = pthread_self(); g_count.store(0); g_armed.store(true); }
static long disarm() { g_armed.store(false); return g_count.load(); }

using namespace ff;
using namespace fftest;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
} while (0)

static std::string short_tmpdir() {
    char tmpl[] = "/tmp/ffzc-XXXXXX";
    char * d = mkdtemp(tmpl);
    return d ? std::string(d) : std::string("/tmp/ffzc-fallback");
}

int main() {
    // A distinctive payload size unlikely to collide with any incidental heap allocation:
    // 16384 fp32 = 65536 bytes (256 tokens x hidden 64).
    const int64_t n_tokens = 256, hidden = 64;
    const size_t  nbytes = (size_t) n_tokens * hidden * 4;   // 65536
    std::vector<float> act((size_t) n_tokens * hidden, 1.0f);

    // ---- 6.1.1a: the SEND FRAME BUILD is zero-copy (pointer identity + ZERO payload alloc) ----
    arm(nbytes);
    zmq::message_t msg = make_activation_frame(act.data(), nbytes);
    long build_allocs = disarm();
    CHECK(msg.data() == act.data(), "6.1.1a: message data() == activation.data (non-freeing wrap)");
    CHECK(msg.size() == nbytes, "6.1.1a: message size() == activation nbytes");
    CHECK(build_allocs == 0, "6.1.1a: ZERO payload-sized allocations in the send-frame build (no copy)");
    std::printf("RESULT zerocopy_send_pointer_identity %s\n", (msg.data() == act.data()) ? "true" : "false");
    std::printf("RESULT zerocopy_send_frame_payload_allocs %ld\n", build_allocs);
    std::printf("RESULT zerocopy_send_watch_bytes %zu\n", nbytes);
    msg = zmq::message_t();   // release the wrap (does NOT free act — non-freeing deallocator)

    // ---- 6.1.1b: a FULL dispatch through a mock Receiver; report send+recv payload allocs ----
    // The hard send-window claim is 6.1.1a; this end-to-end leg reports the TOTAL activation-
    // sized allocations on the dispatcher thread across execute() (send builds zero — proven —
    // so any count here is the RECV path receiving the response frame; reported, not asserted).
    std::string dir = short_tmpdir();
    ReceiverEndpoints ep;
    ep.name = "R0";
    ep.management = "ipc://" + dir + "/m0";
    ep.reop       = "ipc://" + dir + "/r0";
    ep.preload    = "ipc://" + dir + "/p0";
    MockReceiver peer(net::process_context(), ep.reop);
    peer.mode = PeerMode::SERVE;
    peer.serve_fill = 3.0f;
    peer.start();

    DispatcherConfig cfg;
    Dispatcher disp(net::process_context(), { ep }, cfg);
    disp.connect();

    PlacementPlan plan;
    plan.receivers = { ep };
    plan.modes.assign(2, LayerMode::DECLINE);
    plan.modes[1] = LayerMode::INTERCEPT;
    plan.expert_owner.assign(2, {});
    plan.expert_owner[1] = { {0, 0} };   // expert 0 -> receiver 0
    Planner planner(plan);

    AssignmentArrays assign;
    for (uint32_t t = 0; t < (uint32_t) n_tokens; ++t) {
        assign.token_idx.push_back(t);
        assign.expert_id.push_back(0);
        assign.weight.push_back(1.0f);
    }
    std::vector<Planner::Part> parts;
    std::string tok;
    CHECK(planner.lookup(1, assign, &parts, &tok), "6.1.1b: planner lookup ok");

    ActivationView view;
    view.data = act.data(); view.nbytes = nbytes; view.dtype = GGML_TYPE_F32;
    view.n_tokens = n_tokens; view.hidden_dim = hidden; view.contiguous_zero_copy = true;

    std::vector<float> out((size_t) n_tokens * hidden, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = out.size() * 4;

    arm(nbytes);
    DispatchResult dr = disp.execute(1, 1, view, assign, parts, ob);
    long e2e_allocs = disarm();
    CHECK(dr.success, "6.1.1b: full dispatch through mock receiver succeeded");
    std::printf("RESULT dispatch_e2e_success %s\n", dr.success ? "true" : "false");
    std::printf("RESULT dispatch_e2e_dispatcher_thread_payload_allocs %ld\n", e2e_allocs);

    disp.close();
    peer.stop();

    std::printf("RESULT hard_failures %d\n", g_failures);
    std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return g_failures == 0 ? 0 : 1;
}
