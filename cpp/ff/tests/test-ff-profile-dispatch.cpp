// SPDX-License-Identifier: MIT
// T21 U-5 (test-plan) — a REAL ff::Dispatcher driving the T21 profiling receivers end to end:
//   (1) ff-worker-cpp NULL over ipc         → recombine yields a full-size ZERO output
//   (2) in-head InprocReceiver NULL over inproc → same, on the process context (P2i shape)
//   (3) in-head InprocReceiver KCPP over inproc → recombine == a direct kcpp::compute reference
//                                                  (P5 shape; the K_cpp datum through the wire)
// The Dispatcher's full R1–R8b response validation runs unchanged against all of them (execute()
// succeeding IS R1–R8b green); the byte-size guard (R8b [disp_resp_size_mismatch]) liveness is the
// U-3 defeat (half-size payload → panic), recorded there. argv[1] = the ff-t21 fixtures dir (its
// `golden/` holds layer-10 q8_0 toy shards for experts 0/1/2, hidden 32 / inter 64).
//
// InprocReceiver is used for BOTH the ipc and inproc legs: it hosts the SAME WorkerCpp/Handler code
// ff-worker-cpp ships, on ff::net::process_context() — inproc requires the Dispatcher's context and
// ipc works on it too, so one helper covers both. "Same worker code on both legs" is literal here.

#include "ff/worker_cpp.h"
#include "ff/dispatch.h"
#include "ff/kcpp.h"
#include "ff/seam.h"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ff;

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } \
} while (0)

static std::string short_tmpdir() {
    char tmpl[] = "/tmp/ffpd-XXXXXX";
    char * d = mkdtemp(tmpl);
    return d ? std::string(d) : std::string("/tmp/ffpd-fallback");
}

// A deterministic fp32 intercept (n_tokens × hidden) + SoA assignments (token,expert,weight).
struct Intercept {
    int64_t n_tokens, hidden;
    std::vector<float> act;
    AssignmentArrays assign;
    ActivationView view() const {
        ActivationView v;
        v.data = act.data(); v.nbytes = act.size() * 4;
        v.dtype = GGML_TYPE_F32; v.n_tokens = n_tokens; v.hidden_dim = hidden;
        v.contiguous_zero_copy = true;
        return v;
    }
};

static Intercept make_intercept(int64_t n_tokens, int64_t hidden,
                                std::vector<std::tuple<uint32_t, uint32_t, float>> asg) {
    Intercept ic; ic.n_tokens = n_tokens; ic.hidden = hidden;
    ic.act.assign((size_t) n_tokens * hidden, 0.0f);
    // NB: cast (i % 23) to signed BEFORE subtracting — size_t is unsigned, so (i%23)-11 would
    // underflow to ~1e19 for small i and blow the FFN output to ~1e30 (float can't then even
    // represent a +3 perturbation — it would silently defeat the recombine-vs-reference check).
    for (size_t i = 0; i < ic.act.size(); ++i) { ic.act[i] = 0.017f * (float) ((int) (i % 23) - 11); }
    for (auto & te : asg) {
        ic.assign.token_idx.push_back(std::get<0>(te));
        ic.assign.expert_id.push_back(std::get<1>(te));
        ic.assign.weight.push_back(std::get<2>(te));
    }
    return ic;
}

static PlacementPlan make_plan(const std::vector<ReceiverEndpoints> & recv, int n_layers,
                               int layer, std::unordered_map<uint32_t, size_t> owners) {
    PlacementPlan p;
    p.receivers = recv;
    p.modes.assign(n_layers, LayerMode::DECLINE);
    if (layer < n_layers) { p.modes[layer] = LayerMode::INTERCEPT; }
    p.expert_owner.assign(n_layers, {});
    p.expert_owner[layer] = std::move(owners);
    return p;
}

// Run one intercept through a real Dispatcher against a single receiver `ep`, returning the
// recombined output. `owners` maps expert_id → receiver 0.
static bool dispatch_one(const ReceiverEndpoints & ep, int layer, const Intercept & ic,
                         std::unordered_map<uint32_t, size_t> owners, std::vector<float> * out) {
    std::vector<ReceiverEndpoints> recv = { ep };
    Planner planner(make_plan(recv, layer + 1, layer, std::move(owners)));
    std::vector<Planner::Part> parts; std::string tok;
    if (!planner.lookup(layer, ic.assign, &parts, &tok)) {
        std::fprintf(stderr, "  planner.lookup failed: %s\n", tok.c_str());
        return false;
    }
    Dispatcher disp(net::process_context(), recv, {});
    disp.connect();
    out->assign((size_t) ic.n_tokens * ic.hidden, -99.0f);   // poison → zero-fill must overwrite
    ActivationBuffer ob; ob.data = out->data(); ob.capacity = out->size() * 4;
    ActivationView v = ic.view();
    DispatchResult dr = disp.execute(1, layer, v, ic.assign, parts, ob);
    disp.close();
    if (!dr.success) {
        std::fprintf(stderr, "  execute failed: %s\n", dr.failure_reason.c_str());
        return false;
    }
    CHECK(dr.bytes_written == out->size() * 4, "bytes_written != full output size");
    return true;
}

int main(int argc, char ** argv) {
    std::string fixdir = (argc >= 2) ? argv[1] : "";
    std::string tmp = short_tmpdir();
    const int layer = 10;
    const int64_t hidden = 32, n_tokens = 4;

    // Shared null intercept: 4 tokens, hidden 32, experts 0/1/2 owned by the one receiver.
    Intercept ic = make_intercept(n_tokens, hidden,
        { {0, 0, 1.0f}, {1, 1, 0.5f}, {2, 2, 0.25f}, {3, 0, 0.75f} });
    std::unordered_map<uint32_t, size_t> owners = { {0, 0}, {1, 0}, {2, 0} };

    // ---- (1) ff-worker-cpp NULL over ipc ----
    {
        ReceiverEndpoints ep;
        ep.name = "ipc-null";
        ep.management = "ipc://" + tmp + "/m0"; ep.reop = "ipc://" + tmp + "/r0";
        ep.preload = "ipc://" + tmp + "/p0";
        profile::WorkerCppConfig wc{ ep.management, ep.reop, ep.preload };
        profile::InprocReceiver rx(net::process_context(), wc,
                                   profile::Handler::make_null((uint32_t) hidden, "ipc-null"));
        rx.start(); rx.wait_bound();
        std::vector<float> out;
        bool ok = dispatch_one(ep, layer, ic, owners, &out);
        CHECK(ok, "(1) ipc null dispatch succeeded (R1–R8b green)");
        bool all_zero = true;
        for (float f : out) { if (f != 0.0f) { all_zero = false; break; } }
        CHECK(ok && all_zero, "(1) ipc null recombine == full-size zeros (zero-fill defeats poison)");
        rx.stop();
    }

    // ---- (2) InprocReceiver NULL over inproc (P2i shape) ----
    {
        ReceiverEndpoints ep;
        ep.name = "inproc-null";
        ep.management = "inproc://ffpd-null-m"; ep.reop = "inproc://ffpd-null-r";
        ep.preload = "inproc://ffpd-null-p";
        profile::WorkerCppConfig wc{ ep.management, ep.reop, ep.preload };
        profile::InprocReceiver rx(net::process_context(), wc,
                                   profile::Handler::make_null((uint32_t) hidden, "inproc-null"));
        rx.start(); rx.wait_bound();
        std::vector<float> out;
        bool ok = dispatch_one(ep, layer, ic, owners, &out);
        CHECK(ok, "(2) inproc null dispatch succeeded (R1–R8b green)");
        bool all_zero = true;
        for (float f : out) { if (f != 0.0f) { all_zero = false; break; } }
        CHECK(ok && all_zero, "(2) inproc null recombine == full-size zeros");
        rx.stop();
    }

    // ---- (3) InprocReceiver KCPP over inproc (P5 shape) — recombine vs a direct kcpp reference ----
    if (!fixdir.empty()) {
        kcpp::ExpertSet set; std::string err;
        std::vector<std::pair<int, int>> pairs = { {layer, 0}, {layer, 1}, {layer, 2} };
        bool loaded = set.load(fixdir + "/golden", "q8_0", pairs, &err);
        CHECK(loaded, ("(3) load golden ExpertSet: " + err).c_str());
        if (loaded) {
            CHECK(set.hidden() == hidden, "(3) fixture hidden == 32");
            // Reference: run the SAME kernel directly (single thread → deterministic, byte-exact).
            std::vector<float> ref((size_t) n_tokens * hidden, 0.0f);
            bool rok = kcpp::compute(set, layer, ic.act.data(), (int) n_tokens, (int) hidden,
                                     ic.assign.token_idx.data(), ic.assign.expert_id.data(),
                                     ic.assign.weight.data(), (int) ic.assign.token_idx.size(),
                                     ref.data(), /*num_threads=*/1, &err);
            CHECK(rok, ("(3) reference kcpp::compute: " + err).c_str());

            ReceiverEndpoints ep;
            ep.name = "inproc-kcpp";
            ep.management = "inproc://ffpd-kcpp-m"; ep.reop = "inproc://ffpd-kcpp-r";
            ep.preload = "inproc://ffpd-kcpp-p";
            profile::WorkerCppConfig wc{ ep.management, ep.reop, ep.preload };
            profile::InprocReceiver rx(net::process_context(), wc,
                profile::Handler::make_kcpp(std::move(set), /*num_threads=*/1, "inproc-kcpp"));
            rx.start(); rx.wait_bound();
            std::vector<float> out;
            bool ok = dispatch_one(ep, layer, ic, owners, &out);
            CHECK(ok, "(3) inproc kcpp dispatch succeeded (R1–R8b green)");
            // Byte-identical: same kernel, same single-thread accumulation, through the wire.
            CHECK(ok && out == ref, "(3) inproc kcpp recombine == direct kcpp::compute reference");
            // And distinct from a null leg (the kernel actually did work).
            bool nonzero = false;
            for (float f : out) { if (f != 0.0f) { nonzero = true; break; } }
            CHECK(nonzero, "(3) kcpp output is non-trivial (kernel ran, not a stealth null)");
            rx.stop();
        }
    } else {
        std::fprintf(stderr, "  (3) SKIPPED — no fixtures dir arg\n");
        ++g_fail;   // U-5 requires the kcpp leg; a missing fixtures dir is a hard failure
    }

    if (g_fail == 0) { std::fprintf(stdout, "test-ff-profile-dispatch: PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-profile-dispatch: %d failure(s)\n", g_fail);
    return 1;
}
