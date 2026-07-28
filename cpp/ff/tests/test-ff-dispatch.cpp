// SPDX-License-Identifier: MIT
// Speedwagon v0 — Planner/Scheduler units + Dispatcher fault-injection (4.4.5/6/8/9).
// todo-9 / T8, test-plan T-5..T-21. In-process scripted mock Receivers (hld D12) on
// short tmpdir ipc:// endpoints. Plain-assert binary; greppable frankenfence tokens.

#include "ff/dispatch.h"
#include "ff/reop_wire.h"
#include "ff_mock_receiver.h"

#include "ggml.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <sys/stat.h>
#include <vector>

using namespace ff;
using namespace fftest;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_failures; } \
} while (0)

static int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

static std::string short_tmpdir() {
    char tmpl[] = "/tmp/ffw-XXXXXX";
    char * d = mkdtemp(tmpl);
    return d ? std::string(d) : std::string("/tmp/ffw-fallback");
}

// Build endpoint set i under `dir` (ipc paths kept well under the ~107-byte limit).
static ReceiverEndpoints endpoints_for(const std::string & dir, int i) {
    ReceiverEndpoints e;
    e.name       = "R" + std::to_string(i);
    e.management = "ipc://" + dir + "/m" + std::to_string(i);
    e.reop       = "ipc://" + dir + "/r" + std::to_string(i);
    e.preload    = "ipc://" + dir + "/p" + std::to_string(i);
    return e;
}

// A simple fp32 intercept: n_tokens x hidden activation + SoA assignments.
struct Intercept {
    int64_t              n_tokens, hidden;
    std::vector<float>   act;
    AssignmentArrays     assign;
    ActivationView view() const {
        ActivationView v;
        v.data = act.data(); v.nbytes = act.size() * 4;
        v.dtype = GGML_TYPE_F32; v.n_tokens = n_tokens; v.hidden_dim = hidden;
        v.contiguous_zero_copy = true;
        return v;
    }
};

static Intercept make_intercept(int64_t n_tokens, int64_t hidden,
                                std::vector<std::pair<uint32_t, uint32_t>> tok_exp) {
    Intercept ic; ic.n_tokens = n_tokens; ic.hidden = hidden;
    ic.act.assign((size_t) n_tokens * hidden, 0.0f);
    for (size_t i = 0; i < ic.act.size(); ++i) { ic.act[i] = 0.01f * (float) i; }
    for (auto & te : tok_exp) {
        ic.assign.token_idx.push_back(te.first);
        ic.assign.expert_id.push_back(te.second);
        ic.assign.weight.push_back(1.0f);
    }
    return ic;
}

// A plan: n_receivers, one intercept layer `layer`, expert->receiver ownership map.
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

// ============================ T-5: Planner partition order ============================
static void t5_planner_partition_order() {
    std::string dir = short_tmpdir();
    std::vector<ReceiverEndpoints> recv = { endpoints_for(dir, 0), endpoints_for(dir, 1) };
    // experts 0,1 -> receiver 0; 2,3 -> receiver 1. plan order [R0, R1].
    Planner planner(make_plan(recv, 3, 1, {{0,0},{1,0},{2,1},{3,1}}));
    // assignments in wire order (ascending token, then rank): interleave receivers.
    Intercept ic = make_intercept(3, 4, {{0,2},{0,0},{1,1},{1,3},{2,0},{2,2}});
    std::vector<Planner::Part> parts; std::string tok;
    CHECK(planner.lookup(1, ic.assign, &parts, &tok), "T-5: lookup ok");
    CHECK(parts.size() == 2, "T-5: two non-empty parts");
    CHECK(parts[0].receiver == 0 && parts[1].receiver == 1, "T-5: parts in PLAN receiver order");
    // rows: 0(t0,e2) 1(t0,e0) 2(t1,e1) 3(t1,e3) 4(t2,e0) 5(t2,e2).
    // R0 owns experts {0,1}: rows 1,2,4 (wire order). R1 owns {2,3}: rows 0,3,5.
    std::vector<size_t> exp0 = {1,2,4};
    std::vector<size_t> exp1 = {0,3,5};
    CHECK(parts[0].assignment_indices == exp0, "T-5: R0 indices preserve wire order");
    CHECK(parts[1].assignment_indices == exp1, "T-5: R1 indices preserve wire order");

    // lookup-miss: an assignment referencing an expert no receiver owns -> false + token.
    Intercept miss = make_intercept(1, 4, {{0, 9}});   // expert 9 unowned
    std::vector<Planner::Part> mp; std::string mtok;
    CHECK(!planner.lookup(1, miss.assign, &mp, &mtok) &&
          mtok.find("[disp_no_receiver_for_expert]") != std::string::npos,
          "T-5: unowned expert -> [disp_no_receiver_for_expert]");
    // and an uncovered intercept layer (no placement entry) -> same token.
    std::vector<Planner::Part> mp2; std::string mtok2;
    CHECK(!planner.lookup(2, ic.assign, &mp2, &mtok2) &&
          mtok2.find("[disp_no_receiver_for_expert]") != std::string::npos,
          "T-5: uncovered layer -> [disp_no_receiver_for_expert]");

    Intercept mismatch = make_intercept(1, 4, {{0,0}});
    mismatch.assign.weight.clear();
    std::vector<Planner::Part> bad_parts; std::string mismatch_token;
    CHECK(!planner.lookup(1, mismatch.assign, &bad_parts, &mismatch_token) &&
          mismatch_token.find("[disp_assignment_soa_mismatch]") != std::string::npos,
          "T-5: malformed SoA fails before Planner indexing");
}

// ============================ T-6: invalid plan rejected ============================
static void t6_invalid_plan() {
    std::string dir = short_tmpdir();
    std::vector<ReceiverEndpoints> recv = { endpoints_for(dir, 0) };
    auto throws_token = [](PlacementPlan p, const char * needle) {
        try { Planner pl(std::move(p)); } catch (const std::exception & e) {
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    // DYNAMIC mode
    { PlacementPlan p = make_plan(recv, 2, 1, {{0,0}}); p.modes[0] = LayerMode::DYNAMIC;
      CHECK(throws_token(p, "[plan_invalid]"), "T-6: dynamic mode -> [plan_invalid]"); }
    // out-of-range owner index
    { PlacementPlan p = make_plan(recv, 2, 1, {{0,5}});
      CHECK(throws_token(p, "[plan_invalid]"), "T-6: OOR owner -> [plan_invalid]"); }
    // expert_owner/modes size mismatch
    { PlacementPlan p = make_plan(recv, 2, 1, {{0,0}}); p.expert_owner.resize(1);
      CHECK(throws_token(p, "[plan_invalid]"), "T-6: size mismatch -> [plan_invalid]"); }
    // can-fail: a well-formed plan constructs
    { bool ok = true; try { Planner pl(make_plan(recv, 2, 1, {{0,0}})); } catch (...) { ok = false; }
      CHECK(ok, "T-6 can-fail: valid plan constructs"); }
}

// Shared fixture: K mock receivers + connected Dispatcher.
struct Rig {
    std::string dir;
    std::vector<ReceiverEndpoints> recv;
    std::vector<std::unique_ptr<MockReceiver>> peers;
    std::unique_ptr<Dispatcher> disp;
    Rig(int k, DispatcherConfig cfg = {}) {
        dir = short_tmpdir();
        for (int i = 0; i < k; ++i) { recv.push_back(endpoints_for(dir, i)); }
        for (int i = 0; i < k; ++i) {
            peers.push_back(std::make_unique<MockReceiver>(net::process_context(), recv[i].reop));
        }
        disp = std::make_unique<Dispatcher>(net::process_context(), recv, cfg);
    }
    void start() {
        for (auto & p : peers) { p->start(); }
        disp->connect();
    }
    ~Rig() { if (disp) disp->close(); for (auto & p : peers) { p->stop(); } }
};

// ============================ T-7: Scheduler result + telemetry stub ============================
static void t7_scheduler_result() {
    Rig rig(1);
    rig.peers[0]->mode = PeerMode::SERVE; rig.peers[0]->serve_fill = 2.0f;
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,0}}));
    Scheduler sched(planner, *rig.disp);

    Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = out.size() * 4;
    ActivationView v = ic.view();
    DispatchResult dr = sched.dispatch_layer(1, v, ic.assign, ob);
    CHECK(dr.success, "T-7: dispatch_layer success");
    CHECK(dr.dispatcher_request_id == sched.last_request_id(), "T-7: result id == last_request_id");
    CHECK(dr.retry_count == 0, "T-7: retry_count 0");
    CHECK(dr.bytes_written == out.size() * 4, "T-7: bytes_written == expected");
    for (float f : out) { CHECK(f == 2.0f, "T-7: recombined output == serve_fill"); }

    // telemetry stub: publish a record (as the Seam does) -> recorded in-process.
    TelemetryRecord rec; rec.layer_idx = 1; rec.n_tokens = 2; rec.n_assignments = 2;
    rec.dispatcher_request_id = dr.dispatcher_request_id;
    sched.publish_telemetry(rec);
    CHECK(sched.telemetry_log().size() == 1, "T-7: telemetry_log gained one record");
    CHECK(sched.telemetry_log()[0].dispatcher_request_id == dr.dispatcher_request_id &&
          sched.telemetry_log()[0].layer_idx == 1 && sched.telemetry_log()[0].n_tokens == 2 &&
          sched.telemetry_log()[0].n_assignments == 2, "T-7: telemetry correlation fields");
}

// ============================ T-8: request_id monotonic + fanout shared ============================
static void t8_request_id() {
    Rig rig(2);
    for (auto & p : rig.peers) { p->mode = PeerMode::SERVE; p->serve_fill = 1.0f; }
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,1}}));
    Scheduler sched(planner, *rig.disp);
    for (int step = 0; step < 3; ++step) {
        Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
        std::vector<float> out(8, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
        ActivationView v = ic.view();
        DispatchResult dr = sched.dispatch_layer(1, v, ic.assign, ob);
        CHECK(dr.success, "T-8: dispatch ok");
    }
    auto a = rig.peers[0]->received();
    auto b = rig.peers[1]->received();
    CHECK(a.size() == 3 && b.size() == 3, "T-8: each peer saw 3 intercepts");
    bool inc = true, shared = true;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i].header.request_id != b[i].header.request_id) { shared = false; }
        if (i > 0 && a[i].header.request_id <= a[i-1].header.request_id) { inc = false; }
    }
    CHECK(shared, "T-8(b): both peers saw the SAME request_id within each intercept");
    CHECK(inc, "T-8(a): request_id strictly increasing across intercepts");
}

// ============================ T-9: retry once, same request_id ============================
static void t9_retry_once() {
    DispatcherConfig cfg; cfg.intercept_timeout_ms = 300;
    Rig rig(1, cfg);
    rig.peers[0]->mode = PeerMode::WITHHOLD_THEN_SERVE; rig.peers[0]->serve_fill = 3.0f;
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(2, 4, {{0,0},{1,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
    ActivationView v = ic.view();
    const int64_t t0 = now_ms();
    DispatchResult dr = rig.disp->execute(77, 1, v, ic.assign, parts, ob);
    const int64_t elapsed = now_ms() - t0;

    CHECK(dr.success, "T-9(iii): retry succeeds");
    CHECK(dr.retry_count == 1, "T-9(iii): retry_count == 1 (via DispatchResult, not a header field)");
    CHECK(elapsed >= 300, "T-9(i): first request genuinely timed out (elapsed >= budget)");
    for (float f : out) { CHECK(f == 3.0f, "T-9(iv): output correct after retry"); }
    auto rc = rig.peers[0]->received();
    CHECK(rc.size() == 2, "T-9(i): peer received request #1 (unanswered) AND the retry #2");
    if (rc.size() == 2) {
        CHECK(rc[0].frames == rc[1].frames,
              "T-9(ii): retry request byte-identical to the original, ALL 5 frames "
              "(header+activation+3 SoA), not just the header (same request_id)");
        CHECK(rc[0].header.request_id == 77 && rc[1].header.request_id == 77,
              "T-9(ii): both carry request_id 77");
    }
}

// ============================ T-10: panic on second timeout ============================
static void t10_panic_timeout() {
    DispatcherConfig cfg; cfg.intercept_timeout_ms = 250;
    Rig rig(1, cfg);
    rig.peers[0]->mode = PeerMode::NEVER_REPLY;
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(2, 4, {{0,0},{1,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
    ActivationView v = ic.view();
    const int64_t t0 = now_ms();
    DispatchResult dr = rig.disp->execute(9, 2, v, ic.assign, parts, ob);
    const int64_t elapsed = now_ms() - t0;

    CHECK(!dr.success, "T-10: second timeout panics");
    const std::string & fr = dr.failure_reason;
    CHECK(fr.find("[disp_panic_timeout]") != std::string::npos, "T-10: [disp_panic_timeout]");
    // v0spec §8 four fields, roll-called individually:
    CHECK(fr.find("R0") != std::string::npos, "T-10: names the Receiver");
    CHECK(fr.find("layer 2") != std::string::npos, "T-10: names the layer_idx");
    CHECK(fr.find("experts") != std::string::npos, "T-10: names the expert subset");
    CHECK(fr.find("elapsed") != std::string::npos, "T-10: names the elapsed time");
    CHECK(elapsed >= 500 && elapsed < 1500, "T-10: wall-clock ~2x budget, bounded (no hang)");
}

// ============================ T-11: error frame terminal, no retry ============================
static void t11_error_terminal() {
    DispatcherConfig cfg; cfg.intercept_timeout_ms = 1000;
    Rig rig(1, cfg);
    rig.peers[0]->mode = PeerMode::ERROR_FRAME; rig.peers[0]->error_body = "expert oom";
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(2, 4, {{0,0},{1,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
    ActivationView v = ic.view();
    DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
    CHECK(!dr.success, "T-11: error frame is terminal (fails)");
    CHECK(dr.failure_reason.find("[disp_panic_error_frame]") != std::string::npos,
          "T-11: [disp_panic_error_frame]");
    CHECK(dr.failure_reason.find("expert oom") != std::string::npos, "T-11: message surfaced");
    // give any (erroneous) retry a moment to arrive, then assert exactly ONE request.
    usleep(200000);
    CHECK(rig.peers[0]->request_count() == 1, "T-11 liveness: exactly ONE request (no retry)");
}

// ============================ T-12: error frame bad UTF-8 sanitized ============================
static void t12_error_bad_utf8() {
    Rig rig(1);
    rig.peers[0]->mode = PeerMode::ERROR_FRAME;
    rig.peers[0]->error_body = std::string("\xff\xfe\x80\x01\x02", 5);
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(1, 4, {{0,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(4, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 16;
    ActivationView v = ic.view();
    DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
    CHECK(!dr.success, "T-12: bad-UTF-8 error frame still fails (no crash/throw escape)");
    CHECK(dr.failure_reason.find("<non-UTF-8 error frame, first 64 bytes hex:") != std::string::npos,
          "T-12: sanitized hex form present");
    CHECK(dr.failure_reason.find("fffe80") != std::string::npos, "T-12: hex bytes rendered");
}

// ============================ T-13: response validation matrix ============================
static void t13_response_matrix() {
    struct Row { RawMutation::Kind kind; const char * token; const char * label; };
    Row rows[] = {
        { RawMutation::MAGIC,           "[disp_resp_bad_magic]",        "magic REPO" },
        { RawMutation::VERSION,         "[disp_resp_bad_version]",      "version 2" },
        { RawMutation::HEADER_SIZE,     "[disp_resp_bad_header_size]",  "header_size 44" },
        { RawMutation::VERB,            "[disp_resp_bad_verb]",         "verb 1" },
        { RawMutation::RESERVED_FLAG,   "[disp_resp_reserved_flags]",   "reserved flag bit3" },
        { RawMutation::REQUEST_ID,      "[disp_resp_bad_request_id]",   "wrong request_id" },
        { RawMutation::FRAME_COUNT_3,   "[disp_resp_frame_count]",      "frame count 3" },
        { RawMutation::FRAME1_SIZE_OFF, "[disp_resp_size_mismatch]",    "frame1 size off" },
        { RawMutation::NTOKENS_ECHO,    "[disp_resp_echo_mismatch]",    "n_tokens echo" },
        { RawMutation::HIDDEN_ECHO,     "[disp_resp_echo_mismatch]",    "hidden echo" },
        { RawMutation::LAYER_ECHO,      "[disp_resp_echo_mismatch]",    "layer echo" },
        { RawMutation::ACTIVATION_DTYPE_ECHO, "[disp_resp_echo_mismatch]", "activation dtype echo" },
        { RawMutation::WIRE_QUANT_SCHEME, "[disp_resp_echo_mismatch]",  "wire quant scheme" },
        { RawMutation::NASSIGN_NONZERO, "[disp_resp_echo_mismatch]",    "success n_assignments nonzero" },
    };
    // extra magic variants discharge 4.4.8 (incl. pre-rename "REPO").
    const char * magics[] = { "REPO", "FFSW", "\0\0\0\0", "reop" };
    for (auto & row : rows) {
        Rig rig(1);
        rig.peers[0]->mode = PeerMode::RAW_RESPONSE;
        rig.peers[0]->raw_mut.kind = row.kind;
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
        std::vector<Planner::Part> parts; std::string tok;
        Intercept ic = make_intercept(2, 4, {{0,0},{1,0}});
        planner.lookup(1, ic.assign, &parts, &tok);
        std::vector<float> out(8, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
        ActivationView v = ic.view();
        DispatchResult dr = rig.disp->execute(55, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success, row.label);
        CHECK(dr.failure_reason.find(row.token) != std::string::npos, row.token);
    }
    for (const char * mg : magics) {
        Rig rig(1);
        rig.peers[0]->mode = PeerMode::RAW_RESPONSE;
        rig.peers[0]->raw_mut.kind = RawMutation::MAGIC;
        rig.peers[0]->raw_mut.magic4 = std::string(mg, 4);
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
        std::vector<Planner::Part> parts; std::string tok;
        Intercept ic = make_intercept(1, 4, {{0,0}});
        planner.lookup(1, ic.assign, &parts, &tok);
        std::vector<float> out(4, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 16;
        ActivationView v = ic.view();
        DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success && dr.failure_reason.find("[disp_resp_bad_magic]") != std::string::npos,
              "T-13/4.4.8: magic variant rejected");
    }
}

// ============================ T-14: deadline poll not serialized ============================
static void t14_deadline_not_serialized() {
    DispatcherConfig cfg; cfg.intercept_timeout_ms = 300;
    Rig rig(2, cfg);
    for (auto & p : rig.peers) { p->mode = PeerMode::NEVER_REPLY; }
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,1}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
    ActivationView v = ic.view();
    const int64_t t0 = now_ms();
    DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
    const int64_t elapsed = now_ms() - t0;
    CHECK(!dr.success, "T-14: both-timeout intercept fails");
    // one deadline poll over BOTH sockets: ~2B (retry), NOT ~4B (per-socket serialization).
    CHECK(elapsed < 1000, "T-14: ~2x budget (single deadline poll), not ~4x serialized");
}

// ============================ T-15: recombine placement order + calibration ============================
static float fold(std::vector<float> vals) { float a = 0.0f; for (float x : vals) a += x; return a; }
static void t15_recombine_order() {
    // calibration guard FIRST: plan-order fold must be bit-distinguishable from a
    // permuted-order fold (else the pin is vacuous — lesson-7).
    float plan_fold = fold({1e8f, -1e8f, 1.0f});
    float perm_fold = fold({1e8f, 1.0f, -1e8f});
    CHECK(std::memcmp(&plan_fold, &perm_fold, 4) != 0,
          "T-15 CALIBRATION: placement-order fold bit-differs from a permuted fold");

    const float fills[3] = { 1e8f, -1e8f, 1.0f };
    // reference: plan-order left-fold over the three receivers, per element.
    uint32_t ref_bits; std::memcpy(&ref_bits, &plan_fold, 4);

    uint32_t first_bits = 0; bool have_first = false, all_same = true, all_ref = true;
    for (int rep = 0; rep < 20; ++rep) {
        Rig rig(3);
        for (int i = 0; i < 3; ++i) {
            rig.peers[i]->mode = PeerMode::DELAY_SERVE;
            rig.peers[i]->serve_fill = fills[i];
            rig.peers[i]->delay_ms = ((rep * 7 + i * 13) % 5) * 10;  // scramble arrival
        }
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,1},{2,2}}));
        std::vector<Planner::Part> parts; std::string tok;
        Intercept ic = make_intercept(2, 4, {{0,0},{1,1},{1,2}});
        planner.lookup(1, ic.assign, &parts, &tok);
        std::vector<float> out(8, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
        ActivationView v = ic.view();
        DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
        CHECK(dr.success, "T-15: recombine dispatch ok");
        uint32_t b0; std::memcpy(&b0, &out[0], 4);
        if (!have_first) { first_bits = b0; have_first = true; }
        if (b0 != first_bits) { all_same = false; }
        if (b0 != ref_bits) { all_ref = false; }
    }
    CHECK(all_same, "T-15: recombined output bit-identical across 20 scrambled-arrival runs");
    CHECK(all_ref, "T-15: recombined == placement-order left-fold reference");
}

// ============================ T-16: recombine zero-fill ============================
static void t16_zero_fill() {
    Rig rig(1);
    rig.peers[0]->mode = PeerMode::SERVE; rig.peers[0]->serve_fill = 5.0f;
    rig.peers[0]->serve_assigned_only = true;   // only assigned rows are non-zero
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    // 4 tokens, hidden 4; assignments cover only tokens {0,2}.
    Intercept ic = make_intercept(4, 4, {{0,0},{2,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(16, 0.0f);
    std::memset(out.data(), 0xA5, out.size() * 4);   // pre-poison stale bytes — D-054 (zero-copy receive) case
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = out.size() * 4;
    ActivationView v = ic.view();
    DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
    CHECK(dr.success, "T-16: dispatch ok");
    bool rows02_filled = true, rows13_zero = true;
    for (int h = 0; h < 4; ++h) {
        if (out[0*4+h] != 5.0f || out[2*4+h] != 5.0f) { rows02_filled = false; }
        if (out[1*4+h] != 0.0f || out[3*4+h] != 0.0f) { rows13_zero = false; }
    }
    CHECK(rows02_filled, "T-16: assigned rows {0,2} filled");
    CHECK(rows13_zero, "T-16: unhit rows {1,3} exactly zero after recombine (zero-fill defeats 0xA5)");
}

// ============================ T-17: empty receiver omitted + [disp_empty_dispatch] ============================
static void t17_empty_omitted() {
    Rig rig(2);
    for (auto & p : rig.peers) { p->mode = PeerMode::SERVE; p->serve_fill = 1.0f; }
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,0},{2,1},{3,1}}));
    // all assignments belong to experts owned by receiver 0.
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
    planner.lookup(1, ic.assign, &parts, &tok);
    CHECK(parts.size() == 1 && parts[0].receiver == 0, "T-17: Planner omits the zero-assignment receiver");
    std::vector<float> out(8, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 32;
    ActivationView v = ic.view();
    DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
    CHECK(dr.success, "T-17: dispatch ok");
    usleep(150000);
    CHECK(rig.peers[0]->request_count() == 1, "T-17: receiver A saw the request");
    CHECK(rig.peers[1]->request_count() == 0, "T-17 liveness: receiver B saw NOTHING");

    // Directly assert the [disp_empty_dispatch] defense-in-depth guard: hand-build a
    // parts vector with an empty part.
    std::vector<Planner::Part> bad = { { 1, {} } };
    DispatchResult dr2 = rig.disp->execute(2, 1, v, ic.assign, bad, ob);
    CHECK(!dr2.success && dr2.failure_reason.find("[disp_empty_dispatch]") != std::string::npos,
          "T-17: empty part -> [disp_empty_dispatch] guard");
}

// ============================ T-18: zero-copy send pointer ============================
static void t18_zero_copy_pointer() {
    std::vector<float> act(16, 1.0f);
    zmq::message_t msg = make_activation_frame(act.data(), act.size() * 4);
    CHECK(msg.data() == act.data(), "T-18: message data() == activation.data (non-freeing wrap)");
    CHECK(msg.size() == act.size() * 4, "T-18: message size == activation nbytes");
    // The deallocator (ff_activation_no_free) captures nothing — a free function, not a
    // capturing lambda (Trap 7). Structural core; full ASan lifetime is T14.
}

// ============================ T-19: socket options before connect ============================
static void t19_socket_options() {
    DispatcherConfig cfg; cfg.sndtimeo_ms = 100; cfg.rcvtimeo_ms = 5000;
    zmq::socket_t req(net::process_context(), zmq::socket_type::req);
    configure_dispatcher_req(req, cfg);
    CHECK(req.get(zmq::sockopt::linger) == 0, "T-19: REQ LINGER==0");
    CHECK(req.get(zmq::sockopt::immediate) == 1, "T-19: REQ IMMEDIATE==1");
    CHECK(req.get(zmq::sockopt::rcvhwm) == 1000, "T-19: REQ RCVHWM==1000");
    CHECK(req.get(zmq::sockopt::sndhwm) == 1000, "T-19: REQ SNDHWM==1000");
    CHECK(req.get(zmq::sockopt::sndtimeo) == 100, "T-19: REQ SNDTIMEO set");
    CHECK(req.get(zmq::sockopt::rcvtimeo) == 5000, "T-19: REQ RCVTIMEO set");
    zmq::socket_t push(net::process_context(), zmq::socket_type::push);
    configure_dispatcher_push(push);
    CHECK(push.get(zmq::sockopt::sndhwm) == 100, "T-19: PUSH SNDHWM==100");
    CHECK(push.get(zmq::sockopt::linger) == 0, "T-19: PUSH LINGER==0");
}

// ============================ T-20: shutdown clean + idempotent ============================
static void t20_shutdown() {
    Rig rig(1);
    rig.peers[0]->mode = PeerMode::SERVE; rig.peers[0]->serve_fill = 1.0f;
    rig.start();
    Planner planner(make_plan(rig.recv, 3, 1, {{0,0}}));
    std::vector<Planner::Part> parts; std::string tok;
    Intercept ic = make_intercept(1, 4, {{0,0}});
    planner.lookup(1, ic.assign, &parts, &tok);
    std::vector<float> out(4, 0.0f);
    ActivationBuffer ob; ob.data = out.data(); ob.capacity = 16;
    ActivationView v = ic.view();
    CHECK(rig.disp->execute(1, 1, v, ic.assign, parts, ob).success, "T-20: dispatch ok");
    rig.disp->close();
    rig.disp->close();   // idempotent — no hang, no crash
    CHECK(!rig.disp->connected(), "T-20: connected() false after close (idempotent)");
}

// ============================ T-21: unsupported dtype + not connected ============================
static void t21_dtype_and_not_connected() {
    // not connected: fresh Dispatcher, no connect()
    {
        std::string dir = short_tmpdir();
        std::vector<ReceiverEndpoints> recv = { endpoints_for(dir, 0) };
        Dispatcher d(net::process_context(), recv, {});
        Intercept ic = make_intercept(1, 4, {{0,0}});
        std::vector<Planner::Part> parts = { { 0, {0} } };
        std::vector<float> out(4, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 16;
        ActivationView v = ic.view();
        DispatchResult dr = d.execute(1, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success && dr.failure_reason.find("[disp_not_connected]") != std::string::npos,
              "T-21: execute before connect -> [disp_not_connected]");
    }
    // unsupported dtype: connected, quantized activation view.
    {
        Rig rig(1); rig.peers[0]->mode = PeerMode::SERVE; rig.start();
        Intercept ic = make_intercept(1, 4, {{0,0}});
        std::vector<Planner::Part> parts = { { 0, {0} } };
        std::vector<float> out(4, 0.0f);
        ActivationBuffer ob; ob.data = out.data(); ob.capacity = 16;
        ActivationView v = ic.view();
        v.dtype = GGML_TYPE_Q8_0;   // not F32/F16/BF16
        DispatchResult dr = rig.disp->execute(1, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success && dr.failure_reason.find("[disp_unsupported_dtype]") != std::string::npos,
              "T-21: quantized dtype -> [disp_unsupported_dtype]");
    }
}

// SI-039 (D-262 (tolerant describe readiness probe)): tolerant readiness. A describe reply slower than a single probe window (a large
// loaded-expert inventory costs seconds to build) must be caught as long as it lands before the
// deadline; a too-short TOTAL budget must NOT catch it (and must return promptly, not hang). This
// is the regression for the two-box/397B provisioning failure (legacy fixed 200ms window vs a
// ~3-4s describe). The mock's MANAGEMENT socket serves a valid describe after `delay_ms`.
static void t22_describe_probe_ready_si039() {
    // RED: reply at 300ms; a 200ms total budget cannot catch it — returns false, promptly.
    {
        std::string dir = short_tmpdir();
        std::vector<ReceiverEndpoints> recv = { endpoints_for(dir, 0) };
        MockReceiver mgmt(net::process_context(), recv[0].management);
        mgmt.mode = PeerMode::DELAY_SERVE; mgmt.delay_ms = 300;
        mgmt.start();
        Dispatcher disp(net::process_context(), recv, {});
        disp.connect();
        std::string err;
        const int64_t t0 = now_ms();
        const bool got = disp.describe_probe_ready(0, /*probe_ms*/150, /*deadline_ms*/200, &err);
        const int64_t red_ms = now_ms() - t0;
        CHECK(!got, "SI-039 RED: a 200ms budget cannot catch a 300ms describe reply");
        CHECK(red_ms < 2000, "SI-039 RED: returns at the deadline, no hang");
        mgmt.stop();
    }
    // GREEN: the SAME 300ms reply IS caught by a tolerant per-attempt window + deadline (the fix).
    {
        std::string dir = short_tmpdir();
        std::vector<ReceiverEndpoints> recv = { endpoints_for(dir, 0) };
        MockReceiver mgmt(net::process_context(), recv[0].management);
        mgmt.mode = PeerMode::DELAY_SERVE; mgmt.delay_ms = 300;
        mgmt.start();
        Dispatcher disp(net::process_context(), recv, {});
        disp.connect();
        std::string err;
        const bool got = disp.describe_probe_ready(0, /*probe_ms*/5000, /*deadline_ms*/10000, &err);
        CHECK(got, "SI-039 GREEN: a tolerant window catches the 300ms describe reply");
        mgmt.stop();
    }
}

static void t23_dispatch_ledger() {
    // Successful fanout: assert the exact tuple SoAs each leg receives.
    {
        Rig rig(2);
        for (auto & p : rig.peers) { p->mode = PeerMode::SERVE; }
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,0},{2,1},{3,1}}));
        Intercept ic = make_intercept(3, 4, {{0,2},{0,0},{1,1},{1,3},{2,0},{2,2}});
        ic.assign.weight = {0.11f, 0.22f, 0.33f, 0.44f, 0.55f, 0.66f};
        std::vector<Planner::Part> parts; std::string token;
        CHECK(planner.lookup(1, ic.assign, &parts, &token), "T-23: Planner builds exact ledger");
        std::vector<float> out(12);
        ActivationBuffer ob{out.data(), out.size() * sizeof(float)};
        ActivationView v = ic.view();
        CHECK(rig.disp->execute(2301, 1, v, ic.assign, parts, ob).success,
              "T-23: exact-ledger dispatch succeeds");
        const std::vector<std::vector<size_t>> expected = {{1,2,4}, {0,3,5}};
        for (size_t r = 0; r < expected.size(); ++r) {
            auto records = rig.peers[r]->received();
            CHECK(records.size() == 1 && records[0].frames.size() == 5,
                  "T-23: each receiver records one five-frame request");
            if (records.size() != 1 || records[0].frames.size() != 5) { continue; }
            const Recorded & rec = records[0];
            CHECK(rec.frames[2].size() == expected[r].size() * sizeof(uint32_t) &&
                  rec.frames[3].size() == expected[r].size() * sizeof(uint32_t) &&
                  rec.frames[4].size() == expected[r].size() * sizeof(float),
                  "T-23: per-leg tuple SoA frame sizes exact");
            for (size_t j = 0; j < expected[r].size(); ++j) {
                uint32_t t = 0, e = 0; float w = 0;
                std::memcpy(&t, rec.frames[2].data() + j * sizeof(uint32_t), sizeof(t));
                std::memcpy(&e, rec.frames[3].data() + j * sizeof(uint32_t), sizeof(e));
                std::memcpy(&w, rec.frames[4].data() + j * sizeof(float), sizeof(w));
                const size_t source = expected[r][j];
                CHECK(t == ic.assign.token_idx[source] && e == ic.assign.expert_id[source] &&
                      std::memcmp(&w, &ic.assign.weight[source], sizeof(float)) == 0,
                      "T-23: sent tuple equals the exact original assignment row");
            }
        }
    }

    // Malformed direct ledgers fail before any peer receives a request.
    {
        Rig rig(2);
        for (auto & p : rig.peers) { p->mode = PeerMode::SERVE; }
        rig.start();
        Intercept base = make_intercept(2, 4, {{0,0},{0,1},{1,2}});
        ActivationView v = base.view();
        std::vector<float> out(8, 1.0f);
        ActivationBuffer ob{out.data(), out.size() * sizeof(float)};
        auto no_send_failure = [&](const char * label, AssignmentArrays assignments,
                                   std::vector<Planner::Part> parts, const char * expected_token) {
            const int before0 = rig.peers[0]->request_count();
            const int before1 = rig.peers[1]->request_count();
            DispatchResult dr = rig.disp->execute(2302, 1, v, assignments, parts, ob);
            CHECK(!dr.success && dr.failure_reason.find(expected_token) != std::string::npos, label);
            usleep(20000);
            CHECK(rig.peers[0]->request_count() == before0 && rig.peers[1]->request_count() == before1,
                  "T-23: malformed ledger sends nothing to every peer");
        };
        no_send_failure("T-23: globally empty ledger rejected", AssignmentArrays{}, {},
                        "[disp_empty_dispatch]");
        AssignmentArrays mismatch = base.assign; mismatch.weight.pop_back();
        no_send_failure("T-23: mismatched SoA lengths rejected", mismatch, {{0,{0,1}},{1,{2}}},
                        "[disp_assignment_soa_mismatch]");
        no_send_failure("T-23: empty part rejected", base.assign, {{0,{0,1}},{1,{}}},
                        "[disp_empty_dispatch]");
        no_send_failure("T-23: out-of-range receiver rejected", base.assign, {{0,{0,1}},{2,{2}}},
                        "[disp_receiver_out_of_range]");
        no_send_failure("T-23: duplicate receiver part rejected", base.assign, {{0,{0}},{0,{1,2}}},
                        "[disp_duplicate_receiver_part]");
        no_send_failure("T-23: reversed receiver order rejected", base.assign, {{1,{2}},{0,{0,1}}},
                        "[disp_part_order_mismatch]");
        no_send_failure("T-23: assignment index out of range rejected", base.assign, {{0,{0,1}},{1,{3}}},
                        "[disp_assignment_index_out_of_range]");
        no_send_failure("T-23: duplicate assignment index rejected", base.assign, {{0,{0,1}},{1,{1,2}}},
                        "[disp_duplicate_assignment_index]");
        no_send_failure("T-23: missing assignment index rejected", base.assign, {{0,{0}},{1,{2}}},
                        "[disp_missing_assignment_index]");
        no_send_failure("T-23: per-part assignment reorder rejected", base.assign, {{0,{1,0}},{1,{2}}},
                        "[disp_assignment_order_mismatch]");
    }
}

static void t24_no_partial_accumulation() {
    {
        Rig rig(2);
        rig.peers[0]->mode = PeerMode::SERVE; rig.peers[0]->serve_fill = 7.0f;
        rig.peers[1]->mode = PeerMode::RAW_RESPONSE;
        rig.peers[1]->raw_mut.kind = RawMutation::LAYER_ECHO;
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,1}}));
        Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
        std::vector<Planner::Part> parts; std::string token;
        planner.lookup(1, ic.assign, &parts, &token);
        std::vector<float> out(8);
        std::memset(out.data(), 0xA5, out.size() * sizeof(float));
        ActivationBuffer ob{out.data(), out.size() * sizeof(float)};
        ActivationView v = ic.view();
        DispatchResult dr = rig.disp->execute(2401, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success, "T-24: one malformed response fails whole intercept");
        bool all_zero = true;
        const uint8_t * bytes = reinterpret_cast<const uint8_t *>(out.data());
        for (size_t i = 0; i < out.size() * sizeof(float); ++i) { all_zero = all_zero && bytes[i] == 0; }
        CHECK(all_zero, "T-24: valid buffered leg is not accumulated before every response validates");
    }
    {
        DispatcherConfig cfg; cfg.intercept_timeout_ms = 100;
        Rig rig(2, cfg);
        rig.peers[0]->mode = PeerMode::SERVE; rig.peers[0]->serve_fill = 7.0f;
        rig.peers[1]->mode = PeerMode::NEVER_REPLY;
        rig.start();
        Planner planner(make_plan(rig.recv, 3, 1, {{0,0},{1,1}}));
        Intercept ic = make_intercept(2, 4, {{0,0},{1,1}});
        std::vector<Planner::Part> parts; std::string token;
        planner.lookup(1, ic.assign, &parts, &token);
        std::vector<float> out(8);
        std::memset(out.data(), 0xA5, out.size() * sizeof(float));
        ActivationBuffer ob{out.data(), out.size() * sizeof(float)};
        ActivationView v = ic.view();
        DispatchResult dr = rig.disp->execute(2402, 1, v, ic.assign, parts, ob);
        CHECK(!dr.success && dr.failure_reason.find("[disp_panic_timeout]") != std::string::npos,
              "T-24: missing response fails after bounded retry");
        bool all_zero = true;
        const uint8_t * bytes = reinterpret_cast<const uint8_t *>(out.data());
        for (size_t i = 0; i < out.size() * sizeof(float); ++i) { all_zero = all_zero && bytes[i] == 0; }
        CHECK(all_zero, "T-24: timed-out fanout never accumulates the valid leg");
    }
}

int main() {
    t5_planner_partition_order();
    t6_invalid_plan();
    t7_scheduler_result();
    t8_request_id();
    t9_retry_once();
    t10_panic_timeout();
    t11_error_terminal();
    t12_error_bad_utf8();
    t13_response_matrix();
    t14_deadline_not_serialized();
    t15_recombine_order();
    t16_zero_fill();
    t17_empty_omitted();
    t18_zero_copy_pointer();
    t19_socket_options();
    t20_shutdown();
    t21_dtype_and_not_connected();
    t22_describe_probe_ready_si039();
    t23_dispatch_ledger();
    t24_no_partial_accumulation();
    if (g_failures == 0) { std::printf("test-ff-dispatch: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-dispatch: %d FAILURES\n", g_failures);
    return 1;
}
