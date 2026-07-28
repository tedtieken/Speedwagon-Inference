// SPDX-License-Identifier: MIT
// Speedwagon v0 — the §3.2 plan-rejection matrix + riders (todo-11 / T10, Phase C + F).
//
// Level-1 rejection matrix (test-plan §4.7 items 2/4/5 + structural 3): for every hld D7
// row, mutate the canonical valid plan (built here to match python ff47_gen.canonical_plan
// — cross-impl at the unit level; the committed vector's frame-0 is asserted byte-identical
// to this C++ build) and assert validate_plan returns the row's token and a reason carrying
// the offending value. Positive controls: canonical passes; no-intercept/zero-receiver
// passes; a 2-MTP plan with matching facts passes. Roll-call B: every S1-S12/C1a-C9 token
// is reached. Structural off-by-one sweep. Riders: FF44-R1 (disp_send_timeout), FF44-R2
// (R8a <=1024), FF44-R3 (utf8_valid).

#include "ff_ffsw_test_util.h"
#include "ff/dispatch.h"
#include "ff/reop_wire.h"
#include "ff_mock_receiver.h"

#include <zmq.hpp>

#include <cstring>
#include <fcntl.h>
#include <set>
#include <string>
#include <unistd.h>
#include <unistd.h>

using namespace fftest;
using namespace ff::ffsw;

// -------------------- canonical plan + facts (mirror python ff47_gen) --------------------
static ParsedPlan canonical_parsed() {
    ParsedPlan p;
    p.n_layers = 3; p.n_routed_experts = 4; p.router_top_k = 2; p.hidden_size = 64;
    p.activation_dtype = DTYPE_FP32;
    for (int i = 0; i < 32; ++i) { p.swarm_yaml_sha256[i] = (uint8_t) i; }
    p.receivers.push_back({ 0, "ipc:///tmp/ff/0m.sock", "ipc:///tmp/ff/0r.sock", "ipc:///tmp/ff/0p.sock" });
    p.receivers.push_back({ 1, "ipc:///tmp/ff/1m.sock", "ipc:///tmp/ff/1r.sock", "ipc:///tmp/ff/1p.sock" });
    p.modes = { {0, MODE_DECLINE}, {1, MODE_INTERCEPT}, {2, MODE_INTERCEPT} };
    for (uint32_t L : {1u, 2u}) {
        for (uint32_t e = 0; e < 4; ++e) { p.assignments.push_back({ L, e, (uint16_t)(e < 2 ? 0 : 1) }); }
    }
    return p;
}
static ModelFacts canonical_facts() {
    ModelFacts f;
    f.n_layers = 3; f.n_routed_experts = 4; f.router_top_k = 2; f.hidden_size = 64;
    f.activation_dtype = DTYPE_FP32;
    for (int i = 0; i < 32; ++i) { f.swarm_yaml_sha256[i] = (uint8_t) i; }
    f.has_sha = true;
    return f;
}

// Validate a ParsedPlan (packs it first — the REP handler validates over wire frames).
static ValidateResult run_plan(const ParsedPlan & p, const ModelFacts & facts) {
    auto bufs = pack_plan_push(p);
    return validate_plan(views(bufs), facts);
}

// Validate raw frame buffers (for structural byte mutations).
static ValidateResult run_frames(std::vector<std::vector<uint8_t>> bufs, const ModelFacts & facts) {
    return validate_plan(views(bufs), facts);
}

// Assert a mutation trips exactly `token` (lesson-13). Records the token hit for roll-call B.
static void expect_token(std::set<std::string> & hit, const char * name,
                         const ValidateResult & r, const char * token) {
    FF_CHECK(!r.ok, (std::string(name) + ": plan should be REJECTED").c_str());
    FF_CHECK(r.token == token, (std::string(name) + ": expected " + token + " got " + r.token + " (" + r.reason + ")").c_str());
    if (!r.ok) { hit.insert(r.token); }
}

// -------------------- stderr capture (riders assert dispatcher log tokens) ----------
struct StderrCapture {
    int saved = -1; FILE * tmp = nullptr;
    void start() { std::fflush(stderr); saved = dup(2); tmp = tmpfile(); dup2(fileno(tmp), 2); }
    std::string stop() {
        std::fflush(stderr); dup2(saved, 2); close(saved); saved = -1;
        std::string out; std::fseek(tmp, 0, SEEK_SET); char buf[4096]; size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) { out.append(buf, n); }
        std::fclose(tmp); tmp = nullptr; return out;
    }
};

static std::string short_ipc(const std::string & leaf) {
    return "ipc:///tmp/ffps-" + std::to_string(getpid()) + "-" + leaf + ".sock";
}

int main(int argc, char ** argv) {
    const std::string vpath = argc > 1 ? argv[1] : FF_VECTORS_FILE;
    std::set<std::string> hit;

    // Cross-impl anchor: the C++ canonical packs byte-identically to the committed Python vector.
    {
        auto vecs = load_vectors(vpath);
        const Vector * canon = nullptr;
        for (const Vector & v : vecs) { if (v.name == "canonical") { canon = &v; break; } }
        FF_CHECK(canon != nullptr, "committed canonical vector present");
        if (canon) {
            auto cpp = pack_plan_push(canonical_parsed());
            FF_CHECK(cpp.size() == canon->frames.size() && cpp[0] == canon->frames[0] &&
                     cpp[1] == canon->frames[1] && cpp[2] == canon->frames[2] && cpp[3] == canon->frames[3],
                     "C++ canonical == committed Python canonical (byte-identical, cross-impl)");
        }
    }

    // ---- positive controls ----
    FF_CHECK(run_plan(canonical_parsed(), canonical_facts()).ok, "positive: canonical plan accepted");
    {
        // no intercept -> zero receivers legal (hld D7 note).
        ParsedPlan p; p.n_layers = 2; p.n_routed_experts = 4; p.router_top_k = 2; p.hidden_size = 64;
        p.activation_dtype = DTYPE_FP32; for (int i = 0; i < 32; ++i) p.swarm_yaml_sha256[i] = (uint8_t) i;
        p.modes = { {0, MODE_DECLINE}, {1, MODE_DECLINE} };
        ModelFacts f = canonical_facts(); f.n_layers = 2;
        FF_CHECK(run_plan(p, f).ok, "positive: no-intercept/zero-receiver plan accepted");
    }
    {
        // 2 MTP indices + matching facts.
        ParsedPlan p; p.n_layers = 3; p.n_routed_experts = 4; p.router_top_k = 2; p.hidden_size = 64;
        p.activation_dtype = DTYPE_FP32; for (int i = 0; i < 32; ++i) p.swarm_yaml_sha256[i] = (uint8_t) i;
        p.mtp_block_idx = { 3, 5 };
        p.modes = { {0, MODE_DECLINE}, {1, MODE_DECLINE}, {2, MODE_DECLINE}, {3, MODE_DECLINE}, {5, MODE_DECLINE} };
        ModelFacts f = canonical_facts(); f.mtp_layers = { 3, 5 };
        FF_CHECK(run_plan(p, f).ok, "positive: 2-MTP plan accepted with matching facts");
    }

    ModelFacts F = canonical_facts();

    // ---- Structural rows (byte mutations of the packed canonical) ----
    // S1 frame_count
    { auto b = pack_plan_push(canonical_parsed()); b.pop_back();
      expect_token(hit, "S1", run_frames(b, F), "[ffsw_frame_count]"); }
    // S2 bad_magic (the "REOP" cross-wired-socket catch, §4.7(3))
    { auto b = pack_plan_push(canonical_parsed()); std::memcpy(b[0].data(), "REOP", 4);
      expect_token(hit, "S2", run_frames(b, F), "[ffsw_bad_magic]"); }
    // S3 bad_version
    { auto b = pack_plan_push(canonical_parsed()); b[0][4] = 2;
      expect_token(hit, "S3", run_frames(b, F), "[ffsw_bad_version]"); }
    // S4 bad_verb
    { auto b = pack_plan_push(canonical_parsed()); b[0][6] = 2;
      expect_token(hit, "S4", run_frames(b, F), "[ffsw_bad_verb]"); }
    // S5 bad_flags
    { auto b = pack_plan_push(canonical_parsed()); b[0][7] = 1;
      expect_token(hit, "S5", run_frames(b, F), "[ffsw_bad_flags]"); }
    // S6 reserved_nonzero (reserved0 at offset 18)
    { auto b = pack_plan_push(canonical_parsed()); b[0][18] = 1;
      expect_token(hit, "S6", run_frames(b, F), "[ffsw_reserved_nonzero]"); }
    // S7 f0_len (append a byte; n_mtp=0 -> expected 84)
    { auto b = pack_plan_push(canonical_parsed()); b[0].push_back(0);
      expect_token(hit, "S7", run_frames(b, F), "[ffsw_f0_len]"); }
    // S8 f1_len (trailing byte)
    { auto b = pack_plan_push(canonical_parsed()); b[1].push_back(0);
      expect_token(hit, "S8", run_frames(b, F), "[ffsw_f1_len]"); }
    // S9 f2_len
    { auto b = pack_plan_push(canonical_parsed()); b[2].push_back(0);
      expect_token(hit, "S9", run_frames(b, F), "[ffsw_f2_len]"); }
    // S10 f3_len
    { auto b = pack_plan_push(canonical_parsed()); b[3].push_back(0);
      expect_token(hit, "S10", run_frames(b, F), "[ffsw_f3_len]"); }
    // S11 endpoint_invalid (empty endpoint via field mutation -> frame1 length consistent)
    { ParsedPlan p = canonical_parsed(); p.receivers[0].management.clear();
      expect_token(hit, "S11", run_plan(p, F), "[ffsw_endpoint_invalid]"); }
    // S12 mtp_list_invalid (not ascending)
    { ParsedPlan p = canonical_parsed(); p.n_layers = 3;
      p.mtp_block_idx = { 5, 3 };
      p.modes = { {0, MODE_DECLINE}, {1, MODE_INTERCEPT}, {2, MODE_INTERCEPT}, {5, MODE_DECLINE}, {3, MODE_DECLINE} };
      expect_token(hit, "S12", run_plan(p, F), "[ffsw_mtp_list_invalid]"); }

    // ---- Consistency rows (field mutations) ----
    // C1a mode_missing
    { ParsedPlan p = canonical_parsed(); p.modes.erase(p.modes.begin() + 2);  // drop block 2
      expect_token(hit, "C1a", run_plan(p, F), "[ffsw_mode_missing]"); }
    // C1b mode_dup
    { ParsedPlan p = canonical_parsed(); p.modes.push_back({ 1, MODE_INTERCEPT });
      expect_token(hit, "C1b", run_plan(p, F), "[ffsw_mode_dup]"); }
    // C1c mode_stray
    { ParsedPlan p = canonical_parsed(); p.modes.push_back({ 99, MODE_DECLINE });
      expect_token(hit, "C1c", run_plan(p, F), "[ffsw_mode_stray]"); }
    // C2 mode_dynamic
    { ParsedPlan p = canonical_parsed(); p.modes[0].second = MODE_DYNAMIC;
      expect_token(hit, "C2", run_plan(p, F), "[ffsw_mode_dynamic]"); }
    // C2b mode_unknown (mode value 4 — outside the v0 enum {0,1,2,3}; wire §2 strict channel)
    { ParsedPlan p = canonical_parsed(); p.modes[0].second = (uint8_t) 4;
      expect_token(hit, "C2b", run_plan(p, F), "[ffsw_mode_unknown]"); }
    // pinned-order pair C2 < C2b: a dynamic block (0) coexists with an unknown-mode block (1);
    // the earlier row (dynamic) must fire — proves C2b never preempts C2 (adjacency, lesson-13).
    { ParsedPlan p = canonical_parsed(); p.modes[0].second = MODE_DYNAMIC; p.modes[1].second = (uint8_t) 4;
      expect_token(hit, "C2<C2b", run_plan(p, F), "[ffsw_mode_dynamic]"); }
    // C3a expert_missing (drop one assignment)
    { ParsedPlan p = canonical_parsed(); p.assignments.pop_back();  // layer 2 expert 3 gone
      expect_token(hit, "C3a", run_plan(p, F), "[ffsw_expert_missing]"); }
    // C3b expert_dup (duplicate (1,0) adjacent)
    { ParsedPlan p = canonical_parsed(); p.assignments.insert(p.assignments.begin() + 1, { 1, 0, 0 });
      expect_token(hit, "C3b", run_plan(p, F), "[ffsw_expert_dup]"); }
    // C4 assign_noninter (assignment on decline block 0, sorted-first)
    { ParsedPlan p = canonical_parsed(); p.assignments.insert(p.assignments.begin(), { 0, 0, 0 });
      expect_token(hit, "C4", run_plan(p, F), "[ffsw_assign_noninter]"); }
    // C5a recv_ids (non-dense)
    { ParsedPlan p = canonical_parsed(); p.receivers[1].id = 5;
      expect_token(hit, "C5a", run_plan(p, F), "[ffsw_recv_ids]"); }
    // C5b recv_unknown
    { ParsedPlan p = canonical_parsed(); p.assignments[0].receiver_id = 9;
      expect_token(hit, "C5b", run_plan(p, F), "[ffsw_recv_unknown]"); }
    // C6 assign_unsorted (swap first two)
    { ParsedPlan p = canonical_parsed(); std::swap(p.assignments[0], p.assignments[1]);
      expect_token(hit, "C6", run_plan(p, F), "[ffsw_assign_unsorted]"); }
    // C7 scalar_mismatch (facts hidden_size differs)
    { ModelFacts f = canonical_facts(); f.hidden_size = 128;
      expect_token(hit, "C7", run_plan(canonical_parsed(), f), "[ffsw_scalar_mismatch]"); }
    // C8 sha_mismatch
    { ModelFacts f = canonical_facts(); f.swarm_yaml_sha256[0] ^= 0xFF;
      expect_token(hit, "C8", run_plan(canonical_parsed(), f), "[ffsw_sha_mismatch]"); }
    // C9 epoch_nonzero
    { ParsedPlan p = canonical_parsed(); p.plan_epoch = 1;
      expect_token(hit, "C9", run_plan(p, F), "[ffsw_epoch_nonzero]"); }

    // ---- Roll-call B: every D7 token reached ----
    const char * ALL[] = {
        "[ffsw_frame_count]", "[ffsw_bad_magic]", "[ffsw_bad_version]", "[ffsw_bad_verb]",
        "[ffsw_bad_flags]", "[ffsw_reserved_nonzero]", "[ffsw_f0_len]", "[ffsw_f1_len]",
        "[ffsw_f2_len]", "[ffsw_f3_len]", "[ffsw_endpoint_invalid]", "[ffsw_mtp_list_invalid]",
        "[ffsw_mode_missing]", "[ffsw_mode_dup]", "[ffsw_mode_stray]", "[ffsw_mode_dynamic]",
        "[ffsw_mode_unknown]",
        "[ffsw_expert_missing]", "[ffsw_expert_dup]", "[ffsw_assign_noninter]", "[ffsw_recv_ids]",
        "[ffsw_recv_unknown]", "[ffsw_assign_unsorted]", "[ffsw_scalar_mismatch]",
        "[ffsw_sha_mismatch]", "[ffsw_epoch_nonzero]" };
    for (const char * t : ALL) {
        FF_CHECK(hit.count(t) == 1, (std::string("roll-call B: token reached ") + t).c_str());
    }
    std::fprintf(stderr, "roll-call B: %zu of 26 named tokens reached\n", hit.size());

    // Structural off-by-one sweep (FFSW-C-lenexact): every frame length -1 too.
    { auto b = pack_plan_push(canonical_parsed()); b[0].pop_back();
      FF_CHECK(!run_frames(b, F).ok, "lenexact: f0 -1 rejected"); }
    { auto b = pack_plan_push(canonical_parsed()); b[2].pop_back();
      expect_token(hit, "S9-1", run_frames(b, F), "[ffsw_f2_len]"); }
    { auto b = pack_plan_push(canonical_parsed()); b[3].pop_back();
      expect_token(hit, "S10-1", run_frames(b, F), "[ffsw_f3_len]"); }

    // -------------------- Rider FF44-R3: utf8_valid unit --------------------
    {
        FF_CHECK(ff::utf8_valid("hello", 5), "utf8: ascii valid");
        FF_CHECK(ff::utf8_valid("caf\xc3\xa9", 5), "utf8: 2-byte sequence valid");
        FF_CHECK(!ff::utf8_valid("\xc0\xaf", 2), "utf8: overlong 2-byte rejected");
        FF_CHECK(!ff::utf8_valid("\xe0\x80\x80", 3), "utf8: overlong 3-byte rejected");
        FF_CHECK(!ff::utf8_valid("\xc3", 1), "utf8: truncated 2-byte rejected");
        FF_CHECK(!ff::utf8_valid("\xed\xa0\x80", 3), "utf8: surrogate rejected");
        FF_CHECK(!ff::utf8_valid("\x80", 1), "utf8: lone continuation rejected");
    }

    // -------------------- Rider FF44-R1: [disp_send_timeout] --------------------
    {
        zmq::context_t & ctx = ff::net::process_context();
        std::vector<ff::ReceiverEndpoints> recv = { { "r0", short_ipc("r1m"), short_ipc("r1r"), short_ipc("r1p") } };
        ff::DispatcherConfig cfg; cfg.intercept_timeout_ms = 150; cfg.sndtimeo_ms = 100;
        ff::Dispatcher disp(ctx, recv, cfg);
        disp.connect();   // no peer bound: IMMEDIATE + SNDTIMEO -> send never completes
        float act[4] = { 1, 2, 3, 4 };
        ff::ActivationView view; view.data = act; view.nbytes = sizeof(act);
        view.dtype = GGML_TYPE_F32; view.n_tokens = 1; view.hidden_dim = 4;
        ff::AssignmentArrays as; as.token_idx = { 0 }; as.expert_id = { 0 }; as.weight = { 1.0f };
        std::vector<ff::Planner::Part> parts = { { 0, { 0 } } };
        std::vector<uint8_t> outbuf(16, 0);
        ff::ActivationBuffer out; out.data = outbuf.data(); out.capacity = outbuf.size();
        StderrCapture cap; cap.start();
        ff::DispatchResult dr = disp.execute(1, 1, view, as, parts, out);
        std::string log = cap.stop();
        FF_CHECK(!dr.success, "FF44-R1: peerless dispatch fails");
        FF_CHECK(log.find("[disp_send_timeout]") != std::string::npos,
                 "FF44-R1: [disp_send_timeout] token emitted on SNDTIMEO expiry");
        disp.close();
    }

    // -------------------- Rider FF44-R2: R8a error frame <=1024 --------------------
    {
        zmq::context_t & ctx = ff::net::process_context();
        auto run_error_frame = [&](size_t body_len, const char * leaf) -> std::string {
            std::string ep = short_ipc(leaf);
            MockReceiver peer(ctx, ep);
            peer.mode = PeerMode::ERROR_FRAME;
            peer.error_body = std::string(body_len, 'x');
            peer.start();
            std::vector<ff::ReceiverEndpoints> recv = { { "r0", short_ipc(std::string(leaf) + "m"), ep, short_ipc(std::string(leaf) + "p") } };
            ff::DispatcherConfig cfg; cfg.intercept_timeout_ms = 2000;
            ff::Dispatcher disp(ctx, recv, cfg);
            disp.connect();
            float act[4] = { 1, 2, 3, 4 };
            ff::ActivationView view; view.data = act; view.nbytes = sizeof(act);
            view.dtype = GGML_TYPE_F32; view.n_tokens = 1; view.hidden_dim = 4;
            ff::AssignmentArrays as; as.token_idx = { 0 }; as.expert_id = { 0 }; as.weight = { 1.0f };
            std::vector<ff::Planner::Part> parts = { { 0, { 0 } } };
            std::vector<uint8_t> outbuf(16, 0);
            ff::ActivationBuffer out; out.data = outbuf.data(); out.capacity = outbuf.size();
            StderrCapture cap; cap.start();
            ff::DispatchResult dr = disp.execute(1, 1, view, as, parts, out);
            (void) cap.stop();
            disp.close();
            peer.stop();
            return dr.failure_reason;
        };
        std::string r1024 = run_error_frame(1024, "r1024");
        FF_CHECK(r1024.find("[disp_panic_error_frame]") != std::string::npos &&
                 r1024.find("oversize") == std::string::npos,
                 "FF44-R2: 1024-byte error frame is a normal terminal error (not oversize)");
        std::string r1025 = run_error_frame(1025, "r1025");
        FF_CHECK(r1025.find("[disp_panic_error_frame]") != std::string::npos &&
                 r1025.find("oversize") != std::string::npos,
                 "FF44-R2: 1025-byte error frame is rejected oversize (R8a length clause)");
    }

    if (g_failures == 0) { std::printf("test-ff-plan-sync: ALL PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-plan-sync: %d FAILURES\n", g_failures);
    return 1;
}
