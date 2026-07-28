// SPDX-License-Identifier: MIT
// T21 U-3 — the profile null handler: full-size zero payload (the full-bytes decline is
// STRUCTURAL — n_tokens*hidden*4 unconditionally), echo header bit0=0, malformed → error frame
// <=1024B, bad magic → reset with no reply. Optional argv[1]=fixture dir → also checks the Kcpp
// handler wraps kcpp::compute byte-for-byte.

#include "ff/profile_handlers.h"
#include "ff/reop_wire.h"
#include "ff/kcpp.h"
#include "ff/kggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++g_fail; } \
} while (0)

using ff::profile::Frame;
using ff::profile::Frames;

static Frame make_header(uint16_t verb, uint32_t layer, uint32_t n_tokens, uint32_t hidden,
                         uint32_t n_asg, uint64_t rid, const char magic[4]) {
    ff::reop::Header h;
    std::memcpy(h.magic, magic, 4);
    h.verb = verb; h.flags = 0; h.activation_dtype = ff::reop::DTYPE_FP32;
    h.request_id = rid; h.layer_idx = layer; h.n_tokens = n_tokens;
    h.hidden_dim = hidden; h.n_assignments = n_asg;
    Frame f(ff::reop::HEADER_SIZE);
    ff::reop::pack_header(h, f.data());
    return f;
}

static Frames make_request(uint32_t layer, uint32_t n_tokens, uint32_t hidden, uint32_t n_asg,
                           const std::vector<uint32_t> & tok, const std::vector<uint32_t> & exp,
                           const std::vector<float> & w, const std::vector<float> & act) {
    Frames req;
    req.push_back(make_header(ff::reop::VERB_EXPERT_COMPUTE, layer, n_tokens, hidden, n_asg, 42, "REOP"));
    Frame af(act.size() * 4); std::memcpy(af.data(), act.data(), af.size()); req.push_back(af);
    Frame tf(tok.size() * 4); std::memcpy(tf.data(), tok.data(), tf.size()); req.push_back(tf);
    Frame ef(exp.size() * 4); std::memcpy(ef.data(), exp.data(), ef.size()); req.push_back(ef);
    Frame wf(w.size() * 4);   std::memcpy(wf.data(), w.data(),   wf.size()); req.push_back(wf);
    return req;
}

static uint16_t resp_flags(const Frame & hdr) {
    ff::reop::Header h; std::string tok;
    ff::reop::unpack_header(hdr.data(), hdr.size(), &h, &tok);
    return h.flags;
}

int main(int argc, char ** argv) {
    // --- null handler: full-size zero payload for varied (n_tokens, n_assignments) ---
    ff::profile::Handler null_h = ff::profile::Handler::make_null(/*hidden=*/8, "p-null");
    struct Dims { uint32_t n_tokens, n_asg; };
    for (Dims d : { Dims{1, 1}, Dims{3, 6}, Dims{16, 32} }) {
        const uint32_t hidden = 8, layer = 10;
        std::vector<uint32_t> tok(d.n_asg, 0), exp(d.n_asg, 0);
        std::vector<float> w(d.n_asg, 1.0f);
        std::vector<float> act((size_t) d.n_tokens * hidden, 1.5f);
        Frames req = make_request(layer, d.n_tokens, hidden, d.n_asg, tok, exp, w, act);
        auto res = null_h.handle_expert_compute(req);
        CHECK(!res.is_error, "null handler errored on a valid request");
        CHECK(res.frames.size() == 2, "null response frame count != 2");
        if (res.frames.size() == 2) {
            CHECK((resp_flags(res.frames[0]) & ff::reop::FLAG_ERROR) == 0, "null response bit0 set");
            size_t want = (size_t) d.n_tokens * hidden * 4;
            CHECK(res.frames[1].size() == want, "null payload != n_tokens*hidden*4 (full-bytes!)");
            bool all_zero = true;
            for (uint8_t b : res.frames[1]) { if (b != 0) { all_zero = false; break; } }
            CHECK(all_zero, "null payload not all-zero");
        }
    }

    // --- malformed: wrong activation frame size → error frame <=1024B, bit0=1 ---
    {
        std::vector<uint32_t> tok(1, 0), exp(1, 0);
        std::vector<float> w(1, 1.0f);
        std::vector<float> act(4, 1.0f);   // hidden mismatch (declared 8, only 4)
        Frames req = make_request(10, 1, 8, 1, tok, exp, w, act);
        auto res = null_h.handle_expert_compute(req);
        CHECK(res.is_error, "malformed request not flagged error");
        CHECK(res.frames.size() == 2, "error result frame count != 2");
        if (res.frames.size() == 2) {
            CHECK((resp_flags(res.frames[0]) & ff::reop::FLAG_ERROR) != 0, "error header bit0 not set");
            CHECK(res.frames[1].size() <= 1024, "error payload > 1024B");
        }
    }

    // --- bad frame count (2 frames) → error ---
    {
        Frames req; req.push_back(make_header(ff::reop::VERB_EXPERT_COMPUTE, 10, 1, 8, 1, 1, "REOP"));
        req.push_back(Frame(32, 0));
        auto res = null_h.handle_expert_compute(req);
        CHECK(res.is_error, "bad frame count not flagged");
    }

    // --- bad magic → handle() requests reset, EMPTY frames (no reply) ---
    {
        Frames req = make_request(10, 1, 8, 1, {0}, {0}, {1.0f}, std::vector<float>(8, 1.0f));
        // corrupt magic
        req[0][0] = 'X';
        bool reset = false;
        auto res = null_h.handle(req, &reset);
        CHECK(reset, "bad magic did not request REP reset");
        CHECK(res.frames.empty(), "bad magic must produce no reply frames");
    }

    // --- optional: Kcpp handler wraps kcpp::compute byte-for-byte (fixture dir given) ---
    if (argc >= 2) {
        std::string fix = argv[1];
        ff::kcpp::ExpertSet set; std::string err;
        bool ok = set.load(fix + "/golden", "q8_0", {{10, 0}, {10, 1}, {10, 2}}, &err);
        CHECK(ok, ("kcpp fixture load: " + err).c_str());
        if (ok) {
            const uint32_t hidden = (uint32_t) set.hidden(), layer = 10, n_tokens = 3;
            std::vector<uint32_t> tok = {0, 0, 1, 2};
            std::vector<uint32_t> exp = {0, 1, 2, 0};
            std::vector<float> w = {0.5f, 0.5f, 1.0f, 1.0f};
            std::vector<float> act((size_t) n_tokens * hidden);
            for (size_t i = 0; i < act.size(); ++i) { act[i] = 0.01f * (float) (i % 7) - 0.03f; }
            Frames req = make_request(layer, n_tokens, hidden, (uint32_t) tok.size(), tok, exp, w, act);

            ff::profile::Handler kh = ff::profile::Handler::make_kcpp(std::move(set), 1, "p-kcpp");
            auto res = kh.handle_expert_compute(req);
            CHECK(!res.is_error, "kcpp handler errored on valid request");
            CHECK(res.frames.size() == 2 && res.frames[1].size() == (size_t) n_tokens * hidden * 4,
                  "kcpp payload wrong size");
            // Direct kcpp::compute on the same inputs must byte-match the handler payload.
            ff::kcpp::ExpertSet set2; std::string e2;
            set2.load(fix + "/golden", "q8_0", {{10, 0}, {10, 1}, {10, 2}}, &e2);
            std::vector<float> direct((size_t) n_tokens * hidden, 0);
            ff::kcpp::compute(set2, layer, act.data(), n_tokens, hidden,
                              tok.data(), exp.data(), w.data(), (int) tok.size(),
                              direct.data(), 1, &e2);
            if (res.frames.size() == 2) {
                bool eq = std::memcmp(res.frames[1].data(), direct.data(),
                                      res.frames[1].size()) == 0;
                CHECK(eq, "Kcpp handler payload != direct kcpp::compute (wrapper bug)");
            }
        }
    }

    // --- todo-2-6 gap (codex GATE-B M2): the describe backend_kind vocabulary consumer ---
    {
        using ff::profile::Handler;
        // (a) the fail-closed mapping itself
        CHECK(std::strcmp(Handler::backend_kind_for_device(nullptr), "ggml_cpu") == 0,
              "M2 kind(nullptr) == ggml_cpu");
        CHECK(std::strcmp(Handler::backend_kind_for_device("CPU"), "ggml_cpu") == 0,
              "M2 kind(CPU) == ggml_cpu");
        CHECK(std::strcmp(Handler::backend_kind_for_device("CUDA0"), "ggml_cuda") == 0,
              "M2 kind(CUDA0) == ggml_cuda");
        CHECK(std::strcmp(Handler::backend_kind_for_device("Vulkan0"), "ggml_vulkan") == 0,
              "M2 kind(Vulkan0) == ggml_vulkan");
        CHECK(std::strcmp(Handler::backend_kind_for_device("SYCL0"), "ggml_unknown_device") == 0,
              "M2 kind(unknown family) fails closed (ggml_unknown_device)");
        // (b) the describe echo carries the TRUE kind end-to-end (device worker must not
        // masquerade as ggml_cpu). Empty set + failing Compute are fine: describe reads
        // only mode/kind/name/hidden.
        ff::kggml::ExpertSet empty_set;
        Handler hdev = Handler::make_ggml_dev(std::move(empty_set), "CUDA0", 1, "m2-dev");
        Frames dreq; dreq.push_back(make_header(ff::reop::VERB_DESCRIBE, 0, 0, 0, 0, 7, "REOP"));
        auto dres = hdev.handle_describe(dreq);
        CHECK(!dres.is_error && dres.frames.size() == 2, "M2 describe(make_ggml_dev CUDA0) replies");
        if (dres.frames.size() == 2) {
            std::string body(dres.frames[1].begin(), dres.frames[1].end());
            CHECK(body.find("backend_kind: ggml_cuda") != std::string::npos,
                  "M2 describe body reports backend_kind: ggml_cuda (not ggml_cpu)");
        }
        // (c) regression: the plain ggml worker still reports ggml_cpu, null reports ff-worker-cpp
        ff::kggml::ExpertSet empty2;
        Handler hcpu = Handler::make_ggml(std::move(empty2), 1, "m2-cpu");
        auto cres = hcpu.handle_describe(dreq);
        if (cres.frames.size() == 2) {
            std::string body(cres.frames[1].begin(), cres.frames[1].end());
            CHECK(body.find("backend_kind: ggml_cpu") != std::string::npos,
                  "M2 describe(make_ggml) still ggml_cpu");
        }
        Handler hnull = Handler::make_null(8, "m2-null");
        auto nres = hnull.handle_describe(dreq);
        if (nres.frames.size() == 2) {
            std::string body(nres.frames[1].begin(), nres.frames[1].end());
            CHECK(body.find("backend_kind: ff-worker-cpp") != std::string::npos,
                  "M2 describe(null) still ff-worker-cpp");
        }
    }

    if (g_fail == 0) { std::fprintf(stdout, "test-ff-null-handler: PASS\n"); return 0; }
    std::fprintf(stderr, "test-ff-null-handler: %d failure(s)\n", g_fail);
    return 1;
}
