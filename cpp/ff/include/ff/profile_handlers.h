// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. Declared "scaffolding not product surface"
// at the todo-20 closeout (parkinglot T20 proposal 4, 2026-07-06; built by todo-21). The v0
// product worker is python/ff_worker; this profiling apparatus is banked, not a deployed path.
// (tech-debt C-7/C-8, 2026-07-08.)
// Speedwagon — T21 profile handlers: the shared expert_compute/describe request handlers used
// by BOTH ff-worker-cpp (zmq REP shell) and the in-head inproc receiver thread — "same worker
// code on both legs" holds by construction (one TU). Two compute backends:
//   * NullHandler — validate, zero-fill a FULL-SIZE (n_tokens*hidden*esize) response payload,
//     compute NOTHING. This is a BACKEND SUBSTITUTION (hld §2 hazard note) — NOT the seam's
//     DECLINE mode and NOT a wire verb; layer mode stays INTERCEPT, the full round-trip happens,
//     only the matmul is skipped. Full bytes are structural: the Dispatcher panics on an
//     undersized response ([disp_resp_size_mismatch], R8b).
//   * KcppHandler — the ff_kcpp naive-v1 fp32 kernel (K_cpp).
//
// Zmq-free (operates on raw frame byte-buffers) — reuses the canonical REOP codec (ff/reop_wire.h)
// so the response header echoes exactly as the Python Receiver's response_header does. Frame
// contract is reo-p §5 (5-frame request / 2-frame response), mirrored from python/ff_worker
// (receiver.py / validation.py / wire.py).
#pragma once

#include "ff/kcpp.h"
#include "ff/kggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ff {
namespace profile {

using Frame  = std::vector<uint8_t>;
using Frames = std::vector<Frame>;

// The result of handling one request: the response frames to send back. On the error path
// `is_error` is set and frames = { response-header(bit0=1), utf8 reason (<=1024B) }.
struct HandlerResult {
    Frames frames;
    bool is_error = false;
};

// Compute mode of the worker/receiver.
//   Null  — validate + zero-fill (transport instrument).
//   Kcpp  — the naive fp32 kernel (K_cpp).
//   Ggml  — the head's own ggml-Q4 mul_mat_id kernel on quantized-resident shards (K_ggml; T23).
enum class Mode { Null, Kcpp, Ggml };

// A profiling handler = a mode + (for Kcpp) a loaded ExpertSet. Construct once per worker.
class Handler {
public:
    // Null-compute worker. hidden_dim is the model hidden (for full-size response sizing +
    // the C2 hidden check); it is taken from the request header and (if >0) cross-checked here.
    static Handler make_null(uint32_t hidden_dim, const std::string & worker_name);
    // Kernel worker over a loaded ExpertSet (K_cpp).
    static Handler make_kcpp(kcpp::ExpertSet experts, int num_threads, const std::string & worker_name);
    // ggml-Q4 worker over a quantized-resident kggml::ExpertSet (K_ggml; T23, hld D1). Creates the
    // persistent CPU backend + gallocr (num_threads) at construction.
    static Handler make_ggml(kggml::ExpertSet experts, int num_threads, const std::string & worker_name);
    // todo-2-6 (D-b1): device-parametrized ggml worker — the Compute backend/gallocr come
    // from ggml's device registry ("CUDA0"/...). device nullptr/"CPU" == make_ggml exactly.
    // The caller loads the ExpertSet with the SAME device (weights + graph co-resident).
    static Handler make_ggml_dev(kggml::ExpertSet experts, const char * device, int num_threads,
                                 const std::string & worker_name);
    // codex GATE-B M2 (the SEVENTH lesson-38 vocabulary consumer): the describe echo's
    // backend_kind for a registry device string. Explicit fail-closed mapping —
    // nullptr/"CPU" => ggml_cpu, CUDA* => ggml_cuda, Vulkan* => ggml_vulkan; an
    // unrecognized device family maps to "ggml_unknown_device", which any validator's
    // fail-closed kind check REJECTS (honest — never a ggml_cpu masquerade).
    static const char * backend_kind_for_device(const char * device);

    // Handle a 5-frame expert_compute request. Never throws; any malformity → a bit-0 error
    // frame (<=1024B). On success: 2 frames — echo response header + a full-size fp32 payload
    // (zeros for Null, kcpp::compute output for Kcpp).
    HandlerResult handle_expert_compute(const Frames & req) const;

    // Handle a describe request (verb 1). Minimal UTF-8 YAML body — enough for describe_probe,
    // which validates header + frame count + UTF-8 only (spec OQ3). Documented non-goal:
    // describe_v0_v5 schema completeness.
    HandlerResult handle_describe(const Frames & req) const;

    // Route a request by its header verb (used by the zmq REP loop + inproc thread). A bad
    // magic returns is_error with EMPTY frames — the caller must RESET the REP with no reply
    // (reo-p §7). Any other malformity returns a bit-0 error frame.
    HandlerResult handle(const Frames & req, bool * bad_magic_reset) const;

    Mode mode() const { return mode_; }
    uint32_t hidden_dim() const { return hidden_dim_; }
    // The kind the describe echo reports (codex GATE-B M2): ggml_cpu / ggml_cuda /
    // ggml_vulkan on ggml workers (per the lane's device), ff-worker-cpp otherwise.
    const char * describe_backend_kind() const { return backend_kind_.c_str(); }

private:
    Mode mode_ = Mode::Null;
    uint32_t hidden_dim_ = 0;
    int num_threads_ = 1;
    std::string backend_kind_ = "ff-worker-cpp";
    std::string name_;
    kcpp::ExpertSet experts_;
    kggml::ExpertSet ggml_experts_;
    // Persistent ggml compute state (backend + gallocr), shared so a copied Handler shares one
    // owner (freed once). Mutated through the shared_ptr in the const handle path (single in-flight).
    std::shared_ptr<kggml::Compute> ggml_compute_;
};

} // namespace profile
} // namespace ff
