// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. Declared "scaffolding not product surface"
// at the todo-20 closeout (parkinglot T20 proposal 4, 2026-07-06; built by todo-21). The v0
// product worker is python/ff_worker; this profiling apparatus is banked, not a deployed path.
// (tech-debt C-7/C-8, 2026-07-08.)
// T21 profile handlers — see ff/profile_handlers.h. Mirrors python/ff_worker request/response
// framing (reo-p §5) using the canonical C++ REOP codec (ff/reop_wire.h).

#include "ff/profile_handlers.h"
#include "ff/reop_wire.h"

#include <cstring>

namespace ff {
namespace profile {

namespace {

constexpr size_t ESIZE_FP32 = 4;

// Build a 40-byte response header echoing the request (reo-p §5 response frames): echoes
// request_id/layer_idx/n_tokens/hidden_dim/activation_dtype; n_assignments=0; bit0 set iff error.
Frame response_header(const reop::Header & req, bool error) {
    reop::Header h;                       // defaults: magic REOP, version 1, header_size 40
    h.verb             = req.verb;
    h.flags            = error ? reop::FLAG_ERROR : 0;
    h.wire_quant_scheme = reop::WIRE_QUANT_NONE;
    h.activation_dtype = req.activation_dtype;
    h.request_id       = req.request_id;
    h.layer_idx        = req.layer_idx;
    h.n_tokens         = req.n_tokens;
    h.hidden_dim       = req.hidden_dim;
    h.n_assignments    = 0;
    Frame out(reop::HEADER_SIZE);
    reop::pack_header(h, out.data());
    return out;
}

// A best-effort response header when the request header could not be fully parsed (echo if the
// magic was ok, else a minimal header with the socket's default verb). Mirrors
// wire.best_effort_response_header.
Frame best_effort_header(const Frame & frame0, uint16_t default_verb, bool error) {
    reop::Header h; std::string tok;
    if (frame0.size() == reop::HEADER_SIZE &&
        reop::unpack_header(frame0.data(), frame0.size(), &h, &tok) &&
        std::memcmp(h.magic, reop::MAGIC, 4) == 0) {
        return response_header(h, error);
    }
    reop::Header m;
    m.verb  = default_verb;
    m.flags = error ? reop::FLAG_ERROR : 0;
    m.activation_dtype = 0;
    m.request_id = 0; m.layer_idx = 0; m.n_tokens = 0; m.hidden_dim = 0; m.n_assignments = 0;
    Frame out(reop::HEADER_SIZE);
    reop::pack_header(m, out.data());
    return out;
}

// A UTF-8 error payload, capped at 1024 bytes (reo-p §5). Format "reason: message".
Frame error_payload(const std::string & reason, const std::string & message) {
    std::string s = reason + ": " + message;
    if (s.size() > 1024) { s.resize(1024); }
    return Frame(s.begin(), s.end());
}

HandlerResult error_result(const Frame & frame0, uint16_t default_verb,
                           const std::string & reason, const std::string & message) {
    HandlerResult r;
    r.is_error = true;
    r.frames.push_back(best_effort_header(frame0, default_verb, /*error=*/true));
    r.frames.push_back(error_payload(reason, message));
    return r;
}

} // namespace

Handler Handler::make_null(uint32_t hidden_dim, const std::string & worker_name) {
    Handler h;
    h.mode_ = Mode::Null;
    h.hidden_dim_ = hidden_dim;
    h.name_ = worker_name;
    return h;
}

Handler Handler::make_kcpp(kcpp::ExpertSet experts, int num_threads, const std::string & worker_name) {
    Handler h;
    h.mode_ = Mode::Kcpp;
    h.experts_ = std::move(experts);
    h.hidden_dim_ = (uint32_t) h.experts_.hidden();
    h.num_threads_ = num_threads;
    h.name_ = worker_name;
    return h;
}

Handler Handler::make_ggml(kggml::ExpertSet experts, int num_threads, const std::string & worker_name) {
    Handler h;
    h.mode_ = Mode::Ggml;
    h.backend_kind_ = "ggml_cpu";
    h.ggml_experts_ = std::move(experts);
    h.hidden_dim_ = (uint32_t) h.ggml_experts_.hidden();
    h.num_threads_ = num_threads;
    h.name_ = worker_name;
    h.ggml_compute_ = std::make_shared<kggml::Compute>(num_threads);
    return h;
}

// todo-2-6 (D-b1): identical to make_ggml except the Compute is device-parametrized via the
// registry (nullptr/"CPU" delegates to the exact CPU ctor inside Compute).
const char * Handler::backend_kind_for_device(const char * device) {
    // codex GATE-B M2: explicit fail-closed mapping (lesson-38 consumer 7). Unknown
    // families deliberately produce a kind no validator accepts.
    if (!device || std::strcmp(device, "CPU") == 0) { return "ggml_cpu"; }
    if (std::strncmp(device, "CUDA", 4) == 0)   { return "ggml_cuda"; }
    if (std::strncmp(device, "Vulkan", 6) == 0) { return "ggml_vulkan"; }
    return "ggml_unknown_device";
}

Handler Handler::make_ggml_dev(kggml::ExpertSet experts, const char * device, int num_threads,
                               const std::string & worker_name) {
    Handler h;
    h.mode_ = Mode::Ggml;
    h.backend_kind_ = backend_kind_for_device(device);
    h.ggml_experts_ = std::move(experts);
    h.hidden_dim_ = (uint32_t) h.ggml_experts_.hidden();
    h.num_threads_ = num_threads;
    h.name_ = worker_name;
    h.ggml_compute_ = std::make_shared<kggml::Compute>(device, num_threads);
    if (!h.ggml_compute_->ok()) {
        std::fprintf(stderr, "ff-profile: make_ggml_dev: Compute init FAILED for device '%s' "
                             "(structural — requests will error)\n", device ? device : "CPU");
    }
    return h;
}

HandlerResult Handler::handle_expert_compute(const Frames & req) const {
    const Frame empty;
    const Frame & f0 = req.empty() ? empty : req[0];

    // Parse header (frame 0).
    if (req.empty() || req[0].size() != reop::HEADER_SIZE) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "bad-header-size",
                            "header frame is not 40 bytes");
    }
    reop::Header h; std::string tok;
    if (!reop::unpack_header(req[0].data(), req[0].size(), &h, &tok)) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "bad-header", tok);
    }
    if (h.verb != reop::VERB_EXPERT_COMPUTE) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "bad-verb",
                            "verb is not expert_compute (2)");
    }
    // v0 profiling wire is fp32.
    if (h.activation_dtype != reop::DTYPE_FP32) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "dtype-mismatch",
                            "profiling wire requires activation_dtype=fp32(2)");
    }
    if (hidden_dim_ != 0 && h.hidden_dim != hidden_dim_) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "hidden-dim-mismatch",
                            "hidden_dim != worker hidden");
    }
    if (h.n_tokens == 0) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "n-tokens-range", "n_tokens == 0");
    }
    if (h.n_assignments == 0) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "n-assignments-range",
                            "n_assignments == 0");
    }
    if (req.size() != 5) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "bad-frame-count",
                            "expert_compute needs exactly 5 frames");
    }
    const size_t act_bytes = (size_t) h.n_tokens * h.hidden_dim * ESIZE_FP32;
    const size_t soa_bytes = (size_t) h.n_assignments * 4;
    if (req[1].size() != act_bytes) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "frame1-size", "activation frame size");
    }
    if (req[2].size() != soa_bytes || req[3].size() != soa_bytes || req[4].size() != soa_bytes) {
        return error_result(f0, reop::VERB_EXPERT_COMPUTE, "soa-frame-size", "SoA frame size");
    }

    // The response payload is UNCONDITIONALLY full-size (this is what makes the null decline
    // structurally return full bytes — R8b guard). Zero it, then (Kcpp) compute into it.
    HandlerResult r;
    r.frames.push_back(response_header(h, /*error=*/false));
    Frame payload(act_bytes, 0);          // zero-filled full-size fp32 out

    if (mode_ == Mode::Kcpp) {
        const float * activation = reinterpret_cast<const float *>(req[1].data());
        const uint32_t * token_idx = reinterpret_cast<const uint32_t *>(req[2].data());
        const uint32_t * expert_id = reinterpret_cast<const uint32_t *>(req[3].data());
        const float * weight = reinterpret_cast<const float *>(req[4].data());
        float * out = reinterpret_cast<float *>(payload.data());
        std::string err;
        bool ok = kcpp::compute(experts_, (int) h.layer_idx, activation,
                                (int) h.n_tokens, (int) h.hidden_dim,
                                token_idx, expert_id, weight, (int) h.n_assignments,
                                out, num_threads_, &err);
        if (!ok) {
            return error_result(f0, reop::VERB_EXPERT_COMPUTE, "backend-error", err);
        }
    } else if (mode_ == Mode::Ggml) {
        const float * activation = reinterpret_cast<const float *>(req[1].data());
        const uint32_t * token_idx = reinterpret_cast<const uint32_t *>(req[2].data());
        const uint32_t * expert_id = reinterpret_cast<const uint32_t *>(req[3].data());
        const float * weight = reinterpret_cast<const float *>(req[4].data());
        float * out = reinterpret_cast<float *>(payload.data());
        std::string err;
        bool ok = ggml_compute_ && kggml::compute_request(
            ggml_experts_, *ggml_compute_, (int) h.layer_idx, activation,
            (int) h.n_tokens, (int) h.hidden_dim,
            token_idx, expert_id, weight, (int) h.n_assignments, out, &err);
        if (!ok) {
            if (!ggml_compute_) { err = "ggml compute state missing"; }
            return error_result(f0, reop::VERB_EXPERT_COMPUTE, "backend-error", err);
        }
    }
    r.frames.push_back(std::move(payload));
    return r;
}

HandlerResult Handler::handle_describe(const Frames & req) const {
    const Frame empty;
    const Frame & f0 = req.empty() ? empty : req[0];
    if (req.empty() || req[0].size() != reop::HEADER_SIZE) {
        return error_result(f0, reop::VERB_DESCRIBE, "bad-header-size", "header not 40 bytes");
    }
    reop::Header h; std::string tok;
    if (!reop::unpack_header(req[0].data(), req[0].size(), &h, &tok)) {
        return error_result(f0, reop::VERB_DESCRIBE, "bad-header", tok);
    }
    if (h.verb != reop::VERB_DESCRIBE) {
        return error_result(f0, reop::VERB_DESCRIBE, "bad-verb", "verb is not describe (1)");
    }
    // Minimal UTF-8 YAML body (spec OQ3): describe_probe only checks header+frames+UTF-8.
    HandlerResult r;
    r.frames.push_back(response_header(h, /*error=*/false));
    // backend_kind is the D5 registration name — for ggml workers the TRUE lane kind
    // (ggml_cpu / ggml_cuda / ggml_vulkan per the device, codex GATE-B M2 — a device
    // worker must never masquerade as ggml_cpu in describe); ff-worker-cpp for the
    // null/kcpp transport instrument. compute_kind names the kernel.
    const char * backend_kind = backend_kind_.c_str();
    const char * compute_kind = (mode_ == Mode::Ggml) ? "k_ggml"
                              : (mode_ == Mode::Kcpp) ? "k_cpp" : "null";
    std::string body = std::string("backend_kind: ") + backend_kind + "\n"
                       "worker_name: " + name_ + "\n"
                       "compute_kind: " + compute_kind + "\n"
                       "activation_dtype: fp32\n"
                       "hidden_dim: " + std::to_string(hidden_dim_) + "\n";
    r.frames.push_back(Frame(body.begin(), body.end()));
    return r;
}

HandlerResult Handler::handle(const Frames & req, bool * bad_magic_reset) const {
    if (bad_magic_reset) { *bad_magic_reset = false; }
    // Bad magic → REP reset with no reply (reo-p §7). Detect it up front on frame 0.
    if (!req.empty() && req[0].size() >= 4 && std::memcmp(req[0].data(), reop::MAGIC, 4) != 0) {
        if (bad_magic_reset) { *bad_magic_reset = true; }
        HandlerResult r; r.is_error = true;  // empty frames = caller resets, no reply
        return r;
    }
    // Route by verb (default to expert_compute if unparseable — the reop socket's verb).
    uint16_t verb = reop::VERB_EXPERT_COMPUTE;
    if (!req.empty() && req[0].size() == reop::HEADER_SIZE) {
        reop::Header h; std::string tok;
        if (reop::unpack_header(req[0].data(), req[0].size(), &h, &tok)) { verb = h.verb; }
    }
    if (verb == reop::VERB_DESCRIBE) { return handle_describe(req); }
    return handle_expert_compute(req);
}

} // namespace profile
} // namespace ff
