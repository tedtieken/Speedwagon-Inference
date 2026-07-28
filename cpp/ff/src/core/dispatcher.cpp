// SPDX-License-Identifier: MIT
// Speedwagon v0 — the REOP client Dispatcher (v0spec §8; reo-p §7/§8/§10). todo-9 / T8.
//
// Wire mechanics only: sockets (3/Receiver, options-before-connect), zero-copy send,
// per-intercept deadline poll, retry-once-on-timeout/panic-on-second, terminal error
// frames, reo-p §10 response validation, deterministic placement-order recombine, clean
// shutdown. NEVER abort()s — a panic returns DispatchResult{success=false, failure_reason
// = "ff: [token] ..."}; the Seam hook records it and the shipped post-compute
// drain (ADR-003) converts it to GGML_STATUS_FAILED. No local-compute fallback anywhere.
//
// Verbatim upstream transcriptions (hld D5–D10) are quoted at each site.

#include "ff/dispatch.h"
#include "ff/reop_wire.h"
#include "ff/ffsw_wire.h"   // shared ff::utf8_valid (rider hld D11 §3)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace ff {

using namespace std::chrono;
static int64_t now_ms() {
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// todo-2-38: request-gated head phase trace. The trace-off hot path is one false
// range check; no clock calls, allocation, or file open. Selected spans buffer in
// memory and flush during normal process teardown, outside the measured token.
namespace {
struct HeadPhaseRecord {
    uint64_t request_id = 0;
    int layer_idx = -1;
    const char * phase = nullptr;
    int64_t start_ns = 0;
    int64_t end_ns = 0;
    size_t bytes = 0;
    int n_tokens = 0;
    int n_assignments = 0;
    int attempt = 0;
    int pid = 0;
    long tid = 0;
    int cpu_core = -1;
    std::string receiver;
    std::string detail;
};

class HeadPhaseTrace {
public:
    HeadPhaseTrace() {
        const char * p = std::getenv("FF_PHASE_TRACE_HEAD_PATH");
        const char * r = std::getenv("FF_PHASE_TRACE_RUN_ID");
        if (!p || !*p || !r || !*r) { return; }
        path_ = p; run_id_ = r;
        first_ = parse_u64("FF_PHASE_TRACE_REQUEST_FIRST");
        last_ = parse_u64("FF_PHASE_TRACE_REQUEST_LAST");
        token_idx_ = parse_i("FF_PHASE_TRACE_TOKEN_IDX", -1);
        decode_eval_idx_ = parse_i("FF_PHASE_TRACE_DECODE_EVAL_IDX", -1);
        const char * c = std::getenv("FF_PHASE_TRACE_CLOCK_DOMAIN");
        clock_domain_ = c && *c ? c : "monotonic_raw";
        active_ = first_ > 0 && last_ >= first_;
        if (active_) { records_.reserve(1024); }
    }

    ~HeadPhaseTrace() { flush(); }

    bool enabled(uint64_t request_id) const {
        return active_ && request_id >= first_ && request_id <= last_;
    }

    static int64_t now_ns() {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return (int64_t) ts.tv_sec * 1000000000ll + ts.tv_nsec;
    }

    void emit(uint64_t request_id, int layer_idx, const char * phase,
              int64_t start_ns, int64_t end_ns, size_t bytes, int n_tokens,
              int n_assignments, int attempt, const std::string & receiver = {},
              const std::string & detail = {}) {
        if (!enabled(request_id)) { return; }
        records_.push_back({request_id, layer_idx, phase, start_ns, end_ns, bytes,
                            n_tokens, n_assignments, attempt, (int) getpid(),
                            syscall(SYS_gettid), sched_getcpu(), receiver, detail});
    }

private:
    static uint64_t parse_u64(const char * name) {
        const char * s = std::getenv(name);
        return s && *s ? std::strtoull(s, nullptr, 10) : 0;
    }
    static int parse_i(const char * name, int fallback) {
        const char * s = std::getenv(name);
        return s && *s ? std::atoi(s) : fallback;
    }
    void flush() {
        if (!active_ || flushed_) { return; }
        flushed_ = true;
        std::ofstream out(path_, std::ios::out | std::ios::trunc);
        if (!out) { return; }
        size_t seq = 0;
        for (const auto & rec : records_) {
            out << "{\"schema_version\":1,\"run_id\":\"" << run_id_
                << "\",\"path\":\"seam\",\"phase\":\"" << rec.phase
                << "\",\"span_id\":\"head-" << rec.request_id << '-' << rec.phase << '-' << seq++
                << "\",\"parent_span_id\":\"request-" << rec.request_id
                << "\",\"request_id\":" << rec.request_id
                << ",\"layer_idx\":" << rec.layer_idx
                << ",\"token_idx\":" << token_idx_
                << ",\"decode_eval_idx\":" << decode_eval_idx_
                << ",\"clock_domain\":\"" << clock_domain_
                << "\",\"start_ns\":" << rec.start_ns
                << ",\"end_ns\":" << rec.end_ns
                << ",\"duration_ns\":" << (rec.end_ns - rec.start_ns)
                << ",\"pid\":" << rec.pid << ",\"tid\":" << rec.tid
                << ",\"cpu_core\":" << rec.cpu_core
                << ",\"backend\":\"" << (std::strcmp(rec.phase, "ipc_send") == 0 ||
                                                std::strcmp(rec.phase, "ipc_wait") == 0 ? "zmq" : "head_cpu")
                << "\",\"n_tokens\":" << rec.n_tokens
                << ",\"n_assignments\":" << rec.n_assignments
                << ",\"bytes\":" << rec.bytes
                << ",\"direction\":" << (std::strcmp(rec.phase, "ipc_send") == 0 ? "\"head_to_worker\"" : "null")
                << ",\"src_backend\":null,\"dst_backend\":null,\"device\":null,\"stream\":null,\"api\":null"
                << ",\"graph_reuse\":null,\"allocator_reuse\":null,\"success\":true,\"rc\":0"
                << ",\"retry_count\":" << rec.attempt
                << ",\"receiver\":\"" << rec.receiver << "\",\"detail\":\"" << rec.detail << "\"}\n";
        }
    }

    bool active_ = false;
    bool flushed_ = false;
    uint64_t first_ = 0;
    uint64_t last_ = 0;
    int token_idx_ = -1;
    int decode_eval_idx_ = -1;
    std::string path_;
    std::string run_id_;
    std::string clock_domain_;
    std::vector<HeadPhaseRecord> records_;
};

HeadPhaseTrace & head_phase_trace() {
    static HeadPhaseTrace trace;
    return trace;
}
} // namespace

// --- zero-copy activation frame (reo-p §8, VERBATIM pattern) -----------------
// "DO NOTHING. The ggml_tensor owns this memory." The deallocator captures nothing —
// ZMQ may invoke it on its internal IO thread, possibly after the enclosing function
// returns (Trap 7). Our callback is synchronous (ADR-003): the tensor/staging buffer is
// held alive for the whole op, which spans the dispatch exactly.
static void ff_activation_no_free(void * /*data*/, void * /*hint*/) { /* owner frees */ }

zmq::message_t make_activation_frame(const void * data, size_t nbytes) {
    return zmq::message_t(const_cast<void *>(data), nbytes, &ff_activation_no_free, nullptr);
}

// reo-p §7: "All socket options MUST be set BEFORE zmq_bind/zmq_connect … options set
// after binding/connecting silently have no effect on existing connections."
void configure_dispatcher_req(zmq::socket_t & s, const DispatcherConfig & cfg) {
    int linger = 0, hwm = 1000, immediate = 1;
    s.set(zmq::sockopt::linger, linger);
    s.set(zmq::sockopt::rcvhwm, hwm);
    s.set(zmq::sockopt::sndhwm, hwm);
    s.set(zmq::sockopt::rcvtimeo, cfg.rcvtimeo_ms);   // backstop; deadline loop governs
    s.set(zmq::sockopt::sndtimeo, cfg.sndtimeo_ms);   // reo-p §7 lower bound 10ms
    s.set(zmq::sockopt::immediate, immediate);        // queue only to completed connections
}
void configure_dispatcher_push(zmq::socket_t & s) {
    int linger = 0, hwm = 100;
    s.set(zmq::sockopt::linger, linger);
    s.set(zmq::sockopt::sndhwm, hwm);
}

// --- UTF-8 validation (reo-p §10 error-frame handling) — the SHARED validator ---
// Rider hld D11 §3: one ff::utf8_valid used by FFSW S11 and this R8a error-frame path.
static bool is_valid_utf8(const uint8_t * s, size_t n) {
    return ff::utf8_valid(reinterpret_cast<const char *>(s), n);
}

// reo-p §10: "MUST NOT throw a secondary exception during error handling if frame 1
// fails UTF-8 decoding." On invalid UTF-8 produce a hex-sanitized message.
static std::string sanitize_error_frame(const uint8_t * s, size_t n) {
    if (is_valid_utf8(s, n)) {
        return std::string(reinterpret_cast<const char *>(s), n);
    }
    static const char * hexd = "0123456789abcdef";
    std::string out = "<non-UTF-8 error frame, first 64 bytes hex: ";
    const size_t lim = n < 64 ? n : 64;
    for (size_t i = 0; i < lim; ++i) {
        out += hexd[s[i] >> 4];
        out += hexd[s[i] & 0xF];
    }
    out += ">";
    return out;
}

// --- fp16/bf16 element helpers (recombine widened-per-element, plan order) ---
// Delegated micro-choice (hld D9, logged): for fp16/bf16 outputs the elementwise add
// widens to fp32 per element, in plan-receiver order; for fp32 it is a direct float
// add. Fixed plan order makes any consistent arithmetic deterministic (the T-15 pin is
// agnostic to which). v0 live traffic is fp32 (arch: the C++ MoE activation is the F32
// residual stream); fp16/bf16 paths exist for completeness.
static void accumulate(void * dst, const void * src, size_t n_elems, uint16_t dtype) {
    switch (dtype) {
        case reop::DTYPE_FP32: {
            float * d = (float *) dst; const float * s = (const float *) src;
            for (size_t i = 0; i < n_elems; ++i) { d[i] += s[i]; }
            break;
        }
        case reop::DTYPE_FP16: {
            ggml_fp16_t * d = (ggml_fp16_t *) dst; const ggml_fp16_t * s = (const ggml_fp16_t *) src;
            for (size_t i = 0; i < n_elems; ++i) {
                d[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(d[i]) + ggml_fp16_to_fp32(s[i]));
            }
            break;
        }
        case reop::DTYPE_BF16: {
            ggml_bf16_t * d = (ggml_bf16_t *) dst; const ggml_bf16_t * s = (const ggml_bf16_t *) src;
            for (size_t i = 0; i < n_elems; ++i) {
                d[i] = ggml_fp32_to_bf16(ggml_bf16_to_fp32(d[i]) + ggml_bf16_to_fp32(s[i]));
            }
            break;
        }
        default: break;
    }
}

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct Dispatcher::Impl {
    zmq::context_t &               ctx;
    std::vector<ReceiverEndpoints> receivers;
    DispatcherConfig               cfg;
    std::vector<zmq::socket_t>     reop;         // REQ, one per receiver
    std::vector<zmq::socket_t>     mgmt;         // REQ, one per receiver
    std::vector<zmq::socket_t>     preload;      // PUSH, one per receiver (unused in v0)
    bool                           connected = false;
    uint64_t                       probe_id = 0xD000000000000000ull;
    std::vector<Dispatcher::PartObservation> * part_sink = nullptr;  // test-only (4.4.9)

    Impl(zmq::context_t & c, std::vector<ReceiverEndpoints> r, DispatcherConfig cf)
        : ctx(c), receivers(std::move(r)), cfg(cf) {}

    void configure_req(zmq::socket_t & s)  { configure_dispatcher_req(s, cfg); }
    void configure_push(zmq::socket_t & s) { configure_dispatcher_push(s); }
    zmq::socket_t fresh_reop(size_t r) {
        zmq::socket_t s(ctx, zmq::socket_type::req);
        configure_req(s);
        s.connect(receivers[r].reop);
        return s;
    }
};

Dispatcher::Dispatcher(zmq::context_t & ctx, std::vector<ReceiverEndpoints> receivers,
                       DispatcherConfig cfg)
    : impl_(std::make_unique<Impl>(ctx, std::move(receivers), cfg)) {}

Dispatcher::~Dispatcher() { close(); }

bool Dispatcher::connected() const { return impl_ && impl_->connected; }

void Dispatcher::observe_parts(std::vector<PartObservation> * sink) { impl_->part_sink = sink; }

void Dispatcher::connect() {
    Impl & I = *impl_;
    const size_t n = I.receivers.size();
    I.reop.clear(); I.mgmt.clear(); I.preload.clear();
    I.reop.reserve(n); I.mgmt.reserve(n); I.preload.reserve(n);
    for (size_t r = 0; r < n; ++r) {
        zmq::socket_t reop(I.ctx, zmq::socket_type::req);
        I.configure_req(reop); reop.connect(I.receivers[r].reop);
        I.reop.push_back(std::move(reop));

        zmq::socket_t mgmt(I.ctx, zmq::socket_type::req);
        I.configure_req(mgmt); mgmt.connect(I.receivers[r].management);
        I.mgmt.push_back(std::move(mgmt));

        zmq::socket_t push(I.ctx, zmq::socket_type::push);
        I.configure_push(push); push.connect(I.receivers[r].preload);
        I.preload.push_back(std::move(push));
    }
    I.connected = true;
}

void Dispatcher::close() {
    if (!impl_) { return; }
    Impl & I = *impl_;
    // LINGER=0 was set before connect, so close() cannot block ctx term (todo-6 P-A3).
    I.reop.clear();
    I.mgmt.clear();
    I.preload.clear();
    I.connected = false;
}

// --- per-receiver request payload (rebuilt for send AND resend) --------------
namespace {
struct PartRequest {
    size_t                receiver;
    uint8_t               header[reop::HEADER_SIZE];
    const void *          act_data;   // borrowed (activation view; lives through callback)
    size_t                act_nbytes;
    std::vector<uint32_t> token_idx;  // Dispatcher-owned SoA subset
    std::vector<uint32_t> expert_id;
    std::vector<float>    weight;
};

bool validate_dispatch_ledger(const AssignmentArrays & assignments,
                              const std::vector<Planner::Part> & parts,
                              size_t n_receivers, std::string * token) {
    const size_t n = assignments.token_idx.size();
    if (assignments.expert_id.size() != n || assignments.weight.size() != n) {
        *token = "[disp_assignment_soa_mismatch] token_idx/expert_id/weight lengths differ";
        return false;
    }
    if (n == 0 || parts.empty()) {
        *token = "[disp_empty_dispatch] globally empty assignment ledger";
        return false;
    }

    std::vector<uint8_t> seen_assignment(n, 0);
    std::vector<uint8_t> seen_receiver(n_receivers, 0);
    size_t covered = 0;
    size_t previous_receiver = 0;
    bool have_receiver = false;
    for (const Planner::Part & part : parts) {
        if (part.assignment_indices.empty()) {
            *token = "[disp_empty_dispatch] receiver " + std::to_string(part.receiver)
                   + " has zero assignments";
            return false;
        }
        if (part.receiver >= n_receivers) {
            *token = "[disp_receiver_out_of_range] receiver " + std::to_string(part.receiver)
                   + " >= " + std::to_string(n_receivers);
            return false;
        }
        if (seen_receiver[part.receiver]) {
            *token = "[disp_duplicate_receiver_part] receiver " + std::to_string(part.receiver);
            return false;
        }
        if (have_receiver && part.receiver <= previous_receiver) {
            *token = "[disp_part_order_mismatch] receiver parts are not in placement-plan order";
            return false;
        }
        seen_receiver[part.receiver] = 1;
        previous_receiver = part.receiver;
        have_receiver = true;

        size_t previous_index = 0;
        bool have_index = false;
        for (size_t index : part.assignment_indices) {
            if (index >= n) {
                *token = "[disp_assignment_index_out_of_range] index " + std::to_string(index)
                       + " >= " + std::to_string(n);
                return false;
            }
            if (have_index && index <= previous_index) {
                *token = "[disp_assignment_order_mismatch] receiver " + std::to_string(part.receiver)
                       + " indices are not in original wire order";
                return false;
            }
            if (seen_assignment[index]) {
                *token = "[disp_duplicate_assignment_index] index " + std::to_string(index);
                return false;
            }
            seen_assignment[index] = 1;
            previous_index = index;
            have_index = true;
            ++covered;
        }
    }
    if (covered != n) {
        *token = "[disp_missing_assignment_index] covered " + std::to_string(covered)
               + " of " + std::to_string(n);
        return false;
    }
    return true;
}

// Returns false if the send timed out / failed (SNDTIMEO expiry or a dead peer) — that
// receiver is then treated as outstanding and handled by the deadline/retry path
// ([disp_send_timeout] -> timeout path). Never throws out.
bool send_part(zmq::socket_t & sock, const PartRequest & pr) {
    // 5 frames: header, activation (zero-copy), token_idx, expert_id, weight.
    // Header + SoA are small Dispatcher-owned temporaries (copied into the message —
    // Trap 8: don't waste effort zero-copying the header); only the activation is
    // zero-copied (reo-p §8).
    try {
        if (!sock.send(zmq::message_t(pr.header, reop::HEADER_SIZE), zmq::send_flags::sndmore)) return false;
        if (!sock.send(make_activation_frame(pr.act_data, pr.act_nbytes), zmq::send_flags::sndmore)) return false;
        if (!sock.send(zmq::message_t(pr.token_idx.data(), pr.token_idx.size() * 4), zmq::send_flags::sndmore)) return false;
        if (!sock.send(zmq::message_t(pr.expert_id.data(), pr.expert_id.size() * 4), zmq::send_flags::sndmore)) return false;
        if (!sock.send(zmq::message_t(pr.weight.data(), pr.weight.size() * 4), zmq::send_flags::none)) return false;
    } catch (const zmq::error_t &) {
        return false;   // EAGAIN (SNDTIMEO) or EFSM after a peer death — treat as timeout
    }
    return true;
}
} // namespace

DispatchResult Dispatcher::execute(uint64_t request_id, int layer_idx,
                                   const ActivationView & activation,
                                   const AssignmentArrays & assignments,
                                   const std::vector<Planner::Part> & parts,
                                   ActivationBuffer & out) {
    DispatchResult dr;
    dr.dispatcher_request_id = request_id;
    dr.retry_count = 0;

    auto panic = [&](const std::string & token) {
        dr.success = false;
        dr.failure_reason = "ff: " + token;
        std::fprintf(stderr, "%s\n", dr.failure_reason.c_str());
        return dr;
    };

    Impl & I = *impl_;
    if (!I.connected) { return panic("[disp_not_connected] execute() before connect()"); }

    // Wire dtype from the activation's ggml type (F32/F16/BF16 only).
    uint16_t wire_dtype;
    std::string tok;
    if (!reop::wire_dtype_from_ggml(activation.dtype, &wire_dtype, &tok)) { return panic(tok); }
    const size_t esize = reop::element_size(wire_dtype);
    const int64_t n_tokens   = activation.n_tokens;
    const int64_t hidden_dim = activation.hidden_dim;
    const size_t  n_elems    = (size_t) n_tokens * (size_t) hidden_dim;
    const size_t  expected_bytes = n_elems * esize;

    if (expected_bytes > out.capacity) {
        return panic("[disp_resp_size_mismatch] output capacity smaller than expected recombine size");
    }

    std::string ledger_token;
    if (!validate_dispatch_ledger(assignments, parts, I.receivers.size(), &ledger_token)) {
        return panic(ledger_token);
    }

    HeadPhaseTrace & phase_trace = head_phase_trace();
    const bool traced = phase_trace.enabled(request_id);
    const int64_t encode_start_ns = traced ? HeadPhaseTrace::now_ns() : 0;

    // Zero-fill the output storage FIRST (reo-p §5: unhit rows stay zero; the output
    // buffer is the graph tensor's own storage and holds stale bytes — hld D9).
    std::memset(out.data, 0, expected_bytes);

    // Build the per-receiver requests (in plan-receiver order = recombine order).
    std::vector<PartRequest> reqs;
    reqs.reserve(parts.size());
    for (const Planner::Part & part : parts) {
        if (part.assignment_indices.empty()) {
            // Defense in depth (reo-p §5: an empty expert_compute is a protocol error;
            // the Planner already omits these). Never reached via a well-formed path.
            return panic("[disp_empty_dispatch] receiver " + std::to_string(part.receiver) +
                         " has zero assignments");
        }
        PartRequest pr;
        pr.receiver   = part.receiver;
        pr.act_data   = activation.data;
        pr.act_nbytes = activation.nbytes;
        const size_t na = part.assignment_indices.size();
        pr.token_idx.reserve(na); pr.expert_id.reserve(na); pr.weight.reserve(na);
        for (size_t idx : part.assignment_indices) {
            pr.token_idx.push_back(assignments.token_idx[idx]);
            pr.expert_id.push_back(assignments.expert_id[idx]);
            pr.weight.push_back(assignments.weight[idx]);
        }
        reop::Header h;
        h.verb             = reop::VERB_EXPERT_COMPUTE;
        h.activation_dtype = wire_dtype;
        h.request_id       = request_id;
        h.layer_idx        = (uint32_t) layer_idx;
        h.n_tokens         = (uint32_t) n_tokens;
        h.hidden_dim       = (uint32_t) hidden_dim;
        h.n_assignments    = (uint32_t) na;
        reop::pack_header(h, pr.header);
        // Test-only observability (4.4.9): record (receiver, request_id) for this part.
        // Every part of this intercept carries the SAME request_id (the single shared id
        // stamped above) — so grouping observations by request_id recovers the fan-out set.
        if (I.part_sink) { I.part_sink->push_back({ pr.receiver, request_id }); }
        reqs.push_back(std::move(pr));
    }
    if (traced) {
        phase_trace.emit(request_id, layer_idx, "encode", encode_start_ns,
                         HeadPhaseTrace::now_ns(), activation.nbytes,
                         (int) n_tokens, (int) assignments.size(), 0, {},
                         "zero output + partition assignments + pack REOP headers");
    }

    // Buffered responses (hold each until its turn), keyed by receiver index in `reqs`.
    std::vector<zmq::message_t> resp_payload(reqs.size());
    std::vector<bool>           have(reqs.size(), false);
    std::vector<int64_t>        send_end_ns(reqs.size(), 0);

    // reo-p §7 deadline poll + retry-once-on-timeout / panic-on-second.
    const int64_t t_intercept_start = now_ms();
    int attempt = 0;                         // 0 = first, 1 = the single retry
    std::vector<size_t> outstanding;         // indices into `reqs`
    for (size_t i = 0; i < reqs.size(); ++i) { outstanding.push_back(i); }

    // initial send (a send-timeout / dead-peer failure is logged and folded into the
    // per-Receiver timeout path — the deadline loop + retry handle it, reo-p §7).
    for (size_t i : outstanding) {
        const int64_t send_start = traced ? HeadPhaseTrace::now_ns() : 0;
        const bool sent = send_part(I.reop[reqs[i].receiver], reqs[i]);
        const int64_t send_end = traced ? HeadPhaseTrace::now_ns() : 0;
        if (traced) {
            send_end_ns[i] = send_end;
            const size_t wire_bytes = reop::HEADER_SIZE + reqs[i].act_nbytes +
                                      reqs[i].token_idx.size() * 12;
            phase_trace.emit(request_id, layer_idx, "ipc_send", send_start, send_end,
                             wire_bytes, (int) n_tokens,
                             (int) reqs[i].token_idx.size(), attempt,
                             I.receivers[reqs[i].receiver].name, "five-frame REOP request");
        }
        if (!sent) {
            std::fprintf(stderr, "ff: [disp_send_timeout] receiver %s layer %d — "
                         "send did not complete; deferring to the deadline/retry path\n",
                         I.receivers[reqs[i].receiver].name.c_str(), layer_idx);
        }
    }

    while (!outstanding.empty()) {
        const int64_t deadline = now_ms() + I.cfg.intercept_timeout_ms;
        std::vector<size_t> still;
        // poll loop for THIS attempt's deadline
        while (!outstanding.empty()) {
            const int64_t remaining = deadline - now_ms();
            if (remaining <= 0) { break; }
            std::vector<zmq::pollitem_t> items;
            items.reserve(outstanding.size());
            for (size_t i : outstanding) {
                items.push_back({ (void *) I.reop[reqs[i].receiver].handle(), 0, ZMQ_POLLIN, 0 });
            }
            zmq::poll(items.data(), items.size(), milliseconds(remaining));
            std::vector<size_t> next_outstanding;
            for (size_t k = 0; k < outstanding.size(); ++k) {
                const size_t i = outstanding[k];
                if (!(items[k].revents & ZMQ_POLLIN)) { next_outstanding.push_back(i); continue; }
                const int64_t ready_ns = traced ? HeadPhaseTrace::now_ns() : 0;
                if (traced) {
                    phase_trace.emit(request_id, layer_idx, "ipc_wait", send_end_ns[i],
                                     ready_ns, 0, (int) n_tokens,
                                     (int) reqs[i].token_idx.size(), attempt,
                                     I.receivers[reqs[i].receiver].name,
                                     "send completion to ZMQ_POLLIN");
                }
                // Receive the full multipart response.
                zmq::socket_t & sock = I.reop[reqs[i].receiver];
                std::vector<zmq::message_t> frames;
                zmq::message_t f0;
                (void) sock.recv(f0, zmq::recv_flags::none);
                frames.push_back(std::move(f0));
                while (frames.back().more()) {
                    zmq::message_t fn;
                    (void) sock.recv(fn, zmq::recv_flags::none);
                    frames.push_back(std::move(fn));
                }
                // --- reo-p §10 response validation rows (evaluation order pinned) ----
                const std::string rname = I.receivers[reqs[i].receiver].name;
                reop::Header rh;
                std::string vt;
                // R1 length / R2 magic / R3 header_size / R4 version (codec).
                if (!reop::unpack_header((const uint8_t *) frames[0].data(),
                                         frames[0].size(), &rh, &vt)) {
                    return panic(vt + " (receiver " + rname + ")");
                }
                // R5 verb echoes request verb (expert_compute).
                if (rh.verb != reop::VERB_EXPERT_COMPUTE) {
                    return panic("[disp_resp_bad_verb] receiver " + rname);
                }
                // R6 request_id matches the outstanding request (one per socket in v0).
                if (rh.request_id != request_id) {
                    return panic("[disp_resp_bad_request_id] receiver " + rname);
                }
                // R7 flags bits 1-15 zero.
                if ((rh.flags & ~((uint16_t) reop::FLAG_ERROR)) != 0) {
                    return panic("[disp_resp_reserved_flags] receiver " + rname);
                }
                // R8a error path (bit 0 set): TERMINAL panic, no retry.
                if (rh.flags & reop::FLAG_ERROR) {
                    if (frames.size() != 2) {
                        return panic("[disp_resp_frame_count] error response not 2 frames (receiver " +
                                     rname + ")");
                    }
                    // R8a length clause (rider hld D11 §2 / todo-9 deviation #2): an error
                    // frame whose frame-1 exceeds 1024 B is itself a protocol violation —
                    // same terminal token with an "oversize" detail. 1024 exactly is a
                    // normal terminal error path (boundary both sides — FF44-R2).
                    if (frames[1].size() > 1024) {
                        return panic("[disp_panic_error_frame] receiver " + rname +
                                     " layer " + std::to_string(layer_idx) +
                                     ": oversize error frame (" + std::to_string(frames[1].size()) +
                                     " B > 1024)");
                    }
                    std::string msg = sanitize_error_frame((const uint8_t *) frames[1].data(),
                                                           frames[1].size());
                    return panic("[disp_panic_error_frame] receiver " + rname +
                                 " layer " + std::to_string(layer_idx) + ": " + msg);
                }
                // R8b success path: frame count 2, echo dims, frame-1 size.
                if (frames.size() != 2) {
                    return panic("[disp_resp_frame_count] success response not 2 frames (receiver " +
                                 rname + ")");
                }
                if (rh.layer_idx != (uint32_t) layer_idx ||
                    rh.activation_dtype != wire_dtype ||
                    rh.wire_quant_scheme != reop::WIRE_QUANT_NONE ||
                    rh.n_tokens != (uint32_t) n_tokens ||
                    rh.hidden_dim != (uint32_t) hidden_dim ||
                    rh.n_assignments != 0) {
                    return panic("[disp_resp_echo_mismatch] receiver " + rname +
                                 ": layer/dtype/quant/shape/n_assignments do not echo success contract");
                }
                if (frames[1].size() != expected_bytes) {
                    return panic("[disp_resp_size_mismatch] receiver " + rname +
                                 ": output frame " + std::to_string(frames[1].size()) +
                                 " != expected " + std::to_string(expected_bytes));
                }
                resp_payload[i] = std::move(frames[1]);
                have[i] = true;
                if (traced) {
                    phase_trace.emit(request_id, layer_idx, "head_decode", ready_ns,
                                     HeadPhaseTrace::now_ns(), reop::HEADER_SIZE + expected_bytes,
                                     (int) n_tokens, (int) reqs[i].token_idx.size(), attempt,
                                     rname, "receive multipart + validate REOP response");
                }
            }
            outstanding.swap(next_outstanding);
        }
        if (outstanding.empty()) { break; }

        // Timeout: some receivers did not answer within this attempt's deadline.
        if (attempt >= 1) {
            // Second timeout (same request, fresh socket) -> panic (reo-p §7 step 5).
            std::string names, experts;
            for (size_t i : outstanding) {
                if (!names.empty()) { names += ","; }
                names += I.receivers[reqs[i].receiver].name;
                for (uint32_t e : reqs[i].expert_id) { experts += std::to_string(e) + " "; }
            }
            const int64_t elapsed = now_ms() - t_intercept_start;
            return panic("[disp_panic_timeout] receiver(s) " + names +
                         " layer " + std::to_string(layer_idx) +
                         " experts [ " + experts + "] elapsed " + std::to_string(elapsed) + "ms");
        }
        // First timeout: retry the still-outstanding receivers (reo-p §7 steps 1-4).
        // Poison + close (LINGER=0) + fresh socket + same options + reconnect + resend the
        // EXACT same request once; a FRESH deadline (not the remainder).
        std::fprintf(stderr, "ff: [disp_timeout_retry] layer %d — retrying %zu receiver(s)\n",
                     layer_idx, outstanding.size());
        for (size_t i : outstanding) {
            const size_t r = reqs[i].receiver;
            I.reop[r] = I.fresh_reop(r);      // move-assign: old socket destroyed (LINGER=0)
            const int64_t send_start = traced ? HeadPhaseTrace::now_ns() : 0;
            const bool sent = send_part(I.reop[r], reqs[i]);
            const int64_t send_end = traced ? HeadPhaseTrace::now_ns() : 0;
            if (traced) {
                send_end_ns[i] = send_end;
                const size_t wire_bytes = reop::HEADER_SIZE + reqs[i].act_nbytes +
                                          reqs[i].token_idx.size() * 12;
                phase_trace.emit(request_id, layer_idx, "ipc_send", send_start, send_end,
                                 wire_bytes, (int) n_tokens,
                                 (int) reqs[i].token_idx.size(), 1,
                                 I.receivers[r].name, "retry five-frame REOP request");
            }
            if (!sent) {
                std::fprintf(stderr, "ff: [disp_send_timeout] receiver %s layer %d "
                             "(retry send) — deferring to the deadline\n",
                             I.receivers[r].name.c_str(), layer_idx);
            }
        }
        attempt = 1;
        dr.retry_count = 1;
        // loop continues with a fresh deadline
    }

    // Recombine: accumulate in plan-receiver order (reqs is already in plan order),
    // regardless of arrival order (responses were buffered).
    const int64_t recombine_start = traced ? HeadPhaseTrace::now_ns() : 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (!have[i]) {
            return panic("[disp_panic_timeout] internal: missing response for receiver " +
                         std::to_string(reqs[i].receiver));
        }
        accumulate(out.data, resp_payload[i].data(), n_elems, wire_dtype);
    }
    if (traced) {
        phase_trace.emit(request_id, layer_idx, "head_decode", recombine_start,
                         HeadPhaseTrace::now_ns(), expected_bytes,
                         (int) n_tokens, (int) assignments.size(), attempt, {},
                         "deterministic response recombination into seam output");
    }

    dr.success       = true;
    dr.bytes_written = expected_bytes;
    return dr;
}

// --- describe readiness probe (spec OQ3: header + frame shape + UTF-8 only) --
bool Dispatcher::describe_probe(size_t receiver, int timeout_ms, std::string * err) {
    auto fail = [&](const std::string & e) { if (err) { *err = e; } return false; };
    Impl & I = *impl_;
    if (!I.connected || receiver >= I.mgmt.size()) { return fail("[disp_not_connected]"); }

    const uint64_t rid = ++I.probe_id;
    reop::Header h;
    h.verb = reop::VERB_DESCRIBE;
    h.activation_dtype = 0; h.request_id = rid;
    h.layer_idx = 0; h.n_tokens = 0; h.hidden_dim = 0; h.n_assignments = 0;
    uint8_t hbuf[reop::HEADER_SIZE];
    reop::pack_header(h, hbuf);

    zmq::socket_t & sock = I.mgmt[receiver];
    try {
        if (!sock.send(zmq::message_t(hbuf, reop::HEADER_SIZE), zmq::send_flags::none)) {
            // SNDTIMEO expired (peer not yet up). Recreate so the next probe re-tries clean.
            zmq::socket_t s(I.ctx, zmq::socket_type::req);
            I.configure_req(s); s.connect(I.receivers[receiver].management);
            I.mgmt[receiver] = std::move(s);
            return fail("describe send timeout (peer not up yet)");
        }
    } catch (const zmq::error_t & e) {
        zmq::socket_t s(I.ctx, zmq::socket_type::req);
        I.configure_req(s); s.connect(I.receivers[receiver].management);
        I.mgmt[receiver] = std::move(s);
        return fail(std::string("describe send error: ") + e.what());
    }

    zmq::pollitem_t item{ (void *) sock.handle(), 0, ZMQ_POLLIN, 0 };
    zmq::poll(&item, 1, milliseconds(timeout_ms));
    if (!(item.revents & ZMQ_POLLIN)) {
        // The REQ socket is now stuck mid-transaction; recreate it so a later probe works.
        zmq::socket_t s(I.ctx, zmq::socket_type::req);
        I.configure_req(s); s.connect(I.receivers[receiver].management);
        I.mgmt[receiver] = std::move(s);
        return fail("describe timeout");
    }
    std::vector<zmq::message_t> frames;
    zmq::message_t f0;
    (void) sock.recv(f0, zmq::recv_flags::none);
    frames.push_back(std::move(f0));
    while (frames.back().more()) {
        zmq::message_t fn; (void) sock.recv(fn, zmq::recv_flags::none);
        frames.push_back(std::move(fn));
    }
    reop::Header rh; std::string vt;
    if (!reop::unpack_header((const uint8_t *) frames[0].data(), frames[0].size(), &rh, &vt)) {
        return fail(vt);
    }
    if (rh.verb != reop::VERB_DESCRIBE) { return fail("[disp_resp_bad_verb] describe"); }
    if (rh.request_id != rid)           { return fail("[disp_resp_bad_request_id] describe"); }
    if ((rh.flags & ~((uint16_t) reop::FLAG_ERROR)) != 0) { return fail("[disp_resp_reserved_flags]"); }
    if (frames.size() != 2)             { return fail("[disp_resp_frame_count] describe not 2 frames"); }
    if (rh.flags & reop::FLAG_ERROR) {
        return fail("describe error: " +
                    sanitize_error_frame((const uint8_t *) frames[1].data(), frames[1].size()));
    }
    // Body non-empty + UTF-8-decodable (no YAML parse — spec OQ3).
    if (frames[1].size() == 0) { return fail("describe body empty"); }
    if (!is_valid_utf8((const uint8_t *) frames[1].data(), frames[1].size())) {
        return fail("describe body not UTF-8");
    }
    return true;
}

// SI-039 (D-262 (tolerant describe readiness probe)): tolerant readiness — describe_probe in a loop bounded by a TOTAL `deadline_ms`,
// each attempt using `probe_timeout_ms` as its recv window. A describe reply slower than any single
// window (a large loaded-expert inventory costs seconds to build) is caught as long as it arrives
// before the deadline. Returns true on the first well-formed describe; false if the deadline
// elapses (a genuinely-down/too-slow peer). Fixes the legacy fixed-200ms probe that never overlaps
// a ~3-4s describe at 30720-expert (397B) scale, so the two-box seam never provisioned over TCP.
bool Dispatcher::describe_probe_ready(size_t receiver, int probe_timeout_ms,
                                      long long deadline_ms, std::string * err) {
    if (probe_timeout_ms < 1) { probe_timeout_ms = 1; }
    if (deadline_ms < 1) { deadline_ms = 1; }
    std::string perr;
    const auto start = steady_clock::now();
    for (;;) {
        const long long elapsed =
            duration_cast<milliseconds>(steady_clock::now() - start).count();
        if (elapsed >= deadline_ms) { break; }
        int attempt_ms = (int) std::min<long long>(probe_timeout_ms, deadline_ms - elapsed);
        if (attempt_ms < 1) { attempt_ms = 1; }
        if (describe_probe(receiver, attempt_ms, &perr)) { return true; }
    }
    if (err) { *err = perr.empty() ? "describe deadline exceeded" : perr; }
    return false;
}

} // namespace ff
