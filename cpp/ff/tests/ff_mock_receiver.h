// SPDX-License-Identifier: MIT
// Speedwagon v0 — in-process scripted mock REOP Receiver (hld D12). todo-9 / T8.
//
// A minimal C++ test peer: a REP socket on its OWN std::thread (sockets created/closed
// in-thread, sharing the process zmq context — contexts are thread-safe, sockets are
// not). Scripted per-request behaviors let the fault-injection suite drive the retry,
// terminal-error, response-validation, recombine-order, and empty-dispatch legs the
// live ff-worker cannot deterministically produce. Every peer RECORDS the raw frames it
// received (byte-level assertions: retry byte-identity, request_id capture, "B saw
// NOTHING" liveness).
//
// This is NOT the ff_seam library — test infrastructure only. The real cross-impl happy
// path is the live ff-worker legs (test-plan §4).
#pragma once

#include "ff/reop_wire.h"

#include <zmq.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fftest {

enum class PeerMode {
    SERVE,                // validate-lite + response (fill or echo)
    WITHHOLD_THEN_SERVE,  // request #1: record + reset REP, no reply; #2: SERVE
    NEVER_REPLY,          // record + reset REP, never reply (double-timeout -> panic)
    ERROR_FRAME,          // reply error frame (bit0 + payload bytes; may be invalid UTF-8)
    RAW_RESPONSE,         // reply an otherwise-valid frame set with ONE field mutated
    DELAY_SERVE,          // sleep(delay_ms) then SERVE (recombine arrival scramble)
};

// A mutation applied to an otherwise-valid success response (RAW_RESPONSE mode). Each
// row is crafted so it fails via exactly ONE branch (lesson-13).
struct RawMutation {
    enum Kind { NONE, MAGIC, VERSION, HEADER_SIZE, VERB, RESERVED_FLAG, REQUEST_ID,
                FRAME_COUNT_3, FRAME1_SIZE_OFF, NTOKENS_ECHO, HIDDEN_ECHO, LAYER_ECHO,
                ACTIVATION_DTYPE_ECHO, WIRE_QUANT_SCHEME, NASSIGN_NONZERO } kind = NONE;
    std::string magic4 = "REPO";   // for MAGIC
};

struct Recorded {
    std::vector<std::string> frames;    // raw received frames
    ff::reop::Header         header{};  // parsed frame 0
    bool                     header_ok = false;
};

class MockReceiver {
public:
    MockReceiver(zmq::context_t & ctx, std::string endpoint)
        : ctx_(ctx), endpoint_(std::move(endpoint)) {}
    ~MockReceiver() { stop(); }

    // config (set before start)
    PeerMode    mode        = PeerMode::SERVE;
    float       serve_fill  = 0.0f;      // fp32 fill value for the output (SERVE/DELAY)
    bool        serve_echo  = false;     // echo activation bytes as output instead of fill
    bool        serve_assigned_only = false;  // fill ONLY assigned token rows (unhit rows stay 0)
    int         delay_ms    = 0;         // DELAY_SERVE
    std::string error_body  = "expert oom";   // ERROR_FRAME payload (may be non-UTF-8)
    RawMutation raw_mut;                  // RAW_RESPONSE mutation

    void start() {
        stop_.store(false);
        thread_ = std::thread([this] { run(); });
        // wait until bound so the client can connect deterministically
        while (!bound_.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    }

    void stop() {
        stop_.store(true);
        if (thread_.joinable()) { thread_.join(); }
    }

    int request_count() { std::lock_guard<std::mutex> lk(mtx_); return (int) log_.size(); }
    std::vector<Recorded> received() { std::lock_guard<std::mutex> lk(mtx_); return log_; }

private:
    void unlink_stale() {
        if (endpoint_.rfind("ipc://", 0) == 0) {
            std::remove(endpoint_.c_str() + 6);
        }
    }
    zmq::socket_t make_rep() {
        zmq::socket_t s(ctx_, zmq::socket_type::rep);
        int linger = 0, hwm = 1000, snd = 100;
        s.set(zmq::sockopt::linger, linger);
        s.set(zmq::sockopt::rcvhwm, hwm);
        s.set(zmq::sockopt::sndhwm, hwm);
        s.set(zmq::sockopt::sndtimeo, snd);
        unlink_stale();
        s.bind(endpoint_);
        return s;
    }

    void run() {
        zmq::socket_t rep = make_rep();
        bound_.store(true);
        while (!stop_.load()) {
            zmq::pollitem_t item{ (void *) rep.handle(), 0, ZMQ_POLLIN, 0 };
            zmq::poll(&item, 1, std::chrono::milliseconds(20));
            if (!(item.revents & ZMQ_POLLIN)) { continue; }

            std::vector<zmq::message_t> frames;
            zmq::message_t f0;
            (void) rep.recv(f0, zmq::recv_flags::none);
            frames.push_back(std::move(f0));
            while (frames.back().more()) {
                zmq::message_t fn; (void) rep.recv(fn, zmq::recv_flags::none);
                frames.push_back(std::move(fn));
            }

            Recorded rec;
            for (auto & f : frames) {
                rec.frames.emplace_back((const char *) f.data(), f.size());
            }
            std::string vt;
            rec.header_ok = ff::reop::unpack_header((const uint8_t *) frames[0].data(),
                                                    frames[0].size(), &rec.header, &vt);
            int idx;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                log_.push_back(rec);
                idx = (int) log_.size();   // 1-based request number
            }

            const PeerMode m = mode;
            const bool withhold =
                (m == PeerMode::NEVER_REPLY) ||
                (m == PeerMode::WITHHOLD_THEN_SERVE && idx == 1);
            if (withhold) {
                // reo-p §7 REP reset: close (LINGER=0) + recreate + reapply options +
                // rebind (+ ipc stale-path unlink) — frees the REP transaction state so
                // the client's fresh retry socket can connect and be served.
                rep.close();
                rep = make_rep();
                continue;
            }

            if (m == PeerMode::DELAY_SERVE && delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }

            std::vector<zmq::message_t> out;
            build_response(rec.header, frames, out);
            for (size_t i = 0; i + 1 < out.size(); ++i) {
                rep.send(out[i], zmq::send_flags::sndmore);
            }
            if (!out.empty()) { rep.send(out.back(), zmq::send_flags::none); }
        }
        rep.close();
        unlink_stale();
    }

    ff::reop::Header echo_header(const ff::reop::Header & req, bool error) {
        ff::reop::Header h;
        h.verb = req.verb; h.flags = error ? ff::reop::FLAG_ERROR : 0;
        h.activation_dtype = req.activation_dtype; h.request_id = req.request_id;
        h.layer_idx = req.layer_idx; h.n_tokens = req.n_tokens; h.hidden_dim = req.hidden_dim;
        h.n_assignments = 0;
        return h;
    }

    void build_response(const ff::reop::Header & req,
                        const std::vector<zmq::message_t> & reqframes,
                        std::vector<zmq::message_t> & out) {
        if (mode == PeerMode::ERROR_FRAME) {
            ff::reop::Header h = echo_header(req, /*error=*/true);
            uint8_t hb[ff::reop::HEADER_SIZE]; ff::reop::pack_header(h, hb);
            out.emplace_back(hb, ff::reop::HEADER_SIZE);
            out.emplace_back(error_body.data(), error_body.size());
            return;
        }
        if (mode == PeerMode::RAW_RESPONSE) { build_raw(req, out); return; }

        // SERVE / DELAY_SERVE: success response, 2 frames.
        ff::reop::Header h = echo_header(req, /*error=*/false);
        uint8_t hb[ff::reop::HEADER_SIZE]; ff::reop::pack_header(h, hb);
        out.emplace_back(hb, ff::reop::HEADER_SIZE);
        if (req.verb == ff::reop::VERB_DESCRIBE) {
            // SI-039 readiness tests: describe_probe validates header + 2-frame shape + a
            // NON-EMPTY, UTF-8-decodable body only (spec OQ3, no YAML parse). A describe request
            // carries n_tokens=hidden_dim=0, so the compute path below would emit an empty body;
            // emit a minimal well-formed describe body instead.
            static const char kDescribeBody[] = "schema_version: 1\n";
            out.emplace_back(kDescribeBody, sizeof(kDescribeBody) - 1);
            return;
        }
        const size_t esize = ff::reop::element_size(req.activation_dtype);
        const size_t nbytes = (size_t) req.n_tokens * req.hidden_dim * esize;
        if (serve_echo && reqframes.size() >= 2 && reqframes[1].size() == nbytes) {
            out.emplace_back(reqframes[1].data(), nbytes);   // echo activation
        } else {
            // fp32 fill (recombine tests are fp32; the fill covers the whole output, or
            // — with serve_assigned_only — only the assigned token rows, mirroring the
            // real Receiver's unhit-row-stays-zero rule for the zero-fill pin, T-16).
            std::string payload(nbytes, '\0');
            if (req.activation_dtype == ff::reop::DTYPE_FP32) {
                float * p = (float *) payload.data();
                const int64_t hd = req.hidden_dim;
                if (serve_assigned_only && reqframes.size() >= 3) {
                    const uint32_t * ti = (const uint32_t *) reqframes[2].data();
                    const size_t na = reqframes[2].size() / 4;
                    for (size_t a = 0; a < na; ++a) {
                        const uint32_t t = ti[a];
                        for (int64_t h = 0; h < hd; ++h) { p[(size_t) t * hd + h] = serve_fill; }
                    }
                } else {
                    const size_t n = nbytes / 4;
                    for (size_t i = 0; i < n; ++i) { p[i] = serve_fill; }
                }
            }
            out.emplace_back(payload.data(), payload.size());
        }
    }

    void build_raw(const ff::reop::Header & req, std::vector<zmq::message_t> & out) {
        // Start from an otherwise-valid success response, then apply one mutation.
        ff::reop::Header h = echo_header(req, /*error=*/false);
        const size_t esize = ff::reop::element_size(req.activation_dtype);
        size_t payload_bytes = (size_t) req.n_tokens * req.hidden_dim * esize;
        char magic[4] = { 'R', 'E', 'O', 'P' };
        bool add_third = false;
        switch (raw_mut.kind) {
            case RawMutation::MAGIC:
                std::memcpy(magic, raw_mut.magic4.data(),
                            raw_mut.magic4.size() < 4 ? raw_mut.magic4.size() : 4);
                break;
            case RawMutation::VERSION:       h.reop_version = 2; break;
            case RawMutation::HEADER_SIZE:   h.header_size = 44; break;
            case RawMutation::VERB:          h.verb = ff::reop::VERB_DESCRIBE; break;
            case RawMutation::RESERVED_FLAG: h.flags = (uint16_t) (1u << 3); break;
            case RawMutation::REQUEST_ID:    h.request_id = req.request_id ^ 0xABCDull; break;
            case RawMutation::FRAME_COUNT_3: add_third = true; break;
            case RawMutation::FRAME1_SIZE_OFF: payload_bytes += esize; break;
            case RawMutation::NTOKENS_ECHO:  h.n_tokens = req.n_tokens + 1; break;
            case RawMutation::HIDDEN_ECHO:   h.hidden_dim = req.hidden_dim + 1; break;
            case RawMutation::LAYER_ECHO:    h.layer_idx = req.layer_idx + 1; break;
            case RawMutation::ACTIVATION_DTYPE_ECHO:
                h.activation_dtype = req.activation_dtype == ff::reop::DTYPE_FP32
                                   ? ff::reop::DTYPE_FP16 : ff::reop::DTYPE_FP32;
                break;
            case RawMutation::WIRE_QUANT_SCHEME: h.wire_quant_scheme = 1; break;
            case RawMutation::NASSIGN_NONZERO: h.n_assignments = 1; break;
            case RawMutation::NONE: default: break;
        }
        uint8_t hb[ff::reop::HEADER_SIZE]; ff::reop::pack_header(h, hb);
        std::memcpy(hb, magic, 4);   // magic mutation is applied to the raw bytes
        out.emplace_back(hb, ff::reop::HEADER_SIZE);
        std::string payload(payload_bytes, '\0');
        out.emplace_back(payload.data(), payload.size());
        if (add_third) { out.emplace_back(payload.data(), 4); }
    }

    zmq::context_t &      ctx_;
    std::string           endpoint_;
    std::thread           thread_;
    std::atomic<bool>     stop_{ false };
    std::atomic<bool>     bound_{ false };
    std::mutex            mtx_;
    std::vector<Recorded> log_;
};

} // namespace fftest
