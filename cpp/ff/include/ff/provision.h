// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_provision: the reusable seam CONTROL/PROVISIONING unit (todo-2-32,
// D-278 (reusable ff_provision unit)). The seam COMPUTE (ghost loader + eval-callback) already lives in libllama and is
// frontend-agnostic; this library carries the executable-side provisioning that was stranded
// in the one-shot ff-head main(): the zmq Dispatcher bring-up, the plan-sync REP control
// thread, ModelFacts assembly, the live-ghost arming, and ff::seam_install.
//
// Linked EXECUTABLE-SIDE ONLY (ff-head + _ff_llama-cli / _ff_llama-server). NEVER into
// libllama — libllama stays ZeroMQ-free (the 2.4MB zero-llama-runtime worker closure depends
// on it). ZeroMQ arrives transitively through ff_core.
//
// Threading law (arch §3 / wire §4), preserved from ff-head: the plan-sync REP is
// created/bound/used/closed ONLY on the control thread; the telemetry PUB + every Dispatcher
// hot-path socket are created/used/closed ONLY on the inference (decode) thread. In a frontend
// the model-load thread creates the PUB + Dispatcher and the inference thread that runs
// llama_decode() then owns them — a legal single-owner migration (the thread-creation barrier
// between provisioning and the decode loop covers it). Only plain data crosses threads.

#pragma once

#include "ff/dispatch.h"       // Dispatcher / Planner / Scheduler / TelemetryPublisher / PlacementPlan / net::process_context
#include "ff/seam.h"           // SeamArchParams / FileKind / seam_install
#include "ff/ffsw_wire.h"      // ModelFacts / ParsedPlan / validate_plan

#include <zmq.hpp>

#include <memory>
#include <string>

struct llama_model;

namespace ff {
namespace provision {

// ---------------------------------------------------------------------------
// Config — the provisioning inputs. A frontend fills it from FF_* env
// (config_from_env); ff-head fills it from its own argv. Model-load knobs
// (n_gpu_layers, no_mmap, ...) are NOT here: the frontend owns model params
// via its own flags; ff-head owns them via its Args.
// ---------------------------------------------------------------------------
struct Config {
    // Provisioning mode: wire mode iff plan_sync_socket is non-empty; else facts mode iff
    // facts is non-empty (a control-plane-free path: provision straight from a facts file).
    std::string plan_sync_socket;   // ipc://.../ps.sock — the plan-sync REP endpoint (wire)
    std::string facts;              // ff-head facts.txt — facts-mode provisioning (no plan-sync)
    std::string telemetry_socket;   // ipc://.../tel.sock — optional telemetry PUB

    // Live-ghost arming (a frontend loads the stock .gguf itself; see LiveArm).
    bool        live = false;
    std::string source_swarm;       // swarm.yaml path; its bytes are sha256'd into ModelFacts (SI-017)
    std::string live_placement;     // "L:dense|decline|intercept,..." (derived by ff run)
    bool        prefill_local = false;

    // Dispatcher + handshake knobs (ff-head defaults preserved).
    int  intercept_timeout_ms = 5000;
    int  plan_wait_timeout_ms = 60000;
    int  ack_provision        = 1;   // 1 = ack-after-provision (D5 default)
};

// Read FF_* environment into a Config (frontend entry). Recognized:
//   FF_PLAN_SYNC_SOCKET, FF_TELEMETRY_SOCKET, FF_LIVE (0/1), FF_SOURCE_SWARM,
//   FF_LIVE_PLACEMENT, FF_PREFILL_LOCAL (0/1), FF_INTERCEPT_TIMEOUT_MS,
//   FF_PLAN_WAIT_TIMEOUT_MS, FF_ACK_PROVISION.
Config config_from_env();

// True iff any FF provisioning is requested (wire socket present). A frontend uses this to
// decide whether to engage the seam at all (absent ⇒ byte-honest stock frontend).
bool wants_provisioning(const Config & cfg);

// ---------------------------------------------------------------------------
// ModelFacts assembly + file-kind (shared helpers; touch llama + ghost state).
// ---------------------------------------------------------------------------
ff::ffsw::ModelFacts assemble_facts(const llama_model * m);
ff::FileKind         file_kind_of(const llama_model * m);

// Compact SHA-256 of a file's bytes → lowercase hex (SI-017 swarm-sha bind). false on read error.
bool sha256_file_hex(const std::string & path, std::string * hex);

// ---------------------------------------------------------------------------
// LiveArm — live-ghost one-shot override for a frontend that loads the model itself.
//   1) arm() BEFORE the frontend's model load (same thread as the load).
//   2) the frontend loads the stock .gguf (must load NON-MMAP when force_non_mmap()).
//   3) confirm_consumed() AFTER a successful load — fail-closed if the override was not
//      consumed (an arm/loader path mismatch would silently run stock, D-166 (forces non-mmap) / gap-fix-3).
// Inert (arm() returns true, armed()==false) when cfg.live is false.
// ---------------------------------------------------------------------------
class LiveArm {
public:
    LiveArm();
    ~LiveArm();
    LiveArm(const LiveArm &)             = delete;
    LiveArm & operator=(const LiveArm &) = delete;

    bool arm(const Config & cfg, const std::string & model_path, std::string * err);
    bool armed()          const;
    bool force_non_mmap() const;                 // §C2: a live HEAD_GHOST forces non-mmap
    bool confirm_consumed(std::string * err);    // AFTER load; also disarms the guard

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// install_seam — the atomic seam bring-up shared by ff-head (both modes) and the
// frontends: Dispatcher(connect) → describe-probe-ready(every receiver) →
// Scheduler(+telemetry PUB) → ff::seam_install(model). The returned Installed owns
// dispatcher / planner / scheduler and (unless one was supplied) the PUB; its teardown
// closes them. Call on the thread that will run llama_decode().
//
// `existing_pub`: wire mode creates the PUB before the model load (D5 step 1) and passes
// it here so the ack ordering can reference it; facts/direct callers pass nullptr and
// install_seam creates the PUB from cfg.telemetry_socket (owned by Installed).
// ---------------------------------------------------------------------------
class Installed {
public:
    ~Installed();
    void teardown();                              // idempotent; disp->close + owned pub->close
    ff::TelemetryPublisher * pub() const;         // borrowed (may be null)
    unsigned long long seq_published() const;
    unsigned long long drops() const;

    struct Impl;
    explicit Installed(std::unique_ptr<Impl> impl);
private:
    std::unique_ptr<Impl> impl_;
};

bool install_seam(zmq::context_t & ctx, llama_model * model,
                  const ff::PlacementPlan & plan, const ff::SeamArchParams & arch,
                  ff::FileKind file_kind, const Config & cfg,
                  ff::TelemetryPublisher * existing_pub,
                  std::unique_ptr<Installed> * out, std::string * err);

// Parse an ff-head facts.txt into a dispatch PlacementPlan + SeamArchParams (facts mode — a
// control-plane-free provisioning path, no plan-sync REP). false + *err on a malformed file.
bool parse_facts_file(const std::string & path, ff::PlacementPlan * plan,
                      ff::SeamArchParams * arch, std::string * err);

// ---------------------------------------------------------------------------
// Frontend one-shot hook (env-driven; process-global state — one model per frontend).
// A frontend with a load-then-decode lifecycle (e.g. _ff_llama-cli / _ff_llama-server)
// calls, guarded by LLAMA_SPEEDWAGON:
//   pre_load(model_path)   BEFORE its model load — reads FF_* env; arms the live-ghost
//                          override; spins the wire control thread (wire mode). Inert (returns
//                          true, active()==false) when no FF provisioning is requested.
//   force_non_mmap()       the frontend must load NON-MMAP when this is true (§C2 live head).
//   post_load(model)       AFTER a successful load — confirms the override was consumed and
//                          provisions the seam (wire: blocks on plan-accept; facts: immediate).
// A fatal condition prints a clear ff-side diagnostic to stderr and returns false — the
// frontend should abort with OUR name on OUR error (D-277 (ff run naming)), not crash the underlying binary.
// ---------------------------------------------------------------------------
bool frontend_pre_load(const std::string & model_path, std::string * err);
bool frontend_force_non_mmap();
bool frontend_post_load(llama_model * model, std::string * err);
bool frontend_active();

// frontend_teardown — deterministic FF teardown for a LONG-LIVED frontend (todo-2-32 STEP 2,
// F2). A one-push frontend (_ff_llama-cli) can rely on the process-exit static destructor, but
// a long-lived server (_ff_llama-server) must tear the seam down BEFORE it frees the llama
// backend and returns from main: the WireSession control thread + Dispatcher/telemetry sockets
// live on ff::net::process_context(), and a socket still open when that context's static
// destructor runs would block zmq_ctx_term forever (net.cpp's documented enemy). Calling this
// on the shutdown path closes those sockets and joins the control thread deterministically, so
// the later context teardown has nothing to wait on. Idempotent; inert when never engaged.
void frontend_teardown();

// ---------------------------------------------------------------------------
// WireSession — the production plan-sync provisioning path, reusable across ff-head
// run_wire_mode and the frontends.
//   begin()      BEFORE the model load: create+bind the telemetry PUB, spin the plan-sync
//                REP control thread (binds at startup; a plan may arrive during model load).
//   provision()  AFTER the model load: assemble ModelFacts, hand them to the control thread,
//                wait for accept (bounded by plan_wait_timeout_ms), install the seam on
//                `model`, signal PROVISIONED so the control thread acks(0). Blocks until the
//                handshake completes. Returns false (with *err) on reject/timeout/failure.
//   teardown()   join the control thread + close sockets (also runs in the destructor).
// ---------------------------------------------------------------------------
class WireSession {
public:
    explicit WireSession(const Config & cfg);
    ~WireSession();
    WireSession(const WireSession &)             = delete;
    WireSession & operator=(const WireSession &) = delete;

    bool begin(std::string * err);
    bool provision(llama_model * model, std::string * err);
    void teardown();

    ff::TelemetryPublisher * pub() const;   // borrowed; created in begin() (may be null)
    unsigned long long seq_published() const;
    unsigned long long drops() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace provision
} // namespace ff
