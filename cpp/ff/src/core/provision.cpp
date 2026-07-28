// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_provision implementation (todo-2-32, D-278 (reusable ff_provision unit)).
//
// The provisioning that was inline in ff-head's run_wire_mode / run_facts_mode, lifted into a
// reusable executable-side unit so ff-head AND the seam-enabled frontends (_ff_llama-cli,
// _ff_llama-server) share ONE provisioning path instead of copy-pasting it. Behavior is a
// faithful move of the ff-head code: the same Dispatcher→probe→Scheduler→seam_install order,
// the same D5 ack-after-provision handshake, the same SI-039 tolerant describe-probe.

#include "ff/provision.h"

#include "ff/ghost.h"          // GhostState / synthesize_live_ghost_state / LiveGhostOverrideGuard / live_ghost_override_armed

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"        // llama_model_n_expert (PRIVATE fork src include)

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ff {
namespace provision {

// ==================== env → Config ====================
static std::string env_str(const char * k) {
    const char * v = std::getenv(k);
    return v ? std::string(v) : std::string();
}
static bool env_bool(const char * k, bool dflt) {
    const char * v = std::getenv(k);
    if (!v || !*v) { return dflt; }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0);
}
static int env_int(const char * k, int dflt) {
    const char * v = std::getenv(k);
    if (!v || !*v) { return dflt; }
    return std::atoi(v);
}

Config config_from_env() {
    Config c;
    c.plan_sync_socket    = env_str("FF_PLAN_SYNC_SOCKET");
    c.facts               = env_str("FF_FACTS");
    c.telemetry_socket    = env_str("FF_TELEMETRY_SOCKET");
    c.live                = env_bool("FF_LIVE", false);
    c.source_swarm        = env_str("FF_SOURCE_SWARM");
    c.live_placement      = env_str("FF_LIVE_PLACEMENT");
    c.prefill_local       = env_bool("FF_PREFILL_LOCAL", false);
    c.intercept_timeout_ms = env_int("FF_INTERCEPT_TIMEOUT_MS", 5000);
    c.plan_wait_timeout_ms = env_int("FF_PLAN_WAIT_TIMEOUT_MS", 60000);
    c.ack_provision        = env_int("FF_ACK_PROVISION", 1);
    return c;
}

bool wants_provisioning(const Config & cfg) {
    return !cfg.plan_sync_socket.empty() || !cfg.facts.empty();
}

// ==================== SHA-256 (SI-017 swarm-sha bind) ====================
// Compact FIPS 180-4 — a faithful copy of the ff-head sha256impl (tool-side only; ff_ghost
// stays stdlib+ggml, so a live head COMPUTES its swarm sha from the --source-swarm bytes).
namespace {
struct ShaCtx { uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t n = 0; };
const uint32_t SHA_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
inline uint32_t sha_rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
void sha_init(ShaCtx & c) {
    static const uint32_t h0[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    for (int i = 0; i < 8; ++i) { c.h[i] = h0[i]; } c.len = 0; c.n = 0;
}
void sha_block(ShaCtx & c, const uint8_t * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) |
               (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i-15],7) ^ sha_rotr(w[i-15],18) ^ (w[i-15] >> 3);
        uint32_t s1 = sha_rotr(w[i-2],17) ^ sha_rotr(w[i-2],19)  ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c.h[0],b=c.h[1],cc=c.h[2],d=c.h[3],e=c.h[4],f=c.h[5],g=c.h[6],hh=c.h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e,6) ^ sha_rotr(e,11) ^ sha_rotr(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = sha_rotr(a,2) ^ sha_rotr(a,13) ^ sha_rotr(a,22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        hh=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c.h[0]+=a; c.h[1]+=b; c.h[2]+=cc; c.h[3]+=d; c.h[4]+=e; c.h[5]+=f; c.h[6]+=g; c.h[7]+=hh;
}
void sha_update(ShaCtx & c, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    c.len += len;
    while (len) {
        size_t take = std::min(len, sizeof(c.buf) - c.n);
        std::memcpy(c.buf + c.n, p, take);
        c.n += take; p += take; len -= take;
        if (c.n == 64) { sha_block(c, c.buf); c.n = 0; }
    }
}
void sha_final_hex(ShaCtx & c, std::string * hex) {
    uint64_t bits = c.len * 8;
    uint8_t pad = 0x80; sha_update(c, &pad, 1);
    uint8_t z = 0;
    while (c.n != 56) { sha_update(c, &z, 1); }
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) { lb[i] = (uint8_t) (bits >> (56 - 8*i)); }
    sha_update(c, lb, 8);
    static const char * hx = "0123456789abcdef";
    hex->clear();
    for (int i = 0; i < 8; ++i) {
        for (int b = 28; b >= 0; b -= 4) { hex->push_back(hx[(c.h[i] >> b) & 0xF]); }
    }
}
} // namespace

bool sha256_file_hex(const std::string & path, std::string * hex) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { return false; }
    ShaCtx c; sha_init(c);
    uint8_t buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { sha_update(c, buf, n); }
    const bool ok = !std::ferror(f);
    std::fclose(f);
    if (!ok) { return false; }
    sha_final_hex(c, hex);
    return true;
}

// ==================== ModelFacts assembly (D6) ====================
static bool meta_str(const llama_model * m, const char * key, std::string * out) {
    char buf[256];
    int n = llama_model_meta_val_str(m, key, buf, sizeof(buf));
    if (n < 0) { return false; }
    out->assign(buf, (size_t) n);
    return true;
}
static bool hex_decode_32(const std::string & hex, std::array<uint8_t, 32> * out) {
    if (hex.size() != 64) { return false; }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
        if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) { return false; }
        (*out)[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

ff::ffsw::ModelFacts assemble_facts(const llama_model * m) {
    ff::ffsw::ModelFacts f;
    const ff::GhostState * gs = ff::ghost_state(*m);
    int32_t nl_engine = llama_model_n_layer(m);
    uint32_t nl_ghost = (gs && gs->meta.has_n_layers) ? gs->meta.n_layers : (uint32_t) nl_engine;
    if ((uint32_t) nl_engine != nl_ghost) {
        std::fprintf(stderr, "ff-provision: WARNING n_layers disagree engine=%d ghost=%u\n",
                     nl_engine, nl_ghost);
    }
    f.n_layers = (uint32_t) nl_engine;
    if (gs) { for (uint32_t x : gs->meta.mtp_layers) { f.mtp_layers.push_back(x); } }
    f.n_routed_experts = (uint32_t) llama_model_n_expert(m);

    // SI-043: llama.cpp already normalizes every supported architecture's
    // LLM_KV_EXPERT_USED_COUNT into hparams.n_expert_used while loading. Use
    // that canonical value rather than reconstructing an arch-specific GGUF
    // key or depending on optional GhostState lifecycle.
    f.router_top_k = (uint32_t) llama_model_n_expert_used(m);
    if (f.n_routed_experts > 0 && f.router_top_k == 0) {
        std::string arch;
        if (!meta_str(m, "general.architecture", &arch) || arch.empty()) {
            arch = "<unknown>";
        }
        throw std::runtime_error(
            "ff: [router_top_k_unresolved] loaded MoE hparams have zero "
            "n_expert_used (n_routed_experts=" +
            std::to_string(f.n_routed_experts) + ", arch='" + arch + "')");
    }
    if (f.router_top_k > f.n_routed_experts) {
        throw std::runtime_error(
            "ff: [router_top_k_invalid] loaded hparams have "
            "n_expert_used=" + std::to_string(f.router_top_k) +
            " greater than n_routed_experts=" + std::to_string(f.n_routed_experts));
    }
    f.hidden_size = (uint32_t) llama_model_n_embd(m);
    f.activation_dtype = ff::ffsw::DTYPE_FP32;   // engine wire dtype (F32 residual stream, D-060 (fp32 wire) / SI-008)
    std::string sha_hex;
    if (gs && !gs->meta.swarm_yaml_sha256.empty() &&
        hex_decode_32(gs->meta.swarm_yaml_sha256, &f.swarm_yaml_sha256)) {
        f.has_sha = true;
    // TODO(v0.2): retire the legacy frankenfence.* fallback read once every artifact set
    // is re-cut on speedwagon.* keys (SI-056; D-337 (metadata namespace dual-read window)).
    } else if ((meta_str(m, "speedwagon.swarm_yaml_sha256", &sha_hex) ||   // SI-056 dual-read:
                meta_str(m, "frankenfence.swarm_yaml_sha256", &sha_hex)) && // prefer new, fall back legacy
               hex_decode_32(sha_hex, &f.swarm_yaml_sha256)) {
        f.has_sha = true;
    }
    return f;
}

ff::FileKind file_kind_of(const llama_model * m) {
    const ff::GhostState * gs = ff::ghost_state(*m);
    if (gs && !gs->meta.file_kind.empty()) {
        return (gs->meta.file_kind == "head_prefill_local")
               ? ff::FileKind::HEAD_PREFILL_LOCAL : ff::FileKind::HEAD_GHOST;
    }
    std::string k;
    // SI-056 dual-read: prefer speedwagon.*, fall back to legacy frankenfence.*.
    // TODO(v0.2): retire the legacy frankenfence.* fallback read (SI-056; D-337 (metadata namespace dual-read window)).
    if (meta_str(m, "speedwagon.file_kind", &k) || meta_str(m, "frankenfence.file_kind", &k)) {
        if (k == "head_prefill_local") { return ff::FileKind::HEAD_PREFILL_LOCAL; }
        if (k == "head_ghost") { return ff::FileKind::HEAD_GHOST; }
    }
    return ff::FileKind::HEAD_GHOST;
}

// ==================== live-placement parse ====================
static bool parse_live_placement(const std::string & s, std::unordered_map<uint32_t, int> * out) {
    std::stringstream ss(s); std::string item;
    while (std::getline(ss, item, ',')) {
        auto c = item.find(':');
        if (c == std::string::npos) { return false; }
        const int L = std::atoi(item.substr(0, c).c_str());
        const std::string m = item.substr(c + 1);
        int mode;
        if      (m == "dense")     { mode = ff::FF_LAYER_DENSE; }
        else if (m == "decline")   { mode = ff::FF_LAYER_DECLINE; }
        else if (m == "intercept") { mode = ff::FF_LAYER_INTERCEPT; }
        else { return false; }
        if (L < 0) { return false; }
        (*out)[(uint32_t) L] = mode;
    }
    return true;
}

// ==================== LiveArm ====================
struct LiveArm::Impl {
    std::unique_ptr<ff::LiveGhostOverrideGuard> guard;
    bool force_non_mmap = false;
};

LiveArm::LiveArm() : impl_(std::make_unique<Impl>()) {}
LiveArm::~LiveArm() = default;
bool LiveArm::armed()          const { return impl_->guard != nullptr; }
bool LiveArm::force_non_mmap() const { return impl_->force_non_mmap; }

bool LiveArm::arm(const Config & cfg, const std::string & model_path, std::string * err) {
    if (!cfg.live) { return true; }   // inert
    if (cfg.source_swarm.empty()) {
        if (err) { *err = "[live_swarm_sha_required] FF_LIVE set without FF_SOURCE_SWARM (SI-017)"; }
        return false;
    }
    std::string sha_hex;
    if (!sha256_file_hex(cfg.source_swarm, &sha_hex)) {
        if (err) { *err = "[live_swarm_unreadable] cannot read FF_SOURCE_SWARM " + cfg.source_swarm; }
        return false;
    }
    std::unordered_map<uint32_t, int> modes;
    if (!cfg.live_placement.empty() && !parse_live_placement(cfg.live_placement, &modes)) {
        if (err) { *err = "[live_placement_malformed] FF_LIVE_PLACEMENT must be L:dense|decline|intercept,..."; }
        return false;
    }
    // Pre-scan the stock source: arch + block_count (metadata only, no tensor data).
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * meta = gguf_init_from_file(model_path.c_str(), gp);
    if (!meta) {
        if (err) { *err = "[live_source_unreadable] cannot pre-scan " + model_path; }
        return false;
    }
    std::string arch;
    { int64_t kid = gguf_find_key(meta, "general.architecture");
      if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_STRING) { arch = gguf_get_val_str(meta, kid); } }
    uint32_t n_layers = 0;
    { int64_t kid = gguf_find_key(meta, (arch + ".block_count").c_str());
      if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_UINT32) { n_layers = gguf_get_val_u32(meta, kid); } }
    if (arch.empty() || n_layers == 0) {
        gguf_free(meta);
        if (err) { *err = "[live_source_no_arch] " + model_path + " lacks general.architecture / <arch>.block_count"; }
        return false;
    }
    if (!cfg.prefill_local && modes.empty()) {
        gguf_free(meta);
        if (err) { *err = "[live_placement_required] live HEAD_GHOST needs FF_LIVE_PLACEMENT (or FF_PREFILL_LOCAL)"; }
        return false;
    }

    ff::LivePlacement pl;
    pl.arch = arch;
    pl.source_path = model_path;
    pl.n_layers = n_layers;
    pl.prefill_local = cfg.prefill_local;
    pl.layer_modes = modes;
    pl.swarm_yaml_sha256 = sha_hex;

    ff::GhostState st;
    try {
        st = ff::synthesize_live_ghost_state(meta, pl);
    } catch (const std::exception & e) {
        gguf_free(meta);
        if (err) { *err = std::string("[live_synthesis_failed] ") + e.what(); }
        return false;
    }
    impl_->force_non_mmap = st.meta.force_non_mmap;
    std::fprintf(stderr, "ff-provision: live synthesis kind=%s ghosts=%zu n_layers=%u swarm_sha=%s%s\n",
                 st.meta.file_kind.c_str(), st.ghost_names.size(), n_layers, sha_hex.c_str(),
                 impl_->force_non_mmap ? " (use_mmap must be forced off, D-166 (forces non-mmap))" : "");
    gguf_free(meta);

    try {
        impl_->guard = std::make_unique<ff::LiveGhostOverrideGuard>(model_path, std::move(st));
    } catch (const std::exception & e) {
        if (err) { *err = std::string("[live_override_arm_failed] ") + e.what(); }
        return false;
    }
    return true;
}

bool LiveArm::confirm_consumed(std::string * err) {
    if (!impl_->guard) { return true; }   // inert
    if (ff::live_ghost_override_armed()) {
        // The load did not consume the override (arm/loader path mismatch); refusing a
        // silently-stock live load (MINOR-A / gap-fix-3). The guard destructor clears it.
        if (err) { *err = "[live_override_not_consumed] the live-ghost override was not consumed "
                          "by the model load — refusing a silently-stock live run"; }
        return false;
    }
    impl_->guard->disarm();   // success: the load consumed it
    return true;
}

// ============ describe-probe readiness (SI-039 / D-262 (describe readiness probe)) ============
static bool probe_ready(ff::Dispatcher * disp, size_t n, std::string * err) {
    int probe_ms = 30000;
    if (const char * v = std::getenv("FF_DESCRIBE_PROBE_TIMEOUT_MS")) {
        const int p = std::atoi(v); if (p > 0) { probe_ms = p; }
    }
    int64_t deadline_ms = 120000;
    if (const char * v = std::getenv("FF_DESCRIBE_PROBE_DEADLINE_MS")) {
        const int64_t d = std::atoll(v); if (d > 0) { deadline_ms = d; }
    } else if (const char * t = std::getenv("FF44_PROBE_TRIES")) {
        const int64_t tries = std::atoll(t); if (tries > 0) { deadline_ms = tries * 200; }
    }
    for (size_t r = 0; r < n; ++r) {
        std::string perr;
        if (!disp->describe_probe_ready(r, probe_ms, (long long) deadline_ms, &perr)) {
            if (err) { *err = "receiver " + std::to_string(r) + " never ready: " + perr; }
            return false;
        }
    }
    return true;
}

static ff::DispatcherConfig make_dispatcher_cfg(const Config & cfg) {
    ff::DispatcherConfig d;
    d.intercept_timeout_ms = cfg.intercept_timeout_ms;
    d.rcvtimeo_ms          = cfg.intercept_timeout_ms;
    return d;
}

// ==================== install_seam ====================
struct Installed::Impl {
    ff::Planner *             planner  = nullptr;
    ff::Dispatcher *          disp     = nullptr;
    ff::Scheduler *           sched    = nullptr;
    ff::TelemetryPublisher *  pub      = nullptr;   // borrowed OR owned (owned_pub)
    ff::TelemetryPublisher *  owned_pub = nullptr;  // deleted by us iff we created it
    bool torn = false;

    void teardown() {
        if (torn) { return; }
        torn = true;
        if (disp) { disp->close(); }
        if (owned_pub) { owned_pub->close(); }
    }
    // Match ff-head's proven lifecycle: close the sockets, then leak the C++ objects at
    // process exit. The Scheduler is borrowed by the model's SeamState; NOT deleting it here
    // avoids any use-after-free ordering hazard vs. llama_model_free (the process is one-shot).
    ~Impl() { teardown(); }
};

Installed::Installed(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Installed::~Installed() = default;
void Installed::teardown() { impl_->teardown(); }
ff::TelemetryPublisher * Installed::pub() const { return impl_->pub; }
unsigned long long Installed::seq_published() const {
    return impl_->pub ? (unsigned long long) (impl_->pub->seq() - 1) : 0ull;
}
unsigned long long Installed::drops() const {
    if (!impl_->pub) { return 0ull; }
    return (unsigned long long) (impl_->pub->published() - (impl_->pub->seq() - 1));
}

bool install_seam(zmq::context_t & ctx, llama_model * model,
                  const ff::PlacementPlan & plan, const ff::SeamArchParams & arch,
                  ff::FileKind file_kind, const Config & cfg,
                  ff::TelemetryPublisher * existing_pub,
                  std::unique_ptr<Installed> * out, std::string * err) {
    auto impl = std::make_unique<Installed::Impl>();
    ff::DispatcherConfig dcfg = make_dispatcher_cfg(cfg);
    impl->planner = new ff::Planner(plan);
    impl->disp    = new ff::Dispatcher(ctx, plan.receivers, dcfg);
    impl->disp->connect();
    std::string perr;
    if (!probe_ready(impl->disp, plan.receivers.size(), &perr)) {
        if (err) { *err = perr; }
        return false;   // impl dtor closes the dispatcher
    }
    if (existing_pub) {
        impl->pub = existing_pub;
    } else if (!cfg.telemetry_socket.empty()) {
        ff::TelemetryConfig tc; tc.endpoint = cfg.telemetry_socket;
        impl->owned_pub = new ff::TelemetryPublisher(ctx, tc);
        impl->pub = impl->owned_pub;
    }
    impl->sched = new ff::Scheduler(*impl->planner, *impl->disp, impl->pub);
    ff::SeamPlan sp; sp.modes = plan.modes;
    ff::seam_install(*model, sp, arch, file_kind, impl->sched);
    *out = std::unique_ptr<Installed>(new Installed(std::move(impl)));
    return true;
}

// ==================== WireSession: plan-sync control thread + handshake ====================
namespace {
// control-thread <-> inference-thread handoff (D5), verbatim from ff-head.
struct Handoff {
    std::mutex m;
    std::condition_variable cv;
    bool facts_ready = false;
    ff::ffsw::ModelFacts facts;
    bool shutdown = false;
    bool plan_ready = false;
    bool accepted = false;
    ff::ffsw::ParsedPlan plan;
    std::string reject_reason;
    bool provisioned = false;
    bool provision_failed = false;
};

// The control thread: bind REP at startup, poll for ONE plan_push, validate against
// ModelFacts, ack AFTER the inference thread signals PROVISIONED (D5). One-push v0 lifecycle:
// close REP after the single ack. A verbatim move of ff-head's control_thread.
void control_thread(const std::string & endpoint, Handoff * h, int ack_provision) {
    zmq::context_t & ctx = ff::net::process_context();
    zmq::socket_t rep(ctx, zmq::socket_type::rep);
    int linger = 0;
    rep.set(zmq::sockopt::linger, linger);
    rep.bind(endpoint);

    std::vector<zmq::message_t> frames;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(h->m);
            if (h->shutdown) { rep.close(); return; }
        }
        zmq::pollitem_t item{ (void *) rep.handle(), 0, ZMQ_POLLIN, 0 };
        zmq::poll(&item, 1, std::chrono::milliseconds(250));
        if (!(item.revents & ZMQ_POLLIN)) { continue; }
        zmq::message_t f0;
        (void) rep.recv(f0, zmq::recv_flags::none);
        frames.push_back(std::move(f0));
        while (frames.back().more()) {
            zmq::message_t fn; (void) rep.recv(fn, zmq::recv_flags::none);
            frames.push_back(std::move(fn));
        }
        break;
    }

    ff::ffsw::ModelFacts facts;
    {
        std::unique_lock<std::mutex> lk(h->m);
        h->cv.wait(lk, [h] { return h->facts_ready || h->shutdown; });
        if (h->shutdown) { rep.close(); return; }
        facts = h->facts;
    }

    std::vector<ff::ffsw::Frame> fv;
    fv.reserve(frames.size());
    for (auto & f : frames) { fv.push_back({ (const uint8_t *) f.data(), f.size() }); }
    ff::ffsw::ParsedPlan pp;
    ff::ffsw::ValidateResult vr = ff::ffsw::validate_plan(fv, facts, &pp);

    if (!vr.ok) {
        ff::ffsw::Ack ack; ack.status = 1; ack.plan_epoch = pp.plan_epoch;
        ack.reason = ff::ffsw::reject_reason(vr);
        auto bufs = ff::ffsw::pack_plan_ack(ack);
        for (size_t i = 0; i + 1 < bufs.size(); ++i) {
            rep.send(zmq::message_t(bufs[i].data(), bufs[i].size()), zmq::send_flags::sndmore);
        }
        rep.send(zmq::message_t(bufs.back().data(), bufs.back().size()), zmq::send_flags::none);
        {
            std::lock_guard<std::mutex> lk(h->m);
            h->plan_ready = true; h->accepted = false; h->reject_reason = ack.reason;
        }
        h->cv.notify_all();
        rep.close();
        return;
    }

    {
        std::lock_guard<std::mutex> lk(h->m);
        h->plan_ready = true; h->accepted = true; h->plan = pp;
    }
    h->cv.notify_all();

    bool provisioned = true;
    if (ack_provision) {
        std::unique_lock<std::mutex> lk(h->m);
        h->cv.wait(lk, [h] { return h->provisioned || h->provision_failed || h->shutdown; });
        provisioned = h->provisioned && !h->provision_failed && !h->shutdown;
    }

    ff::ffsw::Ack ack; ack.plan_epoch = 0;
    if (provisioned) {
        ack.status = 0;
        auto bufs = ff::ffsw::pack_plan_ack(ack);
        rep.send(zmq::message_t(bufs[0].data(), bufs[0].size()), zmq::send_flags::none);
    } else {
        ack.status = 1; ack.reason = "ff: [ffsw_provision_failed] provisioning aborted";
        auto bufs = ff::ffsw::pack_plan_ack(ack);
        for (size_t i = 0; i + 1 < bufs.size(); ++i) {
            rep.send(zmq::message_t(bufs[i].data(), bufs[i].size()), zmq::send_flags::sndmore);
        }
        rep.send(zmq::message_t(bufs.back().data(), bufs.back().size()), zmq::send_flags::none);
    }
    rep.close();
}
} // namespace

struct WireSession::Impl {
    Config cfg;
    Handoff h;
    std::thread control;
    ff::TelemetryPublisher * pub = nullptr;
    std::unique_ptr<Installed> installed;
    bool control_running = false;

    explicit Impl(const Config & c) : cfg(c) {}
    ~Impl() { teardown(); }

    void teardown() {
        if (control_running && control.joinable()) {
            { std::lock_guard<std::mutex> lk(h.m); h.shutdown = true; }
            h.cv.notify_all();
            control.join();
            control_running = false;
        }
        if (installed) { installed->teardown(); }
        if (pub) { pub->close(); pub = nullptr; }
    }
};

WireSession::WireSession(const Config & cfg) : impl_(std::make_unique<Impl>(cfg)) {}
WireSession::~WireSession() = default;
void WireSession::teardown() { impl_->teardown(); }
ff::TelemetryPublisher * WireSession::pub() const { return impl_->pub; }

unsigned long long WireSession::seq_published() const {
    return impl_->pub ? (unsigned long long) (impl_->pub->seq() - 1) : 0ull;
}
unsigned long long WireSession::drops() const {
    if (!impl_->pub) { return 0ull; }
    return (unsigned long long) (impl_->pub->published() - (impl_->pub->seq() - 1));
}

bool WireSession::begin(std::string * err) {
    if (impl_->cfg.plan_sync_socket.empty()) {
        if (err) { *err = "[wire_no_plan_sync_socket] WireSession::begin requires a plan-sync socket"; }
        return false;
    }
    zmq::context_t & ctx = ff::net::process_context();
    // main IS the (future) inference thread: create+bind PUB first (D5 step 1).
    if (!impl_->cfg.telemetry_socket.empty()) {
        ff::TelemetryConfig tc; tc.endpoint = impl_->cfg.telemetry_socket;
        impl_->pub = new ff::TelemetryPublisher(ctx, tc);
    }
    impl_->control = std::thread(control_thread, impl_->cfg.plan_sync_socket, &impl_->h,
                                 impl_->cfg.ack_provision);
    impl_->control_running = true;
    return true;
}

bool WireSession::provision(llama_model * model, std::string * err) {
    Impl & I = *impl_;
    // hand ModelFacts to the control thread (model load done).
    ff::ffsw::ModelFacts facts;
    try {
        facts = assemble_facts(model);
    } catch (const std::exception & e) {
        I.teardown();
        if (err) { *err = e.what(); }
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(I.h.m);
        I.h.facts = facts; I.h.facts_ready = true;
    }
    I.h.cv.notify_all();

    // wait for the control thread's decision (bounded by plan_wait_timeout_ms).
    bool accepted = false;
    ff::ffsw::ParsedPlan plan;
    std::string reject;
    {
        std::unique_lock<std::mutex> lk(I.h.m);
        bool got = I.h.cv.wait_for(lk, std::chrono::milliseconds(I.cfg.plan_wait_timeout_ms),
                                   [&] { return I.h.plan_ready; });
        if (!got) {
            I.h.shutdown = true;
            lk.unlock(); I.h.cv.notify_all();
            if (err) { *err = "[plan_wait_timeout] no plan within " +
                              std::to_string(I.cfg.plan_wait_timeout_ms) + " ms"; }
            return false;
        }
        accepted = I.h.accepted;
        plan = I.h.plan;
        reject = I.h.reject_reason;
    }
    if (!accepted) {
        if (err) { *err = "plan REJECTED: " + reject; }
        return false;
    }

    // Provision the ADR-004 constructor path ON THIS (inference) thread.
    ff::PlacementPlan pplan = ff::ffsw::to_placement_plan(plan);
    ff::SeamArchParams arch;
    arch.n_layers = (int) facts.n_layers;
    arch.n_routed_experts = (int) facts.n_routed_experts;
    arch.router_top_k = (int) facts.router_top_k;
    arch.hidden_dim = (int) facts.hidden_size;
    arch.activation_dtype = GGML_TYPE_F32;

    zmq::context_t & ctx = ff::net::process_context();
    std::unique_ptr<Installed> inst;
    std::string ierr;
    if (!install_seam(ctx, model, pplan, arch, file_kind_of(model), I.cfg, I.pub, &inst, &ierr)) {
        { std::lock_guard<std::mutex> lk(I.h.m); I.h.provision_failed = true; }
        I.h.cv.notify_all();
        if (err) { *err = ierr; }
        return false;
    }
    I.installed = std::move(inst);

    // signal PROVISIONED so the control thread acks(0) (D5).
    { std::lock_guard<std::mutex> lk(I.h.m); I.h.provisioned = true; }
    I.h.cv.notify_all();
    // join the control thread (it sent ack(0) + closed REP).
    if (I.control.joinable()) { I.control.join(); I.control_running = false; }
    return true;
}

// ==================== facts-mode parse ====================
// Faithful reader of the ff-head facts.txt schema → a dispatch PlacementPlan + SeamArchParams.
// Lines: head_path <p> | n_layers N | hidden N | top_k N | n_experts N |
//        layer_mode <L> intercept|decline | receiver <i> <name> <mgmt> <reop> <preload> |
//        owner <L> <expert> <receiver_index>.
bool parse_facts_file(const std::string & path, ff::PlacementPlan * plan,
                      ff::SeamArchParams * arch, std::string * err) {
    std::FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) { if (err) { *err = "[facts_unreadable] cannot open " + path; } return false; }
    std::string content;
    { char buf[65536]; size_t n; while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) { content.append(buf, n); } }
    std::fclose(fp);

    int n_layers = 0, hidden = 0, top_k = 0, n_experts = 0;
    std::vector<ff::LayerMode> modes;
    std::vector<ff::ReceiverEndpoints> receivers;
    std::vector<std::unordered_map<uint32_t, size_t>> owners;

    std::istringstream in(content);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string key; ss >> key;
        if (key == "n_layers") { ss >> n_layers; }
        else if (key == "hidden") { ss >> hidden; }
        else if (key == "top_k") { ss >> top_k; }
        else if (key == "n_experts") { ss >> n_experts; }
        else if (key == "layer_mode") {
            int L; std::string m; ss >> L >> m;
            if (L < 0) { continue; }
            if ((int) modes.size() <= L) { modes.resize(L + 1, ff::LayerMode::DECLINE); }
            modes[L] = (m == "intercept") ? ff::LayerMode::INTERCEPT : ff::LayerMode::DECLINE;
        } else if (key == "receiver") {
            size_t i; ff::ReceiverEndpoints e; ss >> i >> e.name >> e.management >> e.reop >> e.preload;
            if (receivers.size() <= i) { receivers.resize(i + 1); }
            receivers[i] = e;
        } else if (key == "owner") {
            int L; uint32_t ex; size_t r; ss >> L >> ex >> r;
            if (L < 0) { continue; }
            if ((int) owners.size() <= L) { owners.resize(L + 1); }
            owners[L][ex] = r;
        }
        // head_path is consumed by the frontend's own -m; ignored here.
    }
    if (n_layers <= 0) { if (err) { *err = "[facts_no_n_layers] facts file missing n_layers"; } return false; }
    if (receivers.empty()) { if (err) { *err = "[facts_no_receivers] facts file declares no receivers"; } return false; }
    if ((int) modes.size()  < n_layers) { modes.resize(n_layers, ff::LayerMode::DECLINE); }
    if ((int) owners.size() < n_layers) { owners.resize(n_layers); }

    plan->receivers    = std::move(receivers);
    plan->modes        = modes;
    plan->expert_owner = std::move(owners);
    arch->n_layers = n_layers; arch->n_routed_experts = n_experts;
    arch->router_top_k = top_k; arch->hidden_dim = hidden;
    arch->activation_dtype = GGML_TYPE_F32;
    return true;
}

// ==================== frontend one-shot hook ====================
namespace {
struct FrontendState {
    Config cfg;
    LiveArm arm;
    std::unique_ptr<WireSession> wire;
    std::unique_ptr<Installed>   installed;   // facts mode owns its Installed here
    bool active   = false;
    bool pre_done = false;
};
FrontendState & fe() { static FrontendState s; return s; }
} // namespace

bool frontend_active() { return fe().active; }

bool frontend_pre_load(const std::string & model_path, std::string * err) {
    FrontendState & s = fe();
    s.cfg = config_from_env();
    if (!wants_provisioning(s.cfg)) { return true; }   // inert — byte-honest stock frontend
    s.active = true;

    // arm the live-ghost override (the frontend performs the actual model load).
    if (!s.arm.arm(s.cfg, model_path, err)) { return false; }

    // wire mode: spin the plan-sync control thread + telemetry PUB BEFORE the load.
    if (!s.cfg.plan_sync_socket.empty()) {
        s.wire = std::make_unique<WireSession>(s.cfg);
        if (!s.wire->begin(err)) { return false; }
    }
    s.pre_done = true;
    std::fprintf(stderr, "ff-provision: engaged (%s) — live=%d\n",
                 s.cfg.plan_sync_socket.empty() ? "facts" : "wire", s.cfg.live ? 1 : 0);
    return true;
}

bool frontend_force_non_mmap() {
    FrontendState & s = fe();
    return s.active && s.arm.force_non_mmap();
}

bool frontend_post_load(llama_model * model, std::string * err) {
    FrontendState & s = fe();
    if (!s.active) { return true; }   // inert

    // confirm the live-ghost override was consumed by the load (fail-closed otherwise).
    if (!s.arm.confirm_consumed(err)) { return false; }

    if (s.wire) {                     // wire mode: block on plan-accept + install.
        if (!s.wire->provision(model, err)) { return false; }
        std::fprintf(stderr, "ff-provision: seam PROVISIONED (wire) — %llu telemetry seq, %llu drops\n",
                     s.wire->seq_published(), s.wire->drops());
        return true;
    }

    // facts mode: parse the facts file → PlacementPlan + arch, install directly.
    ff::PlacementPlan plan;
    ff::SeamArchParams arch;
    if (!parse_facts_file(s.cfg.facts, &plan, &arch, err)) { return false; }
    zmq::context_t & ctx = ff::net::process_context();
    if (!install_seam(ctx, model, plan, arch, file_kind_of(model), s.cfg,
                      /*existing_pub*/ nullptr, &s.installed, err)) {
        return false;
    }
    std::fprintf(stderr, "ff-provision: seam PROVISIONED (facts) — %llu telemetry seq, %llu drops\n",
                 s.installed->seq_published(), s.installed->drops());
    return true;
}

void frontend_teardown() {
    FrontendState & s = fe();
    if (!s.active) { return; }   // inert — never engaged
    // wire mode owns its Installed inside the WireSession; facts mode owns it directly. Tear
    // both down (join the control thread, close the Dispatcher + telemetry sockets) BEFORE the
    // caller frees the llama backend and the process_context static destructor runs (F2).
    if (s.wire)      { s.wire->teardown();      s.wire.reset();      }
    if (s.installed) { s.installed->teardown(); s.installed.reset(); }
    s.active   = false;
    s.pre_done = false;
    std::fprintf(stderr, "ff-provision: seam torn down (clean shutdown)\n");
}

} // namespace provision
} // namespace ff
