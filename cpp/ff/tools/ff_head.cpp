// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff-head, the head-session binary (todo-11 / T10, hld D2/D5/D10).
//
// The C++ hot-path session process `ff run` launches. Two modes:
//   * WIRE (default): binds the plan-sync REP (control thread) + telemetry PUB (main /
//     inference thread), loads the ghost head, assembles ModelFacts, awaits one plan_push,
//     validates it (ffsw::validate_plan, defense in depth), provisions the ADR-004
//     constructor path at acceptance, acks AFTER provisioning (D5), then decodes.
//   * --facts <facts.txt>: the INJECTED-plan baseline leg (FF47-E1) — same decode loop,
//     plan built from facts like the ff44 live harness; no REP, no plan-wait.
//
// Output surface (the byte-identity witness): per decode step `TOK <id> FNV <16hex>` on
// stdout; diagnostics + a session trailer on stderr. Zero fork edits: everything here is
// above the libllama line (arch §2) — a binary we own that simply does not decode until a
// plan is accepted (the gate is on serving, not loading — wire §1).
//
// Threading law (arch §3 / wire §4): REP created/bound/used/closed ONLY on the control
// thread; PUB + every Dispatcher hot-path socket ONLY on the main (inference) thread; one
// zmq::context_t per process = ff::net::process_context(). Only plain data crosses threads.

#include "ff/dispatch.h"
#include "ff/ffsw_wire.h"
#include "ff/ghost.h"
#include "ff/provision.h"     // todo-2-32, D-278 (reusable ff_provision unit): the shared seam CONTROL/PROVISIONING unit
#include "ff/seam.h"
#include "ff/spec_decode.h"   // T24 inc-1: head-side speculative accept-walk + ngram lift (D-132 (speculative loop)/133)

#include "ggml.h"
#include "ggml-backend.h"     // 2-31: ggml_backend_cpu_buffer_type() for --n-cpu-moe override
#include "gguf.h"             // todo-2-5: live-load pre-scan (D-165 (live-load override))
#include "llama.h"
#include "llama-ext.h"

#include "ff/worker_cpp.h"    // T21 A.3(3): InprocReceiver + Handler (P5/P2i)
#include "ff/kcpp.h"          // T21: ExpertSet (inproc kernel mode)

#include "ff_ppl_kld.h"       // todo-2-22: the seam-engaged PPL/KLD eval mode (D-1)

#include <zmq.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// -------------------- args --------------------
struct Args {
    std::string head, plan_sync_socket, telemetry_socket, facts, session_dir;
    int  n_ubatch = 64;
    int  steps = 4;
    bool prefill_local = false;
    int  plan_wait_timeout_ms = 60000;
    int  ack_provision = 1;    // hidden knob (OQ2): 1 = ack-after-provision (default)

    // --- T12 (D-H1) prompt/parity extension. All additive; wire+facts modes use them, the
    //     toy `--steps` path is untouched (n_predict < 0 ⇒ toy path). ---
    std::string prompt_file;      // UTF-8 prompt text, tokenized via libllama (add_special=true)
    std::string prompt_tokens;    // comma-separated literal token IDs (p8 = "11"); excl. prompt_file
    int  expect_prompt_tokens = -1;   // fail fast (exit 2) if tokenization != N (tokenizer-parity)
    int  n_predict = -1;          // >=0 ⇒ real prompt-decode mode (generate exactly N); <0 ⇒ toy
    std::string tokens_out;       // write generated IDs, D-014 (token-hash serialization) VERBATIM
    std::string top5_out;         // OPTIONAL per-step top-5 (id,logit) jsonl, for §1.4 dumps
    // parity flags: replace the make_ctx toy hardcodes (128/64/2/2); default = old toy values
    // so the `--steps`/FF47 legs are byte-for-byte unchanged when the flags are absent.
    int  ctx_size = 128;
    int  n_batch = 0;             // 0 ⇒ follow n_ubatch (old behavior: n_batch == n_ubatch)
    int  threads = 2;
    int  threads_batch = 2;

    // --- T13 D-084 (intercept-timeout knob) per-intercept deadline knob. Additive; DEFAULT 5000 == the hardcoded
    //     DispatcherConfig default, so the toy/facts and pass-1 paths are byte-for-byte
    //     unchanged when the flag is absent. The knob sets intercept_timeout_ms AND the
    //     rcvtimeo_ms per-socket backstop together (pass-2 prefill intercepts move ~4 MiB /
    //     4,040 assignments — the hardcoded 5 s can be crossed by a cold contended worker;
    //     gates run at 60000). See tests/integration/README + hld H-2. ---
    int  intercept_timeout_ms = 5000;
    bool print_dispatcher_cfg = false;  // introspection: emit the effective cfg + exit 0 (no model)

    // --- T21 D-104 (profiling config). Additive; DEFAULTS byte-preserving:
    //     no_mmap=false ⇒ use_mmap=true (today's hardcode), mlock=false ⇒ no mlock (today's
    //     hardcode). --no-mmap forces a full up-front read (no page-fault-on-touch during
    //     decode → stationary timings, the whole point of a reproducible profile); --mlock
    //     pins the resident set (ineffective where `ulimit -l` is small, e.g. the-reference-workstation 8192k —
    //     llama.cpp warns and continues; the harness records mlock_effective). Both flags
    //     live entirely above the libllama line (they only set llama_model_params) — NO fork
    //     edit. See IMPLEMENTATION_DECISIONS D-104 (profiling config). ---
    bool no_mmap = false;
    bool mlock   = false;
    // --- todo-2-13 B-1 (cross-CPU PROOF, repack-parity bench). Additive; DEFAULT
    //     byte-preserving: no_repack=false ⇒ use_extra_bufts=true (today's hardcode/upstream
    //     default). --no-repack forces use_extra_bufts=false, disabling the CPU_REPACK weight
    //     repacking so the ff-head load takes the same plain-kernel path a stock `-nr`
    //     (llama-cli --no-repack, common/arg.cpp:2159→no_extra_bufts) load takes — the S3
    //     repack-parity controlled A/B (Leg 2). Threads the EXISTING public
    //     llama_model_params.use_extra_bufts (include/llama.h:327), exactly as D-104 (profiling config) threaded
    //     use_mmap/use_mlock — entirely above the libllama line, NO fork edit. See
    //     IMPLEMENTATION_DECISIONS D-149 (repack toggle). ---
    bool no_repack = false;
    // --- qwen397b-campaign (D-253 (head dense GPU offload)). Additive; DEFAULT byte-preserving:
    //     n_gpu_layers=0 ⇒ the exact prior hardcode (mp.n_gpu_layers = 0, all-CPU head).
    //     --n-gpu-layers N offloads the head's first N layers to the primary GPU backend
    //     via the EXISTING public llama_model_params.n_gpu_layers — the head artifact holds
    //     only dense weights + ghost placeholders (routed experts live on the workers), so
    //     offloading the head IS the "gpu-dense" arm. Entirely above the libllama line,
    //     exactly the D-104 (profiling config)/D-149 (repack toggle) pattern — NO fork edit. ---
    int  n_gpu_layers = 0;
    // --- 2-31 matching-smoke (todo-2-31, D-263 (declined-experts CPU override)). Additive; DEFAULT byte-preserving:
    //     n_cpu_moe=0 ⇒ tensor_buft_overrides stays null ⇒ the exact prior load. --n-cpu-moe N
    //     mirrors llama.cpp's -ncmoe (common/arg.cpp:2466): force the FFN routed-expert tensors
    //     of blocks 0..N-1 onto the CPU buffer type via the EXISTING public
    //     llama_model_params.tensor_buft_overrides, so dense/attn can ride --n-gpu-layers to the
    //     GPU while the declined layers' experts stay native-on-CPU (the hybrid config the
    //     2-31 matching smoke needs). Entirely above the libllama line — NO fork edit. ---
    int  n_cpu_moe = 0;
    bool print_load_cfg = false;  // introspection: emit effective load params + exit 0 (no model)

    // --- todo-2-5 (D-165 (live-load override) / D-166 (live non-mmap)) live-load of a stock `.gguf`. All additive; defaults
    //     byte-preserving (live=false ⇒ every existing path untouched). --live arms the
    //     one-shot path-bound live-ghost override (cpp/ff/src/ghost/live.cpp) before the
    //     ordinary llama_model_load_from_file: the ghost/split decisions are synthesized
    //     at load from the swarm placement + the SHARED classifier (SI-016), zero fork
    //     edit. --source-swarm names the swarm.yaml whose BYTES are sha256'd at load into
    //     ModelFacts (SI-017: the F-a1 swarm-sha bind must NOT silently drop — a live head
    //     has no baked key, so C8 compares the plan sha to this computed value). REQUIRED
    //     with --live. --live-placement is the parsed placement descriptor
    //     "L:dense|decline|intercept,..." (OQ-2: the thin pre-step — `ff run` derives it
    //     from the SAME validated plan it pushes; facts mode derives it from facts modes).
    //     §C2: a live HEAD_GHOST synthesis forces use_mmap=false (D-166 (live non-mmap)) regardless of
    //     --no-mmap's absence; live HEAD_PREFILL_LOCAL may mmap. ---
    bool live = false;
    std::string source_swarm;     // swarm.yaml path; its bytes are hashed at load (SI-017)
    std::string live_placement;   // "L:mode,..." (wire mode; facts mode uses facts modes)
    bool print_model_facts = false; // introspection: load + assemble_facts + print + exit

    // --- todo-2-22 (D-1) the seam-engaged PPL/KLD eval mode. Additive; DEFAULTS
    //     byte-preserving: kld_base empty ⇒ run_decode routes to the unchanged decode/toy
    //     paths. When --kld-base <file> is set, run_decode dispatches to ff::pplkld::run_eval
    //     (the caller has already provisioned the seam). --kld-pass DECODE (D-3) is default so
    //     head_prefill_local intercept layers fire on every window position; `prefill` yields
    //     the pure-local control on the same binary. --kld-write-base emits our candidate base
    //     for the S-off `cmp` witness; --kld-max-chunks / --kld-threads bound cost. ---
    std::string kld_base;         // stock --kl-divergence-base _logits_ file (the oracle)
    std::string kld_json;         // out: distilled kld-stats.json
    std::string kld_write_base;   // out: candidate-side base-format file (S-off cmp)
    std::string kld_pass = "decode";   // "decode" (D-3 default) | "prefill" (local control)
    int  kld_threads = 0;         // 0 ⇒ hardware_concurrency
    int  kld_max_chunks = 0;      // 0 ⇒ every chunk in the base file

    // --- T21 A.3(3) inproc receiver (P5 = K_cpp in-main-binary datum; P2i = inproc null).
    //     When a facts receiver endpoint uses the inproc:// scheme, ff-head starts an in-process
    //     receiver THREAD (ff::profile::InprocReceiver) serving the SAME handlers as ff-worker-cpp
    //     on ff::net::process_context() (inproc requires the Dispatcher's context). The Dispatcher/
    //     Seam/Scheduler hot path is UNTOUCHED — the inproc endpoint is just a facts receiver. The
    //     mode/shards apply to all inproc receivers (the suite has exactly one). Absent inproc
    //     endpoints ⇒ these are inert (byte-preserving). See hld D-b / IMPLEMENTATION_DECISIONS. ---
    std::string inproc_mode;              // "null" | "kernel" (empty ⇒ null when inproc present)
    std::string inproc_shards;            // kernel mode: shard root
    std::string inproc_quant = "q4_k_m";  // kernel mode: quant tag
    std::string inproc_experts;           // kernel mode: "L:E,L:E,..."
    int         inproc_threads = 1;       // kernel mode: kcpp OMP threads

    // --- T24 D-132 (speculative loop, arch C-2). Additive; DEFAULTS
    //     byte-preserving: spec_mode empty ⇒ the toy/facts/decode paths are byte-for-byte the
    //     prior binary (the K=1 spec-off control routes through the unchanged decode_prompt).
    //     `--spec-mode replay|ngram` engages the draft→verify→accept loop with `--spec-k` K
    //     rows per verify pass (K=1 degenerates to plain decode). Draft sources:
    //       replay — forced-draft from the same-session control tokens (`--replay-source`),
    //                acceptance ≡ 1 expected ⇒ the clean amortization CEILING;
    //       ngram  — a verbatim lift of common_ngram_simple_draft (D-133 (ngram-simple lift)), realistic accept<1.
    //     `--spass-out` writes the per-pass instrumentation jsonl (D-134 (pass instrumentation)). See D-131 (scope lift). ---
    std::string spec_mode;                // "" | "replay" | "ngram"
    int  spec_k = 1;                       // rows per verify pass (drafts per pass = K-1)
    std::string replay_source;             // replay: path to the control tokens.txt (one id/line)
    std::string spass_out;                 // optional per-pass jsonl (n_rows, t_pass_ms, n_accepted, draft_src)
    int  ngram_size_n = 12;                // ngram-simple lookup n-gram (upstream default, D-133 (ngram-simple lift))
    int  ngram_size_m = 48;                // ngram-simple draft m-gram (upstream default, D-133 (ngram-simple lift))
};

// Build the Dispatcher config from parsed args (single source of truth: facts mode, wire mode
// and the --print-dispatcher-cfg introspection all go through here so the printed values are
// exactly what the real dispatch path uses). The knob drives BOTH the deadline and the socket
// receive-timeout backstop (hld H-2).
static ff::DispatcherConfig make_dispatcher_cfg(const Args & a) {
    ff::DispatcherConfig cfg;
    cfg.intercept_timeout_ms = a.intercept_timeout_ms;
    cfg.rcvtimeo_ms          = a.intercept_timeout_ms;
    return cfg;
}

static bool arg_val(int argc, char ** argv, int & i, std::string & out) {
    if (i + 1 >= argc) { return false; }
    out = argv[++i];
    return true;
}

// -------------------- FNV-1a (byte-identity witness) --------------------
static uint64_t fnv1a(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// -------------------- model load + facts.txt (injected mode) --------------------
// D-104 (profiling config): `no_mmap`/`mlock` default false ⇒ the exact prior hardcode (use_mmap=true, no
// mlock). Only when the flags are set does the model_params diverge — so the FF47 / gate
// legs are byte-for-byte unchanged when the flags are absent (same additive-default pattern
// as D-H1 / D-084 (intercept-timeout knob)). Above the libllama line: no fork edit.
static llama_model * load_head(const std::string & path, bool no_mmap = false, bool mlock = false,
                               bool no_repack = false, int n_gpu_layers = 0, int n_cpu_moe = 0) {
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap  = !no_mmap;   // default no_mmap=false ⇒ use_mmap=true (today's hardcode)
    mp.use_mlock = mlock;      // default false ⇒ no mlock (today's hardcode)
    // todo-2-13 B-1 D-149 (repack toggle): default no_repack=false ⇒ use_extra_bufts=true
    // (upstream default preserved) ⇒ byte-for-byte the prior binary. Only --no-repack diverges.
    mp.use_extra_bufts = !no_repack;
    // D-253 (head dense GPU offload): default 0 ⇒ the exact prior hardcode (all-CPU head).
    mp.n_gpu_layers = n_gpu_layers;
    // 2-31 (D-263 (declined-experts CPU override)): default n_cpu_moe=0 ⇒ tensor_buft_overrides stays null (default_params) ⇒
    // byte-identical prior load. When set, force blocks 0..N-1 routed-expert tensors to the CPU
    // buffer type — mirrors llama.cpp -ncmoe (common.h llm_ffn_exps_block_regex +
    // ggml_backend_cpu_buffer_type). The regex/override storage must outlive the load_from_file
    // call below: both vectors are function-local and remain in scope across that call.
    std::vector<std::string> ncmoe_regexes;
    std::vector<llama_model_tensor_buft_override> ncmoe_overrides;
    if (n_cpu_moe > 0) {
        ncmoe_regexes.reserve((size_t) n_cpu_moe);
        for (int i = 0; i < n_cpu_moe; ++i) {
            // Matches common.h LLM_FFN_EXPS_REGEX "\\.ffn_(up|down|gate|gate_up)_(ch|)exps".
            ncmoe_regexes.push_back("blk\\." + std::to_string(i) +
                                    "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        ncmoe_overrides.reserve((size_t) n_cpu_moe + 1);
        for (int i = 0; i < n_cpu_moe; ++i) {
            ncmoe_overrides.push_back({ ncmoe_regexes[(size_t) i].c_str(), ggml_backend_cpu_buffer_type() });
        }
        ncmoe_overrides.push_back({ nullptr, nullptr });   // null-terminate the override list
        mp.tensor_buft_overrides = ncmoe_overrides.data();
    }
    // D-104 (profiling config) runtime witness: emit the effective load config so every manifest captures the
    // profiling-stationary knobs (stderr only — the byte-identity witness is stdout TOK lines).
    std::fprintf(stderr, "ff-head: load_cfg use_mmap=%d use_mlock=%d use_extra_bufts=%d n_gpu_layers=%d n_cpu_moe=%d\n",
                 mp.use_mmap ? 1 : 0, mp.use_mlock ? 1 : 0, mp.use_extra_bufts ? 1 : 0,
                 mp.n_gpu_layers, n_cpu_moe);
    return llama_model_load_from_file(path.c_str(), mp);
}

// -------------------- todo-2-5 live-load (D-165 (live-load override), D-166 (live non-mmap)) ----------
// Compact SHA-256 (FIPS 180-4), tool-side only (ff_ghost stays stdlib+ggml per ghost §9;
// the 32-byte wire value normally arrives from Python — a live head must COMPUTE it from
// the --source-swarm bytes, same basis as split run.py:152, so the C8 bind holds, SI-017).
namespace sha256impl {
struct Ctx { uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t n = 0; };
static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
static inline uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
static void init(Ctx & c) {
    static const uint32_t h0[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    for (int i = 0; i < 8; ++i) { c.h[i] = h0[i]; } c.len = 0; c.n = 0;
}
static void block(Ctx & c, const uint8_t * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) |
               (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19)  ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c.h[0],b=c.h[1],cc=c.h[2],d=c.h[3],e=c.h[4],f=c.h[5],g=c.h[6],hh=c.h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        hh=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c.h[0]+=a; c.h[1]+=b; c.h[2]+=cc; c.h[3]+=d; c.h[4]+=e; c.h[5]+=f; c.h[6]+=g; c.h[7]+=hh;
}
static void update(Ctx & c, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    c.len += len;
    while (len) {
        size_t take = std::min(len, sizeof(c.buf) - c.n);
        std::memcpy(c.buf + c.n, p, take);
        c.n += take; p += take; len -= take;
        if (c.n == 64) { block(c, c.buf); c.n = 0; }
    }
}
static void final_hex(Ctx & c, std::string * hex) {
    uint64_t bits = c.len * 8;
    uint8_t pad = 0x80; update(c, &pad, 1);
    uint8_t z = 0;
    while (c.n != 56) { update(c, &z, 1); }
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) { lb[i] = (uint8_t) (bits >> (56 - 8*i)); }
    update(c, lb, 8);
    static const char * hx = "0123456789abcdef";
    hex->clear();
    for (int i = 0; i < 8; ++i) {
        for (int b = 28; b >= 0; b -= 4) { hex->push_back(hx[(c.h[i] >> b) & 0xF]); }
    }
}
} // namespace sha256impl

static bool sha256_file_hex(const std::string & path, std::string * hex) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { return false; }
    sha256impl::Ctx c; sha256impl::init(c);
    uint8_t buf[65536]; size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) { sha256impl::update(c, buf, n); }
    const bool ok = !std::ferror(f);
    std::fclose(f);
    if (!ok) { return false; }
    sha256impl::final_hex(c, hex);
    return true;
}

// Parse "L:dense|decline|intercept,..." into the LivePlacement layer_modes map.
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

// Arm the live-ghost override for `head` (a STOCK .gguf) from the given layer modes +
// the --source-swarm bytes, and load. The F-a1 bind is NON-OPTIONAL: --live without
// --source-swarm is a hard fail (SI-017 — the bind must not silently drop). §C2: when
// the synthesis says HEAD_GHOST, use_mmap is FORCED off (D-166 (live non-mmap)), logged as a witness.
static llama_model * load_head_live(const Args & a, const std::string & head,
                                    const std::unordered_map<uint32_t, int> & layer_modes) {
    if (a.source_swarm.empty()) {
        std::fprintf(stderr, "ff-head: [live_swarm_sha_required] --live requires --source-swarm "
                     "<swarm.yaml> (the F-a1 swarm-sha bind is computed at load and must not "
                     "silently drop; SI-017)\n");
        return nullptr;
    }
    std::string sha_hex;
    if (!sha256_file_hex(a.source_swarm, &sha_hex)) {
        std::fprintf(stderr, "ff-head: [live_swarm_unreadable] cannot read --source-swarm %s\n",
                     a.source_swarm.c_str());
        return nullptr;
    }
    // Pre-scan the stock source: arch + block_count (metadata only, no tensor data).
    gguf_init_params gp{ /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * meta = gguf_init_from_file(head.c_str(), gp);
    if (!meta) {
        std::fprintf(stderr, "ff-head: [live_source_unreadable] cannot pre-scan %s\n", head.c_str());
        return nullptr;
    }
    std::string arch;
    { int64_t kid = gguf_find_key(meta, "general.architecture");
      if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_STRING) { arch = gguf_get_val_str(meta, kid); } }
    uint32_t n_layers = 0;
    { int64_t kid = gguf_find_key(meta, (arch + ".block_count").c_str());
      if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_UINT32) { n_layers = gguf_get_val_u32(meta, kid); } }
    if (arch.empty() || n_layers == 0) {
        std::fprintf(stderr, "ff-head: [live_source_no_arch] %s lacks general.architecture / "
                     "<arch>.block_count; not a loadable stock GGUF\n", head.c_str());
        gguf_free(meta);
        return nullptr;
    }
    if (!a.prefill_local && layer_modes.empty()) {
        std::fprintf(stderr, "ff-head: [live_placement_required] --live HEAD_GHOST needs a "
                     "placement (--live-placement L:mode,... or facts layer_mode rows); an "
                     "all-local head takes --prefill-local\n");
        gguf_free(meta);
        return nullptr;
    }

    ff::LivePlacement pl;
    pl.arch = arch;
    pl.source_path = head;
    pl.n_layers = n_layers;
    pl.prefill_local = a.prefill_local;
    pl.layer_modes = layer_modes;
    pl.swarm_yaml_sha256 = sha_hex;

    ff::GhostState st;
    try {
        st = ff::synthesize_live_ghost_state(meta, pl);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ff-head: live synthesis failed: %s\n", e.what());
        gguf_free(meta);
        return nullptr;
    }
    const bool force_non_mmap = st.meta.force_non_mmap;
    std::fprintf(stderr, "ff-head: live synthesis kind=%s ghosts=%zu n_layers=%u "
                 "swarm_sha=%s%s\n", st.meta.file_kind.c_str(), st.ghost_names.size(),
                 n_layers, sha_hex.c_str(),
                 force_non_mmap ? " (use_mmap FORCED off, D-166 (live non-mmap))" : "");
    gguf_free(meta);

    // gap-fix-2 M1: arm via the RAII guard. load_head() runs OUTSIDE any try — if it
    // throws (or returns null), the guard's destructor clears the armed override so it
    // cannot leak into the next model load and bind it to the wrong file. disarm() is
    // reached ONLY on a successful load that consumed the override.
    ff::LiveGhostOverrideGuard guard(head, std::move(st));
    llama_model * m = load_head(head, /*no_mmap*/ force_non_mmap || a.no_mmap,
                                a.mlock, a.no_repack, a.n_gpu_layers, a.n_cpu_moe);
    if (!m) { return nullptr; }   // guard destructor clears the override
    // MINOR-A (gap-fix-3): a non-null load that did NOT consume the override means the
    // live intent was silently dropped (an arm/loader path mismatch), so the model would
    // run as STOCK despite --live. Make that loud, not leaky: fail closed (the guard's
    // generation-scoped destructor then clears the still-armed override).
    if (ff::live_ghost_override_armed()) {
        std::fprintf(stderr, "ff-head: [live_override_not_consumed] the live-ghost override "
                     "for %s was not consumed by the load (arm/loader path mismatch); refusing "
                     "a silently-stock live load\n", head.c_str());
        llama_model_free(m);
        return nullptr;
    }
    guard.disarm();               // success: the load consumed it; leave the global alone
    return m;
}

// Load dispatch: --live routes through the armed-override path; otherwise byte-preserving.
static llama_model * load_head_maybe_live(const Args & a, const std::string & head,
                                          const std::vector<ff::LayerMode> * facts_modes = nullptr) {
    if (!a.live) { return load_head(head, a.no_mmap, a.mlock, a.no_repack, a.n_gpu_layers, a.n_cpu_moe); }
    std::unordered_map<uint32_t, int> modes;
    if (!a.live_placement.empty()) {
        if (!parse_live_placement(a.live_placement, &modes)) {
            std::fprintf(stderr, "ff-head: [live_placement_malformed] --live-placement must be "
                         "L:dense|decline|intercept,... (got %s)\n", a.live_placement.c_str());
            return nullptr;
        }
    } else if (facts_modes) {
        for (size_t L = 0; L < facts_modes->size(); ++L) {
            modes[(uint32_t) L] = ((*facts_modes)[L] == ff::LayerMode::INTERCEPT)
                                  ? ff::FF_LAYER_INTERCEPT : ff::FF_LAYER_DECLINE;
        }
    }
    return load_head_live(a, head, modes);
}

struct Facts {
    std::string head_path;
    int n_layers = 0, hidden = 0, top_k = 0, n_experts = 0;
    std::vector<ff::LayerMode> modes;
    std::vector<ff::ReceiverEndpoints> receivers;
    std::vector<std::unordered_map<uint32_t, size_t>> owners;
};

static Facts load_facts(const std::string & path) {
    Facts f;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string key; ss >> key;
        if (key == "head_path") { ss >> f.head_path; }
        else if (key == "n_layers") { ss >> f.n_layers; }
        else if (key == "hidden") { ss >> f.hidden; }
        else if (key == "top_k") { ss >> f.top_k; }
        else if (key == "n_experts") { ss >> f.n_experts; }
        else if (key == "layer_mode") {
            int L; std::string m; ss >> L >> m;
            if ((int) f.modes.size() <= L) { f.modes.resize(L + 1, ff::LayerMode::DECLINE); }
            f.modes[L] = (m == "intercept") ? ff::LayerMode::INTERCEPT : ff::LayerMode::DECLINE;
        }
        else if (key == "receiver") {
            size_t i; ff::ReceiverEndpoints e; ss >> i >> e.name >> e.management >> e.reop >> e.preload;
            if (f.receivers.size() <= i) { f.receivers.resize(i + 1); }
            f.receivers[i] = e;
        }
        else if (key == "owner") {
            int L; uint32_t e; size_t r; ss >> L >> e >> r;
            if ((int) f.owners.size() <= L) { f.owners.resize(L + 1); }
            f.owners[L][e] = r;
        }
    }
    if ((int) f.modes.size() < f.n_layers) { f.modes.resize(f.n_layers, ff::LayerMode::DECLINE); }
    if ((int) f.owners.size() < f.n_layers) { f.owners.resize(f.n_layers); }
    return f;
}

// -------------------- decode loop (shared by both modes) --------------------
// Parity flags REPLACE the old toy hardcodes (128 ctx / 2 threads); defaults reproduce them
// so the toy `--steps`/FF47 legs are unchanged. flash-attn is set OFF explicitly — the
// oracle pinned `--flash-attn off` and the b9867 default must not be trusted (D-H1 / sharp
// edge #5). Both baseline (--facts) and wire legs route through here, so FF47-E1 byte-
// identity is preserved (both change together).
static llama_context * make_ctx(llama_model * m, const Args & a) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.ctx_size;
    cp.n_ubatch = (uint32_t) a.n_ubatch;
    cp.n_batch = (uint32_t) (a.n_batch > 0 ? a.n_batch : a.n_ubatch);
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads_batch;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // T24 inc-2: qwen35moe 3.6 is hybrid recurrent (Gated DeltaNet + M-RoPE). A K>1 speculative
    // verify batch that partially rejects needs recurrent-state rollback SNAPSHOTS to seq_rm the
    // rejected tail (arch-gated; llm_arch_supports_rs_rollback(qwen35moe)=true). Enable exactly K
    // snapshots for any K>1 spec leg (replay/ngram); 0 for the control/toy paths (byte-preserving).
    cp.n_rs_seq = (!a.spec_mode.empty() && a.spec_k > 1) ? (uint32_t) a.spec_k : 0u;
    return llama_init_from_model(m, cp);
}

// Build the prompt token vector (D-H1): from a literal comma-separated ID list
// (--prompt-tokens, p8 = "11") OR a UTF-8 text file tokenized by libllama at the pin
// (--prompt-file, add_special=true). Mutual exclusion is enforced in main() (exit 2).
// --expect-prompt-tokens N fails fast (exit 2) naming BOTH counts if tokenization != N.
// Returns 0 on success, else the process exit code to use.
static int build_prompt(llama_model * m, const Args & a, std::vector<llama_token> * out) {
    out->clear();
    if (!a.prompt_tokens.empty()) {
        std::stringstream ss(a.prompt_tokens);
        std::string item;
        while (std::getline(ss, item, ',')) {
            // trim spaces
            size_t b = item.find_first_not_of(" \t");
            size_t e = item.find_last_not_of(" \t");
            if (b == std::string::npos) { continue; }
            out->push_back((llama_token) std::strtol(item.substr(b, e - b + 1).c_str(), nullptr, 10));
        }
        if (out->empty()) {
            std::fprintf(stderr, "ff-head: --prompt-tokens parsed to zero tokens\n");
            return 2;
        }
    } else if (!a.prompt_file.empty()) {
        std::ifstream in(a.prompt_file, std::ios::binary);
        if (!in) { std::fprintf(stderr, "ff-head: cannot open --prompt-file %s\n", a.prompt_file.c_str()); return 2; }
        std::stringstream buf; buf << in.rdbuf();
        std::string text = buf.str();
        const llama_vocab * vocab = llama_model_get_vocab(m);
        // two-pass: size then fill. add_special=true (server completion path applies it);
        // parse_special=true (render control tokens as tokens, matching the server tokenizer).
        // A pathological vocab (e.g. a toy SPM with no byte fallback) can THROW from
        // libllama's tokenizer; convert that to a clean exit(2) rather than a core dump
        // (defensive — the real Q4_K_M vocab has byte fallback and does not throw).
        try {
            int32_t need = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                           nullptr, 0, /*add_special=*/true, /*parse_special=*/true);
            out->resize((size_t) need);
            int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                       out->data(), need, true, true);
            if (n < 0) { std::fprintf(stderr, "ff-head: tokenization failed (%d)\n", n); return 2; }
            out->resize((size_t) n);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "ff-head: [tokenize_failed] tokenizer threw on --prompt-file: %s\n", e.what());
            return 2;
        }
    } else {
        std::fprintf(stderr, "ff-head: prompt mode (--n-predict >= 0) requires --prompt-file or --prompt-tokens\n");
        return 2;
    }
    if (a.expect_prompt_tokens >= 0 && (int) out->size() != a.expect_prompt_tokens) {
        std::fprintf(stderr, "ff-head: [prompt_token_count_mismatch] tokenized %zu tokens, "
                     "expected %d (--expect-prompt-tokens)\n", out->size(), a.expect_prompt_tokens);
        return 2;
    }
    return 0;
}

// Real prompt-decode (D-H1): PREFILL the prompt (local FFN under head_prefill_local, 4.3.3),
// then greedy-argmax DECODE exactly n_predict tokens (distributed intercept at the intercept
// layers). Writes D-014 (token-hash serialization) tokens to --tokens-out; timing on stderr; optional per-step
// top-5 to --top5-out (for the §1.4 diagnostic dump). Sampling = argmax, first-max-wins on ties
// (== the stock greedy sampler temperature 0 / top_k 1 the oracle used).
static int decode_prompt(llama_model * m, const Args & a,
                         const std::vector<llama_token> & prompt,
                         ff::TelemetryPublisher * pub, std::string * err) {
    llama_context * ctx = make_ctx(m, a);
    if (!ctx) { *err = "ctx failed"; return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (pub) { pub->hello(); }   // after acceptance, before the first intercept (D4/D5)

    auto argmax = [&](const float * lg) -> llama_token {
        llama_token am = 0; float best = lg[0];
        for (int i = 1; i < n_vocab; ++i) { if (lg[i] > best) { best = lg[i]; am = i; } }
        return am;
    };

    // ---- PREFILL: prompt batches (chunked by n_batch), local expert FFN ----
    const auto t_pref0 = std::chrono::steady_clock::now();
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::PREFILL);
    const int P = (int) prompt.size();
    const int nb = a.n_batch > 0 ? a.n_batch : a.n_ubatch;
    for (int pos = 0; pos < P; ) {
        int cnt = std::min(nb, P - pos);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(prompt.data()) + pos, cnt);
        if (llama_decode(ctx, b) != 0) {
            *err = "prefill decode failed at pos " + std::to_string(pos);
            llama_free(ctx); return 1;
        }
        pos += cnt;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { *err = "no prefill logits"; llama_free(ctx); return 1; }
    const auto t_pref1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "PREFILL_MS %.3f prompt_tokens=%d\n",
                 std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count(), P);

    // ---- DECODE: greedy-argmax, exactly n_predict tokens (distributed intercept) ----
    std::ofstream top5;
    if (!a.top5_out.empty()) { top5.open(a.top5_out); }
    std::vector<llama_token> generated;
    generated.reserve((size_t) a.n_predict);

    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
    const auto t_dec0 = std::chrono::steady_clock::now();
    const float * cur = logits;         // logits that produce the next token
    llama_token tok = argmax(cur);
    for (int s = 0; s < a.n_predict; ++s) {
        generated.push_back(tok);
        uint64_t fnv = fnv1a(cur, (size_t) n_vocab * sizeof(float));
        std::printf("TOK %d FNV %016llx\n", tok, (unsigned long long) fnv);
        std::fflush(stdout);
        if (top5.is_open()) {
            // partial top-5 (id, logit) — honest logits, gaps == logprob gaps (README/D-1).
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; ++i) { idx[i] = i; }
            int k = std::min(5, n_vocab);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int x, int y) { return cur[x] > cur[y]; });
            top5 << "{\"i\": " << s << ", \"tok\": " << tok << ", \"top\": [";
            for (int j = 0; j < k; ++j) {
                if (j) { top5 << ", "; }
                top5 << "{\"id\": " << idx[j] << ", \"logit\": " << cur[idx[j]] << "}";
            }
            top5 << "]}\n";
        }
        if (s + 1 < a.n_predict) {
            llama_batch b = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, b) != 0) {
                *err = "decode failed at step " + std::to_string(s);
                llama_free(ctx); return 1;
            }
            cur = llama_get_logits_ith(ctx, -1);
            if (!cur) { *err = "no logits at step " + std::to_string(s); llama_free(ctx); return 1; }
            tok = argmax(cur);
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    std::fprintf(stderr, "DECODE_MS %.3f n_predict=%d per_token_ms=%.3f\n",
                 dec_ms, a.n_predict, a.n_predict > 0 ? dec_ms / a.n_predict : 0.0);

    if (!a.tokens_out.empty()) {
        // D-014 (token-hash serialization) VERBATIM: ASCII decimal, one per line, \n-terminated.
        std::ofstream tf(a.tokens_out, std::ios::binary);
        if (!tf) { *err = "cannot open --tokens-out " + a.tokens_out; llama_free(ctx); return 1; }
        for (llama_token t : generated) { tf << (long) t << "\n"; }
    }
    llama_free(ctx);
    if (pub) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
    return 0;
}

// -------------------- T24 inc-1: head-side speculative decode (D-132 (speculative loop), arch C-2) --------------------
// Load the replay draft source: the same-session control tokens.txt (one decimal id per line).
static bool load_replay_source(const std::string & path, std::vector<llama_token> * out, std::string * err) {
    std::ifstream in(path);
    if (!in) { *err = "cannot open --replay-source " + path; return false; }
    std::string line;
    while (std::getline(in, line)) {
        size_t b = line.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) { continue; }
        out->push_back((llama_token) std::strtol(line.c_str() + b, nullptr, 10));
    }
    if (out->empty()) { *err = "--replay-source parsed to zero tokens: " + path; return false; }
    return true;
}

// The speculative draft→verify→accept decode loop. Per pass: build a K-row batch
// [last, d0..d_{D-1}] (D = drafts this pass ≤ K-1) at contiguous positions from n_past, ONE
// llama_decode under the DECODE pass (so every decode graph carries the seam node at n_tokens=D+1
// → ONE REOP dispatch per intercepted layer at n_tokens=D+1), greedy-argmax each row, accept the
// longest matching prefix + bonus (ff::spec::accept_walk), and llama_memory_seq_rm the rejected
// tail. Emitted stream is byte-identical to the K=1 control by greedy target-invariance (ADR-008
// batch-shape near-ties are the one honest wrinkle — B-2). Draft sources: replay (forced, accept≡1
// ceiling) and ngram (common_ngram_simple_draft lift, realistic). See D-131 (scope-line lift)..D-135 (guard arithmetic).
static int decode_prompt_spec(llama_model * m, const Args & a,
                              const std::vector<llama_token> & prompt,
                              ff::TelemetryPublisher * pub, std::string * err) {
    const bool is_replay = (a.spec_mode == "replay");
    const int  K = a.spec_k;
    llama_context * ctx = make_ctx(m, a);
    if (!ctx) { *err = "ctx failed"; return 1; }
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (pub) { pub->hello(); }

    // Replay source (forced-draft) + taint tracking.
    std::vector<llama_token> src;
    if (is_replay) {
        if (!load_replay_source(a.replay_source, &src, err)) { llama_free(ctx); return 1; }
    }
    const ff::spec::NgramSimpleConfig ncfg{ (size_t) a.ngram_size_n, (size_t) a.ngram_size_m };

    auto argmax_row = [&](int row) -> llama_token {
        const float * lg = llama_get_logits_ith(ctx, row);
        return lg ? ff::spec::argmax_first_max(lg, n_vocab) : (llama_token) 0;
    };

    // ---- PREFILL: prompt batches (chunked), local expert FFN under PREFILL pass ----
    const auto t_pref0 = std::chrono::steady_clock::now();
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::PREFILL);
    const int P = (int) prompt.size();
    const int nb = a.n_batch > 0 ? a.n_batch : a.n_ubatch;
    for (int pos = 0; pos < P; ) {
        int cnt = std::min(nb, P - pos);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(prompt.data()) + pos, cnt);
        if (llama_decode(ctx, b) != 0) { *err = "prefill decode failed at pos " + std::to_string(pos); llama_free(ctx); return 1; }
        pos += cnt;
    }
    const float * plogits = llama_get_logits_ith(ctx, -1);
    if (!plogits) { *err = "no prefill logits"; llama_free(ctx); return 1; }
    const auto t_pref1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "PREFILL_MS %.3f prompt_tokens=%d\n",
                 std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count(), P);

    std::ofstream top5;  if (!a.top5_out.empty()) { top5.open(a.top5_out); }
    std::ofstream spass; if (!a.spass_out.empty()) { spass.open(a.spass_out); }
    std::vector<llama_token> generated; generated.reserve((size_t) a.n_predict);
    std::vector<ff::spec::tok_t> hist;                  // settled history (prompt + emitted-except-last), for ngram
    for (llama_token t : prompt) { hist.push_back(t); }

    // Emit one token (id) with its producing logits: TOK/FNV on stdout, optional top5 jsonl.
    auto emit = [&](llama_token id, const float * lg) {
        generated.push_back(id);
        uint64_t fnv = fnv1a(lg, (size_t) n_vocab * sizeof(float));
        std::printf("TOK %d FNV %016llx\n", id, (unsigned long long) fnv);
        std::fflush(stdout);
        if (top5.is_open()) {
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; ++i) { idx[i] = i; }
            int k = std::min(5, n_vocab);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int x, int y) { return lg[x] > lg[y]; });
            top5 << "{\"i\": " << (generated.size() - 1) << ", \"tok\": " << id << ", \"top\": [";
            for (int j = 0; j < k; ++j) { if (j) { top5 << ", "; } top5 << "{\"id\": " << idx[j] << ", \"logit\": " << lg[idx[j]] << "}"; }
            top5 << "]}\n";
        }
    };

    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
    const auto t_dec0 = std::chrono::steady_clock::now();

    // Seed: the first token comes from the prefill logits (== the K=1 control's g[0]).
    llama_token last = ff::spec::argmax_first_max(plogits, n_vocab);
    emit(last, plogits);
    int n_past = P;                 // KV positions 0..P-1 filled; `last` will occupy position P
    long n_passes = 0, n_drafted = 0, sum_accepted = 0;
    int tainted_at = -1;

    while ((int) generated.size() < a.n_predict && tainted_at < 0) {
        // ---- DRAFT ----
        std::vector<llama_token> drafts;
        const int max_draft = std::min(K - 1, a.n_predict - (int) generated.size());  // never exceed the n_predict cap
        const char * src_tag = "plain";
        if (max_draft > 0) {
            if (is_replay) {
                // drafts guess source[e..], where e = tokens emitted so far (last == source[e-1]).
                drafts = ff::spec::replay_drafts(src, (int) generated.size(), max_draft);
                src_tag = "replay";
            } else { // ngram
                std::vector<ff::spec::tok_t> ng = ff::spec::ngram_simple_draft(ncfg, hist, last);
                for (int j = 0; j < max_draft && j < (int) ng.size(); ++j) { drafts.push_back(ng[j]); }
                src_tag = drafts.empty() ? "plain" : "ngram";
            }
        }
        const int D = (int) drafts.size();

        // ---- VERIFY: one llama_decode of the (D+1)-row batch [last, d0..d_{D-1}] ----
        const auto t_p0 = std::chrono::steady_clock::now();
        llama_batch b = llama_batch_init(D + 1, 0, 1);
        b.n_tokens = D + 1;
        for (int r = 0; r <= D; ++r) {
            b.token[r] = (r == 0) ? last : drafts[(size_t) (r - 1)];
            b.pos[r] = n_past + r;
            b.n_seq_id[r] = 1;
            b.seq_id[r][0] = 0;
            b.logits[r] = 1;
        }
        int drc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (drc != 0) { *err = "verify decode failed at pass " + std::to_string(n_passes); llama_free(ctx); return 1; }

        // per-row target picks verify[0..D]
        std::vector<ff::spec::tok_t> verify((size_t) (D + 1));
        for (int r = 0; r <= D; ++r) { verify[(size_t) r] = argmax_row(r); }
        ff::spec::AcceptResult ar = ff::spec::accept_walk(verify, drafts);
        const int A = ar.n_accepted;   // 0..D
        const auto t_p1 = std::chrono::steady_clock::now();
        double t_pass_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

        // ---- ACCEPT: emit verify[0..A] (A+1 tokens), settle history, advance anchor ----
        // Newly settled: old `last`, then verify[0..A-1]; new anchor = verify[A] (=bonus).
        hist.push_back(last);
        for (int j = 0; j < A && (int) generated.size() < a.n_predict; ++j) {
            llama_token id = verify[(size_t) j];
            if (is_replay) {
                int e = (int) generated.size();
                if (e < (int) src.size() && id != src[(size_t) e]) { tainted_at = e; }  // batch-shape flip vs source (B-3)
            }
            emit(id, llama_get_logits_ith(ctx, j));
            hist.push_back(id);
            if (tainted_at >= 0) { break; }
        }
        if (tainted_at < 0 && (int) generated.size() < a.n_predict) {
            llama_token id = verify[(size_t) A];  // bonus
            if (is_replay) {
                int e = (int) generated.size();
                if (e < (int) src.size() && id != src[(size_t) e]) { tainted_at = e; }
            }
            emit(id, llama_get_logits_ith(ctx, A));
            last = id;
        }

        // ---- KV ROLLBACK: keep positions ≤ n_past+A (row0..rowA correct); drop rejected tail ----
        llama_memory_seq_rm(mem, 0, n_past + A + 1, -1);
        n_past += A + 1;

        n_passes++;
        sum_accepted += A;
        if (std::strcmp(src_tag, "plain") != 0 && D > 0) { n_drafted++; }
        std::fprintf(stderr, "SPASS n_rows=%d t_pass_ms=%.3f n_accepted=%d draft_src=%s bonus=%d\n",
                     D + 1, t_pass_ms, A, src_tag, (int) verify[(size_t) A]);
        if (spass.is_open()) {
            spass << "{\"pass\": " << (n_passes - 1) << ", \"n_rows\": " << (D + 1)
                  << ", \"t_pass_ms\": " << t_pass_ms << ", \"n_accepted\": " << A
                  << ", \"draft_src\": \"" << src_tag << "\", \"n_emitted\": " << (A + 1) << "}\n";
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const int n_tok = (int) generated.size();
    std::fprintf(stderr, "DECODE_MS %.3f n_predict=%d per_token_ms=%.3f\n",
                 dec_ms, n_tok, n_tok > 0 ? dec_ms / n_tok : 0.0);
    std::fprintf(stderr, "SPEC_SUMMARY mode=%s spec_k=%d n_passes=%ld n_tokens=%d n_drafted_passes=%ld "
                 "mean_accepted=%.4f tainted_at=%d\n",
                 a.spec_mode.c_str(), K, n_passes, n_tok, n_drafted,
                 n_passes > 0 ? (double) sum_accepted / (double) n_passes : 0.0, tainted_at);
    if (tainted_at >= 0) {
        std::fprintf(stderr, "SPEC_TAINT tainted_at=%d clean_prefix=%d (batch-shape flip vs replay source; B-3)\n",
                     tainted_at, tainted_at);
    }

    if (!a.tokens_out.empty()) {
        std::ofstream tf(a.tokens_out, std::ios::binary);
        if (!tf) { *err = "cannot open --tokens-out " + a.tokens_out; llama_free(ctx); return 1; }
        for (llama_token t : generated) { tf << (long) t << "\n"; }
    }
    llama_free(ctx);
    if (pub) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
    return 0;
}

// -------------------- T24 inc-2: real trained-MTP-head speculative decode (D-136 (draft-mtp drafter wiring), arch C-2/§A) --------------------
// The draft source is the model's OWN trained NextN/MTP head (blk.40 for qwen35moe 3.6), resident
// LOCAL on the head (NOT split, NOT intercepted — E_MTP_PLACEMENT stays). Reuses inc-1's
// verify/accept/rollback machinery (ff::spec::accept_walk / argmax_first_max, UNCHANGED) and inc-1's
// byte-identity emission; ONLY the drafter is swapped in. Wiring = option A (D-136 (draft-mtp drafter wiring)): a single-head
// chained drafter over a SECOND llama context of type LLAMA_CONTEXT_TYPE_MTP (ctx_dft) driven by the
// already-linked staging API (llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith), mirroring
// the single-seq/single-head path of common_speculative_impl_draft_mtp (speculative.cpp:1340-1470)
// WITHOUT linking common/. ZERO fork edits (all API public/staging at the pin, already #include'd).
//
// Per pass (n_past = anchor pos, `last` = anchor token, pending_h = TARGET h-row pairing with `last`):
//   DRAFT   : chain-decode ctx_dft from (last,pending_h) -> d0..d_{D-1}; extends ctx_dft KV [n_past..n_past+D-1].
//             MTP predicts token@(p+1) from (token@p, h@(p-1)); the chain feeds each draft's OWN h forward.
//   VERIFY  : ONE llama_decode(ctx_tgt) of [last, d0..d_{D-1}] (D+1 rows) -> the seam fires at n_tokens=D+1
//             (one REOP dispatch per intercepted layer) exactly as inc-1.
//   ACCEPT  : accept_walk -> A accepted; emit verify[0..A] (A+1 tokens; byte-identical to greedy).
//   ROLLBACK: seq_rm(ctx_tgt >= n_past+A+1) — drop the rejected verify tail (inc-1, now actually exercised).
//   SYNC    : seq_rm(ctx_dft >= n_past); catch-up-decode ctx_dft over the accepted [last,verify[0..A-1]]
//             with TARGET h-rows (process()); pending_h = tgt_h[A]. Keeps ctx_dft KV == the accepted prefix.
// S-4 (spec flag 1, the ONE fork-edit forcing function): asserted on the first target pass — the
// seam-patched TARGET graph MUST populate embeddings_nextn (finite, non-zero h rows). If not, STOP.
static int decode_prompt_spec_mtp(llama_model * m, const Args & a, const std::string & head_path,
                                  const std::vector<llama_token> & prompt,
                                  ff::TelemetryPublisher * pub, std::string * err) {
    const int K = a.spec_k;   // rows per verify pass; drafts per pass = K-1
    // The seam eval-hook registry is keyed per-llama_model and stores ONE installed sched
    // (state.cpp); a reused target graph skips re-install, so interleaving a 2nd context on the
    // SAME model clobbers the stored sched -> [seam_hook_missing] on the reused target verify.
    // Give ctx_dft its OWN model instance (distinct registry key): the draft model is the same
    // head-ghost file (blk.40 = the trained MTP head, real + local; trunk experts are ghosts that
    // graph_mtp never touches). No seam_install on it, and graph_mtp carries no seam nodes, so its
    // hook is inert. This isolates the target's hook. (SI-012; zero fork edits.)
    llama_model * m_dft = load_head(head_path, a.no_mmap, a.mlock, a.no_repack);
    if (!m_dft) { *err = "draft model load failed (" + head_path + ")"; return 1; }
    // qwen35moe (3.6) is HYBRID recurrent (Gated DeltaNet linear-attention layers + full-attention
    // + M-RoPE): a partial-reject rollback CANNOT rewind the recurrent state with a plain seq_rm
    // (the state advanced past the drafts and is not per-position addressable). The stock cure is
    // recurrent-state ROLLBACK SNAPSHOTS: cparams.n_rs_seq = max drafts (draft.n_max = K−1) makes
    // the memory keep per-step snapshots so seq_rm rewinds the recurrent state too (arch-gated —
    // llm_arch_supports_rs_rollback(qwen35moe)=true; common's need_n_rs_seq() sets exactly this for
    // draft-mtp). Without it, verify pass 1 fails "inconsistent sequence positions (M-RoPE X<Y)".
    // Public API, zero fork edits (SI-012). Both contexts get it (harmless where non-recurrent).
    const uint32_t n_rs = (uint32_t) std::max(1, K);
    llama_context_params tp = llama_context_default_params();
    tp.n_ctx = (uint32_t) a.ctx_size;
    tp.n_ubatch = (uint32_t) a.n_ubatch;
    tp.n_batch = (uint32_t) (a.n_batch > 0 ? a.n_batch : a.n_ubatch);
    tp.n_threads = a.threads;
    tp.n_threads_batch = a.threads_batch;
    tp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    tp.n_rs_seq = n_rs;
    llama_context * ctx = llama_init_from_model(m, tp);   // target (seam) context
    if (!ctx) { *err = "ctx (tgt) failed"; return 1; }
    // ctx_dft: a SECOND context on the SAME model, type MTP. graph_mtp runs ONLY blk.40 (the trained
    // NextN head incl. its own local 256-expert MoE) — no trunk, no seam dispatch: drafting is local.
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.ctx_size;
    cp.n_ubatch = (uint32_t) a.n_ubatch;
    cp.n_batch = (uint32_t) (a.n_batch > 0 ? a.n_batch : a.n_ubatch);
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads_batch;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = n_rs;
    llama_context * ctx_dft = llama_init_from_model(m_dft, cp);
    if (!ctx_dft) { *err = "ctx_dft (MTP) init failed — model has no trained NextN head?"; llama_free(ctx); llama_model_free(m_dft); return 1; }
    llama_set_nextn_layer_offset(ctx_dft, 0);             // single head: first (only) NextN block
    llama_set_embeddings_nextn(ctx,     true, /*masked=*/false);  // target: h for ALL rows
    llama_set_embeddings_nextn(ctx_dft, true, /*masked=*/true);   // draft: h only for logits!=0 rows

    llama_memory_t mem     = llama_get_memory(ctx);
    llama_memory_t mem_dft = llama_get_memory(ctx_dft);
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd  = llama_model_n_embd(m);
    if (pub) { pub->hello(); }

    // A reusable ctx_dft batch carrying BOTH token[] and embd[] (the MTP head reads token for the
    // embedding lookup AND embd for the paired target/draft h). llama_batch_init allocs only embd
    // when n_embd>0, so we malloc token ourselves (mirrors speculative.cpp ctor).
    const int cap = std::max(K, (a.n_batch > 0 ? a.n_batch : a.n_ubatch));
    llama_batch db = llama_batch_init(cap, n_embd, 1);
    db.token = (llama_token *) std::malloc(sizeof(llama_token) * (size_t) cap);
    auto dft_free = [&]() { std::free(db.token); db.token = nullptr; llama_batch_free(db); };

    // Fill+decode `n` rows of ctx_dft; logits/nextn-embd emitted only on row `logits_row` (-1 = none).
    auto dft_decode = [&](int n, const llama_token * toks, const llama_pos * poss,
                          const float * const * hs, int logits_row) -> int {
        db.n_tokens = n;
        for (int r = 0; r < n; ++r) {
            db.token[r] = toks[r]; db.pos[r] = poss[r]; db.n_seq_id[r] = 1; db.seq_id[r][0] = 0;
            db.logits[r] = (r == logits_row) ? 1 : 0;
            std::memcpy(db.embd + (size_t) r * n_embd, hs[r], (size_t) n_embd * sizeof(float));
        }
        return llama_decode(ctx_dft, db);
    };

    std::ofstream top5;  if (!a.top5_out.empty()) { top5.open(a.top5_out); }
    std::ofstream spass; if (!a.spass_out.empty()) { spass.open(a.spass_out); }
    std::vector<llama_token> generated; generated.reserve((size_t) a.n_predict);
    std::vector<float> pending_h((size_t) n_embd, 0.0f);   // TARGET h pairing with the current `last`
    std::vector<float> zero_h((size_t) n_embd, 0.0f);

    auto emit = [&](llama_token id, const float * lg) {
        generated.push_back(id);
        uint64_t fnv = fnv1a(lg, (size_t) n_vocab * sizeof(float));
        std::printf("TOK %d FNV %016llx\n", id, (unsigned long long) fnv);
        std::fflush(stdout);
        if (top5.is_open()) {
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; ++i) { idx[i] = i; }
            int k = std::min(5, n_vocab);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int x, int y) { return lg[x] > lg[y]; });
            top5 << "{\"i\": " << (generated.size() - 1) << ", \"tok\": " << id << ", \"top\": [";
            for (int j = 0; j < k; ++j) { if (j) { top5 << ", "; } top5 << "{\"id\": " << idx[j] << ", \"logit\": " << lg[idx[j]] << "}"; }
            top5 << "]}\n";
        }
    };

    // ---- PREFILL (target, local FFN) + prime ctx_dft over the prompt (process on prefill ubatches) ----
    const auto t_pref0 = std::chrono::steady_clock::now();
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::PREFILL);
    const int P = (int) prompt.size();
    const int nb = a.n_batch > 0 ? a.n_batch : a.n_ubatch;
    bool s4_ok = false; double s4_first = 0.0, s4_norm = 0.0;
    for (int pos = 0; pos < P; ) {
        int cnt = std::min(nb, P - pos);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(prompt.data()) + pos, cnt);
        if (llama_decode(ctx, b) != 0) { *err = "prefill decode failed at pos " + std::to_string(pos); dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
        // Prime ctx_dft over this chunk: row i (token@pos+i) paired with TARGET h@(pos+i-1);
        // row 0 gets pending_h (h@pos-1, carried from the previous chunk; zeros for chunk 0).
        std::vector<llama_token> toks(cnt); std::vector<llama_pos> poss(cnt); std::vector<const float *> hs(cnt);
        for (int i = 0; i < cnt; ++i) {
            toks[i] = prompt[(size_t) (pos + i)]; poss[i] = pos + i;
            hs[i] = (i == 0) ? pending_h.data() : llama_get_embeddings_nextn_ith(ctx, i - 1);
            if (i > 0 && !hs[i]) { *err = "[seam_nextn_null] target embeddings_nextn NULL under the seam (S-4 FAIL, spec flag 1)"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 3; }
        }
        // S-4: assert the target's last nextn row is populated (finite, non-zero) UNDER the seam node.
        const float * h_last = llama_get_embeddings_nextn_ith(ctx, cnt - 1);
        if (!h_last) { *err = "[seam_nextn_null] target embeddings_nextn NULL under the seam (S-4 FAIL, spec flag 1)"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 3; }
        double nn = 0.0; bool fin = true;
        for (int d = 0; d < n_embd; ++d) { float v = h_last[d]; if (!std::isfinite(v)) { fin = false; break; } nn += (double) v * v; }
        if (!fin || nn == 0.0) { *err = "[seam_nextn_bad] target embeddings_nextn non-finite/zero (S-4 FAIL, spec flag 1)"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 3; }
        if (!s4_ok) { s4_ok = true; s4_first = h_last[0]; s4_norm = std::sqrt(nn); }
        std::vector<const float *> hs2(cnt); for (int i = 0; i < cnt; ++i) { hs2[i] = hs[i]; }
        if (dft_decode(cnt, toks.data(), poss.data(), hs2.data(), -1) != 0) { *err = "ctx_dft prime decode failed at pos " + std::to_string(pos); dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
        // carry pending_h = target h at the last row of this chunk (pairs with the next position)
        std::memcpy(pending_h.data(), h_last, (size_t) n_embd * sizeof(float));
        pos += cnt;
    }
    const float * plogits = llama_get_logits_ith(ctx, -1);
    if (!plogits) { *err = "no prefill logits"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
    const auto t_pref1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "PREFILL_MS %.3f prompt_tokens=%d\n", std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count(), P);
    std::fprintf(stderr, "S4_NEXTN ok=%d first=%.6f norm=%.4f (target embeddings_nextn populated under the seam node)\n",
                 s4_ok ? 1 : 0, s4_first, s4_norm);

    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
    const auto t_dec0 = std::chrono::steady_clock::now();

    // Seed: first token from prefill logits (== the K=1 control's g[0]); pending_h already = tgt h@(P-1).
    llama_token last = ff::spec::argmax_first_max(plogits, n_vocab);
    emit(last, plogits);
    int n_past = P;
    long n_passes = 0, n_drafted = 0, sum_accepted = 0, sum_drafts = 0, n_partial_reject = 0;

    // scratch for the target verify batch (inc-1 shape) + h storage
    while ((int) generated.size() < a.n_predict) {
        const int D = std::min(K - 1, a.n_predict - (int) generated.size());  // drafts this pass (>=0)

        // ---- DRAFT: chain-decode ctx_dft from (last, pending_h) ----
        std::vector<llama_token> drafts; drafts.reserve((size_t) std::max(0, D));
        {
            llama_token cur_tok = last;
            std::vector<float> cur_h = pending_h;   // stable copy; overwritten each step
            // clear any leftover draft cells >= n_past (defensive; sync keeps this true already)
            llama_memory_seq_rm(mem_dft, 0, n_past, -1);
            for (int j = 0; j < D; ++j) {
                llama_pos p = n_past + j; const float * hp = cur_h.data();
                if (dft_decode(1, &cur_tok, &p, &hp, 0) != 0) { *err = "ctx_dft draft decode failed"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
                const float * dl = llama_get_logits_ith(ctx_dft, 0);
                if (!dl) { *err = "no ctx_dft logits"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
                llama_token d = ff::spec::argmax_first_max(dl, n_vocab);
                drafts.push_back(d);
                const float * dh = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                if (dh) { std::memcpy(cur_h.data(), dh, (size_t) n_embd * sizeof(float)); }
                cur_tok = d;
            }
        }
        const int Dd = (int) drafts.size();

        // ---- VERIFY: one llama_decode of the (Dd+1)-row batch [last, d0..d_{Dd-1}] (inc-1) ----
        const auto t_p0 = std::chrono::steady_clock::now();
        llama_batch vb = llama_batch_init(Dd + 1, 0, 1);
        vb.n_tokens = Dd + 1;
        for (int r = 0; r <= Dd; ++r) {
            vb.token[r] = (r == 0) ? last : drafts[(size_t) (r - 1)];
            vb.pos[r] = n_past + r; vb.n_seq_id[r] = 1; vb.seq_id[r][0] = 0; vb.logits[r] = 1;
        }
        int drc = llama_decode(ctx, vb);
        llama_batch_free(vb);
        if (drc != 0) { *err = "verify decode failed at pass " + std::to_string(n_passes); dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }

        std::vector<ff::spec::tok_t> verify((size_t) (Dd + 1));
        std::vector<std::vector<float>> tgt_h((size_t) (Dd + 1));
        for (int r = 0; r <= Dd; ++r) {
            const float * lg = llama_get_logits_ith(ctx, r);
            verify[(size_t) r] = lg ? ff::spec::argmax_first_max(lg, n_vocab) : (llama_token) 0;
            const float * h = llama_get_embeddings_nextn_ith(ctx, r);
            tgt_h[(size_t) r].assign(h ? h : zero_h.data(), (h ? h : zero_h.data()) + n_embd);
        }
        ff::spec::AcceptResult ar = ff::spec::accept_walk(verify, drafts);
        const int A = ar.n_accepted;   // 0..Dd
        const auto t_p1 = std::chrono::steady_clock::now();
        double t_pass_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

        // ---- ACCEPT: emit verify[0..A] (A+1 tokens), byte-identical to greedy (target-invariant) ----
        for (int j = 0; j <= A && (int) generated.size() < a.n_predict; ++j) {
            emit(verify[(size_t) j], llama_get_logits_ith(ctx, j));
        }
        const llama_token new_last = verify[(size_t) A];

        // ---- ROLLBACK the rejected verify tail (inc-1; now genuinely exercised when A < Dd) ----
        llama_memory_seq_rm(mem, 0, n_past + A + 1, -1);

        // ---- SYNC ctx_dft to the accepted prefix (process/catch-up) ----
        // remove ALL draft cells >= n_past, then re-decode the accepted [last, verify[0..A-1]] (A+1 rows)
        // with the TARGET-confirmed h-rows (shift-right-by-one), so ctx_dft KV == the accepted prefix.
        llama_memory_seq_rm(mem_dft, 0, n_past, -1);
        {
            const int nr = A + 1;
            std::vector<llama_token> toks((size_t) nr); std::vector<llama_pos> poss((size_t) nr); std::vector<const float *> hs((size_t) nr);
            for (int i = 0; i < nr; ++i) {
                toks[(size_t) i] = (i == 0) ? last : verify[(size_t) (i - 1)];
                poss[(size_t) i] = n_past + i;
                hs[(size_t) i] = (i == 0) ? pending_h.data() : tgt_h[(size_t) (i - 1)].data();
            }
            if (dft_decode(nr, toks.data(), poss.data(), hs.data(), -1) != 0) { *err = "ctx_dft sync decode failed"; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
        }
        std::memcpy(pending_h.data(), tgt_h[(size_t) A].data(), (size_t) n_embd * sizeof(float));
        last = new_last;
        n_past += A + 1;

        n_passes++; sum_accepted += A; sum_drafts += Dd;
        if (Dd > 0) { n_drafted++; }
        if (Dd > 0 && A < Dd) { n_partial_reject++; }
        std::fprintf(stderr, "SPASS n_rows=%d t_pass_ms=%.3f n_accepted=%d n_drafts=%d draft_src=draft-mtp bonus=%d\n",
                     Dd + 1, t_pass_ms, A, Dd, (int) new_last);
        if (spass.is_open()) {
            spass << "{\"pass\": " << (n_passes - 1) << ", \"n_rows\": " << (Dd + 1)
                  << ", \"t_pass_ms\": " << t_pass_ms << ", \"n_accepted\": " << A
                  << ", \"n_drafts\": " << Dd << ", \"draft_src\": \"draft-mtp\", \"n_emitted\": " << (A + 1) << "}\n";
        }
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const int n_tok = (int) generated.size();
    double drafted_fraction = n_passes > 0 ? (double) n_drafted / (double) n_passes : 0.0;
    std::fprintf(stderr, "DECODE_MS %.3f n_predict=%d per_token_ms=%.3f\n", dec_ms, n_tok, n_tok > 0 ? dec_ms / n_tok : 0.0);
    std::fprintf(stderr, "SPEC_SUMMARY mode=draft-mtp spec_k=%d n_passes=%ld n_tokens=%d n_drafted_passes=%ld "
                 "drafted_fraction=%.4f mean_accepted=%.4f mean_drafts=%.4f n_partial_reject=%ld tainted_at=-1\n",
                 K, n_passes, n_tok, n_drafted, drafted_fraction,
                 n_passes > 0 ? (double) sum_accepted / (double) n_passes : 0.0,
                 n_passes > 0 ? (double) sum_drafts   / (double) n_passes : 0.0, n_partial_reject);

    if (!a.tokens_out.empty()) {
        std::ofstream tf(a.tokens_out, std::ios::binary);
        if (!tf) { *err = "cannot open --tokens-out " + a.tokens_out; dft_free(); llama_free(ctx_dft); llama_free(ctx); llama_model_free(m_dft); return 1; }
        for (llama_token t : generated) { tf << (long) t << "\n"; }
    }
    dft_free();
    llama_free(ctx_dft);
    llama_free(ctx);
    llama_model_free(m_dft);
    if (pub) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
    return 0;
}

static int decode_and_report(llama_model * m, const Args & a,
                             ff::TelemetryPublisher * pub, std::string * err) {
    const int steps = a.steps;
    llama_context * ctx = make_ctx(m, a);
    if (!ctx) { *err = "ctx failed"; return 1; }
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);
    if (pub) { pub->hello(); }   // after acceptance, before the first intercept (D4/D5)

    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token tok = llama_vocab_bos(vocab); if (tok < 0) { tok = 0; }
    for (int s = 0; s < steps; ++s) {
        llama_batch b = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b) != 0) {
            *err = "decode failed at step " + std::to_string(s);
            llama_free(ctx);
            return 1;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { *err = "no logits"; llama_free(ctx); return 1; }
        llama_token am = 0; float best = logits[0];
        for (int i = 1; i < n_vocab; ++i) { if (logits[i] > best) { best = logits[i]; am = i; } }
        uint64_t fnv = fnv1a(logits, (size_t) n_vocab * sizeof(float));
        std::printf("TOK %d FNV %016llx\n", am, (unsigned long long) fnv);
        std::fflush(stdout);
        tok = am;
    }
    llama_free(ctx);
    // Telemetry flush grace: a toy session decodes near-instantly; hold the (still-bound)
    // PUB briefly so the Control Plane's SUB can drain the burst before teardown closes it
    // LINGER=0. This is a graceful-shutdown window, NOT a delivery guarantee (telemetry is
    // lossy by design, wire §4); it makes steady-state-analog flow observable in the toy.
    if (pub) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
    return 0;
}

// Dispatch: real prompt-decode (D-H1) when --n-predict >= 0, else the toy `--steps` path.
// A prompt-build failure returns its own exit code (2) and has already printed the reason,
// so *err stays empty (the caller only prints a non-empty err).
static int run_decode(llama_model * m, const Args & a, const std::string & head_path,
                      ff::TelemetryPublisher * pub, std::string * err) {
    // todo-2-22 (D-1): the seam-engaged PPL/KLD eval mode. The caller has already
    // provisioned the seam (facts or wire); we consume it exactly where the decode
    // loop would run. Byte-preserving when --kld-base is absent.
    if (!a.kld_base.empty()) {
        ff::pplkld::RunParams p;
        p.base_path      = a.kld_base;
        p.json_out       = a.kld_json;
        p.write_base_out = a.kld_write_base;
        p.pass_decode    = (a.kld_pass != "prefill");
        p.n_threads      = a.kld_threads;
        p.max_chunks     = a.kld_max_chunks;
        p.candidate_label = "ff_head:" + head_path + (a.no_repack ? " --no-repack" : " repack-on");
        p.base_label      = a.kld_base;
        return ff::pplkld::run_eval(m, p, pub, err);
    }
    if (a.n_predict >= 0) {
        std::vector<llama_token> prompt;
        int prc = build_prompt(m, a, &prompt);
        if (prc != 0) { return prc; }
        // T24 inc-1/inc-2: --spec-mode {replay,ngram} (inc-1) or draft-mtp (inc-2) with K>1 engages the
        // draft→verify→accept loop. Empty spec-mode OR K<=1 ⇒ the unchanged control path (the M-0 baseline).
        // NOTE: draft-mtp at K=1 still routes here so the S-4 nextn smoke can run (D+1=1 verify, 0 drafts).
        if (a.spec_mode == "draft-mtp") {
            return decode_prompt_spec_mtp(m, a, head_path, prompt, pub, err);
        }
        if (!a.spec_mode.empty() && a.spec_k > 1) {
            return decode_prompt_spec(m, a, prompt, pub, err);
        }
        return decode_prompt(m, a, prompt, pub, err);
    }
    return decode_and_report(m, a, pub, err);
}

// -------------------- T21 A.3(3): inproc receiver bring-up --------------------
static bool is_inproc(const std::string & ep) { return ep.rfind("inproc://", 0) == 0; }

// Parse "L:E,L:E,..." into (layer, expert) pairs. Returns false on a malformed item.
static bool parse_expert_pairs(const std::string & s, std::vector<std::pair<int, int>> * out) {
    std::stringstream ss(s); std::string item;
    while (std::getline(ss, item, ',')) {
        auto c = item.find(':');
        if (c == std::string::npos) { return false; }
        out->push_back({ std::atoi(item.substr(0, c).c_str()), std::atoi(item.substr(c + 1).c_str()) });
    }
    return !out->empty();
}

// Build the profile Handler an inproc receiver serves — null (P2i) or kernel (P5). Kernel mode
// loads the ExpertSet from --inproc-shards/--inproc-experts. Returns false (+ stderr) on failure.
static bool build_inproc_handler(const Args & a, const Facts & f, ff::profile::Handler * out) {
    if (a.inproc_mode == "kernel") {
        std::vector<std::pair<int, int>> pairs;
        if (a.inproc_shards.empty() || !parse_expert_pairs(a.inproc_experts, &pairs)) {
            std::fprintf(stderr, "ff-head: --inproc-mode kernel needs --inproc-shards and --inproc-experts L:E,...\n");
            return false;
        }
        ff::kcpp::ExpertSet set; std::string err;
        if (!set.load(a.inproc_shards, a.inproc_quant, pairs, &err)) {
            std::fprintf(stderr, "ff-head: inproc shard load failed: %s\n", err.c_str());
            return false;
        }
        std::fprintf(stderr, "ff-head: inproc kernel loaded %s hidden=%d inter=%d rss~%.1fMB\n",
                     a.inproc_experts.c_str(), set.hidden(), set.inter(), set.nbytes() / 1e6);
        *out = ff::profile::Handler::make_kcpp(std::move(set), a.inproc_threads, "ff-head-inproc");
        return true;
    }
    // null (default): hidden from the facts model (response sizing + C2 hidden check).
    *out = ff::profile::Handler::make_null((uint32_t) f.hidden, "ff-head-inproc");
    return true;
}

// -------------------- injected-plan (baseline) mode --------------------
static int run_facts_mode(const Args & a) {
    Facts f = load_facts(a.facts);
    std::string head = a.head.empty() ? f.head_path : a.head;
    // todo-2-5: --live derives the placement from the facts layer_mode rows (or
    // --live-placement when given); absent --live this is byte-for-byte the prior load.
    llama_model * m = load_head_maybe_live(a, head, &f.modes);
    if (!m) { std::fprintf(stderr, "ff-head: load head failed (%s)\n", head.c_str()); return 1; }

    ff::PlacementPlan plan;
    plan.receivers = f.receivers;
    plan.modes = f.modes;
    plan.expert_owner = f.owners;

    // T21 A.3(3): start an in-head receiver thread for every inproc:// facts receiver BEFORE the
    // Dispatcher connects (inproc requires bind-before-connect; the receiver binds on the SAME
    // ff::net::process_context() the Dispatcher uses). Hot path untouched — these are endpoints.
    std::vector<std::unique_ptr<ff::profile::InprocReceiver>> inprocs;
    for (const auto & r : f.receivers) {
        if (!is_inproc(r.management) && !is_inproc(r.reop) && !is_inproc(r.preload)) { continue; }
        ff::profile::Handler h;
        if (!build_inproc_handler(a, f, &h)) { llama_model_free(m); return 1; }
        ff::profile::WorkerCppConfig wc{ r.management, r.reop, r.preload };
        auto ir = std::make_unique<ff::profile::InprocReceiver>(
            ff::net::process_context(), wc, std::move(h));
        ir->start();
        inprocs.push_back(std::move(ir));
        std::fprintf(stderr, "ff-head: inproc receiver up (%s) mode=%s reop=%s\n",
                     r.name.c_str(), a.inproc_mode.empty() ? "null" : a.inproc_mode.c_str(),
                     r.reop.c_str());
    }
    for (auto & ir : inprocs) { ir->wait_bound(); }

    // todo-2-32, D-278 (reusable ff_provision unit): the seam bring-up (Dispatcher connect → probe-ready → Scheduler(+PUB)
    // → seam_install) goes through the SHARED ff::provision::install_seam — the same core the
    // wire path and the frontends use. Facts mode keeps its own inproc-receiver bring-up above
    // (a profiling test surface) and its facts-derived arch/plan; only the provisioning core is
    // shared. install_seam creates the telemetry PUB from cfg.telemetry_socket (existing_pub=null).
    ff::provision::Config pcfg;
    pcfg.telemetry_socket     = a.telemetry_socket;
    pcfg.intercept_timeout_ms = a.intercept_timeout_ms;

    ff::SeamArchParams arch;
    arch.n_layers = f.n_layers; arch.n_routed_experts = f.n_experts; arch.router_top_k = f.top_k;
    arch.hidden_dim = f.hidden; arch.activation_dtype = GGML_TYPE_F32;

    std::unique_ptr<ff::provision::Installed> inst;
    std::string ierr;
    if (!ff::provision::install_seam(ff::net::process_context(), m, plan, arch,
                                     ff::provision::file_kind_of(m), pcfg, /*existing_pub*/ nullptr,
                                     &inst, &ierr)) {
        std::fprintf(stderr, "ff-head: %s\n", ierr.c_str()); return 1;
    }
    ff::TelemetryPublisher * pub = inst->pub();

    std::string err;
    int rc = run_decode(m, a, head, pub, &err);
    if (rc != 0 && !err.empty()) { std::fprintf(stderr, "ff-head: %s\n", err.c_str()); }
    std::fprintf(stderr, "SESSION mode=facts seq_published=%llu drops=%llu\n",
                 inst->seq_published(), inst->drops());
    inst->teardown();
    // T21 A.3(3): stop the inproc receiver threads AFTER the Dispatcher closes its REQ sockets
    // (no in-flight intercept remains) but BEFORE the process context is torn down.
    for (auto & ir : inprocs) { ir->stop(); }
    inprocs.clear();
    llama_model_free(m);
    return rc;
}

// -------------------- wire (self-provisioning) mode --------------------
static int run_wire_mode(const Args & a) {
    if (a.plan_sync_socket.empty()) { std::fprintf(stderr, "ff-head: --plan-sync-socket required\n"); return 2; }

    // todo-2-32, D-278 (reusable ff_provision unit): the plan-sync provisioning runs through the SHARED
    // ff::provision::WireSession — the exact control-thread bind + assemble_facts + accept-wait
    // + PROVISIONED(D5) handshake this used to inline, now the same path _ff_llama-cli drives.
    // The live-ghost override stays ff-head's own coupled load path (load_head_maybe_live);
    // begin() spins the control thread + telemetry PUB BEFORE that load (wire §1 window).
    ff::provision::Config cfg;
    cfg.plan_sync_socket     = a.plan_sync_socket;
    cfg.telemetry_socket     = a.telemetry_socket;
    cfg.intercept_timeout_ms = a.intercept_timeout_ms;
    cfg.plan_wait_timeout_ms = a.plan_wait_timeout_ms;
    cfg.ack_provision        = a.ack_provision;

    ff::provision::WireSession sess(cfg);
    std::string err;
    if (!sess.begin(&err)) { std::fprintf(stderr, "ff-head: %s\n", err.c_str()); return 1; }

    llama_model * m = load_head_maybe_live(a, a.head);
    if (!m) {
        std::fprintf(stderr, "ff-head: load head failed (%s)\n", a.head.c_str());
        sess.teardown();
        return 1;
    }

    if (!sess.provision(m, &err)) {
        std::fprintf(stderr, "ff-head: %s\n", err.c_str());
        sess.teardown();
        llama_model_free(m);
        return 1;
    }

    std::string derr;
    int rc = run_decode(m, a, a.head, sess.pub(), &derr);
    if (rc != 0 && !derr.empty()) { std::fprintf(stderr, "ff-head: %s\n", derr.c_str()); }
    std::fprintf(stderr, "SESSION mode=wire seq_published=%llu drops=%llu\n",
                 sess.seq_published(), sess.drops());

    sess.teardown();
    llama_model_free(m);         // releases seam state
    return rc;
}

int main(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if      (k == "--head")               { arg_val(argc, argv, i, a.head); }
        else if (k == "--plan-sync-socket")   { arg_val(argc, argv, i, a.plan_sync_socket); }
        else if (k == "--telemetry-socket")   { arg_val(argc, argv, i, a.telemetry_socket); }
        else if (k == "--facts")              { arg_val(argc, argv, i, a.facts); }
        else if (k == "--session-dir")        { arg_val(argc, argv, i, a.session_dir); }
        else if (k == "--n-ubatch")           { std::string v; arg_val(argc, argv, i, v); a.n_ubatch = std::atoi(v.c_str()); }
        else if (k == "--steps")              { std::string v; arg_val(argc, argv, i, v); a.steps = std::atoi(v.c_str()); }
        else if (k == "--plan-wait-timeout-ms") { std::string v; arg_val(argc, argv, i, v); a.plan_wait_timeout_ms = std::atoi(v.c_str()); }
        else if (k == "--prefill-local")      { a.prefill_local = true; }
        else if (k == "--ack-after-validate") { a.ack_provision = 0; }   // OQ2 fallback ordering
        else if (k == "--prompt-file")        { arg_val(argc, argv, i, a.prompt_file); }
        else if (k == "--prompt-tokens")      { arg_val(argc, argv, i, a.prompt_tokens); }
        else if (k == "--expect-prompt-tokens") { std::string v; arg_val(argc, argv, i, v); a.expect_prompt_tokens = std::atoi(v.c_str()); }
        else if (k == "--n-predict")          { std::string v; arg_val(argc, argv, i, v); a.n_predict = std::atoi(v.c_str()); }
        else if (k == "--tokens-out")         { arg_val(argc, argv, i, a.tokens_out); }
        else if (k == "--top5-out")           { arg_val(argc, argv, i, a.top5_out); }
        else if (k == "--ctx-size")           { std::string v; arg_val(argc, argv, i, v); a.ctx_size = std::atoi(v.c_str()); }
        else if (k == "--n-batch")            { std::string v; arg_val(argc, argv, i, v); a.n_batch = std::atoi(v.c_str()); }
        else if (k == "--threads")            { std::string v; arg_val(argc, argv, i, v); a.threads = std::atoi(v.c_str()); }
        else if (k == "--threads-batch")      { std::string v; arg_val(argc, argv, i, v); a.threads_batch = std::atoi(v.c_str()); }
        else if (k == "--intercept-timeout-ms") { std::string v; arg_val(argc, argv, i, v); a.intercept_timeout_ms = std::atoi(v.c_str()); }
        else if (k == "--no-mmap")            { a.no_mmap = true; }   // T21 D-104 (profiling config)
        else if (k == "--mlock")              { a.mlock = true; }     // T21 D-104 (profiling config)
        else if (k == "--inproc-mode")        { arg_val(argc, argv, i, a.inproc_mode); }      // T21 A.3(3)
        else if (k == "--inproc-shards")      { arg_val(argc, argv, i, a.inproc_shards); }
        else if (k == "--inproc-quant")       { arg_val(argc, argv, i, a.inproc_quant); }
        else if (k == "--inproc-experts")     { arg_val(argc, argv, i, a.inproc_experts); }
        else if (k == "--inproc-threads")     { std::string v; arg_val(argc, argv, i, v); a.inproc_threads = std::atoi(v.c_str()); }
        else if (k == "--spec-mode")          { arg_val(argc, argv, i, a.spec_mode); }              // T24 inc-1 D-132 (speculative loop)
        else if (k == "--spec-k")             { std::string v; arg_val(argc, argv, i, v); a.spec_k = std::atoi(v.c_str()); }
        else if (k == "--replay-source")      { arg_val(argc, argv, i, a.replay_source); }
        else if (k == "--spass-out")          { arg_val(argc, argv, i, a.spass_out); }
        else if (k == "--ngram-size-n")       { std::string v; arg_val(argc, argv, i, v); a.ngram_size_n = std::atoi(v.c_str()); }
        else if (k == "--ngram-size-m")       { std::string v; arg_val(argc, argv, i, v); a.ngram_size_m = std::atoi(v.c_str()); }
        else if (k == "--no-repack")          { a.no_repack = true; }        // todo-2-13 D-149 (repack toggle)
        else if (k == "--n-gpu-layers")       { std::string v; arg_val(argc, argv, i, v); a.n_gpu_layers = std::atoi(v.c_str()); } // D-253 (head dense GPU offload)
        else if (k == "--n-cpu-moe")          { std::string v; arg_val(argc, argv, i, v); a.n_cpu_moe = std::atoi(v.c_str()); } // 2-31 D-263 (declined-experts CPU override)
        else if (k == "--kld-base")           { arg_val(argc, argv, i, a.kld_base); }        // todo-2-22 D-1
        else if (k == "--kld-json")           { arg_val(argc, argv, i, a.kld_json); }
        else if (k == "--kld-write-base")     { arg_val(argc, argv, i, a.kld_write_base); }
        else if (k == "--kld-pass")           { arg_val(argc, argv, i, a.kld_pass); }        // D-3: decode|prefill
        else if (k == "--kld-threads")        { std::string v; arg_val(argc, argv, i, v); a.kld_threads = std::atoi(v.c_str()); }
        else if (k == "--kld-max-chunks")     { std::string v; arg_val(argc, argv, i, v); a.kld_max_chunks = std::atoi(v.c_str()); }
        else if (k == "--print-dispatcher-cfg") { a.print_dispatcher_cfg = true; }
        else if (k == "--print-load-cfg")     { a.print_load_cfg = true; }   // T21 D-104 (profiling config)
        else if (k == "--live")               { a.live = true; }                       // todo-2-5 D-165 (live-load override)
        else if (k == "--source-swarm")       { arg_val(argc, argv, i, a.source_swarm); }   // todo-2-5 SI-017
        else if (k == "--live-placement")     { arg_val(argc, argv, i, a.live_placement); } // todo-2-5 OQ-2
        else if (k == "--print-model-facts")  { a.print_model_facts = true; }          // todo-2-5 L-FACTS
        else { std::fprintf(stderr, "ff-head: unknown arg %s\n", k.c_str()); return 2; }
    }

    // Introspection (T13 D-084 (intercept-timeout knob) ctest seam): print the EFFECTIVE dispatcher config that the
    // real dispatch path (facts + wire) would construct, then exit 0. No model, no workers —
    // proves the --intercept-timeout-ms knob wiring (engage) and the 5000 default (defeat).
    if (a.print_dispatcher_cfg) {
        ff::DispatcherConfig cfg = make_dispatcher_cfg(a);
        std::fprintf(stdout,
            "dispatcher_cfg intercept_timeout_ms=%d rcvtimeo_ms=%d sndtimeo_ms=%d\n",
            cfg.intercept_timeout_ms, cfg.rcvtimeo_ms, cfg.sndtimeo_ms);
        return 0;
    }

    // Introspection (T21 D-104 (profiling config) ctest seam, mirrors --print-dispatcher-cfg): print the
    // EFFECTIVE llama_model_params load config the real load_head() would apply, then exit 0.
    // No model, no fixtures — proves the --no-mmap/--mlock wiring (engage) and the defaults
    // (defeat: use_mmap=1 use_mlock=0 when the flags are absent). See U-6.
    if (a.print_load_cfg) {
        std::fprintf(stdout, "load_cfg use_mmap=%d use_mlock=%d use_extra_bufts=%d n_gpu_layers=%d n_cpu_moe=%d\n",
                     a.no_mmap ? 0 : 1, a.mlock ? 1 : 0, a.no_repack ? 0 : 1, a.n_gpu_layers, a.n_cpu_moe);
        return 0;
    }

    // --prompt-file and --prompt-tokens are mutually exclusive (D-H1 guard-liveness row).
    if (!a.prompt_file.empty() && !a.prompt_tokens.empty()) {
        std::fprintf(stderr, "ff-head: --prompt-file and --prompt-tokens are mutually exclusive\n");
        return 2;
    }

    // T24 inc-1 (D-132 (speculative loop)): --spec-mode validation. Empty ⇒ control path (no-op). Strict fail-fast
    // otherwise: mode ∈ {replay, ngram}, K ≥ 1, replay needs a source file.
    if (!a.spec_mode.empty()) {
        if (a.spec_mode != "replay" && a.spec_mode != "ngram" && a.spec_mode != "draft-mtp") {
            std::fprintf(stderr, "ff-head: --spec-mode must be replay|ngram|draft-mtp (got %s)\n", a.spec_mode.c_str());
            return 2;
        }
        if (a.spec_k < 1) { std::fprintf(stderr, "ff-head: --spec-k must be >= 1 (got %d)\n", a.spec_k); return 2; }
        if (a.spec_mode == "replay" && a.replay_source.empty()) {
            std::fprintf(stderr, "ff-head: --spec-mode replay requires --replay-source\n");
            return 2;
        }
    }

    // todo-2-22 (D-1/D-10): strict --kld-pass validation (fail-fast everywhere).
    if (!a.kld_base.empty() && a.kld_pass != "decode" && a.kld_pass != "prefill") {
        std::fprintf(stderr, "ff-head: --kld-pass must be decode|prefill (got %s)\n", a.kld_pass.c_str());
        return 2;
    }

    llama_log_set([](enum ggml_log_level, const char * s, void *) {
        if (s) { std::fputs(s, stderr); }
    }, nullptr);
    llama_backend_init();

    // Introspection (todo-2-5 L-FACTS): load the head (live or split), assemble ModelFacts,
    // print the fields the plan-sync cross-check consumes, exit. The live-vs-split facts
    // identity witness (Gate-2): both loads must print the same line modulo `live=`.
    if (a.print_model_facts) {
        if (a.head.empty()) { std::fprintf(stderr, "ff-head: --print-model-facts needs --head\n"); llama_backend_free(); return 2; }
        llama_model * m = load_head_maybe_live(a, a.head);
        if (!m) { std::fprintf(stderr, "ff-head: load head failed (%s)\n", a.head.c_str()); llama_backend_free(); return 1; }
        ff::ffsw::ModelFacts f;
        try {
            f = ff::provision::assemble_facts(m);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "ff-head: model facts failed: %s\n", e.what());
            llama_model_free(m);
            llama_backend_free();
            return 1;
        }
        const ff::GhostState * gs = ff::ghost_state(*m);
        std::string sha_hex; sha_hex.reserve(64);
        static const char * hx = "0123456789abcdef";
        for (uint8_t b : f.swarm_yaml_sha256) { sha_hex.push_back(hx[b >> 4]); sha_hex.push_back(hx[b & 0xF]); }
        std::fprintf(stdout,
            "model_facts n_layers=%u n_routed=%u top_k=%u hidden=%u kind=%s ghosts=%zu "
            "has_sha=%d sha=%s live=%d\n",
            f.n_layers, f.n_routed_experts, f.router_top_k, f.hidden_size,
            (ff::provision::file_kind_of(m) == ff::FileKind::HEAD_PREFILL_LOCAL)
                ? "head_prefill_local" : "head_ghost",
            gs ? gs->ghost_names.size() : 0,
            f.has_sha ? 1 : 0, f.has_sha ? sha_hex.c_str() : "-",
            (gs && gs->meta.live_synthesized) ? 1 : 0);
        llama_model_free(m);
        llama_backend_free();
        return 0;
    }

    int rc;
    if (!a.facts.empty()) { rc = run_facts_mode(a); }
    else                  { rc = run_wire_mode(a); }

    llama_backend_free();
    return rc;
}
