// SPDX-License-Identifier: MIT
// SCAFFOLDING (banked, not yet a deployed product path). The ff::kggml Q4 worker is "banked
// scaffolding" per the todo-23 AAR (built T23; exercised via bench-ff-kggml / run_profile), not
// the v0 deployed worker (python/ff_worker). (tech-debt C-7/C-8, 2026-07-08.)
// ff_kggml — the head's own ggml-Q4 routed-expert kernel, remote. See ff/kggml.h.
//
// RAW-quantized `.gguf_ff` shard assembly into per-layer 3-D tensors (NO dequant) + the
// build_moe_ffn mirror graph (llama-graph.cpp 2035-2219) via ggml_mul_mat_id. Zmq-free (ggml
// only), the ff_kcpp / bench-ff-kggml zero-fork-edit precedent.

#include "ff/kggml.h"
#include "ff/metadata_ns.h"

// todo-2-20f (SI-035): the fork's extracted MoE-FFN builder, linked into libffkggml WITHOUT
// LLAMA_SPEEDWAGON (pure ggml — no seam / llama-runtime symbol). The reuse fallback below calls it.
#include "llama-graph-moe.h"

#include "gguf.h"
#include "ggml-cpu.h"

#include <atomic>
#include <cstdlib>

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <chrono>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <sstream>

// todo-2-3a (D-201 (kggml host-residency ABI)): host residency (mlock/prefault) + page-cache disposition (posix_fadvise).
// These are POSIX host-memory primitives; the ExpertSet weight buffers on the CPU path are plain
// host allocations (ggml_backend_cpu_buffer_type), so mlock/munlock/prefault apply directly.
#include <sys/mman.h>   // mlock / munlock
#include <unistd.h>     // sysconf, fileno
#include <fcntl.h>      // posix_fadvise / POSIX_FADV_DONTNEED (glibc; g++ defines _GNU_SOURCE)
#include <time.h>       // CLOCK_MONOTONIC_RAW (todo-2-38 phase trace)

// The x86/AArch64 online-repack CPU weight buffer type (ggml-cpu C++ symbol — not in the public
// headers; resolved at link against libggml-cpu). nullptr if the build/CPU offers no repack path.
// Same declaration as bench-ff-kggml.cpp (D-103 (byte-exact finding) head-load-reality fidelity).
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

namespace ff {
namespace kggml {

namespace {
thread_local bool g_compute_profile_enabled = false;
thread_local bool g_compute_profile_valid = false;
thread_local ComputeProfile g_compute_profile;

int64_t profile_now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (int64_t) ts.tv_sec * 1000000000ll + ts.tv_nsec;
}
} // namespace

void set_compute_profile_enabled(bool enabled) {
    g_compute_profile_enabled = enabled;
    if (enabled) { g_compute_profile_valid = false; }
}

bool last_compute_profile(ComputeProfile * out) {
    if (!out || !g_compute_profile_valid) { return false; }
    *out = g_compute_profile;
    return true;
}

// todo-2-20f (SI-035): dispatch-witness recorder (defined after build_reuse_moe_graph; used by
// compute_request above it).
static void record_dispatch(int layer, bool reuse);
static void record_ragged_metrics(int n_tokens, int n_assignments, int bucket_graphs,
                                  size_t peak_host_scratch, size_t peak_device_staging,
                                  double gather_us, double graph_us, double scatter_us,
                                  const std::string & histogram);

// todo-2-20g gap-fix-1 (G1): map a source arch to the reuse-drivable LLM_ARCH (defined below, near
// build_reuse_moe_graph). compute_request calls it BEFORE path selection so an inadmissible arch fails
// loud on BOTH legs — the arch axis is a MODEL property, not a per-leg one (llm_arch stays file-local).
static bool arch_to_llm_arch(const std::string & source_arch, llm_arch * out, std::string * why);

namespace {

// Repack support probe (todo-2-4 gap-fix-1 §2 / issue-4, replaces the type-only allowlist).
// b9867's online-repack decision (ggml_repack_get_optimal_repack_type, repack.cpp:4528) is per
// TYPE + ISA + ne[1]: e.g. Q4_K repacks q4_K_8x8 on AVX2 iff ne1 % 8 == 0, while Q8_0
// traits exist ONLY on ARM-NEON/RISC-V (IQ4_NL has an AVX2 branch, repack.cpp:4667-4671 —
// review-2 R2-1 correction) — on x86 the function returns nullptr for Q8_0 and the repack
// buffer's set_tensor NULL-DEREFS (repack.cpp:4739, `tensor_traits->repack(...)` on
// extra==nullptr). The old type-only allowlist here (Q4_0/Q4_K/Q8_0/IQ4_NL) over-approximated
// that decision and SEGFAULTED on DS2's Q8_0 down_exps (the head repacked only q4_K — 228
// tensors, zero q8_0). Instead of duplicating ggml's decision table, PROBE ggml's own decision:
// allocate a minimal 1-block-wide tensor of the same (type, ne1) in the repack buffer — its
// init_tensor runs get_optimal_repack_type and stores the trait in tensor->extra — and read the
// result. extra == nullptr => ggml has no repack kernel for this type/shape on this CPU => the
// tensor stays PLAIN, exactly the head's own fallback (D-103 (byte-exact finding) head-reality by construction, on
// every ISA; D-139 (Q5_K load-unchanged) preserved: Q6_K/Q5_K probe false as before).
bool repack_supported(ggml_backend_buffer_type_t repack_buft, ggml_type t, int64_t ne1) {
    if (!repack_buft) { return false; }
    ggml_init_params ip; ip.mem_size = ggml_tensor_overhead() * 2; ip.mem_buffer = nullptr; ip.no_alloc = true;
    ggml_context * c = ggml_init(ip);
    if (!c) { return false; }
    ggml_tensor * probe = ggml_new_tensor_2d(c, t, ggml_blck_size(t), ne1);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, repack_buft);
    const bool ok = (b != nullptr) && (probe->extra != nullptr);
    if (b) { ggml_backend_buffer_free(b); }
    ggml_free(c);
    return ok;
}

bool kv_u32(const gguf_context * m, const char * key, uint32_t * out) {
    int64_t id = gguf_find_key(m, key);
    if (id < 0 || gguf_get_kv_type(m, id) != GGUF_TYPE_UINT32) { return false; }
    *out = gguf_get_val_u32(m, id);
    return true;
}

bool kv_str(const gguf_context * m, const char * key, std::string * out) {
    int64_t id = gguf_find_key(m, key);
    if (id < 0 || gguf_get_kv_type(m, id) != GGUF_TYPE_STRING) { return false; }
    *out = gguf_get_val_str(m, id);
    return true;
}

bool valid_role_id(const std::string & value) {
    if (value.size() != 71 || value.compare(0, 7, "sha256:") != 0) { return false; }
    for (size_t i = 7; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        if (!std::isdigit(c) && !(c >= 'a' && c <= 'f')) { return false; }
    }
    return true;
}

bool read_at(FILE * f, size_t offset, void * dst, size_t nbytes, std::string * err) {
    if (std::fseek(f, (long) offset, SEEK_SET) != 0) { *err = "fseek failed"; return false; }
    if (std::fread(dst, 1, nbytes, f) != nbytes) { *err = "short read"; return false; }
    return true;
}

// One expert tensor's on-disk spec (resolved from a shard's gguf metadata).
struct TensorSpec {
    ggml_type type = GGML_TYPE_F32;
    int64_t ne0 = 0, ne1 = 0;
    size_t  abs_off = 0;   // data_offset + tensor_offset within the shard file
    size_t  nbytes  = 0;   // per-expert slab bytes
};

// todo-2-20g: the widened shape axes the reuse path drives but the hand mirror lacks — read ADDITIVELY
// alongside the pinned gated_separate/ungated/bias spec[3] so the byte-exact common load path is
// untouched (all fields default-off for a shard carrying none of these). A shard set with ANY of these
// axes is mirror-uncovered and auto-engages reuse.
struct ShardExtra {
    bool       is_fused = false;   // gated_fused layout: one ffn_gate_up [n_embd, 2*n_ff] (gate absent)
    TensorSpec gate_up;            // the fused ffn_gate_up spec (valid iff is_fused)
    bool       has_scale = false;  // per-expert scale sidecars present (ffn_{gate,up,down}_scale)
    TensorSpec scale[3];           // per-component per-expert scale scalar spec (index 0=gate,1=up,2=down)
    float      clamp_limit = 0.0f; // speedwagon.swiglu_clamp (0 == absent; SI-028 axis)
    bool       clamp_raw_gate = false; // swiglu_clamp_mode: raw_gate_upper (true) vs activated_gate_upper
    std::string metadata_ns;       // SI-056 dual-read: this shard's ONE detected namespace
                                   // ("speedwagon."|"frankenfence."); cross-checked model-wide (D-337 (metadata namespace dual-read window))
};

// Read the {ffn_gate, ffn_up, ffn_down} specs + (hidden, inter, layer, expert, activation_fn)
// from ONE shard. activation_fn (todo-2-4) is REQUIRED and parsed to the Activation enum; a
// missing key or an unknown value is a structural load error (no silent silu default — every
// shard writers.py ever emitted carries it; a stale artifact lacking it is regenerable).
// ---- todo-2-6 (D-b1/D-b2): device-registry resolution + the load-time op-support probe ----

// Resolve a registry device name. nullptr/"CPU" => nullptr (the legacy CPU path — callers
// special-case it so the CPU code path stays call-for-call identical, G-BYTE V-b1.3).
// Unknown name => *err lists the registered devices (fail-fast, never a fallback).
bool resolve_device(const char * device, ggml_backend_dev_t * out, std::string * err) {
    *out = nullptr;
    if (!device || std::strcmp(device, "CPU") == 0) { return true; }   // legacy CPU path
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(device);
    if (!dev) {
        std::string names;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            if (!names.empty()) { names += ", "; }
            names += ggml_backend_dev_name(ggml_backend_dev_get(i));
        }
        *err = std::string("kggml: device '") + device + "' not found in the ggml registry "
             + "(registered: " + (names.empty() ? "<none>" : names) + ")";
        return false;
    }
    *out = dev;
    return true;
}

// D-b2: probe ggml_backend_dev_supports_op for EVERY node of the mirror graph, built meta
// (no_alloc) with the layer's ACTUAL tensor types/shapes. This is ADR-010 pointed at kernel
// availability: we never assert "device X supports op Y at b9867" from memory — we ask the
// build we are running. First unsupported node => false + *err naming the op and src types.
// (sched-style usage: supports_op on unallocated nodes is the registry's normal query mode.)
bool probe_device_ops(ggml_backend_dev_t dev,
                      ggml_type t_gate, ggml_type t_up, ggml_type t_down,
                      int64_t n_embd, int64_t n_ff, int n_present,
                      Activation act, bool has_bias, std::string * err) {
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { *err = "kggml probe: ggml_init failed"; return false; }
    bool ok = false;
    do {
        const int k = 2, n_tokens = 1;   // shape-representative; supports_op keys on op+types
        ggml_tensor * gate_w = ggml_new_tensor_3d(ctx, t_gate, n_embd, n_ff, n_present);
        ggml_tensor * up_w   = ggml_new_tensor_3d(ctx, t_up,   n_embd, n_ff, n_present);
        ggml_tensor * down_w = ggml_new_tensor_3d(ctx, t_down, n_ff, n_embd, n_present);
        ggml_tensor * cur    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
        ggml_tensor * ids_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens);
        ggml_tensor * wsel_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens);
        // gap-fix-1 G4: the per-component expert BIAS add_id nodes are part of the mirror graph
        // for a biased set (gpt-oss), so the device op-support probe MUST include them or a device
        // lane missing ggml_add_id would pass preflight and then fail mid-compute. Bias planes are
        // F32 [width, n_present] (up/gate width n_ff, down width n_embd), added in the fork's exact
        // order (up + gate BEFORE the activation, down BEFORE the routing-weight multiply).
        ggml_tensor * up_b   = has_bias ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff,   n_present) : nullptr;
        ggml_tensor * gate_b = has_bias ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff,   n_present) : nullptr;
        ggml_tensor * down_b = has_bias ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_present) : nullptr;
        ggml_tensor * up   = ggml_mul_mat_id(ctx, up_w,   cur, ids_t);
        if (has_bias) { up = ggml_add_id(ctx, up, up_b, ids_t); }        // fork :2076
        ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, cur, ids_t);
        if (has_bias) { gate = ggml_add_id(ctx, gate, gate_b, ids_t); }  // fork :2092
        ggml_tensor * a = nullptr;
        switch (act) {
            case Activation::Silu: a = ggml_swiglu_split(ctx, gate, up); break;
            case Activation::Gelu: a = ggml_geglu_split(ctx, gate, up); break;
            case Activation::Relu: a = ggml_reglu_split(ctx, gate, up); break;
            case Activation::SwigluOai: a = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f); break;
            case Activation::ReluSqr: break;   // ungated: device path rejected before probe (2-20b)
        }
        if (!a) { *err = "kggml probe: unresolved activation"; break; }
        ggml_tensor * down = ggml_mul_mat_id(ctx, down_w, a, ids_t);
        if (has_bias) { down = ggml_add_id(ctx, down, down_b, ids_t); }  // fork :2178 (BEFORE weight mul)
        ggml_tensor * weighted = ggml_mul(ctx, down, wsel_t);
        ggml_tensor * moe = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], 0);
        ggml_tensor * v1  = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], (size_t) weighted->nb[1]);
        moe = ggml_add(ctx, moe, v1);
        moe = ggml_cont(ctx, moe);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe);
        bool all_ok = true;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (!ggml_backend_dev_supports_op(dev, node)) {
                std::string srcs;
                for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
                    if (!srcs.empty()) { srcs += ","; }
                    srcs += ggml_type_name(node->src[s]->type);
                }
                *err = std::string("kggml: device '") + ggml_backend_dev_name(dev)
                     + "' does not support mirror op " + ggml_op_desc(node)
                     + " (src types: " + srcs + ") — structural, no CPU fallback (D-b2)";
                all_ok = false;
                break;
            }
        }
        ok = all_ok;
    } while (false);
    ggml_free(ctx);
    return ok;
}

bool read_shard_specs(const std::string & path, TensorSpec spec[3], TensorSpec bias_spec[3],
                      bool * has_bias, ShardExtra * extra,
                      uint32_t * hidden, uint32_t * inter, uint32_t * layer, uint32_t * expert,
                      Activation * act, std::string * arch, std::string * err) {
    *has_bias = false;
    *extra = ShardExtra{};
    if (arch) { arch->clear(); }
    ggml_context * meta = nullptr;
    gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta;
    gguf_context * gg = gguf_init_from_file(path.c_str(), ip);
    if (!gg) { *err = "gguf_init_from_file failed for " + path + " (not a readable .gguf_ff?)"; return false; }
    bool ok = false;
    do {
        // Dual-read namespace (SI-056): prefer speedwagon.*, fall back to legacy
        // frankenfence.*; a shard carrying BOTH namespaces is fatal.
        bool ns_mixed = false;
        const std::string pfx = ff::ff_meta_ns(gg, ns_mixed);
        auto NK = [&](const char * suffix) { return pfx + suffix; };
        if (ns_mixed) {
            *err = path + ": carries BOTH speedwagon.* and frankenfence.* metadata namespaces "
                          "(one-namespace-per-artifact)";
            break;
        }
        extra->metadata_ns = pfx;   // SI-056: retained for the model-wide cross-shard uniformity check
        if (!kv_u32(gg, NK("hidden_size").c_str(), hidden)) { *err = path + ": missing " + NK("hidden_size") + ""; break; }
        if (!kv_u32(gg, NK("ffn_intermediate_size").c_str(), inter)) { *err = path + ": missing " + NK("ffn_intermediate_size") + ""; break; }
        std::string act_s;
        if (!kv_str(gg, NK("activation_fn").c_str(), &act_s)) {
            *err = path + ": missing " + NK("activation_fn") + " (required; regenerate the split)"; break;
        }
        if (!parse_activation(act_s.c_str(), act)) {
            *err = path + ": unknown " + NK("activation_fn") + " value '" + act_s
                 + "' (mirror supports silu|gelu|relu|swiglu_oai|relu_sqr)"; break;
        }
        (void) kv_u32(gg, NK("layer_idx").c_str(), layer);
        (void) kv_u32(gg, NK("expert_id").c_str(), expert);

        // todo-2-20f gap-fix-2 (R1): the SOURCE model architecture. ff-split writes it as the shard's
        // general.architecture (GGUFWriter(path, ctx.arch); writers.py:124). It is the identity the
        // reuse FAIL-LOUD guard gates the validated family on. Optional at READ (absence => empty; the
        // hand-mirror path needs no arch) but the reuse path fail-louds on an empty/unknown arch — so
        // reading it here never assumes qwen. Uniformity across the set is validated by the caller.
        std::string arch_s;
        if (kv_str(gg, "general.architecture", &arch_s) && arch) { *arch = arch_s; }

        // ff-split v0v9 shard-schema v2: the key is REQUIRED and must be u32 with a value
        // in EXACTLY {1,2} (F2(a) — same verdict as the Python reader; the old
        // "default-to-v1 on absence/wrong-type" was reader divergence, killed here). A
        // missing/non-u32 schema key is now a structural load error, not a silent v1.
        uint32_t ssv = 0;
        if (!kv_u32(gg, NK("shard_schema_version").c_str(), &ssv)) {
            *err = path + ": missing or non-u32 " + NK("shard_schema_version") + " "
                 + "(required; this mirror accepts exactly {1, 2})";
            break;
        }
        if (ssv != 1 && ssv != 2) {
            *err = path + ": " + NK("shard_schema_version") + "=" + std::to_string(ssv)
                 + " unsupported (this mirror accepts {1, 2})";
            break;
        }

        const bool have_contract_key = gguf_find_key(gg, NK("artifact_contract").c_str()) >= 0;
        const bool have_dense_key = gguf_find_key(gg, NK("dense_head_id").c_str()) >= 0;
        const bool have_bank_key = gguf_find_key(gg, NK("expert_bank_id").c_str()) >= 0;
        std::string contract, dense_id, bank_id;
        if (have_contract_key) {
            if (!kv_str(gg, NK("artifact_contract").c_str(), &contract)) {
                *err = path + ": " + NK("artifact_contract") + " must be a string"; break;
            }
            if (contract != "ff-canonical-cut-v1") {
                *err = path + ": unknown " + NK("artifact_contract") + "='" + contract + "'"; break;
            }
            if (ssv != 2) {
                *err = path + ": canonical expert shard requires shard_schema_version=2"; break;
            }
            std::string role;
            if (!kv_str(gg, NK("file_kind").c_str(), &role) || role != "expert_shard") {
                *err = path + ": canonical artifact role must be file_kind='expert_shard'"; break;
            }
            if (!kv_str(gg, NK("dense_head_id").c_str(), &dense_id) || !valid_role_id(dense_id)) {
                *err = path + ": missing or malformed " + NK("dense_head_id") + ""; break;
            }
            if (!kv_str(gg, NK("expert_bank_id").c_str(), &bank_id) || !valid_role_id(bank_id)) {
                *err = path + ": missing or malformed " + NK("expert_bank_id") + ""; break;
            }
        } else if (have_dense_key || have_bank_key) {
            *err = path + ": canonical role IDs present without artifact_contract (legacy/canonical mixing)";
            break;
        }
        // ffn_layout: v1 shards omit it (legacy gated_separate); it is REQUIRED at v2
        // (F2(b) — a v2 shard with NO ffn_layout is fatal, never read as legacy). This
        // RESIDENT-LOAD reader assembles gated_separate (2-20a) and UNGATED relu² (2-20b).
        // 2-20c (D-218 (fused ffn_gate_up enabler)) wires the fused COMPUTE + a byte-exact oracle as an extension point
        // (build_fused_moe_graph), but the fused RESIDENT-SHARD load path (a `gated_fused`
        // shard -> a resident gate_up tensor) is DEFERRED with the e2e rung (unit-only ruling;
        // no fused model loads — SI-034). So a gated_fused shard fails-fast HONESTLY here
        // (representable on disk + compute-wired, resident-load-deferred) rather than being
        // mis-read as a 3-plane set. "Reject at startup, never silently accept."
        std::string layout;
        const bool have_layout = kv_str(gg, NK("ffn_layout").c_str(), &layout);
        if (ssv == 2 && !have_layout) {
            *err = path + ": schema v2 shard missing required " + NK("ffn_layout") + " "
                 + "(ff-split v0v9 §3.2.2; required at v2, not defaulted to legacy)";
            break;
        }
        const std::string eff_layout = have_layout ? layout : std::string("gated_separate");
        const bool ungated = (eff_layout == "ungated");
        const bool fused   = (eff_layout == "gated_fused");
        // todo-2-20g: gated_fused resident load is now ADMITTED (SI-034's unit-only deferral is lifted
        // for the reuse path — build_reuse_moe_graph drives gate_up_exps). The mirror still lacks it, so
        // a fused shard routes to reuse. Any OTHER layout string is a structural error.
        if (eff_layout != "gated_separate" && !ungated && !fused) {
            *err = path + ": " + NK("ffn_layout") + "='" + eff_layout + "' unknown "
                   "(this loader assembles gated_separate | gated_fused | ungated)";
            break;
        }
        extra->is_fused = fused;
        // ungated ⟺ relu² (structural, expert_backend v0v5 §2 / llama-graph.cpp:2160-2166):
        // the layout and the activation MUST agree. A gated activation on an ungated shard —
        // or relu² on a gated shard — is a malformed artifact; refuse it (the engine-level
        // abort-if-gated, mirrored at load).
        if (ungated != activation_is_ungated(*act)) {
            *err = path + ": ffn_layout='" + eff_layout + "' disagrees with activation_fn='"
                 + activation_name(*act) + "' — relu² is structurally ungated (a gate on an "
                 "ungated arch, or relu² on a gated arch, is malformed)";
            break;
        }
        // todo-2-20g: the SwiGLU CLAMP axis (SI-028) is now ADMITTED — the reuse builder engages
        // ff_build_moe_ffn's clamp branch (the mirror lacks it, so a clamp-bearing shape routes to
        // reuse). Legal only for gated_separate + silu (ff-split v0v9 §3.2.2); a clamp on any other
        // layout/activation is malformed -> fail-loud. The two clamp keys are PAIRED — "present-or-absent
        // TOGETHER" (v0v9 §3.2.2): clamp-without-mode AND mode-without-clamp are BOTH structural errors.
        // gap-fix-1 (G6): mode-without-clamp previously loaded SILENTLY as unclamped (the mode was only
        // searched inside the clamp-present branch) — a spec violation; now fatal.
        {
            const int64_t cid = gguf_find_key(gg, NK("swiglu_clamp").c_str());
            const bool have_mode = (gguf_find_key(gg, NK("swiglu_clamp_mode").c_str()) >= 0);
            if (cid >= 0) {
                if (gguf_get_kv_type(gg, cid) != GGUF_TYPE_FLOAT32) {
                    *err = path + ": " + NK("swiglu_clamp") + " must be f32"; break;
                }
                if (!(eff_layout == "gated_separate") || *act != Activation::Silu) {
                    *err = path + ": " + NK("swiglu_clamp") + " is legal only for gated_separate+silu "
                                  "(ff-split v0v9 §3.2.2); this shard is layout='" + eff_layout
                                + "' activation='" + activation_name(*act) + "'"; break;
                }
                // todo-2-20g gap-fix-2 (R4): the clamp LIMIT must be finite and > 1e-6 (ff-split v0v9
                // §3.2.2/:210,:218: the splitter emits the clamp key ONLY when the source's effective
                // limit is finite and > 1e-6; an absent or <=1e-6 limit emits NEITHER key). A resident
                // 0 / negative / NaN / Inf limit is a malformed artifact — ggml_clamp(cur,-lim,+lim)
                // with a non-finite or <=0 bound is a silent wrong compute, so refuse at load.
                const float clamp_v = gguf_get_val_f32(gg, cid);
                if (!std::isfinite(clamp_v) || clamp_v <= 1e-6f) {
                    *err = path + ": " + NK("swiglu_clamp") + "=" + std::to_string(clamp_v)
                         + " is illegal — the limit must be finite and > 1e-6 (ff-split v0v9 §3.2.2; "
                           "the splitter emits the key only for a finite >1e-6 limit — 0/negative/NaN/Inf "
                           "are malformed)"; break;
                }
                extra->clamp_limit = clamp_v;
                std::string mode;
                if (!kv_str(gg, NK("swiglu_clamp_mode").c_str(), &mode)) {
                    *err = path + ": " + NK("swiglu_clamp") + " present without " + NK("swiglu_clamp_mode") + " "
                                  "(the clamp keys are paired — present-or-absent together, ff-split v0v9 §3.2.2)";
                    break;
                }
                if (mode == "raw_gate_upper")            { extra->clamp_raw_gate = true; }
                else if (mode == "activated_gate_upper") { extra->clamp_raw_gate = false; }
                else { *err = path + ": unknown " + NK("swiglu_clamp_mode") + " '" + mode
                            + "' (one of raw_gate_upper|activated_gate_upper)"; break; }
            } else if (have_mode) {
                // G6: swiglu_clamp_mode present without swiglu_clamp — the unpaired key that used to load
                // silently as unclamped. Paired-presence is required (v0v9 §3.2.2) -> fail loud.
                *err = path + ": " + NK("swiglu_clamp_mode") + " present without " + NK("swiglu_clamp") + " "
                              "(the clamp keys are paired — present-or-absent together, ff-split v0v9 §3.2.2)";
                break;
            }
        }
        const size_t data_off = gguf_get_data_offset(gg);
        // Fused-layout bias is FORBIDDEN (v9 §3.2). Per-component expert BIAS (ffn_{gate,up,down}_bias,
        // 2-20a) and per-expert SCALE (ffn_{gate,up,down}_scale, todo-2-20g) sidecars ARE admitted —
        // read in the inventory loop below; scale-on-fused is caught there as an unexpected tensor.
        if (gguf_find_tensor(gg, "ffn_gate_up_bias") >= 0) {
            *err = path + ": carries ffn_gate_up_bias — fused-layout bias is forbidden (v9 §3.2)";
            break;
        }
        // Component name table — index 0=gate,1=up,2=down. UNGATED (2-20b) uses {up,down} (s in [1,2]);
        // gated_separate uses all three; gated_fused (todo-2-20g) uses {ffn_gate_up, ffn_down}. Bias
        // sidecars are gated_separate-only; SCALE sidecars are gated_separate/ungated (todo-2-20g).
        const char * wnames[3] = { "ffn_gate", "ffn_up", "ffn_down" };
        const char * bnames[3] = { "ffn_gate_bias", "ffn_up_bias", "ffn_down_bias" };
        const char * snames[3] = { "ffn_gate_scale", "ffn_up_scale", "ffn_down_scale" };
        const int s_begin = ungated ? 1 : 0;   // ungated has no gate plane
        // Read one tensor's on-disk spec from the meta ctx into `out`. Returns false + *err if absent.
        auto read_spec = [&](const char * tn, TensorSpec * out) -> bool {
            int64_t idx = gguf_find_tensor(gg, tn);
            ggml_tensor * t = idx < 0 ? nullptr : ggml_get_tensor(meta, tn);
            if (idx < 0 || !t) { *err = path + ": missing tensor " + tn; return false; }
            out->type = t->type; out->ne0 = t->ne[0]; out->ne1 = t->ne[1];
            out->abs_off = data_off + gguf_get_tensor_offset(gg, idx); out->nbytes = ggml_nbytes(t);
            return true;
        };
        // F2(c) exact-inventory: the tensor set is EXACTLY the layout's weight components + the admitted
        // bias/scale sidecars. Any OTHER tensor is fatal (e.g. a gate smuggled onto an ungated shard, a
        // scale sidecar on a fused shard). Bias + scale presence must each be UNIFORM (all present
        // components or none). A fused shard's weight set is {ffn_gate_up, ffn_down} only.
        int n_bias_found = 0, n_scale_found = 0;
        const int sc_begin = ungated ? 1 : 0;   // scale: gate scale only when gated
        bool extra_found = false;
        for (int64_t ti = 0; ti < gguf_get_n_tensors(gg); ++ti) {
            const char * tn = gguf_get_tensor_name(gg, ti);
            bool known = false;
            if (fused) {
                if (std::strcmp(tn, "ffn_gate_up") == 0 || std::strcmp(tn, "ffn_down") == 0) { known = true; }
            } else {
                for (int s = s_begin; s < 3; ++s) { if (std::strcmp(tn, wnames[s]) == 0) { known = true; } }
                if (!ungated) {
                    for (int s = 0; s < 3; ++s) { if (std::strcmp(tn, bnames[s]) == 0) { known = true; ++n_bias_found; } }
                }
                for (int s = sc_begin; s < 3; ++s) { if (std::strcmp(tn, snames[s]) == 0) { known = true; ++n_scale_found; } }
            }
            if (!known) {
                *err = std::string(path) + ": unexpected tensor '" + tn + "' for a " + eff_layout
                       + " shard (weight set is "
                       + (fused ? "ffn_gate_up/ffn_down"
                          : ungated ? "ffn_up/ffn_down [+ _scale]" : "ffn_gate/ffn_up/ffn_down [+ _bias/_scale]")
                       + "); the ffn_layout key must match the exact routed-weight set (ff-split v0v9)";
                extra_found = true;
                break;
            }
        }
        if (extra_found) { break; }
        const int scale_expect = ungated ? 2 : 3;
        if (n_bias_found != 0 && n_bias_found != 3) {
            *err = path + ": non-uniform bias sidecars (" + std::to_string(n_bias_found)
                 + " of 3 components) — bias presence must be uniform across a layer (v9 §3.2)";
            break;
        }
        if (n_scale_found != 0 && n_scale_found != scale_expect) {
            *err = path + ": non-uniform scale sidecars (" + std::to_string(n_scale_found) + " of "
                 + std::to_string(scale_expect) + " components) — scale presence must be uniform (v9 §3.2)";
            break;
        }
        *has_bias = (n_bias_found == 3);
        extra->has_scale = (n_scale_found == scale_expect);
        // swiglu_oai REQUIRES the (u+1) bias branch to match what the head executed — a
        // swiglu_oai shard with no expert bias would compute a different (unbiased) model than
        // gpt-oss. Refuse loudly (openai-moe.cpp is per-component-biased; expert_backend §2).
        if (*act == Activation::SwigluOai && !*has_bias) {
            *err = path + ": activation_fn=swiglu_oai but no expert bias sidecars present "
                   "(gpt-oss is per-component-biased; refusing to compute an unbiased swiglu_oai)";
            break;
        }
        bool tok = true;
        if (fused) {
            // gated_fused: one ffn_gate_up [n_embd, 2*n_ff] + ffn_down [n_ff, n_embd]. Read gate_up into
            // extra->gate_up and down into spec[2]; gate/up separate slots stay unused (load skips them).
            tok = read_spec("ffn_gate_up", &extra->gate_up) && read_spec("ffn_down", &spec[2]);
        } else {
            for (int s = s_begin; s < 3; ++s) {
                if (!read_spec(wnames[s], &spec[s])) { tok = false; break; }
                if (*has_bias && !read_spec(bnames[s], &bias_spec[s])) { tok = false; break; }
                if (extra->has_scale && s >= sc_begin && !read_spec(snames[s], &extra->scale[s])) { tok = false; break; }
            }
        }
        ok = tok;
    } while (false);
    gguf_free(gg);
    if (meta) { ggml_free(meta); }
    return ok;
}

// ---- todo-2-3a (D-201 (kggml host-residency ABI)): residency primitives (host-memory only) ----
// Sample /proc/self/status VmLck (kB); -1 if unreadable. Kernel-attested locked bytes — the
// witness that mlock actually engaged (config alone is never the evidence, lesson-5).
long read_vmlck_kb() {
    FILE * f = std::fopen("/proc/self/status", "rb");
    if (!f) { return -1; }
    long kb = -1; char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmLck:", 6) == 0) { kb = std::strtol(line + 6, nullptr, 10); break; }
    }
    std::fclose(f);
    return kb;
}

} // namespace

// ---- todo-2-28 gap-fix-4 (CLASS FIX 2): the single-shard spec probe — the loader's OWN
// read_shard_specs routine run on one shard (validator-by-reuse; see kggml.h). Any acceptance
// change to the loader flows here automatically; there is no second enumeration to drift.
bool probe_shard_spec(const std::string & path, ShardSpecSummary * out, std::string * err) {
    TensorSpec spec[3], bias_spec[3];
    bool has_bias = false;
    ShardExtra extra;
    uint32_t hidden = 0, inter = 0;
    // Sentinels: read_shard_specs reads layer/expert OPTIONALLY (leaves them untouched when the
    // key is absent) — 0xFFFFFFFF is unreachable as a real id, so a change means "present".
    uint32_t layer = 0xFFFFFFFFu, expert = 0xFFFFFFFFu;
    Activation act = Activation::Silu;
    std::string arch;
    if (!read_shard_specs(path, spec, bias_spec, &has_bias, &extra,
                          &hidden, &inter, &layer, &expert, &act, &arch, err)) {
        return false;   // the loader's OWN rejection, verbatim error text
    }
    *out = ShardSpecSummary{};
    out->hidden = hidden; out->inter = inter;
    out->act = act; out->arch = arch;
    out->has_bias = has_bias;
    out->has_scale = extra.has_scale;
    out->is_fused = extra.is_fused;
    out->is_ungated = activation_is_ungated(act);
    out->clamp_limit = extra.clamp_limit;
    if (!out->is_fused) {
        // gated_separate/ungated: spec[0..2] = gate/up/down (gate unset for ungated).
        out->gtype = (int) spec[0].type; out->gne0 = spec[0].ne0; out->gne1 = spec[0].ne1;
        out->utype = (int) spec[1].type; out->une0 = spec[1].ne0; out->une1 = spec[1].ne1;
        out->dtype = (int) spec[2].type; out->dne0 = spec[2].ne0; out->dne1 = spec[2].ne1;
    }
    out->has_layer_idx = (layer != 0xFFFFFFFFu);
    out->has_expert_id = (expert != 0xFFFFFFFFu);
    if (out->has_layer_idx) out->layer_idx = layer;
    if (out->has_expert_id) out->expert_id = expert;
    return true;
}

// todo-2-3a gap-fix-1 (A-F1): explicit fault-in for prefault mode. `base` is 64-byte-aligned (ggml
// TENSOR_ALIGNMENT), NOT page-aligned — the OLD loop `for (o=0; o<size; o+=pg)` strided from base by
// page size and returned `size` unconditionally, so on a non-page-aligned multi-page buffer it
// touched N-1 of the N covered pages yet reported full coverage (false evidence). Fix: touch the
// first byte (base's page), every interior page boundary, and the LAST byte (the final partial
// page). Returns `size` — now honest, because every covered page is actually faulted in.
size_t prefault_range(void * base, size_t size) {
    if (!base || size == 0) { return 0; }
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    const volatile uint8_t * p = (const volatile uint8_t *) base;
    const uintptr_t start = (uintptr_t) base;
    volatile uint8_t sink = 0;
    sink = (uint8_t) (sink ^ p[0]);                 // the page containing base (base is 64B-aligned)
    // Every page boundary strictly inside (base, base+size): first multiple of pg above `start`.
    for (uintptr_t o = (start / pg + 1) * pg; o < start + size; o += pg) {
        sink = (uint8_t) (sink ^ p[o - start]);
    }
    sink = (uint8_t) (sink ^ p[size - 1]);          // the last byte's page (final partial page)
    (void) sink;
    return size;                                    // every covered page touched -> honest full range
}

bool apply_residency_ranges(Residency mode,
                            const std::vector<std::pair<void *, size_t>> & ranges,
                            ResidencyReport * report,
                            std::vector<std::pair<void *, size_t>> * locked_ranges) {
    if (!report || !locked_ranges) { return false; }
    bool required_failed = false;
    report->requested = mode;
    for (const auto & range : ranges) {
        void * base = range.first;
        size_t sz = range.second;
        if (!base || sz == 0) { continue; }
        report->n_buffers++;
        report->eligible_bytes += sz;
        if (mode == Residency::Legacy) { continue; }
        if (mode == Residency::Prefault) {
            report->prefaulted_bytes += prefault_range(base, sz);
            continue;
        }
        // Required mode stops lock ATTEMPTS after the first failure but never stops ACCOUNTING.
        // Best-effort keeps attempting every range and records the last failure errno.
        if (!required_failed && mlock(base, sz) == 0) {
            report->locked_bytes += sz;
            locked_ranges->push_back({ base, sz });
        } else if (!required_failed) {
            report->err_errno = errno;
            if (mode == Residency::MlockRequired) { required_failed = true; }
        }
    }
    report->partial = (mode == Residency::MlockBestEffort) &&
                      (report->locked_bytes < report->eligible_bytes);
    report->vmlck_kb = read_vmlck_kb();
    report->effective = required_failed ? Residency::Legacy : mode;
    return !required_failed;
}

// ---- todo-2-3a (D-201 (kggml host-residency ABI)): process-global residency policy (Meyers singletons; thread-safe init) ----
namespace {
std::mutex &      res_policy_mutex()   { static std::mutex m; return m; }
ResidencyPolicy & res_policy_storage() { static ResidencyPolicy p; return p; }
} // namespace

void set_global_residency_policy(Residency mode, bool drop_after_load) {
    std::lock_guard<std::mutex> lk(res_policy_mutex());
    res_policy_storage().mode = mode;
    res_policy_storage().drop_after_load = drop_after_load;
}
ResidencyPolicy get_global_residency_policy() {
    std::lock_guard<std::mutex> lk(res_policy_mutex());
    return res_policy_storage();
}

std::string residency_report_json(const ResidencyReport & r) {
    std::ostringstream o;
    o << "{\"requested\":\"" << residency_name(r.requested) << "\""
      << ",\"effective\":\"" << residency_name(r.effective) << "\""
      << ",\"n_buffers\":" << r.n_buffers
      << ",\"eligible_bytes\":" << r.eligible_bytes
      << ",\"prefaulted_bytes\":" << r.prefaulted_bytes
      << ",\"locked_bytes\":" << r.locked_bytes
      << ",\"vmlck_kb\":" << r.vmlck_kb
      << ",\"errno\":" << r.err_errno
      << ",\"partial\":" << (r.partial ? "true" : "false")
      << ",\"drop_after_load_requested\":" << (r.drop_after_load_requested ? "true" : "false")
      << ",\"drop_after_load_effective\":" << (r.drop_after_load_effective ? "true" : "false")
      << ",\"drop_bytes\":" << r.drop_bytes
      << ",\"elapsed_us\":" << r.elapsed_us << "}";
    return o.str();
}

const ResidencyReport & ExpertSet::residency_report() const {
    static const ResidencyReport empty;
    return st_ ? st_->residency : empty;
}

size_t ExpertSet::nbytes_resident_alloc() const {
    if (!st_) { return 0; }
    size_t total = 0;
    if (st_->wbuf_plain)  { total += ggml_backend_buffer_get_size(st_->wbuf_plain); }
    if (st_->wbuf_repack) { total += ggml_backend_buffer_get_size(st_->wbuf_repack); }
    return total;
}

ExpertSet::State::~State() {
    // todo-2-3a: explicit unlock at teardown — munlock BEFORE freeing the buffers the ranges alias.
    for (const auto & lr : locked_ranges) {
        if (lr.first && lr.second) { munlock(lr.first, lr.second); }
    }
    if (wbuf_plain)  { ggml_backend_buffer_free(wbuf_plain); }
    if (wbuf_repack) { ggml_backend_buffer_free(wbuf_repack); }
    if (wctx_plain)  { ggml_free(wctx_plain); }
    if (wctx_repack) { ggml_free(wctx_repack); }
}

Compute::Compute(int num_threads) : Compute(nullptr, num_threads) {}

// todo-2-6 (D-b1): device==nullptr/"CPU" reproduces the legacy CPU ctor exactly (same calls,
// same order). Otherwise the backend + gallocr buffer type come from ggml's own registry —
// one code path for CUDA/Vulkan/..., never per-device #ifdef siblings.
Compute::Compute(const char * device, int num_threads) {
    if (!device || std::strcmp(device, "CPU") == 0) {
        backend = ggml_backend_cpu_init();
        if (backend) {
            ggml_backend_cpu_set_n_threads(backend, num_threads > 0 ? num_threads : 1);
            galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        }
        return;
    }
    std::string err;
    ggml_backend_dev_t dev = nullptr;
    if (!resolve_device(device, &dev, &err) || !dev) {
        std::fprintf(stderr, "ff-kggml: Compute: %s\n",
                     err.empty() ? "device resolution failed" : err.c_str());
        return;   // ok() == false — the caller renders the structural error
    }
    if (num_threads > 0) {
        std::fprintf(stderr, "ff-kggml: NOTE num_threads=%d is a CPU-only knob; IGNORED on "
                             "device '%s' (D-b1, declared)\n", num_threads, device);
    }
    backend = ggml_backend_dev_init(dev, nullptr);
    if (backend) {
        galloc = ggml_gallocr_new(ggml_backend_dev_buffer_type(dev));
    }
}
Compute::~Compute() {
    if (galloc)  { ggml_gallocr_free(galloc); }
    if (backend) { ggml_backend_free(backend); }
}

bool ExpertSet::load(const std::string & root, const std::string & quant_tag,
                     const std::vector<std::pair<int, int>> & pairs,
                     BufferMode mode, std::string * err) {
    // Legacy 5-arg entry: EXACTLY the device==nullptr path of the 6-arg overload (D-b1;
    // the CPU path's bytes are pinned by G-BYTE V-b1.3 + the ci.sh stage-5c sentinel).
    return load(root, quant_tag, pairs, mode, nullptr, err);
}

bool ExpertSet::load(const std::string & root, const std::string & quant_tag,
                     const std::vector<std::pair<int, int>> & pairs,
                     BufferMode mode, const char * device, std::string * err) {
    if (pairs.empty()) { *err = "kggml load: empty (layer,expert) set"; return false; }

    // todo-2-6 (D-b1): resolve the device up front — unknown name is structural (no fallback).
    ggml_backend_dev_t dev = nullptr;
    if (!resolve_device(device, &dev, err)) { return false; }
    const bool on_device = (dev != nullptr);

    // D-b4: repack is a ggml-CPU concept (ggml_backend_cpu_repack_buffer_type is a
    // libggml-cpu symbol; the probe is CPU-ISA-scoped). On a device lane tensors go PLAIN
    // into the device buffer type and the device backend's own kernel selection handles
    // quantized data — declared (repack_available()==false + this note), never silent.
    if (on_device && mode == BufferMode::Repack) {
        std::fprintf(stderr, "ff-kggml: NOTE repack requested but N/A-by-construction on "
                             "device '%s' — weights go PLAIN into the device buffer "
                             "(D-b4, declared)\n", ggml_backend_dev_name(dev));
        mode = BufferMode::Plain;
    }

    auto st = std::make_shared<State>();
    st->mode = mode;
    st->device_name = on_device ? ggml_backend_dev_name(dev) : "CPU";

    // todo-2-3a (D-201 (kggml host-residency ABI)): capture the process residency policy ONCE for this load. drop-after-load is
    // effective only when the policy asks AND this set allows it (the HotExpertCache overrides it
    // off — its mover re-reads raw shards). mlock/prefault are applied after Pass 3 (host buffers).
    const ResidencyPolicy res_pol   = get_global_residency_policy();
    const bool            drop_eff  = res_pol.drop_after_load && drop_allowed_;
    size_t                drop_bytes_total = 0;

    // todo-2-3a gap-fix-1 (A-F2 i): a residency witness must be emitted on EVERY load outcome,
    // including a structural failure that returns BEFORE the residency-apply block below (missing
    // shard, alloc failure, op-probe reject, …). Config-without-evidence is the hole lesson-5 exists
    // for. This guard emits a MINIMAL witness (requested mode + a structural-failure marker; nothing
    // was applied) unless the residency block is reached — that block then emits the authoritative
    // witness on the success AND the mlock-required-fail paths (so no double emission).
    bool residency_block_reached = false;
    struct WitnessGuard {
        const ResidencyPolicy & pol; const bool & reached;
        ~WitnessGuard() {
            if (reached) { return; }
            ResidencyReport rr;
            rr.requested = pol.mode;
            rr.effective = Residency::Legacy;   // nothing applied — failed before residency-apply
            rr.drop_after_load_requested = pol.drop_after_load;
            std::fprintf(stderr, "ff-kggml: residency %s (structural load failure before residency apply)\n",
                         residency_report_json(rr).c_str());
        }
    } witness_guard{res_pol, residency_block_reached};
    (void) witness_guard;

    // Group present experts by layer (ascending experts within a layer).
    std::map<int, std::vector<int>> by_layer;
    int max_expert_id = -1;
    for (const auto & p : pairs) { by_layer[p.first].push_back(p.second); max_expert_id = std::max(max_expert_id, p.second); }
    for (auto & kv : by_layer) { std::sort(kv.second.begin(), kv.second.end()); }
    st->n_experts_total = max_expert_id + 1;

    // Repack buffer type (non-allowlisted down quants Q6_K/Q5_K always plain; Q4_K repack if requested + available).
    // Device lanes (D-b1): the weight buffer type comes from the registry; mode is already
    // forced Plain above so the repack block below never engages on a device.
    ggml_backend_buffer_type_t plain_buft = on_device ? ggml_backend_dev_buffer_type(dev)
                                                      : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t repack_buft = nullptr;
    if (mode == BufferMode::Repack) {
        repack_buft = ggml_backend_cpu_repack_buffer_type();
        st->repack_available = (repack_buft != nullptr);
        if (!st->repack_available) {
            std::fprintf(stderr, "ff-kggml: WARN repack buffer type unavailable on this CPU/build; "
                                 "DECLARE repack_available=false, falling back to plain.\n");
        }
    }

    // todo-2-20g gap-fix-1 (G4): budget the ACTUAL worst-case per-layer tensor inventory. A spec-legal
    // gated_separate layer can carry 3 weights + 3 bias + 3 per-expert scale sidecars = 9 tensors
    // (ff-split v0v9 §3.2.2 — bias and scale are NOT mutually exclusive). The prior 6/layer budget
    // (3 weights + 3 bias) under-sized a COMPOSED scale+bias set: 3 such layers need 27 tensor
    // overheads, the old budget gave 6*3+8 = 26 -> ggml_init OOM (GGML_ASSERT(obj_new)) at tensor
    // creation. Both weight ctxs (plain/repack) get the full budget because the plain-vs-repack split of
    // any given tensor is decided per-tensor at creation (bias+scale always land plain). 9/layer is the
    // safe static ceiling (fused = 2/layer and ungated = 4/layer are both under it).
    const size_t n_tensors = by_layer.size() * 9;   // worst case: 3 weights + 3 bias + 3 scale sidecars
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * (n_tensors + 8);
    st->wctx_plain  = ggml_init(wp);
    st->wctx_repack = ggml_init(wp);
    if (!st->wctx_plain || !st->wctx_repack) { *err = "kggml: ggml_init failed"; return false; }

    // Fill jobs: (dst tensor, ordered list of (shard abs_off, nbytes) per slot).
    struct Fill { ggml_tensor * dst; std::vector<std::pair<std::string, TensorSpec>> parts; };
    std::vector<Fill> fills;
    bool first_shard = true;   // todo-2-4: the first shard read sets the set's activation
    // D-b2 (device lanes): distinct (gate,up,down) type triples to op-probe after pass 1.
    struct ProbeTriple { ggml_type g, u, d; int64_t ne_embd, ne_ff; int n_present; };
    std::vector<ProbeTriple> probe_triples;

    // --- Pass 1: read specs, validate, create 3-D tensors. ---
    for (auto & kv : by_layer) {
        const int L = kv.first;
        const std::vector<int> & experts = kv.second;
        const int n_present = (int) experts.size();
        LayerTensors lt;
        lt.n_present = n_present;
        lt.slot_of_expert.assign(st->n_experts_total, -1);

        // Reference specs from the first present expert; every other shard must match type/ne.
        TensorSpec ref[3]; uint32_t rh=0, ri=0, rl=0, re=0;
        TensorSpec bref[3];                                    // 2-20a: bias reference specs
        TensorSpec sref[3];                                    // todo-2-20g: scale reference specs
        TensorSpec ref_gu;                                     // todo-2-20g: fused gate_up reference spec
        std::vector<std::pair<std::string, TensorSpec>> parts[3];
        std::vector<std::pair<std::string, TensorSpec>> parts_bias[3];
        std::vector<std::pair<std::string, TensorSpec>> parts_scale[3];
        std::vector<std::pair<std::string, TensorSpec>> parts_gu;
        // todo-2-20g gap-fix-1 (G5): the layout(fused)/scale/clamp/bias axes are uniform PER LAYER
        // (ff-split v0v9 §3.2.2 — "uniform across all experts of a LAYER", NOT across the whole split).
        // The first shard of THIS layer sets the layer's tuple; every other shard of the layer must
        // match it. Distinct layers may legally differ (a spec-valid mixed model: a scale-bearing layer
        // beside a plain one; per-layer clamp limits) — each layer then dispatches by its OWN tuple
        // (mirror_covers keys on the per-layer LayerTensors). Activation + source arch stay MODEL-wide.
        bool  layer_first = true;
        bool  layer_bias = false, layer_fused = false, layer_scale = false, layer_clamp_raw = false;
        float layer_clamp = 0.0f;
        for (int si = 0; si < n_present; ++si) {
            const int E = experts[si];
            char fn[512];
            std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                          root.c_str(), L, E, quant_tag.c_str());
            TensorSpec spec[3]; TensorSpec bspec[3]; bool shard_bias = false; ShardExtra sx;
            uint32_t h=0,in=0,l=0,ex=0; Activation a=Activation::Silu; std::string shard_arch;
            if (!read_shard_specs(fn, spec, bspec, &shard_bias, &sx, &h, &in, &l, &ex, &a, &shard_arch, err)) { return false; }
            // Activation + source arch are MODEL-wide (from model.metadata / general.architecture): the
            // FIRST shard across the whole set sets them; every shard must agree — a mixed activation
            // (the head executed ONE op path per model, todo-2-4) or a mixed source arch (a split is cut
            // from ONE source model, todo-2-20f gap-fix-2 R1) is a structural error.
            if (first_shard) {
                st->act = a; st->source_arch = shard_arch; st->metadata_ns = sx.metadata_ns;
                first_shard = false;
            } else if (a != st->act) {
                *err = std::string(fn) + ": activation_fn '" + activation_name(a)
                     + "' disagrees with the set's '" + activation_name(st->act) + "'";
                return false;
            } else if (shard_arch != st->source_arch) {
                *err = std::string(fn) + ": general.architecture '" + shard_arch
                     + "' disagrees with the set's '" + st->source_arch + "'";
                return false;
            } else if (sx.metadata_ns != st->metadata_ns) {
                // One-namespace-per-artifact-SET (SI-056/D-337 (metadata namespace dual-read window)): each shard is single-namespace
                // (read_shard_specs rejects a mixed file); the set must ALSO be uniform across
                // shards — a legacy-expert + new-expert bank is a smuggled mixed set. Fail loud.
                *err = std::string(fn) + ": metadata namespace '" + sx.metadata_ns
                     + "' disagrees with the set's '" + st->metadata_ns
                     + "' (a shard bank must be single-namespace, SI-056/D-337 (metadata namespace dual-read window))";
                return false;
            }
            // todo-2-20g gap-fix-1 (G5): bias / layout(fused) / scale / clamp are uniform PER LAYER, not
            // per SET. The first shard of THIS layer sets the layer tuple; every other shard of the layer
            // must match it (intra-layer inconsistency stays fail-loud). Distinct layers may differ.
            if (layer_first) {
                layer_bias = shard_bias; layer_fused = sx.is_fused; layer_scale = sx.has_scale;
                layer_clamp = sx.clamp_limit; layer_clamp_raw = sx.clamp_raw_gate;
                layer_first = false;
            } else if (shard_bias != layer_bias) {
                *err = std::string(fn) + ": bias presence (" + (shard_bias ? "biased" : "unbiased")
                     + ") disagrees with layer " + std::to_string(L) + "'s ("
                     + (layer_bias ? "biased" : "unbiased") + ") — bias is uniform per LAYER (v9 §3.2.2)";
                return false;
            } else if (sx.is_fused != layer_fused || sx.has_scale != layer_scale ||
                       sx.clamp_limit != layer_clamp || sx.clamp_raw_gate != layer_clamp_raw) {
                *err = std::string(fn) + ": layout/scale/clamp axis disagrees within layer "
                     + std::to_string(L) + " (fused/scale/clamp must be uniform per LAYER, ff-split v0v9 §3.2.2)";
                return false;
            }
            if (si == 0 && kv.first == by_layer.begin()->first) { st->hidden = (int) h; st->inter = (int) in; }
            if ((int) h != st->hidden || (int) in != st->inter) {
                *err = std::string(fn) + ": (hidden,inter)=(" + std::to_string(h) + "," + std::to_string(in)
                     + ") disagrees with set (" + std::to_string(st->hidden) + "," + std::to_string(st->inter) + ")";
                return false;
            }
            // 2-20b: the UNGATED layout (relu²) has no gate plane — iterate components from s=1 (up).
            // todo-2-20g: gated_fused replaces {gate,up} weights with ONE gate_up; down is spec[2].
            const bool ungated = activation_is_ungated(a);
            const int sb = ungated ? 1 : 0;
            const int sc = ungated ? 1 : 0;   // scale components begin (gate scale gated-only)
            if (layer_fused) {
                if (si == 0) { ref_gu = sx.gate_up; ref[2] = spec[2]; }
                if (sx.gate_up.type != ref_gu.type || sx.gate_up.ne0 != ref_gu.ne0 || sx.gate_up.ne1 != ref_gu.ne1 ||
                    spec[2].type != ref[2].type || spec[2].ne0 != ref[2].ne0 || spec[2].ne1 != ref[2].ne1) {
                    *err = std::string(fn) + ": fused gate_up/down type/shape disagrees within layer";
                    return false;
                }
                parts_gu.push_back({ std::string(fn), sx.gate_up });
                parts[2].push_back({ std::string(fn), spec[2] });
            } else {
                if (si == 0) {
                    for (int s = sb; s < 3; ++s) { ref[s] = spec[s]; if (layer_bias) bref[s] = bspec[s]; }
                    if (layer_scale) { for (int s = sc; s < 3; ++s) { sref[s] = sx.scale[s]; } }
                }
                for (int s = sb; s < 3; ++s) {
                    if (spec[s].type != ref[s].type || spec[s].ne0 != ref[s].ne0 || spec[s].ne1 != ref[s].ne1) {
                        *err = std::string(fn) + ": tensor " + std::to_string(s) + " type/shape disagrees within layer";
                        return false;
                    }
                    parts[s].push_back({ std::string(fn), spec[s] });
                    if (layer_bias) {
                        if (bspec[s].type != bref[s].type || bspec[s].ne0 != bref[s].ne0) {
                            *err = std::string(fn) + ": bias tensor " + std::to_string(s) + " type/shape disagrees within layer";
                            return false;
                        }
                        parts_bias[s].push_back({ std::string(fn), bspec[s] });
                    }
                }
                if (layer_scale) {
                    for (int s = sc; s < 3; ++s) {
                        if (sx.scale[s].type != sref[s].type || sx.scale[s].ne0 != sref[s].ne0) {
                            *err = std::string(fn) + ": scale tensor " + std::to_string(s) + " type/shape disagrees within layer";
                            return false;
                        }
                        parts_scale[s].push_back({ std::string(fn), sx.scale[s] });
                    }
                }
            }
            lt.slot_of_expert[E] = si;
            (void) rh; (void) ri; (void) rl; (void) re;
        }
        // Assign the PER-LAYER tuple onto this layer's LayerTensors (G5). The set-wide aggregates
        // (st->has_bias etc.) are the OR/first-layer summaries kept for the accessors + the HotExpertCache
        // guard; the per-layer values drive compute-time dispatch (mirror_covers keys on lt).
        lt.has_bias = layer_bias;
        lt.has_scale = layer_scale;
        lt.clamp_limit = layer_clamp;
        lt.clamp_raw_gate = layer_clamp_raw;
        st->has_bias      = st->has_bias      || layer_bias;    // "any layer carries bias" (accessor/cache)
        st->set_fused     = st->set_fused     || layer_fused;
        st->set_scale     = st->set_scale     || layer_scale;
        if (layer_clamp > st->set_clamp) { st->set_clamp = layer_clamp; st->set_clamp_raw = layer_clamp_raw; }
        // 2-20b: ungated (relu²) sets skip the gate plane; lt.gate stays nullptr.
        const bool ungated = activation_is_ungated(st->act);
        const int  s_begin = ungated ? 1 : 0;
        const char * tname[3]  = { "gate", "up", "down" };

        if (layer_fused) {
            // todo-2-20g gated_fused: ONE gate_up [n_embd, 2*n_ff, n_present] + down; gate stays NULL.
            const bool gu_repack = (mode == BufferMode::Repack) && st->repack_available &&
                                   repack_supported(repack_buft, ref_gu.type, ref_gu.ne1);
            ggml_tensor * gu = ggml_new_tensor_3d(gu_repack ? st->wctx_repack : st->wctx_plain,
                                                  ref_gu.type, ref_gu.ne0, ref_gu.ne1, n_present);
            char gnm[64]; std::snprintf(gnm, sizeof(gnm), "L%d.gate_up", L); ggml_set_name(gu, gnm);
            lt.gate_up = gu; fills.push_back({ gu, parts_gu }); st->nbytes_resident += ggml_nbytes(gu);
            const bool d_repack = (mode == BufferMode::Repack) && st->repack_available &&
                                  repack_supported(repack_buft, ref[2].type, ref[2].ne1);
            ggml_tensor * dw = ggml_new_tensor_3d(d_repack ? st->wctx_repack : st->wctx_plain,
                                                  ref[2].type, ref[2].ne0, ref[2].ne1, n_present);
            char dnm[64]; std::snprintf(dnm, sizeof(dnm), "L%d.down", L); ggml_set_name(dw, dnm);
            lt.down = dw; fills.push_back({ dw, parts[2] }); st->nbytes_resident += ggml_nbytes(dw);
        } else {
            // Create the routed weight tensors: up [ne0,ne1,n_present], down [...]; gate too when gated.
            ggml_tensor ** slot[3] = { &lt.gate, &lt.up, &lt.down };
            for (int s = s_begin; s < 3; ++s) {
                const bool use_repack = (mode == BufferMode::Repack) && st->repack_available &&
                                        repack_supported(repack_buft, ref[s].type, ref[s].ne1);
                ggml_context * tctx = use_repack ? st->wctx_repack : st->wctx_plain;
                ggml_tensor * w = ggml_new_tensor_3d(tctx, ref[s].type, ref[s].ne0, ref[s].ne1, n_present);
                char nm[64]; std::snprintf(nm, sizeof(nm), "L%d.%s", L, tname[s]);
                ggml_set_name(w, nm);
                *slot[s] = w;
                fills.push_back({ w, parts[s] });
                st->nbytes_resident += ggml_nbytes(w);
            }
            // 2-20a: per-component bias sidecars — F32 [width, n_present], PLAIN (never repacked),
            // ascending resident-slot order (same as weights) so ggml_add_id's slot ids line up.
            if (layer_bias) {
                ggml_tensor ** bslot[3] = { &lt.gate_b, &lt.up_b, &lt.down_b };
                for (int s = 0; s < 3; ++s) {
                    ggml_tensor * b = ggml_new_tensor_2d(st->wctx_plain, bref[s].type, bref[s].ne0, n_present);
                    char nm[64]; std::snprintf(nm, sizeof(nm), "L%d.%s_b", L, tname[s]);
                    ggml_set_name(b, nm);
                    *bslot[s] = b;
                    fills.push_back({ b, parts_bias[s] });
                    st->nbytes_resident += ggml_nbytes(b);
                }
            }
            // todo-2-20g: per-expert SCALE sidecars — per-component [n_present] F32, PLAIN, ascending
            // resident-slot order (the ff_build_moe_ffn mm_id w_s branch get_rows by the slot ids).
            if (layer_scale) {
                ggml_tensor ** sslot[3] = { &lt.gate_s, &lt.up_s, &lt.down_s };
                for (int s = s_begin; s < 3; ++s) {
                    ggml_tensor * sc_t = ggml_new_tensor_1d(st->wctx_plain, sref[s].type, n_present);
                    char nm[64]; std::snprintf(nm, sizeof(nm), "L%d.%s_s", L, tname[s]);
                    ggml_set_name(sc_t, nm);
                    *sslot[s] = sc_t;
                    fills.push_back({ sc_t, parts_scale[s] });
                    st->nbytes_resident += ggml_nbytes(sc_t);
                }
            }
        }
        if (on_device) {
            if (ungated) {
                // Device + ungated (relu²) op-probe is not wired in v0 (CPU-only guardrail for
                // this row). Fail STRUCTURALLY rather than probe a gate op that does not exist.
                *err = "kggml: ungated (relu²) layout on a non-CPU device is not wired in v0 "
                       "(pick a CPU lane); device '" + st->device_name + "'";
                return false;
            }
            // todo-2-20g: the mirror-uncovered axes (fused/scale/clamp) route to the CPU-only reuse
            // builder; the device op-probe validates the MIRROR graph, which will not run for them.
            // Reject them on a device lane structurally (pick a CPU lane) rather than probe the wrong graph.
            if (layer_fused || layer_scale || layer_clamp > 0.0f) {
                *err = "kggml: gated_fused / per-expert-scale / swiglu-clamp shapes route to the CPU-only "
                       "reuse builder and are not wired on a non-CPU device in v0 (pick a CPU lane); device '"
                     + st->device_name + "'";
                return false;
            }
            bool seen = false;
            for (const auto & pt : probe_triples) {
                if (pt.g == ref[0].type && pt.u == ref[1].type && pt.d == ref[2].type) { seen = true; break; }
            }
            if (!seen) {
                probe_triples.push_back({ ref[0].type, ref[1].type, ref[2].type,
                                          ref[0].ne0, ref[0].ne1, n_present });
            }
        }
        st->layers[L] = std::move(lt);
    }

    // --- D-b2: op-support probe on the device, BEFORE any allocation. Structural fail-fast
    // naming the first unsupported op; never a silent CPU fallback (a lane that can't run
    // its graph on its device is a config error — the operator picks a CPU lane instead).
    if (on_device) {
        for (const auto & pt : probe_triples) {
            if (!probe_device_ops(dev, pt.g, pt.u, pt.d, pt.ne_embd, pt.ne_ff, pt.n_present,
                                  st->act, st->has_bias, err)) {
                return false;
            }
        }
    }

    // --- Pass 2: allocate the weight buffers. ---
    st->wbuf_plain = ggml_backend_alloc_ctx_tensors_from_buft(st->wctx_plain, plain_buft);
    if (!st->wbuf_plain) {
        *err = on_device
             ? ("kggml: weight buffer alloc failed on device '" + st->device_name
                + "' for " + std::to_string(st->nbytes_resident)
                + " bytes (VRAM OOM? — structural, whole-set-or-fail per lane, D-b3)")
             : "kggml: plain weight buffer alloc failed";
        return false;
    }
    // repack ctx may be empty (plain mode / no repack) — alloc only if it holds tensors.
    if (repack_buft && st->repack_available && ggml_get_first_tensor(st->wctx_repack) != nullptr) {
        st->wbuf_repack = ggml_backend_alloc_ctx_tensors_from_buft(st->wctx_repack, repack_buft);
        if (!st->wbuf_repack) { *err = "kggml: repack weight buffer alloc failed"; return false; }
    }

    // --- Pass 3: assemble each tensor's full host slab (ascending experts) + one tensor_set. ---
    for (const Fill & fj : fills) {
        const size_t total = ggml_nbytes(fj.dst);
        std::vector<uint8_t> slab(total);
        size_t off = 0;
        for (const auto & part : fj.parts) {
            // todo-2-28 gap-fix-1 (G1): route the payload read through the instance's reader when
            // set (the HotExpertCache's tier_io-backed RAM-tier loads — O_DIRECT + io_engine
            // honored on the capacity tier). Byte-identity vs the fread path is R-URING-BYTES.
            // The reader path skips the drop-after-load fadvise (drop is disallowed on those loads).
            if (payload_reader_) {
                std::string rerr;
                if (!payload_reader_(part.first, part.second.abs_off, slab.data() + off,
                                     part.second.nbytes, &rerr)) {
                    *err = "kggml: payload reader failed: " + rerr + " reading " + part.first;
                    return false;
                }
                off += part.second.nbytes;
                continue;
            }
            FILE * f = std::fopen(part.first.c_str(), "rb");
            if (!f) { *err = "kggml: fopen failed for " + part.first; return false; }
            std::string rerr;
            if (!read_at(f, part.second.abs_off, slab.data() + off, part.second.nbytes, &rerr)) {
                std::fclose(f); *err = "kggml: " + rerr + " reading " + part.first; return false;
            }
            // todo-2-3a §3c: drop-after-load — advise the just-read clean shard range out of the
            // page cache before fclose. Advisory (a hint); count only what the kernel accepted (rc==0)
            // — DO NOT trust it as eviction proof (mincore engagement is 2-3b's instrument).
            if (drop_eff) {
                if (::posix_fadvise(fileno(f), (off_t) part.second.abs_off, (off_t) part.second.nbytes,
                                    POSIX_FADV_DONTNEED) == 0) {
                    drop_bytes_total += part.second.nbytes;
                }
            }
            std::fclose(f);
            off += part.second.nbytes;
        }
        if (off != total) { *err = "kggml: assembled slab size mismatch"; return false; }
        ggml_backend_tensor_set(fj.dst, slab.data(), 0, total);   // repack happens inside tensor_set
    }

    // --- todo-2-3a (D-201 (kggml host-residency ABI)): residency application — prefault / mlock the CPU weight buffers per the
    //     process policy, AFTER the buffers are populated and BEFORE the set is published. An
    //     mlock-required failure returns false here, so the load fails before the worker binds; the
    //     not-yet-published `st` (with any partial locked_ranges) is destroyed on return -> munlock.
    {
        residency_block_reached = true;   // A-F2(i): supersede the guard — this block now witnesses.
        ResidencyReport & rr = st->residency;
        rr.requested                  = res_pol.mode;
        rr.drop_after_load_requested  = res_pol.drop_after_load;
        rr.drop_after_load_effective  = drop_eff;
        rr.drop_bytes                 = drop_bytes_total;
        const auto t0 = std::chrono::steady_clock::now();
        bool required_failed = false;
        if (on_device) {
            // mlock/prefault are host-memory concepts; a device lane's weights are VRAM — N/A.
            rr.effective = Residency::Legacy;
        } else {
            // Enumerate the real ggml buffers first, then use the shared complete-accounting primitive.
            // This structure makes it impossible for a lock failure to truncate buffer discovery; the
            // ISA-neutral two-range unit cell independently defeats that mutation.
            std::vector<std::pair<void *, size_t>> ranges;
            ggml_backend_buffer_t bufs[2] = { st->wbuf_plain, st->wbuf_repack };
            for (ggml_backend_buffer_t b : bufs) {
                if (!b) { continue; }
                void * base = ggml_backend_buffer_get_base(b);   // public GGML_API — consume, never fork
                size_t sz   = ggml_backend_buffer_get_size(b);
                if (base && sz > 0) { ranges.push_back({ base, sz }); }
            }
            required_failed = !apply_residency_ranges(res_pol.mode, ranges, &rr, &st->locked_ranges);
        }
        rr.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        // Witness on stderr regardless of mode (legacy enumerates buffers but applies no residency
        // op — an honest additive record, NOT a byte-for-byte no-op; lesson-5 / A-F6).
        std::fprintf(stderr, "ff-kggml: residency %s\n", residency_report_json(rr).c_str());
        if (required_failed) {
            *err = std::string("kggml residency: mlock-required failed to lock ")
                 + std::to_string(rr.eligible_bytes - rr.locked_bytes) + " of "
                 + std::to_string(rr.eligible_bytes) + " eligible bytes (errno "
                 + std::to_string(rr.err_errno) + ": " + std::strerror(rr.err_errno)
                 + ") — RLIMIT_MEMLOCK too low? (fail-fast BEFORE bind)";
            return false;   // st destroyed here -> ~State munlocks any partial ranges
        }
    }

    st_ = std::move(st);
    return true;
}

std::vector<int> ExpertSet::layers() const {
    std::vector<int> out;
    if (st_) { for (const auto & kv : st_->layers) out.push_back(kv.first); }
    return out;
}

const LayerTensors * ExpertSet::get(int layer) const {
    if (!st_) { return nullptr; }
    auto it = st_->layers.find(layer);
    return it == st_->layers.end() ? nullptr : &it->second;
}

bool ExpertSet::debug_read_layer_bytes(int layer, int which, std::vector<uint8_t> * out,
                                       std::string * err) const {
    const LayerTensors * lt = get(layer);
    if (!lt) { *err = "debug_read: layer " + std::to_string(layer) + " absent"; return false; }
    ggml_tensor * t = which == 0 ? lt->gate : which == 1 ? lt->up : lt->down;
    if (!t) { *err = "debug_read: tensor absent"; return false; }
    if (st_->wbuf_repack && t->buffer == st_->wbuf_repack) {
        *err = "debug_read: tensor lives in a repack buffer (not round-trippable via tensor_get)";
        return false;
    }
    out->resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, out->data(), 0, out->size());
    return true;
}

namespace {

struct PreparedAssignments {
    std::vector<size_t> offsets;
    std::vector<int32_t> slot_ids;
    std::vector<float> weights;
    std::vector<std::vector<int>> tokens_by_k;
    int uniform_k = 0;
    int max_k = 0;
};

bool checked_mul_size(size_t a, size_t b, size_t * out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) { return false; }
    *out = a * b;
    return true;
}

bool checked_add_size(size_t a, size_t b, size_t * out) {
    if (b > std::numeric_limits<size_t>::max() - a) { return false; }
    *out = a + b;
    return true;
}

bool prepare_assignments(const LayerTensors & lt,
                         const uint32_t * token_idx, const uint32_t * expert_id,
                         const float * weight, int n_tokens, int n_assignments,
                         bool allow_cpu_zero_padding_duplicates,
                         PreparedAssignments * prepared, std::string * err) {
    if (!token_idx || !expert_id || !weight || !prepared) {
        *err = "kggml compute: null assignment input";
        return false;
    }
    if (n_tokens <= 0 || n_assignments <= 0) {
        *err = "kggml compute: n_tokens and n_assignments must be positive";
        return false;
    }

    size_t offsets_count = 0;
    if (!checked_mul_size((size_t) n_tokens + 1, sizeof(size_t), &offsets_count)) {
        *err = "kggml compute: assignment-offset size overflow";
        return false;
    }
    (void) offsets_count;

    prepared->offsets.assign((size_t) n_tokens + 1, 0);
    prepared->slot_ids.resize((size_t) n_assignments);
    prepared->weights.resize((size_t) n_assignments);
    std::vector<size_t> counts((size_t) n_tokens, 0);
    std::vector<int> seen_expert_epoch(lt.slot_of_expert.size(), -1);

    uint32_t previous_token = 0;
    bool have_previous = false;
    for (int a = 0; a < n_assignments; ++a) {
        const uint32_t t = token_idx[a];
        if (t >= (uint32_t) n_tokens || t > (uint32_t) std::numeric_limits<int32_t>::max()) {
            *err = "kggml compute: token_idx out of range at assignment " + std::to_string(a)
                 + " (got " + std::to_string(t) + ", n_tokens=" + std::to_string(n_tokens) + ")";
            return false;
        }
        if (have_previous && t < previous_token) {
            *err = "kggml compute: token_idx is not nondecreasing at assignment " + std::to_string(a);
            return false;
        }
        previous_token = t;
        have_previous = true;

        const uint32_t e = expert_id[a];
        if (e >= lt.slot_of_expert.size() || lt.slot_of_expert[e] < 0) {
            *err = "kggml compute: expert id " + std::to_string(e)
                 + " has no resident slot";
            return false;
        }
        const int32_t slot = lt.slot_of_expert[e];
        if (slot < 0 || slot >= lt.n_present) {
            *err = "kggml compute: resident slot mapping is out of range for expert " + std::to_string(e);
            return false;
        }
        if (!std::isfinite(weight[a])) {
            *err = "kggml compute: non-finite routing weight at assignment " + std::to_string(a);
            return false;
        }
        if (seen_expert_epoch[(size_t) e] == (int) t &&
            !(allow_cpu_zero_padding_duplicates && weight[a] == 0.0f)) {
            *err = "kggml compute: duplicate (token,expert) pair at assignment " + std::to_string(a)
                 + " (token=" + std::to_string(t) + ", expert=" + std::to_string(e) + ")";
            return false;
        }
        seen_expert_epoch[(size_t) e] = (int) t;
        prepared->slot_ids[(size_t) a] = slot;
        prepared->weights[(size_t) a] = weight[a];
        ++counts[(size_t) t];
    }

    size_t cursor = 0;
    prepared->max_k = 0;
    int first_k = -1;
    bool uniform = true;
    for (int t = 0; t < n_tokens; ++t) {
        prepared->offsets[(size_t) t] = cursor;
        const size_t count = counts[(size_t) t];
        if (count > (size_t) std::numeric_limits<int>::max()) {
            *err = "kggml compute: per-token assignment count exceeds int range";
            return false;
        }
        if (cursor > (size_t) n_assignments - count) {
            *err = "kggml compute: assignment-offset overflow";
            return false;
        }
        cursor += count;
        prepared->max_k = std::max(prepared->max_k, (int) count);
        if (first_k < 0) { first_k = (int) count; }
        else if ((int) count != first_k) { uniform = false; }
    }
    prepared->offsets[(size_t) n_tokens] = cursor;
    if (cursor != (size_t) n_assignments) {
        *err = "kggml compute: assignment coverage mismatch";
        return false;
    }

    prepared->uniform_k = uniform && first_k > 0 ? first_k : 0;
    return true;
}

constexpr int kDecodeStackAssignments = 64;

bool prepare_single_token_assignments(const LayerTensors & lt,
                                      const uint32_t * token_idx, const uint32_t * expert_id,
                                      const float * weight, int n_assignments,
                                      bool allow_cpu_zero_padding_duplicates,
                                      int32_t * slot_ids, float * weights, std::string * err) {
    if (n_assignments <= 0 || n_assignments > kDecodeStackAssignments) {
        *err = "kggml compute: single-token assignment count outside stack fast-path range";
        return false;
    }
    for (int a = 0; a < n_assignments; ++a) {
        if (token_idx[a] != 0) {
            *err = "kggml compute: token_idx out of range for single-token request at assignment "
                 + std::to_string(a);
            return false;
        }
        const uint32_t e = expert_id[a];
        if (e >= lt.slot_of_expert.size() || lt.slot_of_expert[e] < 0) {
            *err = "kggml compute: expert id " + std::to_string(e) + " has no resident slot";
            return false;
        }
        const int32_t slot = lt.slot_of_expert[e];
        if (slot < 0 || slot >= lt.n_present) {
            *err = "kggml compute: resident slot mapping is out of range for expert "
                 + std::to_string(e);
            return false;
        }
        if (!std::isfinite(weight[a])) {
            *err = "kggml compute: non-finite routing weight at assignment " + std::to_string(a);
            return false;
        }
        for (int prior = 0; prior < a; ++prior) {
            if (expert_id[prior] == e &&
                !(allow_cpu_zero_padding_duplicates && weight[a] == 0.0f)) {
                *err = "kggml compute: duplicate (token,expert) pair at assignment "
                     + std::to_string(a) + " (token=0, expert=" + std::to_string(e) + ")";
                return false;
            }
        }
        slot_ids[a] = slot;
        weights[a] = weight[a];
    }
    return true;
}

bool compute_uniform_request(const ExpertSet & experts, Compute & compute,
                             const LayerTensors * lt, int layer_idx,
                             const float * activation, int n_tokens, int hidden,
                             const int32_t * ids, const float * wsel, int k,
                             bool reuse, float * out, std::string * err,
                             ComputeProfile * profile = nullptr) {
    // todo-2-38 D-319 (request-gated phase trace): when profile != nullptr the caller (single-graph decode/uniform
    // path only) requested request-scoped native phase markers. setup_start_ns is stamped
    // by compute_request; here we close setup, bracket the graph compute, and bracket the
    // output read, then commit the thread-local last-profile. Trace-off (profile==nullptr,
    // the default) adds no clock calls.
    const int n_embd = hidden;
    const int n_ff   = experts.inter();
    size_t activation_count = 0, assignment_count = 0;
    if (!checked_mul_size((size_t) n_tokens, (size_t) n_embd, &activation_count) ||
        !checked_mul_size((size_t) n_tokens, (size_t) k, &assignment_count)) {
        *err = "kggml compute: uniform graph size overflow";
        return false;
    }
    size_t graph_nodes = 0, graph_mem_size = 0;
    const size_t graph_factor = reuse ? 6 : 4;
    const size_t graph_slack = reuse ? 64 : 48;
    if (!checked_mul_size((size_t) k, graph_factor, &graph_nodes) ||
        graph_nodes > std::numeric_limits<size_t>::max() - graph_slack) {
        *err = "kggml compute: graph metadata size overflow";
        return false;
    }
    graph_nodes += graph_slack;
    if (!checked_mul_size(ggml_tensor_overhead(), graph_nodes, &graph_mem_size) ||
        graph_mem_size > std::numeric_limits<size_t>::max() - ggml_graph_overhead()) {
        *err = "kggml compute: graph context size overflow";
        return false;
    }
    graph_mem_size += ggml_graph_overhead();

    if (reuse) {
        ggml_init_params rp; rp.mem_buffer = nullptr; rp.no_alloc = true;
        rp.mem_size = graph_mem_size;
        ggml_context * rctx = ggml_init(rp);
        if (!rctx) { *err = "kggml reuse: graph ggml_init failed"; return false; }
        bool rok = false;
        do {
            // cur is 2-D [n_embd, n_tokens] — ff_build_moe_ffn reshapes to [n_embd,1,n_tokens] itself.
            ggml_tensor * cur  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_name(cur, "cur"); ggml_set_input(cur);
            ggml_tensor * ids_t = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, k, n_tokens);
            ggml_set_name(ids_t, "ids"); ggml_set_input(ids_t);
            ggml_tensor * wsel_t = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, 1, k, n_tokens);
            ggml_set_name(wsel_t, "wsel"); ggml_set_input(wsel_t);

            ggml_cgraph * gf = ggml_new_graph(rctx);   // ff_build_moe_ffn expands into gf as it builds
            std::string berr;
            ggml_tensor * moe = build_reuse_moe_graph(rctx, gf, lt, cur, ids_t, wsel_t,
                                                      experts.activation(), experts.source_arch(),
                                                      n_embd, k, n_tokens, &berr);
            if (!moe) { *err = berr.empty() ? "kggml reuse: build failed" : berr; break; }
            ggml_set_name(moe, "moe_out"); ggml_set_output(moe);
            ggml_build_forward_expand(gf, moe);

            if (!ggml_gallocr_alloc_graph(compute.galloc, gf)) { *err = "kggml reuse: gallocr_alloc_graph failed"; break; }
            ggml_backend_tensor_set(cur,    activation, 0, activation_count * sizeof(float));
            ggml_backend_tensor_set(ids_t,  ids,        0, assignment_count * sizeof(int32_t));
            ggml_backend_tensor_set(wsel_t, wsel,       0, assignment_count * sizeof(float));
            if (profile) {
                profile->setup_end_ns = profile_now_ns();
                profile->compute_start_ns = profile->setup_end_ns;
            }
            const ggml_status compute_status = ggml_backend_graph_compute(compute.backend, gf);
            if (profile) { profile->compute_end_ns = profile_now_ns(); }
            if (compute_status != GGML_STATUS_SUCCESS) {
                *err = "kggml reuse: ggml_backend_graph_compute failed"; break;
            }
            if (profile) { profile->output_start_ns = profile_now_ns(); }
            ggml_backend_tensor_get(moe, out, 0, activation_count * sizeof(float));
            if (profile) {
                profile->output_end_ns = profile_now_ns();
                g_compute_profile = *profile;
                g_compute_profile_valid = true;
            }
            rok = true;
        } while (false);
        ggml_free(rctx);
        return rok;
    }

    // --- Build the mirror graph (llama-graph.cpp 2035-2219, separate gate/up qwen35moe path). ---
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = graph_mem_size;
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { *err = "kggml compute: graph ggml_init failed"; return false; }

    bool ok = false;
    do {
        ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
        ggml_set_name(cur, "cur"); ggml_set_input(cur);
        ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens);
        ggml_set_name(ids_t, "ids"); ggml_set_input(ids_t);
        ggml_tensor * wsel_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens);
        ggml_set_name(wsel_t, "wsel"); ggml_set_input(wsel_t);

        // MIRROR of the fork's build_moe_ffn (llama-graph.cpp 2050-2179), op-for-op. Two
        // layouts:
        //   GATED (separate; silu/gelu/relu/swiglu_oai): up mul_mat_id -> up bias add_id ->
        //     gate mul_mat_id -> gate bias add_id -> activation(gate,up) -> down mul_mat_id ->
        //     down bias add_id -> routing-weight multiply. Bias add_ids (2-20a) are the fork's
        //     ggml_add_id at :2076 (up), :2092 (gate), :2178 (down), gated on gpt-oss.
        //   UNGATED (relu², 2-20b; nemotron_h_moe): up mul_mat_id -> relu -> sqr -> down
        //     mul_mat_id -> routing-weight multiply. NO gate matmul at all, NO bias — the fork
        //     ABORTS a gated relu² (llama-graph.cpp:2160-2166: `cur = ggml_relu(...); cur =
        //     ggml_sqr(...)` on the up projection). The engine-level abort-if-gated is mirrored.
        // ids_t remaps wire id -> resident slot; bias tensors are packed in the same ascending-
        // slot order, so add_id's `b[i0, ids[i1,i2]]` selects the right expert bias.
        ggml_tensor * down = nullptr;
        if (activation_is_ungated(experts.activation())) {
            if (lt->gate != nullptr) {   // structural abort-if-gated (defensive; load leaves gate null)
                *err = "kggml compute: ungated (relu²) set carries a gate tensor — abort-if-gated";
                break;
            }
            ggml_tensor * up  = ggml_mul_mat_id(ctx, lt->up, cur, ids_t);   // [n_ff, k, n_tokens]
            ggml_tensor * act = ggml_sqr(ctx, ggml_relu(ctx, up));          // relu(x)² — fork :2163-2164
            down = ggml_mul_mat_id(ctx, lt->down, act, ids_t);             // [n_embd, k, n_tokens]
            // no bias for relu² (structurally unbiased — expert_backend v0v5 §2)
        } else {
            ggml_tensor * up   = ggml_mul_mat_id(ctx, lt->up,   cur, ids_t);   // [n_ff, k, n_tokens]
            if (lt->has_bias) { up = ggml_add_id(ctx, up, lt->up_b, ids_t); }   // fork :2076
            ggml_tensor * gate = ggml_mul_mat_id(ctx, lt->gate, cur, ids_t);   // [n_ff, k, n_tokens]
            if (lt->has_bias) { gate = ggml_add_id(ctx, gate, lt->gate_b, ids_t); }   // fork :2092
            // Activation: the byte-identical op the head executed at llama-graph.cpp
            // :2127 (silu) / :2135 (gelu) / :2151 (relu) / :2146 (swiglu_oai) for this model.
            // swiglu_oai's α=1.702/limit=7.0 are HARDCODED engine-side (expert_backend v0v5 §2).
            ggml_tensor * act = nullptr;
            switch (experts.activation()) {
                case Activation::Silu: act = ggml_swiglu_split(ctx, gate, up); break;  // silu(gate)*up
                case Activation::Gelu: act = ggml_geglu_split(ctx, gate, up); break;  // gelu(gate)*up
                case Activation::Relu: act = ggml_reglu_split(ctx, gate, up); break;  // relu(gate)*up
                case Activation::SwigluOai:                                            // gpt-oss :2146
                    act = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f); break;
                case Activation::ReluSqr: break;   // handled by the ungated branch above
            }
            if (!act) { *err = "kggml compute: unresolved activation"; break; }
            down = ggml_mul_mat_id(ctx, lt->down, act, ids_t);   // [n_embd, k, n_tokens]
            if (lt->has_bias) { down = ggml_add_id(ctx, down, lt->down_b, ids_t); }   // fork :2178 (BEFORE weight mul)
        }
        ggml_tensor * weighted = ggml_mul(ctx, down, wsel_t);             // [n_embd, k, n_tokens]

        ggml_tensor * moe = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], 0);
        for (int i = 1; i < k; ++i) {
            ggml_tensor * v = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], (size_t) i * weighted->nb[1]);
            moe = ggml_add(ctx, moe, v);
        }
        moe = ggml_cont(ctx, moe);            // [n_embd, n_tokens], contiguous == row-major [token][hidden]
        ggml_set_name(moe, "moe_out"); ggml_set_output(moe);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe);

        if (!ggml_gallocr_alloc_graph(compute.galloc, gf)) { *err = "kggml compute: gallocr_alloc_graph failed"; break; }

        ggml_backend_tensor_set(cur,    activation, 0, activation_count * sizeof(float));
        ggml_backend_tensor_set(ids_t,  ids,        0, assignment_count * sizeof(int32_t));
        ggml_backend_tensor_set(wsel_t, wsel,       0, assignment_count * sizeof(float));

        if (profile) {
            profile->setup_end_ns = profile_now_ns();
            profile->compute_start_ns = profile->setup_end_ns;
        }
        const ggml_status compute_status = ggml_backend_graph_compute(compute.backend, gf);
        if (profile) { profile->compute_end_ns = profile_now_ns(); }
        if (compute_status != GGML_STATUS_SUCCESS) {
            *err = "kggml compute: ggml_backend_graph_compute failed"; break;
        }
        if (profile) { profile->output_start_ns = profile_now_ns(); }
        ggml_backend_tensor_get(moe, out, 0, activation_count * sizeof(float));
        if (profile) {
            profile->output_end_ns = profile_now_ns();
            g_compute_profile = *profile;
            g_compute_profile_valid = true;
        }
        ok = true;
    } while (false);

    ggml_free(ctx);
    return ok;
}

} // namespace

bool compute_request(const ExpertSet & experts, Compute & compute,
                     int layer_idx, const float * activation, int n_tokens, int hidden,
                     const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
                     int n_assignments, float * out, std::string * err) {
    if (!err) { return false; }
    err->clear();
    // todo-2-38 D-319 (request-gated phase trace): request-scoped native phase profiling. Disabled by default
    // (g_compute_profile_enabled==false -> profile==nullptr -> zero clock calls on the
    // hot path). setup_start_ns is stamped here at request entry; compute_uniform_request
    // closes the remaining phases. Only the single-graph decode/uniform paths receive the
    // profile pointer — the ragged multi-bucket path leaves it null (a single per-request
    // phase split is undefined across N bucket graphs; see the D-319 (request-gated phase trace) note).
    ComputeProfile local_profile{};
    ComputeProfile * profile = g_compute_profile_enabled ? &local_profile : nullptr;
    if (profile) {
        g_compute_profile_valid = false;
        profile->setup_start_ns = profile_now_ns();
    }
    if (!activation || !token_idx || !expert_id || !weight || !out) {
        *err = "kggml compute: null request input or output";
        return false;
    }
    if (!compute.ok()) { *err = "kggml compute: backend/gallocr not initialized"; return false; }
    if (hidden <= 0 || hidden != experts.hidden()) {
        *err = "kggml compute: request hidden=" + std::to_string(hidden)
             + " != loaded hidden=" + std::to_string(experts.hidden());
        return false;
    }
    const LayerTensors * lt = experts.get(layer_idx);
    if (!lt) {
        *err = "kggml compute: no experts resident for layer " + std::to_string(layer_idx);
        return false;
    }

    size_t output_count = 0, output_bytes = 0;
    if (n_tokens <= 0 || !checked_mul_size((size_t) n_tokens, (size_t) hidden, &output_count) ||
        !checked_mul_size(output_count, sizeof(float), &output_bytes)) {
        *err = "kggml compute: output shape or byte size overflow";
        return false;
    }

    try {
        PreparedAssignments prepared;
        std::array<int32_t, kDecodeStackAssignments> decode_slot_ids;
        std::array<float, kDecodeStackAssignments> decode_weights;
        const bool allow_cpu_zero_padding_duplicates = ggml_backend_is_cpu(compute.backend);
        const bool decode_stack_path = n_tokens == 1 && n_assignments > 0 &&
                                       n_assignments <= kDecodeStackAssignments;
        if (decode_stack_path) {
            if (!prepare_single_token_assignments(*lt, token_idx, expert_id, weight, n_assignments,
                                                  allow_cpu_zero_padding_duplicates,
                                                  decode_slot_ids.data(), decode_weights.data(), err)) {
                return false;
            }
        } else if (!prepare_assignments(*lt, token_idx, expert_id, weight, n_tokens, n_assignments,
                                        allow_cpu_zero_padding_duplicates, &prepared, err)) {
            return false;
        }

        llm_arch mapped_arch;
        std::string arch_why;
        if (!arch_to_llm_arch(experts.source_arch(), &mapped_arch, &arch_why)) {
            *err = "kggml compute: source arch not admissible for the expert-FFN compute - " + arch_why
                 + " (todo-2-20g arch fail-loud on both paths)";
            return false;
        }

        const bool reuse = select_reuse_path(*lt, experts.activation());
        if (reuse) {
            std::string why;
            if (!reuse_can_compute(*lt, experts.activation(), experts.source_arch(), &why)) {
                *err = "kggml reuse: shape not faithfully computable by build_reuse_moe_graph - " + why;
                return false;
            }
        }
        record_dispatch(layer_idx, reuse);

        if (decode_stack_path) {
            return compute_uniform_request(experts, compute, lt, layer_idx, activation, 1, hidden,
                                           decode_slot_ids.data(), decode_weights.data(),
                                           n_assignments, reuse, out, err, profile);
        }
        if (prepared.uniform_k > 0) {
            return compute_uniform_request(experts, compute, lt, layer_idx, activation, n_tokens, hidden,
                                           prepared.slot_ids.data(), prepared.weights.data(),
                                           prepared.uniform_k, reuse, out, err, profile);
        }

        prepared.tokens_by_k.assign((size_t) prepared.max_k + 1, {});
        for (int t = 0; t < n_tokens; ++t) {
            const size_t count = prepared.offsets[(size_t) t + 1] - prepared.offsets[(size_t) t];
            if (count > 0) { prepared.tokens_by_k[count].push_back(t); }
        }
        std::memset(out, 0, output_bytes);
        std::vector<float> compact_activation;
        std::vector<float> compact_out;
        std::vector<int32_t> compact_ids;
        std::vector<float> compact_weights;
        double gather_us = 0.0, graph_us = 0.0, scatter_us = 0.0;
        size_t peak_host_scratch = 0;
        int bucket_graphs = 0;
        std::ostringstream histogram;
        bool first_hist = true;

        for (size_t bucket_k = 1; bucket_k < prepared.tokens_by_k.size(); ++bucket_k) {
            const int k = (int) bucket_k;
            const std::vector<int> & tokens = prepared.tokens_by_k[bucket_k];
            if (tokens.empty()) { continue; }
            const size_t rows = tokens.size();
            size_t activation_elems = 0, assignment_elems = 0;
            size_t activation_bytes = 0, ids_bytes = 0, weights_bytes = 0;
            if (!checked_mul_size(rows, (size_t) hidden, &activation_elems) ||
                !checked_mul_size(rows, (size_t) k, &assignment_elems) ||
                !checked_mul_size(activation_elems, sizeof(float), &activation_bytes) ||
                !checked_mul_size(assignment_elems, sizeof(int32_t), &ids_bytes) ||
                !checked_mul_size(assignment_elems, sizeof(float), &weights_bytes)) {
                *err = "kggml compute: ragged bucket scratch size overflow";
                return false;
            }
            size_t bucket_scratch = 0;
            if (activation_bytes > std::numeric_limits<size_t>::max() - activation_bytes ||
                ids_bytes > std::numeric_limits<size_t>::max() - weights_bytes ||
                activation_bytes * 2 > std::numeric_limits<size_t>::max() - ids_bytes - weights_bytes) {
                *err = "kggml compute: ragged bucket aggregate scratch overflow";
                return false;
            }
            bucket_scratch = activation_bytes * 2 + ids_bytes + weights_bytes;
            peak_host_scratch = std::max(peak_host_scratch, bucket_scratch);

            compact_activation.resize(activation_elems);
            compact_out.resize(activation_elems);
            compact_ids.resize(assignment_elems);
            compact_weights.resize(assignment_elems);

            size_t activation_capacity_bytes = 0, out_capacity_bytes = 0;
            size_t ids_capacity_bytes = 0, weights_capacity_bytes = 0;
            size_t retained_scratch = 0;
            if (!checked_mul_size(compact_activation.capacity(), sizeof(float), &activation_capacity_bytes) ||
                !checked_mul_size(compact_out.capacity(), sizeof(float), &out_capacity_bytes) ||
                !checked_mul_size(compact_ids.capacity(), sizeof(int32_t), &ids_capacity_bytes) ||
                !checked_mul_size(compact_weights.capacity(), sizeof(float), &weights_capacity_bytes) ||
                !checked_add_size(activation_capacity_bytes, out_capacity_bytes, &retained_scratch) ||
                !checked_add_size(retained_scratch, ids_capacity_bytes, &retained_scratch) ||
                !checked_add_size(retained_scratch, weights_capacity_bytes, &retained_scratch)) {
                *err = "kggml compute: retained ragged scratch size overflow";
                return false;
            }
            peak_host_scratch = std::max(peak_host_scratch, retained_scratch);

            const auto gather_start = std::chrono::steady_clock::now();
            for (size_t row = 0; row < rows; ++row) {
                const int token = tokens[row];
                const size_t begin = prepared.offsets[(size_t) token];
                const size_t end = prepared.offsets[(size_t) token + 1];
                if (end - begin != (size_t) k) {
                    *err = "kggml compute: internal bucket/range mismatch";
                    return false;
                }
                std::memcpy(compact_activation.data() + row * (size_t) hidden,
                            activation + (size_t) token * hidden,
                            (size_t) hidden * sizeof(float));
                std::memcpy(compact_ids.data() + row * (size_t) k,
                            prepared.slot_ids.data() + begin, (size_t) k * sizeof(int32_t));
                std::memcpy(compact_weights.data() + row * (size_t) k,
                            prepared.weights.data() + begin, (size_t) k * sizeof(float));
            }
            gather_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - gather_start).count();

            const auto graph_start = std::chrono::steady_clock::now();
            if (!compute_uniform_request(experts, compute, lt, layer_idx,
                                         compact_activation.data(), (int) rows, hidden,
                                         compact_ids.data(), compact_weights.data(), k, reuse,
                                         compact_out.data(), err)) {
                return false;
            }
            graph_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - graph_start).count();

            const auto scatter_start = std::chrono::steady_clock::now();
            for (size_t row = 0; row < rows; ++row) {
                const int token = tokens[row];
                std::memcpy(out + (size_t) token * hidden,
                            compact_out.data() + row * (size_t) hidden,
                            (size_t) hidden * sizeof(float));
            }
            scatter_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - scatter_start).count();
            ++bucket_graphs;
            if (!first_hist) { histogram << ','; }
            histogram << k << ':' << rows;
            first_hist = false;
        }

        record_ragged_metrics(n_tokens, n_assignments, bucket_graphs,
                              peak_host_scratch, ggml_gallocr_get_buffer_size(compute.galloc, 0),
                              gather_us, graph_us, scatter_us, histogram.str());
        return true;
    } catch (const std::bad_alloc &) {
        *err = "kggml compute: request scratch allocation failed";
        return false;
    } catch (const std::length_error &) {
        *err = "kggml compute: request scratch length overflow";
        return false;
    }
}

// ---- todo-2-20c (D-218 (fused ffn_gate_up enabler)): the fused-expert compute EXTENSION POINT ----------------------------
// Mirrors llama-graph.cpp:2047-2179 `if (gate_up_exps)` op-for-op. See ff/kggml.h for the contract.
ggml_tensor * build_fused_moe_graph(ggml_context * ctx, ggml_tensor * gate_up, ggml_tensor * down,
                                    ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel,
                                    Activation act, int n_embd, int k, int n_tokens, std::string * err) {
    if (activation_is_ungated(act)) {
        // relu² is structurally UNGATED — the fork GGML_ABORTs a gated squared relu
        // (llama-graph.cpp:2160-2162). A fused layout is gated by construction, so this
        // combination is malformed; refuse it (never a silent wrong compute).
        *err = "kggml fused: relu_sqr (ungated) has no fused form — the fork aborts a gated "
               "squared relu (llama-graph.cpp:2160); a gated_fused shard cannot be relu_sqr";
        return nullptr;
    }
    // ONE mul_mat_id on the fused [n_embd, 2*n_ff] expert tensor -> [2*n_ff, k, n_tokens].
    ggml_tensor * gate_up_out = ggml_mul_mat_id(ctx, gate_up, cur, ids);   // fork :2049 build_lora_mm_id
    // Split the MATMUL OUTPUT (ne[0]) at its midpoint: first n_ff rows = gate, second n_ff = up.
    // This is a VIEW split of the f32 output — the quantized weight bytes are NEVER split
    // (carry-fused, v9 §7 / SI-027). The up view's byte offset is n_ff*nb[0] (fork :2073).
    const int64_t n_ff = gate_up_out->ne[0] / 2;
    if (n_ff * 2 != gate_up_out->ne[0]) {
        *err = "kggml fused: fused matmul output ne[0]=" + std::to_string(gate_up_out->ne[0])
             + " is not even — the fused tensor's 2*n_ff dim is malformed";
        return nullptr;
    }
    ggml_tensor * gate = ggml_view_3d(ctx, gate_up_out, n_ff, gate_up_out->ne[1], gate_up_out->ne[2],
                                      gate_up_out->nb[1], gate_up_out->nb[2], 0);                   // fork :2072
    ggml_tensor * up   = ggml_view_3d(ctx, gate_up_out, n_ff, gate_up_out->ne[1], gate_up_out->ne[2],
                                      gate_up_out->nb[1], gate_up_out->nb[2],
                                      (size_t) n_ff * gate_up_out->nb[0]);                          // fork :2074
    // Gated activation over (gate, up) — the SAME op the separate path executes (fork :2094-2166),
    // byte-identical because the fused views carry exactly the separate matmul outputs.
    ggml_tensor * a = nullptr;
    switch (act) {
        case Activation::Silu:      a = ggml_swiglu_split(ctx, gate, up); break;   // silu(gate)*up (fork :2126)
        case Activation::Gelu:      a = ggml_geglu_split(ctx, gate, up); break;   // fork :2135
        case Activation::Relu:      a = ggml_reglu_split(ctx, gate, up); break;   // fork :2151
        case Activation::SwigluOai: a = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f); break;  // fork :2146
        case Activation::ReluSqr:   break;   // handled above (ungated abort)
    }
    if (!a) { *err = "kggml fused: unresolved activation"; return nullptr; }
    // Down projection + routing-weight combine (fused sidecars forbidden -> no bias add_id).
    ggml_tensor * down_out = ggml_mul_mat_id(ctx, down, a, ids);   // [n_embd, k, n_tokens] (fork :2176)
    ggml_tensor * weighted = ggml_mul(ctx, down_out, wsel);        // [n_embd, k, n_tokens]
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], 0);
    for (int i = 1; i < k; ++i) {
        ggml_tensor * v = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2],
                                       (size_t) i * weighted->nb[1]);
        moe = ggml_add(ctx, moe, v);
    }
    moe = ggml_cont(ctx, moe);   // [n_embd, n_tokens] contiguous
    return moe;
}

// ---- todo-2-20f (SI-035) / todo-2-20g: the REUSE fallback + the dispatch witness -----------------

// todo-2-20g: map the ff-split source arch (general.architecture, plumbed to ExpertSet::source_arch())
// to the LLM_ARCH the reuse builder drives. In the reuse EXPERT-FFN compute (weights_in != nullptr, the
// routing/Part-A SKIPPED because the head already routed), the arch enum affects ONLY two things:
//   * weight_before_ffn (arch == LLM_ARCH_LLAMA4) — routing weights applied BEFORE the FFN (S1 hazard,
//     w*FFN(x) != FFN(w*x)); v0-excluded -> FAIL LOUD.
//   * the SwiGLU-clamp MODE (arch == LLM_ARCH_DEEPSEEK4 -> raw_gate_upper; every other arch ->
//     activated_gate_upper; ff_build_moe_ffn:356).
// EVERY other arch-specific path (grovemoe sigmoid+group scaling, deepseek group-topk, sqrt-softplus
// gating, ...) lives in the SKIPPED routing, so ONE neutral enum (QWEN3MOE) faithfully drives the
// separate/fused/ungated gated expert-FFN tuple for the ff-split-admitted family. That arch-agnosticism
// of the expert FFN (verified Part-B line-by-line, review-1) is WHY the reuse path is universal: the
// head does the arch-specific routing; the worker computes only the (near-)arch-agnostic FFN.
//
// todo-2-20g gap-fix-1 (G2, review-1): an EXPLICIT allowlist replaces the prior "map every nonempty
// string to neutral" rule. That rule silently mapped a FUTURE or TYPO'd arch to the qwen3moe tuple —
// the exact future-arch silent-wrong this todo exists to prevent (the "unknown fail loud" claim of
// D-223 (shape-aware universal reuse) was INACCURATE as-built; corrected in D-224 (allowlist)).
// The allowlist is the 8 ff-split-admitted MoE arches
// (python/ff/split/source_check.py ACTIVATION_TABLE — Part-B-verified arch-agnostic) mapped to the
// neutral tuple, plus deepseek4 for its raw_gate_upper clamp mode. llama4 (weight-before-ffn, S1 hazard,
// v0-excluded), the empty string, and ANY other string fail loud (naming the string + the allowlist +
// this todo) — never assume an arch.
static bool arch_to_llm_arch(const std::string & source_arch, llm_arch * out, std::string * why) {
    if (source_arch.empty()) {
        if (why) { *why = "source arch is absent — the reuse builder needs it to select the clamp mode "
                          "and guard weight-before-ffn (never assume an arch; todo-2-20g allowlist)"; }
        return false;
    }
    // The 9 ff-split-admitted MoE arches drive the NEUTRAL expert-FFN tuple (their arch-special logic is
    // ROUTING, which ran on the head). Keep in sync with source_check.py's ACTIVATION_TABLE.
    // kimi-linear (K3/SiTU) graduated from storage-only to serve-admitted once the SiTU op landed in
    // ff_build_moe_ffn (SI-059); its neutral tuple is the standard gated_separate SwiGLU shape.
    static const char * const kNeutralArches[] = {
        "qwen3moe", "qwen2moe", "qwen35moe", "deepseek2",
        "smallthinker", "olmoe", "gpt-oss", "nemotron_h_moe",
        "kimi-linear",
    };
    for (const char * a : kNeutralArches) {
        if (source_arch == a) { *out = LLM_ARCH_QWEN3MOE; return true; }
    }
    if (source_arch == "deepseek4") { *out = LLM_ARCH_DEEPSEEK4; return true; }   // raw_gate_upper clamp
    if (source_arch == "llama4") {
        if (why) { *why = "source arch 'llama4' applies routing weights BEFORE the FFN "
                          "(weight_before_ffn, S1 hazard) — unsupported in v0; reuse fail-loud"; }
        return false;
    }
    if (why) { *why = "source arch '" + source_arch + "' is not in the todo-2-20g reuse allowlist "
                      "{qwen3moe, qwen2moe, qwen35moe, deepseek2, smallthinker, olmoe, gpt-oss, "
                      "nemotron_h_moe, deepseek4}; llama4 + every unrecognized arch fail loud (never "
                      "assume — the future-arch silent-wrong this todo prevents)"; }
    return false;
}

// The clamp MODE ff_build_moe_ffn will apply for a mapped arch: raw_gate_upper iff DEEPSEEK4, else
// activated_gate_upper (ff_build_moe_ffn:356). A clamp-bearing shard whose declared mode contradicts
// this is malformed for reuse (the compute would diverge from what the head executed) -> fail-loud.
static bool arch_implies_raw_gate(llm_arch a) { return a == LLM_ARCH_DEEPSEEK4; }

// Build the routed-expert MoE subgraph by REUSING the fork's own extracted builder ff_build_moe_ffn
// instead of the hand mirror. The routing already ran on the head; we pass the wire's final weights
// (wsel) + selected experts (ids) through ff_build_moe_ffn's weights_in/selected_experts_in bypass so
// it runs ONLY the expert-FFN compute — the identical op path the mirror builds (byte-exact on covered
// shapes; U-REUSE). `cur` is [n_embd, n_tokens] 2-D (the builder reshapes internally). todo-2-20g: the
// builder now drives the REAL tuple — the mapped arch (clamp mode + weight-before-ffn guard), the
// gated_fused layout (lt->gate_up -> gate_up_exps), per-expert SCALE sidecars (lt->{gate,up,down}_s ->
// *_exps_s, applied inside mm_id), the SwiGLU clamp (lt->clamp_limit -> hp_swiglu_clamp_il with il>=0),
// and per-component bias — so an admitted clamp/scale/fused shape computes through the same builder.
ggml_tensor * build_reuse_moe_graph(ggml_context * ctx, ggml_cgraph * gf, const LayerTensors * lt,
                                    ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel,
                                    Activation act, const std::string & source_arch,
                                    int n_embd, int k, int n_tokens, std::string * err) {
    llm_ffn_op_type op;
    switch (act) {
        case Activation::Silu:      op = LLM_FFN_SILU;           break;
        case Activation::Gelu:      op = LLM_FFN_GELU;           break;
        case Activation::Relu:      op = LLM_FFN_RELU;           break;
        case Activation::SwigluOai: op = LLM_FFN_SWIGLU_OAI_MOE; break;
        case Activation::ReluSqr:   op = LLM_FFN_RELU_SQR;       break;
        default: *err = "kggml reuse: unresolved activation"; return nullptr;
    }
    llm_arch arch = LLM_ARCH_QWEN3MOE;
    if (!arch_to_llm_arch(source_arch, &arch, err)) { return nullptr; }

    const bool ungated = activation_is_ungated(act);   // relu² — no gate matmul, no bias (2-20b)
    const bool fused   = (lt->gate_up != nullptr);     // gated_fused: one gate_up tensor, gate == NULL
    if (ungated && (lt->gate != nullptr || fused)) {
        *err = "kggml reuse: ungated (relu²) set carries a gate/gate_up tensor — abort-if-gated";
        return nullptr;
    }
    if (fused && lt->gate != nullptr) {
        *err = "kggml reuse: gated_fused set carries BOTH gate_up and a separate gate tensor";
        return nullptr;
    }
    // Clamp: engage ff_build_moe_ffn's clamp branch only when a positive limit is resident (il>=0 is the
    // branch guard). The MODE follows the mapped arch; a shard whose declared mode disagrees is fatal.
    const bool has_clamp = (lt->clamp_limit > 0.0f);
    if (has_clamp && lt->clamp_raw_gate != arch_implies_raw_gate(arch)) {
        *err = "kggml reuse: swiglu_clamp_mode disagrees with the arch-implied mode (deepseek4=>"
               "raw_gate_upper, else activated_gate_upper) — malformed for reuse";
        return nullptr;
    }
    const int   clamp_il = has_clamp ? 0 : -1;
    const float clamp_v  = has_clamp ? lt->clamp_limit : 0.0f;

    ggml_tensor * gate_exps = (ungated || fused) ? nullptr : lt->gate;
    ggml_tensor * gate_b    = (lt->has_bias && !ungated && !fused) ? lt->gate_b : nullptr;
    ggml_tensor * up_b      = (lt->has_bias && !fused)             ? lt->up_b   : nullptr;
    ggml_tensor * down_b    =  lt->has_bias                        ? lt->down_b : nullptr;
    // Per-expert scale sidecars (gated_separate/ungated only; fused sidecars forbidden, v9 §3.2).
    ggml_tensor * up_s      = (lt->has_scale && !fused)             ? lt->up_s   : nullptr;
    ggml_tensor * gate_s    = (lt->has_scale && !ungated && !fused) ? lt->gate_s : nullptr;
    ggml_tensor * down_s    =  lt->has_scale                        ? lt->down_s : nullptr;

    // Callbacks decouple ff_build_moe_ffn from llm_graph_context. cb: no-op (worker names nothing).
    // mm: unused here (weights_in provided -> routing/Part A skipped). mm_id: plain ggml_mul_mat_id,
    // with the SAME per-expert scale branch build_lora_mm_id applies (empty lora set -> no lora term).
    ff_moe_cb cb = [](ggml_tensor *, const char *, int) {};
    ff_moe_mm mm = [](ggml_tensor *, ggml_tensor *, ggml_tensor *) -> ggml_tensor * { return nullptr; };
    ff_moe_mm_id mm_id = [ctx](ggml_tensor * w, ggml_tensor * c, ggml_tensor * i, ggml_tensor * w_s) -> ggml_tensor * {
        ggml_tensor * res = ggml_mul_mat_id(ctx, w, c, i);
        if (w_s) {
            const int64_t ne = w_s->ne[0];
            const int64_t nt = c->ne[2];
            ggml_tensor * s = ggml_reshape_3d(ctx, w_s, 1, ne, 1);
            s = ggml_repeat_4d(ctx, s, 1, ne, nt, 1);
            s = ggml_get_rows(ctx, s, i);
            res = ggml_mul(ctx, res, s);
        }
        return res;
    };

    return ff_build_moe_ffn(
        ctx, gf, cb, mm, mm_id,
        arch,                                     // todo-2-20g: mapped from the shard's source arch
        /*n_expert_groups*/ 1, /*n_group_used*/ 1, /*n_expert*/ (uint32_t) lt->n_present,
        /*n_group_experts*/ 1, /*swiglu_clamp_il*/ clamp_v, /*n_expert_used*/ (uint32_t) k,
        /*cur*/ cur, /*gate_inp*/ nullptr, /*gate_inp_b*/ nullptr,
        /*up_exps*/ lt->up,   /*up_exps_b*/   up_b,
        /*gate_exps*/ gate_exps, /*gate_exps_b*/ gate_b,
        /*down_exps*/ lt->down, /*down_exps_b*/ down_b,
        /*exp_probs_b*/ nullptr, /*n_expert*/ (int64_t) lt->n_present, /*n_expert_used*/ (int64_t) k,
        op, /*norm_w*/ false, /*w_scale*/ 1.0f,
        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, /*il*/ clamp_il,
        /*probs_in*/ nullptr, /*gate_up_exps*/ lt->gate_up, /*gate_up_exps_b*/ nullptr,
        /*up_exps_s*/ up_s, /*gate_exps_s*/ gate_s, /*down_exps_s*/ down_s,
        /*selected_experts_in*/ ids, /*weights_in*/ wsel);
}

namespace {
struct RaggedDispatchWitness {
    uint64_t ragged_request_count = 0;
    uint64_t bucket_graph_count = 0;
    int      last_ragged_tokens = 0;
    int      last_ragged_assignments = 0;
    int      last_bucket_graphs = 0;
    size_t   peak_host_scratch_bytes = 0;
    size_t   peak_device_staging_bytes = 0;
    double   gather_us = 0.0;
    double   graph_us = 0.0;
    double   scatter_us = 0.0;
    std::string last_bucket_histogram;
};

std::mutex             g_witness_mu;
DispatchWitness        g_witness;          // stable public snapshot
RaggedDispatchWitness  g_ragged_witness;   // private JSON diagnostics
} // namespace

DispatchWitness dispatch_witness() {
    std::lock_guard<std::mutex> lk(g_witness_mu);
    return g_witness;
}
void reset_dispatch_witness() {
    std::lock_guard<std::mutex> lk(g_witness_mu);
    g_witness = DispatchWitness{};
    g_ragged_witness = RaggedDispatchWitness{};
}
std::string dispatch_witness_json() {
    std::lock_guard<std::mutex> lk(g_witness_mu);
    const DispatchWitness & w = g_witness;
    const RaggedDispatchWitness & r = g_ragged_witness;
    std::ostringstream o;
    o << "{\"mirror_count\":" << w.mirror_count
      << ",\"reuse_count\":" << w.reuse_count
      << ",\"ragged_request_count\":" << r.ragged_request_count
      << ",\"bucket_graph_count\":" << r.bucket_graph_count
      << ",\"last_layer\":" << w.last_layer
      << ",\"last_reuse\":" << (w.last_reuse ? "true" : "false")
      << ",\"last_ragged_tokens\":" << r.last_ragged_tokens
      << ",\"last_ragged_assignments\":" << r.last_ragged_assignments
      << ",\"last_bucket_graphs\":" << r.last_bucket_graphs
      << ",\"peak_host_scratch_bytes\":" << r.peak_host_scratch_bytes
      << ",\"peak_device_staging_bytes\":" << r.peak_device_staging_bytes
      << ",\"gather_us\":" << r.gather_us
      << ",\"graph_us\":" << r.graph_us
      << ",\"scatter_us\":" << r.scatter_us
      << ",\"last_bucket_histogram\":\"" << r.last_bucket_histogram << "\"}";
    return o.str();
}
static void record_dispatch(int layer, bool reuse) {
    std::lock_guard<std::mutex> lk(g_witness_mu);
    if (reuse) { ++g_witness.reuse_count; } else { ++g_witness.mirror_count; }
    g_witness.last_layer = layer;
    g_witness.last_reuse = reuse;
}
static void record_ragged_metrics(int n_tokens, int n_assignments, int bucket_graphs,
                                  size_t peak_host_scratch, size_t peak_device_staging,
                                  double gather_us, double graph_us, double scatter_us,
                                  const std::string & histogram) {
    std::lock_guard<std::mutex> lk(g_witness_mu);
    ++g_ragged_witness.ragged_request_count;
    g_ragged_witness.bucket_graph_count += (uint64_t) bucket_graphs;
    g_ragged_witness.last_ragged_tokens = n_tokens;
    g_ragged_witness.last_ragged_assignments = n_assignments;
    g_ragged_witness.last_bucket_graphs = bucket_graphs;
    g_ragged_witness.peak_host_scratch_bytes =
        std::max(g_ragged_witness.peak_host_scratch_bytes, peak_host_scratch);
    g_ragged_witness.peak_device_staging_bytes =
        std::max(g_ragged_witness.peak_device_staging_bytes, peak_device_staging);
    g_ragged_witness.gather_us += gather_us;
    g_ragged_witness.graph_us += graph_us;
    g_ragged_witness.scatter_us += scatter_us;
    g_ragged_witness.last_bucket_histogram = histogram;
}

bool mirror_covers(const LayerTensors & lt, Activation act) {
    // todo-2-20g: the TRUE shape-tuple coverage predicate. The HAND MIRROR (compute_request's mirror
    // branch, kggml.cpp) computes exactly ONE tuple family: gated_separate {silu,gelu,relu,swiglu_oai}
    // (with/without per-component bias) or the ungated relu², with NO clamp, NO per-expert scale, and
    // NO fused gate_up. It has no op for those three axes — a shape carrying any of them is
    // mirror-UNCOVERED and must route to the reuse builder (which does drive them). So mirror_covers
    // subtracts exactly the mirror-lacking axes from the activation set:
    switch (act) {
        case Activation::Silu:
        case Activation::Gelu:
        case Activation::Relu:
        case Activation::SwigluOai:
        case Activation::ReluSqr:
            break;
        default:
            return false;   // an activation the mirror has no branch for
    }
    if (lt.gate_up != nullptr)   { return false; }   // gated_fused: the mirror is separate-only
    if (lt.has_scale)            { return false; }   // per-expert scale: the mirror has no scale mul
    if (lt.clamp_limit > 0.0f)   { return false; }   // SwiGLU clamp: the mirror has no clamp op
    return true;
}
bool select_reuse_path(const LayerTensors & lt, Activation act) {
    const char * f = std::getenv("FF_KGGML_FORCE_REUSE");
    const bool forced = f && f[0] == '1';
    return forced || !mirror_covers(lt, act);
}

// arch_to_llm_arch (above) is the authority; this public predicate exposes its DOMAIN (does the arch
// map to a reuse-drivable LLM_ARCH?) so reuse_can_compute + tests can query the boundary without the
// llm_arch type leaking into the public header (the no-llama-runtime boundary, SI-035).
bool arch_is_reuse_mappable(const std::string & source_arch) {
    llm_arch dummy; std::string why;
    return arch_to_llm_arch(source_arch, &dummy, &why);
}
// todo-2-20g gap-fix-2 (R1): the same predicate, surfacing the arch_to_llm_arch reason so the CACHE
// path (the third dispatch entry) fails loud with the SAME content as the direct path (names the arch +
// the allowlist + this todo). The HotExpertCache slab hit path (kcache compute_over_slabs) computes the
// neutral expert-FFN with NO arch guard — a prewarmed inadmissible-arch expert (llama4 weight-before-ffn
// or an unknown/typo arch) would serve a silent wrong compute on a cache HIT while the direct path
// fatals; the cache rejects such a set at init using this.
bool arch_is_reuse_mappable(const std::string & source_arch, std::string * why) {
    llm_arch dummy;
    return arch_to_llm_arch(source_arch, &dummy, why);
}

bool reuse_can_compute(const LayerTensors & lt, Activation act, const std::string & source_arch,
                       std::string * why) {
    // todo-2-20g FAIL-LOUD reuse boundary — generalized from 2-20f's qwen3moe-only guard to the REAL
    // tuple build_reuse_moe_graph now drives. Returns false (fail-loud) only for a tuple the reuse
    // builder genuinely cannot compute faithfully; clamp/scale/fused are ADMITTED axes here.
    // 0. SOURCE ARCH must map to a reuse-drivable LLM_ARCH (arch_to_llm_arch): every ff-split-admitted
    //    MoE arch maps to the neutral expert-FFN tuple EXCEPT llama4 (weight-before-ffn, S1 hazard) and
    //    an empty/unknown arch — those fail loud (never assume). deepseek4 maps through (raw_gate_upper).
    {
        llm_arch mapped;
        if (!arch_to_llm_arch(source_arch, &mapped, why)) { return false; }   // *why set by the mapper
        // clamp mode must match the arch-implied mode (else the reuse compute would diverge).
        if (lt.clamp_limit > 0.0f && lt.clamp_raw_gate != arch_implies_raw_gate(mapped)) {
            if (why) { *why = "swiglu_clamp_mode disagrees with the arch-implied clamp mode "
                              "(deepseek4=>raw_gate_upper, else activated_gate_upper)"; }
            return false;
        }
    }
    // 1. activation must map to a reuse op (build_reuse_moe_graph's switch).
    switch (act) {
        case Activation::Silu: case Activation::Gelu: case Activation::Relu:
        case Activation::SwigluOai: case Activation::ReluSqr: break;
        default:
            if (why) { *why = "activation has no reuse op mapping"; }
            return false;
    }
    // 2. LAYOUT consistency. gated_fused: exactly one gate_up (no separate gate), gated activation.
    //    ungated (relu²): no gate/gate_up. gated_separate: a gate tensor, gated activation.
    const bool ungated = activation_is_ungated(act);
    const bool fused   = (lt.gate_up != nullptr);
    if (fused) {
        if (ungated)          { if (why) { *why = "ungated (relu²) has no fused form"; } return false; }
        if (lt.gate != nullptr) { if (why) { *why = "gated_fused carries a separate gate tensor too"; } return false; }
    } else if (ungated) {
        if (lt.gate != nullptr) { if (why) { *why = "ungated (relu²) activation but a gate tensor is resident"; } return false; }
    } else {
        if (lt.gate == nullptr) { if (why) { *why = "gated_separate activation but no gate tensor resident"; } return false; }
    }
    // 3. the down (+ up unless fused) expert tensors the reuse builder drives must be present.
    if (lt.down == nullptr)              { if (why) { *why = "down expert tensor missing"; } return false; }
    if (!fused && lt.up == nullptr)      { if (why) { *why = "up expert tensor missing"; } return false; }
    return true;
}

} // namespace kggml
} // namespace ff
