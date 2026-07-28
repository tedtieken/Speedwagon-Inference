// SPDX-License-Identifier: MIT
// SCAFFOLDING (banked, not yet a deployed product path). The ff::kggml Q4 worker is "banked
// scaffolding" per the todo-23 AAR (built T23; exercised via bench-ff-kggml / run_profile), not
// the v0 deployed worker (python/ff_worker). (tech-debt C-7/C-8, 2026-07-08.)
// Speedwagon — ff_kggml: the head's OWN ggml-Q4 routed-expert-FFN kernel, but remote (T23).
//
// A zmq-FREE static lib (ggml public headers only, the ff_kcpp / bench-ff-kggml zero-fork-edit
// precedent): a RAW-quantized `.gguf_ff` expert-shard loader that assembles per-layer 3-D
// quantized tensors (NEVER dequantized to fp32 — that is the entire point; ff_kcpp's fp32 path
// is the disease being cured) + a per-request compute that MIRRORS the head's EXECUTED
// build_moe_ffn op path (llama-graph.cpp 2035-2219, the separate-gate/up qwen35moe path):
//   reshape_3d(act) -> mul_mat_id(up) · mul_mat_id(gate) -> swiglu_split -> mul_mat_id(down)
//   -> mul(weights) -> ascending slot-view adds.
// It is the K_ggml compute (bench-ff-kggml IS this kernel) generalized to n_tokens >= 1 and fed
// from the wire's SoA frames. NO wire/seam/Dispatcher change: the REOP request already carries
// the fp32 activation + token-major/rank-order SoA (token_idx / expert_id / weight) that ggml
// needs (reo-p §5; seam validate.cpp:141-162 builds it token-major then top-k rank).
//
// Faithfulness spec: hld D1 (kernel_variant: ggml-q4). Repack fidelity matches the head's own
// load reality (D-103 (byte-exact finding)) BY CONSTRUCTION: each tensor is probed against
// ggml's own repack decision (type+ISA+ne1; todo-2-4 gap-fix / issue-4) — Q4_K gate/up repack
// to q4_K_8x8 on AVX2; unsupported combos (Q6_K/Q5_K anywhere, Q8_0/IQ4_NL on x86) stay plain
// (D-139 (Q5_K load-unchanged), T24 inc-2).
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ff {
namespace kggml {

enum class BufferMode { Plain, Repack };

// ---- todo-2-3a (D-201 (kggml host-residency ABI)): CPU weight residency + page-cache disposition ----
// Applied at ExpertSet::load AFTER the weight buffers are populated (Pass 3) and BEFORE the set is
// published — so an mlock-required failure fails load() before the worker binds its socket. NOT
// "pin" (that name is the D-197 (pinned static-residency mode) roster-freeze ABI — integrator-caught collision). Eager mlock, NOT
// mlock2(ONFAULT). The SAME policy threads into HotExpertCache::cpu_experts_ (the CPU miss engine)
// via one process-global policy (set through the facade's ffkggml_set_residency) — never a second
// lock implementation.
enum class Residency {
    Legacy,           // default — residency-operation neutral (no prefault/mlock/fadvise); still
                      //           enumerates buffers + emits the additive witness line (A-F6)
    Prefault,         // one volatile read per page — explicit fault-in readiness, no lock
    MlockBestEffort,  // eager mlock; on failure WARN + record errno + PARTIAL, continue
    MlockRequired,    // eager mlock; on failure the load FAILS (before publish/bind)
};

inline const char * residency_name(Residency r) {
    switch (r) { case Residency::Legacy:          return "legacy";
                 case Residency::Prefault:        return "prefault";
                 case Residency::MlockBestEffort: return "mlock-best-effort";
                 case Residency::MlockRequired:   return "mlock-required"; }
    return "?";
}
inline bool parse_residency(const char * s, Residency * out) {
    if (!s) { return false; }
    if (std::strcmp(s, "legacy") == 0)            { *out = Residency::Legacy;          return true; }
    if (std::strcmp(s, "prefault") == 0)          { *out = Residency::Prefault;        return true; }
    if (std::strcmp(s, "mlock-best-effort") == 0) { *out = Residency::MlockBestEffort; return true; }
    if (std::strcmp(s, "mlock-required") == 0)    { *out = Residency::MlockRequired;   return true; }
    return false;
}

// The witness (lesson-5): captured so config is never the only evidence of what happened. Emitted
// on stderr and surfaced via describe/stats BEFORE _ready flips true.
struct ResidencyReport {
    Residency requested = Residency::Legacy;
    Residency effective = Residency::Legacy;   // Legacy when N/A (device lane) or the apply failed
    int    n_buffers = 0;          // CPU weight buffers enumerated
    size_t eligible_bytes = 0;     // Σ buffer sizes eligible for prefault/lock
    size_t prefaulted_bytes = 0;   // bytes touched (prefault)
    size_t locked_bytes = 0;       // bytes actually mlock'd
    long   vmlck_kb = -1;          // /proc/self/status VmLck sample after apply (kB); -1 if unread
    int    err_errno = 0;          // errno of the (last) mlock failure, else 0
    bool   partial = false;        // best-effort: locked < eligible
    bool   drop_after_load_requested = false;
    bool   drop_after_load_effective = false;   // false when overridden off (e.g. the 2-23 cache)
    size_t drop_bytes = 0;         // Σ shard bytes fadvise(DONTNEED)'d (advisory)
    double elapsed_us = 0.0;       // apply wall time
};

// Process-global residency policy (set once by the facade from FF_KGGML_RESIDENCY / the worker CLI;
// consulted by EVERY subsequent load — both the whole-set path and the cache's miss engine). The
// backend stays the single validation point; this is the mechanism it drives. Thread-safe.
struct ResidencyPolicy { Residency mode = Residency::Legacy; bool drop_after_load = false; };
void set_global_residency_policy(Residency mode, bool drop_after_load);
ResidencyPolicy get_global_residency_policy();

// Serialize a ResidencyReport to a compact JSON object (the describe/stats witness).
std::string residency_report_json(const ResidencyReport & r);

// todo-2-3a gap-fix-1 (A-F1): fault-in EVERY page overlapping [base, base+size) with one volatile
// read per covered page. `base` is 64-byte-aligned (ggml TENSOR_ALIGNMENT), NOT page-aligned, so a
// naive stride from base by page size MISSES the final page when base % pagesize != 0 — this touches
// the first byte, every interior page boundary, AND the last byte. Returns the covered byte count
// (== size: every covered page is now resident). Used by ExpertSet::load's prefault mode; exposed
// so the residency unit test can mincore-verify full coverage on a non-page-aligned multi-page buffer.
size_t prefault_range(void * base, size_t size);

// Apply one residency mode to an already-enumerated set of host buffer ranges. The helper owns the
// complete-accounting invariant: mlock-required stops further lock ATTEMPTS after the first failure,
// but still accounts every range. ExpertSet::load uses this exact primitive; the residency test drives
// it with two independent anonymous buffers so the no-mid-enumeration-break regression is ISA-neutral
// rather than depending on whether this CPU/build exposes a ggml repack buffer. `report` retains its
// caller-populated drop-after-load fields. Successfully locked ranges are appended for teardown.
bool apply_residency_ranges(Residency mode,
                            const std::vector<std::pair<void *, size_t>> & ranges,
                            ResidencyReport * report,
                            std::vector<std::pair<void *, size_t>> * locked_ranges);

// The post-routing gated-MoE activation the head EXECUTED (todo-2-4). The mirror graph
// dispatches to the byte-identical ggml op the head used at llama-graph.cpp:2127/2135/2151/2160:
//   Silu      -> ggml_swiglu_split   (silu(gate)*up; qwen*, deepseek*, mixtral, olmoe, ...)
//   Gelu      -> ggml_geglu_split    (gelu(gate)*up; grok/gemma4/bert — unit-verified, no
//                                     runnable-size gguf at b9867)
//   Relu      -> ggml_reglu_split    (relu(gate)*up; smallthinker)
//   SwigluOai -> ggml_swiglu_oai     (gpt-oss; llama-graph.cpp:2149-2153, α=1.702 limit=7.0
//                                     hardcoded; the shifted (u+1) branch — 2-20a). This op
//                                     PAIRS with the per-component expert-bias adds (below).
//   ReluSqr   -> ggml_relu + ggml_sqr (nemotron_h_moe; llama-graph.cpp:2160-2166, relu(x)² on
//                                     the UP projection, NO gate matmul at all — STRUCTURALLY
//                                     UNGATED, 2-20b). The fork ABORTS relu² if a gate is
//                                     supplied (:2161); the mirror mirrors that abort. This
//                                     activation IMPLIES ffn_layout=ungated (a 2-tensor {up,
//                                     down} shard); no bias, no gate, no clamp.
// Rides the artifact's speedwagon.activation_fn shard key — NO wire change (per-model
// static, not per-request). The fused/scale/clamp axes are DEFERRED and fail-fast-at-split
// (spec-arch-hld §3); they never reach this enum. Per-component expert BIASES are WIRED
// (2-20a) via LayerTensors::{gate,up,down}_b + has_bias. The UNGATED layout (2-20b) is wired
// via Activation::ReluSqr (gate tensor absent, LayerTensors::gate == nullptr).
enum class Activation { Silu, Gelu, Relu, SwigluOai, ReluSqr };

// Parse a speedwagon.activation_fn shard-key value; returns false on an unknown value.
inline bool parse_activation(const char * s, Activation * out) {
    if (!s) { return false; }
    if (std::strcmp(s, "silu") == 0)       { *out = Activation::Silu;      return true; }
    if (std::strcmp(s, "gelu") == 0)       { *out = Activation::Gelu;      return true; }
    if (std::strcmp(s, "relu") == 0)       { *out = Activation::Relu;      return true; }
    if (std::strcmp(s, "swiglu_oai") == 0) { *out = Activation::SwigluOai; return true; }
    if (std::strcmp(s, "relu_sqr") == 0)   { *out = Activation::ReluSqr;   return true; }
    return false;
}
inline const char * activation_name(Activation a) {
    switch (a) { case Activation::Silu:      return "silu";
                 case Activation::Gelu:      return "gelu";
                 case Activation::Relu:      return "relu";
                 case Activation::SwigluOai: return "swiglu_oai";
                 case Activation::ReluSqr:   return "relu_sqr"; }
    return "?";
}
// The UNGATED layouts have no gate matmul (Activation::ReluSqr today). A structurally
// ungated activation IMPLIES ffn_layout=ungated and forbids a gate/bias tensor.
inline bool activation_is_ungated(Activation a) { return a == Activation::ReluSqr; }

// One layer's three routed-expert weight tensors, resident (QUANTIZED) in a CPU buffer, plus the
// wire-id -> resident-slot map. gate/up are Q4_K [n_embd, n_ff, n_present]; down is the model's
// down-expert quant (3.5's Q6_K or 3.6-UD's Q5_K) [n_ff, n_embd, n_present]. The expert dimension
// (ne[2]) is ascending by expert id: the ff-split
// byte-verbatim contract makes the ascending concatenation of per-expert shard slabs byte-equal to
// the source model's 3-D slab (test group 4.1.1 re-proven at the consumer, U-1).
struct LayerTensors {
    ggml_tensor * gate = nullptr;   // NULL for the UNGATED layout (relu²; no gate matmul, 2-20b)
    ggml_tensor * up   = nullptr;
    ggml_tensor * down = nullptr;
    // 2-20a: per-component expert BIAS sidecars (SI-025), F32, [width, n_present] indexed by
    // resident slot for ggml_add_id. gate/up bias width = n_ff; down bias width = n_embd.
    // Present iff has_bias (uniform across the whole set, validated at load). The add is the
    // fork's ggml_add_id at llama-graph.cpp:2076/2092/2178 (gap-fix-1 G5 — up bias & gate bias
    // BEFORE the activation, down bias BEFORE the routing-weight multiply).
    ggml_tensor * gate_b = nullptr;
    ggml_tensor * up_b   = nullptr;
    ggml_tensor * down_b = nullptr;
    bool          has_bias = false;
    // ---- todo-2-20g: the shape axes the HAND MIRROR lacks, which the REUSE path (ff_build_moe_ffn)
    // handles. A layer carrying ANY of these is mirror-uncovered (mirror_covers==false) and
    // AUTO-ENGAGES the reuse builder — no FF_KGGML_FORCE_REUSE, no hand port. Admitted by the widened
    // resident loader (read_shard_specs); the mirror compute path never sees them (routed to reuse).
    //   gated_fused: ONE ffn_gate_up [n_embd, 2*n_ff, n_present] tensor (gate = NULL); ff-split v0v9
    //     §3.2.2 (first I cols gate, second I up). build_reuse_moe_graph passes it as gate_up_exps.
    ggml_tensor * gate_up = nullptr;
    //   per-expert SCALE sidecars (ff-split v0v9 §3.2.2, gated_separate/ungated only): F32 [n_present]
    //     per-expert scalars, applied inside ff_build_moe_ffn's mm_id (up_exps_s/gate_exps_s/down_exps_s
    //     -> build_lora_mm_id's w_s branch). Present iff has_scale (uniform across the set).
    ggml_tensor * gate_s = nullptr;
    ggml_tensor * up_s   = nullptr;
    ggml_tensor * down_s = nullptr;
    bool          has_scale = false;
    //   per-layer SwiGLU CLAMP (SI-028, reserved axis; legal for gated_separate+silu). clamp_limit>0
    //     engages ff_build_moe_ffn's clamp branch (il>=0); clamp_raw_gate selects the mode the arch
    //     implies (raw_gate_upper=deepseek4 vs activated_gate_upper=else). 0 == absent.
    float         clamp_limit    = 0.0f;
    bool          clamp_raw_gate = false;
    int           n_present = 0;
    // slot_of_expert[wire_expert_id] = index into ne[2], or -1 if not resident. Dense over
    // [0, n_experts_total) so an id with no slot is a structural backend-error (matches kcpp).
    std::vector<int32_t> slot_of_expert;
};

// A loaded, quantized-resident expert set assembled from `.gguf_ff` shards. Owns its ggml
// contexts + backend buffers via a shared State so the Handler (which copies) shares one owner and
// the resources free exactly once. Copyable/movable; NOT thread-safe to mutate (load-once).
class ExpertSet {
public:
    ExpertSet() = default;

    // Assemble per-layer 3-D quantized tensors from the (layer, expert) shard set under `root`
    // (model-layer-{L}-expert-{E}.{quant_tag}.gguf_ff). Reads each shard RAW (gguf no_alloc
    // metadata + targeted byte read; NO dequant), validates the speedwagon.* keys as kcpp does,
    // byte-concatenates the present experts' slabs in ASCENDING expert order per (layer, tensor),
    // and writes each 3-D tensor with one full-tensor ggml_backend_tensor_set. `mode == Repack`
    // routes a tensor through ggml_backend_cpu_repack_buffer_type() only when a PROBE of ggml's
    // own repack decision (type + ISA + ne1; todo-2-4 gap-fix / issue-4) confirms a kernel
    // exists — unsupported combos (Q6_K/Q5_K anywhere; Q8_0/IQ4_NL on x86) stay plain, the
    // head's D-103 (byte-exact finding) reality by construction (D-139 (Q5_K load-unchanged));
    // if no repack path exists at all it WARNs, records repack_available()==false, and falls
    // back to plain (declared, never silent).
    // Returns false + *err on the first structural failure.
    bool load(const std::string & root, const std::string & quant_tag,
              const std::vector<std::pair<int, int>> & pairs,
              BufferMode mode, std::string * err);

    // todo-2-6 (D-b1): DEVICE-parametrized load through ggml's own device registry
    // (ggml_backend_dev_by_name -> ggml_backend_dev_buffer_type), one code path for every
    // device — never per-device #ifdef siblings. `device == nullptr || "CPU"` is EXACTLY the
    // existing CPU path (the 5-arg overload above delegates here; repack probe intact,
    // byte-preserving — G-BYTE V-b1.3 pins it). Otherwise: weights land PLAIN in the named
    // device's buffer type (repack is a ggml-CPU concept — N/A-by-construction on device
    // lanes, DECLARED via repack_available()==false, D-b4); an op-support PROBE
    // (ggml_backend_dev_supports_op over the mirror's actual op set on the actual tensor
    // types) runs at load and fails STRUCTURALLY naming the first unsupported op (D-b2 —
    // never a silent CPU fallback); a VRAM-OOM alloc failure is a structural error (D-b3).
    bool load(const std::string & root, const std::string & quant_tag,
              const std::vector<std::pair<int, int>> & pairs,
              BufferMode mode, const char * device, std::string * err);

    // todo-2-3a: the residency witness for this set. An EMPTY record when unloaded; effective=Legacy
    // for a device lane (residency N/A) or a legacy policy — but a legacy policy still enumerates the
    // CPU buffers (real n_buffers/eligible, locked/prefaulted 0; A-F6). Valid until the set is destroyed.
    const ResidencyReport & residency_report() const;
    // Allocator-real resident CPU bytes (Σ ggml_backend_buffer_get_size over the weight buffers) —
    // the honest footprint where repack/alignment diverge from Σ ggml_nbytes. 0 when unloaded.
    size_t nbytes_resident_alloc() const;
    // The HotExpertCache overrides drop-after-load OFF (its mover re-reads raw shards — dropping
    // would turn every promotion into storage I/O). Set BEFORE load(); no effect on mlock/prefault.
    // Default: drop allowed (honors the global policy). (todo-2-3a §3c mode-awareness.)
    void set_drop_after_load_allowed(bool b) { drop_allowed_ = b; }

    // todo-2-28 gap-fix-1 (G1): pluggable shard PAYLOAD reader. When set (BEFORE load(), the
    // set_drop_after_load_allowed pattern — an instance knob, no process-global), Pass 3 reads each
    // tensor payload range through it instead of fopen+fread. The HotExpertCache sets a
    // tier_io-backed reader on its RAM-tier single-expert loads so the NVMe capacity tier's serves
    // route through the engineered reader (O_DIRECT + io_engine witness honored). Byte-identity is
    // the R-URING-BYTES contract; the reader path skips the drop-after-load fadvise (the cache
    // disallows drop on those loads anyway). Null (default) = the legacy fopen/fread path,
    // byte-untouched (config 1 and every non-cache load are unaffected).
    using PayloadReader = std::function<bool(const std::string & path, size_t offset,
                                             void * dst, size_t nbytes, std::string * err)>;
    void set_payload_reader(PayloadReader r) { payload_reader_ = std::move(r); }

    int    hidden() const { return st_ ? st_->hidden : 0; }
    int    inter()  const { return st_ ? st_->inter  : 0; }
    // The post-routing activation the head executed (from speedwagon.activation_fn,
    // uniformity-validated across the set at load). Silu when unloaded (harmless default).
    Activation activation() const { return st_ ? st_->act : Activation::Silu; }
    // 2-20a: whether the loaded set carries per-component expert biases (uniform across the
    // set). False when unloaded or for a no-bias arch. The cache path rejects a bias set.
    bool   has_bias() const { return st_ ? st_->has_bias : false; }
    // todo-2-20g gap-fix-2 (R2): whether ANY layer carries per-expert scale sidecars / a SwiGLU clamp
    // (set-wide OR/max aggregates, uniform PER LAYER at load). The GPU-slab cache hit path carries
    // gate/up/down weights only, so it does NOT honor scale/clamp — the cache rejects such a set at init
    // (a hit would silently miscompute; the non-cache compute_request path serves them correctly).
    bool   has_scale() const { return st_ ? st_->set_scale : false; }
    bool   has_clamp() const { return st_ ? (st_->set_clamp > 0.0f) : false; }
    int    n_experts_total() const { return st_ ? st_->n_experts_total : 0; }
    size_t nbytes_resident() const { return st_ ? st_->nbytes_resident : 0; }
    bool   repack_available() const { return st_ ? st_->repack_available : false; }
    BufferMode buffer_mode() const { return st_ ? st_->mode : BufferMode::Plain; }
    bool   empty() const { return !st_ || st_->layers.empty(); }
    // todo-2-6: the registry name of the device the weights are resident on ("CPU" for the
    // legacy path). describe-support for the facade's ffkggml_device().
    const char * device() const { return st_ ? st_->device_name.c_str() : "CPU"; }
    // todo-2-20f gap-fix-2 (R1): the SOURCE model architecture the shards were cut from
    // (general.architecture, uniform across the set — validated at load). Empty string when no
    // shard carried the key or the set is unloaded. The reuse FAIL-LOUD guard gates the reuse
    // SELECTION on this VALIDATED family (never a silent wrong-reuse of a non-qwen3moe-family arch).
    const char * source_arch() const { return st_ ? st_->source_arch.c_str() : ""; }

    std::vector<int> layers() const;                 // ascending
    const LayerTensors * get(int layer) const;

    // U-1 support: read the resident bytes of one layer tensor back into `out` (PLAIN buffers only
    // — repack layouts are not round-trippable via tensor_get). which: 0=gate,1=up,2=down.
    // Returns false + *err if the layer is absent or the tensor lives in a repack buffer.
    bool debug_read_layer_bytes(int layer, int which, std::vector<uint8_t> * out,
                                std::string * err) const;

private:
    struct State {
        ggml_context * wctx_plain  = nullptr;
        ggml_context * wctx_repack = nullptr;
        ggml_backend_buffer_t wbuf_plain  = nullptr;
        ggml_backend_buffer_t wbuf_repack = nullptr;
        std::map<int, LayerTensors> layers;
        int    hidden = 0;
        int    inter  = 0;
        Activation act = Activation::Silu;   // todo-2-4: from speedwagon.activation_fn (required, uniform)
        std::string source_arch;      // todo-2-20f gap-fix-2 (R1): the shard's general.architecture
                                      // (the SOURCE model arch the split was cut from), uniform across
                                      // the set (validated at load). Empty when no shard carried the
                                      // key. The reuse FAIL-LOUD guard gates on this validated family.
        std::string metadata_ns;      // SI-056/D-337 (metadata namespace dual-read window): the set's metadata namespace, taken from the first
                                      // shard; every shard must match (one-namespace-per-artifact-SET).
        bool   has_bias = false;      // 2-20a: per-component expert biases present. todo-2-20g gap-fix-1
                                      // (G5): now the "ANY LAYER carries bias" OR-aggregate (bias is
                                      // uniform PER LAYER, not per set); the per-layer truth lives on
                                      // each LayerTensors::has_bias. Drives the has_bias() accessor + the
                                      // HotExpertCache bias guard (conservative: reject if any layer has bias).
        // todo-2-20g: the widened axes. gap-fix-1 (G5): these are now the set-wide OR/max AGGREGATES
        // (any-layer summaries) — the axes are validated uniform PER LAYER at load and the per-layer
        // LayerTensors carry the truth that gates mirror_covers -> reuse auto-engage. A spec-valid mixed
        // model (a scale-bearing layer beside a plain one; per-layer clamp limits) loads (ff-split v0v9 §3.2.2).
        bool   set_fused = false;     // any layer is gated_fused (ffn_gate_up)
        bool   set_scale = false;     // any layer carries per-expert scale sidecars
        float  set_clamp = 0.0f;      // max per-layer SwiGLU clamp limit (0 == no layer clamps)
        bool   set_clamp_raw = false; // clamp mode of the max-clamp layer (raw_gate_upper vs activated_gate_upper)
        int    n_experts_total = 0;   // per-layer expert count declared by the head topology
        size_t nbytes_resident = 0;
        bool   repack_available = false;
        BufferMode mode = BufferMode::Plain;
        std::string device_name = "CPU";     // todo-2-6 (D-b1): registry device the weights live on
        // todo-2-3a (D-201 (kggml host-residency ABI)): residency witness + the mlock'd ranges (munlock'd exactly once in
        // ~State, BEFORE the backend buffers are freed — explicit unlock at teardown).
        ResidencyReport residency;
        std::vector<std::pair<void *, size_t>> locked_ranges;
        ~State();
    };
    std::shared_ptr<State> st_;
    bool drop_allowed_ = true;   // todo-2-3a: HotExpertCache sets false before load (mover re-reads)
    PayloadReader payload_reader_;   // todo-2-28 G1: tier_io routing for RAM-tier loads (null = legacy)
};

// Persistent compute state (one CPU backend + one graph allocator), worker-lifetime. Separated
// from ExpertSet (weights) per hld D1.b: the graph is rebuilt per request (shape varies with
// n_tokens) but the backend/gallocr persist. Move-only; the Handler holds it via shared_ptr.
struct Compute {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc  = nullptr;
    Compute() = default;
    explicit Compute(int num_threads);
    // todo-2-6 (D-b1): device-parametrized compute state via the ggml device registry.
    // `device == nullptr || "CPU"` reproduces the existing CPU ctor exactly (n_threads
    // applied); otherwise ggml_backend_dev_by_name -> ggml_backend_dev_init and n_threads
    // is a CPU-only knob, IGNORED with a declared stderr note (D-b1). An unknown device
    // name leaves ok()==false (the facade renders that as a structural error).
    Compute(const char * device, int num_threads);
    ~Compute();
    Compute(const Compute &) = delete;
    Compute & operator=(const Compute &) = delete;
    Compute(Compute && o) noexcept : backend(o.backend), galloc(o.galloc) { o.backend=nullptr; o.galloc=nullptr; }
    // Move-assignment (todo-2-23: HotExpertCache assigns device-parametrized Compute members
    // after construction). Frees any held handles, then steals o's — additive, byte-preserving.
    Compute & operator=(Compute && o) noexcept {
        if (this != &o) {
            if (galloc)  { ggml_gallocr_free(galloc); }
            if (backend) { ggml_backend_free(backend); }
            backend = o.backend; galloc = o.galloc; o.backend = nullptr; o.galloc = nullptr;
        }
        return *this;
    }
    bool ok() const { return backend && galloc; }
};

// Handle ONE expert_compute request. Inputs are the (already-validated) wire frames:
// activation fp32 [hidden x n_tokens] and token-major/rank-order COO/SoA assignments. This
// routine defensively revalidates bounds, ordering, finite weights, resident expert mapping,
// and duplicate (token,expert) pairs. Uniform positive-k requests execute the existing one-graph
// path directly. Ragged requests bucket positive-count tokens by exact local k, gather and execute
// that same uniform graph per bucket, then scatter complete rows into one full [n_tokens,hidden]
// owner partial. Rows with no local assignments remain exact positive zero. No pass type is inferred.
// `out` must hold n_tokens*hidden fp32 values and is caller-owned.
bool compute_request(const ExpertSet & experts, Compute & compute,
                     int layer_idx, const float * activation, int n_tokens, int hidden,
                     const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
                     int n_assignments, float * out, std::string * err);

// todo-2-38: additive, request-scoped native phase markers. Profiling is disabled by
// default and adds no clock calls to compute_request(). The Receiver enables it only for
// the selected warmed decode request, then reads the last profile on the same thread.
struct ComputeProfile {
    int64_t setup_start_ns   = 0;
    int64_t setup_end_ns     = 0;
    int64_t compute_start_ns = 0;
    int64_t compute_end_ns   = 0;
    int64_t output_start_ns  = 0;
    int64_t output_end_ns    = 0;
};
void set_compute_profile_enabled(bool enabled);
bool last_compute_profile(ComputeProfile * out);

// ---- todo-2-20c (D-218 (fused ffn_gate_up enabler)): the fused-expert compute EXTENSION POINT (ff-split v0v9 §3.2 /
// expert_backend v0v5 §2 line 203; SI-027 carry-fused Option A) ------------------------------
//
// Build the `gated_fused` MoE subgraph, MIRRORING the fork's gate_up_exps path op-for-op
// (llama-graph.cpp:2047-2179, the `if (gate_up_exps)` branch): ONE ggml_mul_mat_id on the fused
// `[n_embd, 2*n_ff]` expert tensor -> TWO ne[0]-views (first n_ff rows = gate, second n_ff = up;
// the split is on the MATMUL OUTPUT, never on the weight bytes — carry-fused) -> the model's gated
// activation (swiglu/geglu/reglu split, or swiglu_oai) -> down mul_mat_id -> routing-weight combine.
//
// THIS is the clean seam a future device-specific bespoke fused kernel REPLACES (kernel-ratchet law,
// todo-2-6: naive -> steal-ggml -> tested drop-in -> bespoke LAST). The byte-exact oracle
// (test-ff-kggml-fused) drives this function directly and asserts fused-path == separate-path on the
// SAME weights (gate=gate_up[:, :n_ff], up=gate_up[:, n_ff:]) — the exact correctness gate a future
// fused kernel is validated against. Fused sidecars (bias/scale) are FORBIDDEN (§3.2), so none are
// taken. `relu_sqr` is structurally ungated and ABORTS here (the fork GGML_ABORTs a gated squared relu).
//
// Tensor contract (ggml ne, innermost-first): gate_up [n_embd, 2*n_ff, n_present]; down
// [n_ff, n_embd, n_present]; cur [n_embd, 1, n_tokens] (input); ids [k, n_tokens] i32 (wire id ->
// resident slot); wsel [1, k, n_tokens] f32 (routing weights, rank order). Returns the built
// [n_embd, n_tokens] contiguous moe-output node (an unallocated graph node in `ctx`), or nullptr +
// *err. The caller owns graph alloc/compute (so a bespoke kernel can be swapped under the same seam).
ggml_tensor * build_fused_moe_graph(ggml_context * ctx, ggml_tensor * gate_up, ggml_tensor * down,
                                    ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel,
                                    Activation act, int n_embd, int k, int n_tokens, std::string * err);

// ---- todo-2-20f (SI-035): the REUSE fallback — the fork's OWN builder, remote ---------------
//
// Instead of hand-mirroring each new upstream MoE-FFN branch into build_moe_graph, the worker can
// REUSE the fork's extracted builder ff_build_moe_ffn (cpp/ff_llama.cpp/src/llama-graph-moe.{h,cpp},
// linked into libffkggml WITHOUT LLAMA_SPEEDWAGON — pure ggml, no seam/llama-runtime symbol). The
// routing already ran on the head, so we inject the wire's final weights (wsel) + selected experts
// (slot-remapped ids) as ff_build_moe_ffn's `weights_in`/`selected_experts_in` bypass and it runs
// ONLY the expert-FFN compute — the same op path the hand mirror builds, so the two are BYTE-EXACT
// (the 2-20f A/B oracle proves it).
//
// SCOPE (todo-2-20f DOWNSCOPE, human ruling 2026-07-16 — G1). This is a VALIDATED single-family
// reuse path, NOT a universal auto-fallback: build_reuse_moe_graph hardcodes the qwen3moe-family
// neutral MoE shape (separate gate/up/down tensors, no clamp, null per-expert scales, softmax
// gating, no expert-grouping) and handles the v0 loadable activation set {silu,gelu,relu,
// swiglu_oai,relu_sqr} with/without per-component bias. It is engaged for a covered shape via
// FF_KGGML_FORCE_REUSE=1 (the A/B + engine-rung vehicle). A shape it CANNOT faithfully compute must
// FAIL LOUD (reuse_can_compute, below) — never a silent wrong compute. The earlier "a new
// architecture is supported the moment upstream is" claim is FALSE as built and is RETIRED: the TRUE
// shape-aware universal reuse (arbitrary arch/layout/clamp/scale, auto-engage on an uncovered shape)
// is todo-2-20g. The tuned hand mirror stays the DEFAULT for covered shapes (perf parity is not yet
// established — 2-20f records a warm dev-CPU-small-shape datum, does not pre-judge retirement).
//
// Contract mirrors build_fused_moe_graph, but ff_build_moe_ffn expands into the graph as it builds,
// so the caller MUST pass the `gf` it will compute. `cur` is [n_embd, n_tokens] (2-D — the builder
// reshapes to [n_embd,1,n_tokens] internally, as the fork method does). Bias sidecars ride
// lt->{gate,up,down}_b when lt->has_bias. Returns the [n_embd, n_tokens] moe-output node or nullptr+err.
// todo-2-20g: `source_arch` is now REQUIRED — it selects the LLM_ARCH the reuse builder drives (clamp
// MODE + the weight-before-ffn guard; see arch_to_llm_arch in kggml.cpp) and gates the fail-loud
// boundary. The builder reads lt->gate_up (fused), lt->{gate,up,down}_s (scale), lt->clamp_limit
// (clamp) and passes them through ff_build_moe_ffn, so an admitted clamp/scale/fused shape computes
// through the SAME builder the head uses (the TRUE shape-aware universal). Returns the [n_embd,
// n_tokens] moe-output node or nullptr+err (fail-loud on an unmappable arch — e.g. llama4).
ggml_tensor * build_reuse_moe_graph(ggml_context * ctx, ggml_cgraph * gf, const LayerTensors * lt,
                                    ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel,
                                    Activation act, const std::string & source_arch,
                                    int n_embd, int k, int n_tokens, std::string * err);

// ---- todo-2-28 gap-fix-4 (CLASS FIX 2 — validator-by-reuse) --------------------------------
// The single-shard spec probe: runs the LOADER'S OWN shard parse/validation routine
// (read_shard_specs — the same code ExpertSet::load runs per shard) on ONE shard and returns the
// parsed surface. Acceptance semantics are the loader's BY CONSTRUCTION — schema {1,2}, the v1
// omitted-layout -> gated_separate defaulting, the closed-world tensor inventory, clamp legality,
// bias/scale admission, activation/layout agreement — because it IS the loader's routine, not a
// re-enumeration (the 2-20f lesson: reuse the authority, don't mirror it). The HotExpertCache's
// cold-shard validator calls this and then compares the parsed spec against its recorded layer
// spec; parity with config-1 behavior holds in both directions by construction.
struct ShardSpecSummary {
    uint32_t hidden = 0, inter = 0;
    Activation act = Activation::Silu;
    std::string arch;                        // empty when the shard carries no general.architecture
    bool  has_bias = false;                  // ffn_{gate,up,down}_bias sidecars (loader-admitted axis)
    bool  has_scale = false;                 // ffn_{gate,up,down}_scale sidecars (loader-admitted axis)
    bool  is_fused = false;                  // gated_fused layout (single ffn_gate_up)
    bool  is_ungated = false;                // ungated layout (no gate; relu_sqr)
    float clamp_limit = 0.0f;                // speedwagon.swiglu_clamp (0 == absent)
    // per-component {ggml_type, ne0, ne1} for gate/up/down (valid for the gated_separate layout)
    int gtype = -1, utype = -1, dtype = -1;
    int64_t gne0 = 0, gne1 = 0, une0 = 0, une1 = 0, dne0 = 0, dne1 = 0;
    // layer/expert identity keys (optional in the loader; present flags via sentinel-detection)
    bool has_layer_idx = false, has_expert_id = false;
    uint32_t layer_idx = 0, expert_id = 0;
};
// false + *err = the shard fails the loader's OWN acceptance (the same error text the full load
// would produce for this shard). true = the loader would accept it; *out carries the parsed spec.
bool probe_shard_spec(const std::string & path, ShardSpecSummary * out, std::string * err);

// Dispatch witness (lesson-5: never silent). Which compute path served a request is recorded and
// observable. It crosses the C ABI via ffkggml_dispatch_witness_json (ff/ffkggml_capi.h, G3) so the
// stats/describe surface AND the 2-20f coverage test both read it — the "never silent" claim is TRUE
// through the boundary the claim names, not only in C++.
struct DispatchWitness {
    uint64_t mirror_count = 0;   // requests served by the hand mirror (build_moe_graph)
    uint64_t reuse_count  = 0;   // requests served by the reuse fallback (ff_build_moe_ffn)
    int      last_layer   = -1;  // layer of the most recent request
    bool     last_reuse   = false;
};
DispatchWitness dispatch_witness();          // thread-safe snapshot
void            reset_dispatch_witness();     // test hook
std::string     dispatch_witness_json();      // compact JSON snapshot (the C ABI / describe surface)

// ---- todo-2-20g: the TRUE shape-aware coverage predicate + fail-loud boundary ------------------
//
// The dispatch decision keys on the REAL shape tuple, not activation alone (2-20f's G1 defect):
//   (source arch family) x (layout: gated_separate | gated_fused | ungated) x clamp x per-expert
//   scale x bias mode x activation.
// mirror_covers(lt, act) is TRUE only for the tuple the HAND MIRROR (build_moe_graph, kggml.cpp)
// actually computes: gated_separate {silu,gelu,relu,swiglu_oai}(+bias) or ungated relu_sqr, with NO
// clamp, NO per-expert scale, NO fused layout. A shape carrying clamp / scale / a fused gate_up is
// mirror-UNCOVERED (false) — the mirror has no op for those axes.
//
// select_reuse_path(lt, act) = FF_KGGML_FORCE_REUSE || !mirror_covers(lt, act). So:
//   * mirror-covered  -> mirror (the tuned default; "seam on both sides" keeps the mirror for what it
//     covers unless FORCE_REUSE overrides for the A/B rung).
//   * mirror-UNCOVERED -> reuse AUTO-ENGAGES (no force, no hand port) IF reuse_can_compute; else the
//     NEITHER case FAILS LOUD (below). This is the contract 2-20f retracted, now made real: a shape
//     the mirror lacks routes to the fork's own builder the moment the loader admits it.
// Callable so tests can assert the policy.
bool mirror_covers(const LayerTensors & lt, Activation act);   // true only for the hand-mirror tuple
bool select_reuse_path(const LayerTensors & lt, Activation act);  // FORCE_REUSE || !mirror_covers

// The FAIL-LOUD reuse boundary (G1, generalized in 2-20g). Returns true iff build_reuse_moe_graph can
// FAITHFULLY compute this layer's tuple:
//   * SOURCE ARCH maps to a reuse-drivable LLM_ARCH (arch_is_reuse_mappable / arch_to_llm_arch). The
//     ff-split source_check.py ADMITS many MoE families; the reuse builder drives the neutral
//     separate/fused/ungated tuple for all of them EXCEPT the two whose EXPERT-FFN compute is
//     arch-special: LLAMA4 (weight-before-ffn, S1 hazard, v0-excluded) FAILS LOUD; DEEPSEEK4 maps
//     through for its raw_gate_upper clamp mode. An unknown/empty arch is fail-loud (never assume).
//   * ACTIVATION has a reuse op mapping; LAYOUT is consistent (gate present for a gated activation and
//     a separate layout; gate absent for ungated relu_sqr; a fused gate_up for gated_fused); {up,down}
//     (or gate_up+down) present. Clamp/scale/bias are ADMITTED axes (the reuse builder handles them),
//     not rejections.
// compute_request calls this before building the reuse graph: reuse selected + !reuse_can_compute =>
// FATAL (never a silent wrong path).
bool arch_is_reuse_mappable(const std::string & source_arch);   // arch maps to a reuse-drivable LLM_ARCH
// todo-2-20g gap-fix-2 (R1): same predicate + the fail-loud reason (for the cache path's arch guard).
bool arch_is_reuse_mappable(const std::string & source_arch, std::string * why);
bool reuse_can_compute(const LayerTensors & lt, Activation act, const std::string & source_arch,
                       std::string * why);

} // namespace kggml
} // namespace ff
