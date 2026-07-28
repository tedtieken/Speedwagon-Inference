// SPDX-License-Identifier: MIT
// libffkggml — a thin extern "C" facade over ff::kggml (todo-2-15, shape (a)).
//
// Productizes the head's OWN ggml-Q4 routed-expert kernel (ff::kggml, T23 "banked
// scaffolding") so the packaged Python ff-worker can HOST it in-process via ctypes and
// register it as backend kind `ggml_cpu` in ff_backends.BACKENDS — the
// D-122 (startup BACKENDS-registry dispatch) point, previously N/A-declared. This header
// defines an opaque-handle C ABI
// over ff::kggml::ExpertSet / Compute / compute_request; the shared library
// (libffkggml.so, a SHARED CMake target linking ff_kggml + ggml) is loaded from
// python/ff_backends/ggml_cpu via ctypes. ZERO fork edits: this facade lives in cpp/ff/
// (NOT cpp/ff_llama.cpp/), and is zmq-FREE (ggml headers only, the ff_kggml precedent).
//
// Contract fidelity (spec-arch-hld §3.1):
//   * ffkggml_compute is a straight pass-through to ff::kggml::compute_request — the SoA
//     wire frames the Python receiver already deserializes (fp32 activation [hidden x
//     n_tokens] row-major, token-major/rank-order SoA token_idx/expert_id/weight) are
//     handed as raw pointers. No dense<->SoA translation; numerically transparent (the
//     U-FACADE ctest proves bit-identity vs a direct compute_request call).
//   * The `out` buffer is caller-owned (Receiver-owned): compute writes n_tokens*hidden
//     fp32 in place, never allocates.
//   * Structural errors return nonzero + a message in errbuf (never throw across the ABI).
//
// The wire carries token_idx/expert_id as u32; the Python receiver stores them as int32
// (validated non-negative), whose bit pattern is identical to u32 for valid values — so
// the caller passes the int32 buffer address reinterpreted as const uint32_t*.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ffkggml_set ffkggml_set;   // wraps ff::kggml::ExpertSet
typedef struct ffkggml_ctx ffkggml_ctx;   // wraps ff::kggml::Compute

// Assemble the (layer, expert) shard set under `root` into per-layer 3-D quantized tensors.
// `layers`/`experts` are parallel arrays of length `n_pairs`. `quant_tag` is the shard
// filename quant suffix (e.g. "q4_k_m"). `repack != 0` routes tensors whose (type, ISA, ne1)
// ggml's own repack decision supports (probe, todo-2-4 gap-fix / issue-4) through the head's
// online-repack buffer type (the deployed/measured default, D-103 (byte-exact finding));
// repack == 0 keeps plain buffers. On success returns a non-NULL handle; on any structural
// failure returns NULL and writes a message into errbuf (NUL-terminated, up to errlen-1).
ffkggml_set* ffkggml_load(const char* root, const char* quant_tag,
                          const int32_t* layers, const int32_t* experts, int n_pairs,
                          int repack, char* errbuf, int errlen);

// todo-2-6 (D-b5, ADDITIVE — every existing symbol byte-compatible): device-parametrized
// load through ggml's device registry (D-b1). `device == NULL || "CPU"` is EXACTLY
// ffkggml_load (repack honored); otherwise weights land PLAIN in the named device's buffer
// (repack N/A-by-construction on device lanes, D-b4 — the repack arg is ignored with a
// declared stderr note), the mirror's op set is PROBED on the device at load (D-b2,
// structural fail naming the first unsupported op), and a VRAM-OOM alloc is structural
// (D-b3, whole-set-or-fail). Registry names: "CUDA0", "Vulkan0", ... (ggml's own).
ffkggml_set* ffkggml_load_dev(const char* root, const char* quant_tag,
                              const int32_t* layers, const int32_t* experts, int n_pairs,
                              int repack, const char* device, char* errbuf, int errlen);

// describe()-support introspection over a loaded set (all const, no compute).
int   ffkggml_hidden(const ffkggml_set* set);            // n_embd (hidden_size), 0 if null
int   ffkggml_inter(const ffkggml_set* set);             // ffn_intermediate_size, 0 if null
int64_t ffkggml_nbytes_resident(const ffkggml_set* set); // Σ quantized resident bytes
int   ffkggml_repack_available(const ffkggml_set* set);  // 1 if a repack path existed, else 0
// The loaded set's post-routing activation (todo-2-4), enum-coded: 0=silu, 1=gelu, 2=relu;
// -1 for a null handle. Lets the Python ggml_cpu backend cross-check the artifact's
// activation against swarm ModelMetadata.activation_fn (additive; no ABI break).
int   ffkggml_activation_fn(const ffkggml_set* set);
// todo-2-6: the registry name of the device the set's weights are resident on ("CPU" for
// the legacy path; "CUDA0"/"Vulkan0"/... for device lanes). Pointer owned by the set —
// valid until ffkggml_free. NULL handle => "CPU" (harmless default, matches the class).
const char* ffkggml_device(const ffkggml_set* set);

// Enumerate the resident (layer, expert_id) pairs (ascending by layer, then expert_id).
// Returns the TOTAL count of resident pairs. If cap >= that count, out_layers/out_experts
// (parallel, caller-allocated, length >= cap) are filled; otherwise nothing is written and
// the caller re-calls with a large enough cap (call once with cap==0 to size the buffer).
int   ffkggml_loaded_pairs(const ffkggml_set* set,
                           int32_t* out_layers, int32_t* out_experts, int cap);

// Persistent per-worker compute state (one CPU backend + graph allocator). Reused across
// requests (the graph is rebuilt per request as n_tokens varies; the backend persists).
ffkggml_ctx* ffkggml_ctx_new(int num_threads);
void  ffkggml_ctx_free(ffkggml_ctx* ctx);

// todo-2-6 (D-b5): device-parametrized compute state. `device == NULL || "CPU"` is EXACTLY
// ffkggml_ctx_new (num_threads applied); otherwise the backend comes from the registry and
// num_threads is a CPU-only knob (ignored, declared on stderr — D-b1). Unknown device =>
// NULL (structural; the registry's device list is printed on stderr by the resolver).
ffkggml_ctx* ffkggml_ctx_new_dev(const char* device, int num_threads);

// Handle ONE expert_compute request — a pass-through to ff::kggml::compute_request. Writes
// n_tokens*hidden fp32 into `out` (row-major [token][hidden], caller-owned). Returns 0 on
// success; nonzero + a message in errbuf on a structural error (an error frame at the wire).
int   ffkggml_compute(const ffkggml_set* set, ffkggml_ctx* ctx, int layer_idx,
                      const float* activation, int n_tokens, int hidden,
                      const uint32_t* token_idx, const uint32_t* expert_id,
                      const float* weight, int n_assignments,
                      float* out, char* errbuf, int errlen);

// todo-2-38: additive request-scoped native phase timing. Existing compute ABI is
// unchanged. Enable immediately before one selected ffkggml_compute call, then read
// the same thread's last successful profile and disable. Timestamps are
// CLOCK_MONOTONIC_RAW nanoseconds.
typedef struct ffkggml_compute_profile {
    int64_t setup_start_ns;
    int64_t setup_end_ns;
    int64_t compute_start_ns;
    int64_t compute_end_ns;
    int64_t output_start_ns;
    int64_t output_end_ns;
} ffkggml_compute_profile;
void  ffkggml_compute_profile_enable(int enabled);
int   ffkggml_compute_profile_last(ffkggml_compute_profile* out);

void  ffkggml_free(ffkggml_set* set);

// ---------------------------------------------------------------------------
// todo-2-23 (D-173 (additive cache C ABI), ADDITIVE — every symbol above byte-compatible): the per-layer
// hot-expert VRAM cache handle. A SEPARATE opaque handle (NOT an overload of the
// load-once ffkggml_set), wrapping ff::kggml::HotExpertCache. ABI guards on day one
// (null/range/overflow); no exception crosses C; ffkggml_cache_free JOINS the mover.
// See ff/kcache.h and _sahltt/todos/todo-2-23/spec-arch-hld.md §8.
// ---------------------------------------------------------------------------
typedef struct ffkggml_cache ffkggml_cache;   // wraps ff::kggml::HotExpertCache

// Bring up a cache over the (layers[i], experts[i]) set under `root` (quant `quant_tag`) on
// `device` (NULL/"CPU" runs the whole cache on CPU for the hermetic unit tier; "CUDA0"/... a
// real device lane). `num_threads` is the CPU miss-engine knob (ignored on device compute).
// `layer_budget_bytes` (> 0) is the per-layer VRAM budget; capacity is derived from the
// allocator-real per-expert slot size. `prewarm_layers`/`prewarm_experts` (length n_prewarm,
// may be 0/NULL) are hottest-first pre-warm pairs (synchronous, before serving). On success a
// non-NULL handle; on any structural failure NULL + a message in errbuf.
ffkggml_cache* ffkggml_cache_new(const char* root, const char* quant_tag,
                                 const int32_t* layers, const int32_t* experts, int n_pairs,
                                 const char* device, int num_threads, int64_t layer_budget_bytes,
                                 const int32_t* prewarm_layers, const int32_t* prewarm_experts,
                                 int n_prewarm, char* errbuf, int errlen);

// todo-2-28 (D-237 (tier model), ADDITIVE — ffkggml_cache_new above is byte-compatible, delegating here with
// ram_budget_bytes=0, o_direct=0): the tier-aware cache. `ram_budget_bytes` selects the RAM
// residency config — 0 or >= full-set => full-resident (config 1, byte-identical to pre-2-28);
// < full-set => partial (config 2, hot subset in RAM + NVMe cold remainder served on demand).
// `o_direct != 0` opens the NVMe-tier reader with O_DIRECT (unbuffered; aligned staging handled
// internally, buffered fallback if the fs rejects it). All other args exactly as ffkggml_cache_new.
ffkggml_cache* ffkggml_cache_new_ex(const char* root, const char* quant_tag,
                                    const int32_t* layers, const int32_t* experts, int n_pairs,
                                    const char* device, int num_threads, int64_t layer_budget_bytes,
                                    int64_t ram_budget_bytes, int o_direct,
                                    const int32_t* prewarm_layers, const int32_t* prewarm_experts,
                                    int n_prewarm, char* errbuf, int errlen);

// One expert_compute request through the cache (hit->device over VRAM slabs, miss->CPU now,
// promote-after). Writes n_tokens*hidden fp32 into `out` (row-major, caller-owned). Returns 0
// on success; nonzero + errbuf on a structural error.
// todo-2-28 (partial residency, pass-4 M5 — the caller-visible contract): when the cache was
// created with a RAM budget (ffkggml_cache_new_ex ram_budget_bytes > 0), experts outside the RAM
// hot set are served from NVMe SEQUENTIALLY within a request — one expert staged at a time — so
// live tier memory stays within (non-anchor budget + one expert per staging actor). Latency
// implication: a request routing many cold experts serializes their loads (correctness-first; the
// NVMe tier's job is running at all — prefetch/tiering speed is 2-29/2-30). Config 1 (no RAM
// budget) is unaffected.
int   ffkggml_cache_compute(ffkggml_cache* cache, int layer_idx, const float* activation,
                            int n_tokens, int hidden, const uint32_t* token_idx,
                            const uint32_t* expert_id, const float* weight, int n_assignments,
                            float* out, char* errbuf, int errlen);

// Snapshot the cache stats as a JSON string into `out` (capacity `cap`, NUL-terminated).
// Returns the FULL length that would be written (call with cap==0 to size the buffer). Never
// changes correctness.
int   ffkggml_cache_stats_json(const ffkggml_cache* cache, char* out, int cap);

// todo-2-3 (D-197 (pinned static-residency mode), ADDITIVE; F1 tightened by
// D-199 (pinned mover-drain guard)): toggle the PINNED / static-residency mode on a live cache
// handle. pinned!=0 freezes residency from the toggle onward — compute() stops promoting AND the
// mover DROPS any already-queued (unadmitted) promotion instead of admitting it, so no
// eviction/promotion churn occurs under non-roster traffic (a promotion already mid-admit when the
// toggle flips completes; the deployed path pins before any compute(), so the queue is empty and
// that never arises). Non-roster misses still compute on the CPU. Set after ffkggml_cache_new()
// (prewarm has populated residency). No-op on NULL; never throws.
void  ffkggml_cache_set_pinned(ffkggml_cache* cache, int pinned);

// Free the cache: joins the mover thread, releases the slabs + CPU set. Idempotent-safe on NULL.
void  ffkggml_cache_free(ffkggml_cache* cache);

// ---------------------------------------------------------------------------
// todo-2-3a (D-201 (kggml host-residency ABI), ADDITIVE — every symbol above byte-compatible): CPU weight RESIDENCY policy +
// page-cache disposition. NOT "pin" (that is the D-197 (pinned static-residency mode) roster-freeze — integrator-caught collision).
// A SEPARATE additive symbol tier with its own capability flag (ff_has_residency_abi, the
// D-197 (pinned static-residency mode)/D-173 (additive cache C ABI) pattern). Sets a PROCESS-GLOBAL policy consulted by every subsequent
// ffkggml_load*/ffkggml_cache_new load, applied after the weight buffers are populated and BEFORE
// the set is published (so mlock-required failure fails the load before the worker binds).
// ---------------------------------------------------------------------------
#define FFKGGML_RESIDENCY_LEGACY            0   // default — no touch/lock (current behavior)
#define FFKGGML_RESIDENCY_PREFAULT          1   // one volatile read per page (explicit fault-in)
#define FFKGGML_RESIDENCY_MLOCK_BEST_EFFORT 2   // eager mlock; on failure warn+errno+partial, continue
#define FFKGGML_RESIDENCY_MLOCK_REQUIRED    3   // eager mlock; on failure the load() FAILS

// Set the global residency policy. `mode` is one of FFKGGML_RESIDENCY_*; `drop_after_load != 0`
// requests posix_fadvise(DONTNEED) on each clean shard range after read (advisory; the
// HotExpertCache OVERRIDES it off — its mover re-reads shards). Returns 0 on success, nonzero +
// errbuf on an invalid mode. Thread-safe. Env FF_KGGML_RESIDENCY / the ff-worker CLI feed this — the
// backend stays the single validation point.
int   ffkggml_set_residency(int mode, int drop_after_load, char* errbuf, int errlen);

// Witness JSON of a loaded set's residency application (requested/effective mode, eligible/
// prefaulted/locked bytes, VmLck kB sample, errno, partial, drop-after-load, elapsed). Returns the
// full length (call cap==0 to size). A legacy/no-op set still returns a valid record.
int   ffkggml_residency_json(const ffkggml_set* set, char* out, int cap);

// The same witness for a cache handle's CPU miss-engine set (drop-after-load shows effective=false).
int   ffkggml_cache_residency_json(const ffkggml_cache* cache, char* out, int cap);

// Allocator-real resident CPU bytes of the cache's full miss-engine set (Σ buffer_get_size) — the
// honest cache-mode footprint (replaces the Python backend's footprint=0 under-report). 0 on NULL.
int64_t ffkggml_cache_cpu_nbytes_resident(const ffkggml_cache* cache);

// ---------------------------------------------------------------------------
// todo-2-20f gap-fix-1 (G3): the DISPATCH WITNESS across the C ABI. Which compute path (hand mirror
// vs ff_build_moe_ffn reuse) served each request is PROCESS-GLOBAL (one worker, one compute stream in
// v0) and now observable through the boundary — so "never silent / stats-describe surface" is TRUE at
// the C ABI, not only in C++. Same ABI containment as every symbol above (never throws across C).
// ---------------------------------------------------------------------------
// Snapshot the dispatch witness as a compact JSON object
//   {"mirror_count":N,"reuse_count":N,"last_layer":L,"last_reuse":bool}
// into `out` (capacity `cap`, NUL-terminated). Returns the FULL length that would be written (call
// with cap==0 to size the buffer). Read-only; never changes correctness.
int   ffkggml_dispatch_witness_json(char* out, int cap);

// Reset the process-global dispatch witness to zero (test/telemetry-window hook).
void  ffkggml_reset_dispatch_witness(void);

#ifdef __cplusplus
}
#endif
