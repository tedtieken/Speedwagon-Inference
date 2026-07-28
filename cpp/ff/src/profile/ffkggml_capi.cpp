// SPDX-License-Identifier: MIT
// libffkggml — extern "C" facade implementation over ff::kggml (todo-2-15, shape (a)).
// See ff/ffkggml_capi.h for the contract. Zmq-FREE (ggml headers only, via ff_kggml).
//
// Every entry point is noexcept-at-the-ABI: C++ exceptions are caught and rendered as a
// NULL/nonzero return + an errbuf message, so nothing unwinds across the C boundary into
// ctypes. The handles are trivial wrappers so ownership is unambiguous (ffkggml_free /
// ffkggml_ctx_free release exactly once).

#include "ff/ffkggml_capi.h"
#include "ff/kggml.h"
#include "ff/kcache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

struct ffkggml_cache { ff::kggml::HotExpertCache cache; };
struct ffkggml_set { ff::kggml::ExpertSet es; };
struct ffkggml_ctx {
    ff::kggml::Compute cmp;
    explicit ffkggml_ctx(int t) : cmp(t) {}
    // todo-2-6 (D-b5): device-parametrized state (D-b1 registry path inside Compute).
    ffkggml_ctx(const char* dev, int t) : cmp(dev, t) {}
};

namespace {

void set_err(char* errbuf, int errlen, const std::string& msg) {
    if (!errbuf || errlen <= 0) return;
    std::snprintf(errbuf, (size_t) errlen, "%s", msg.c_str());
}

// todo-2-3a: size-query-able JSON copy (the ffkggml_cache_stats_json convention): returns the FULL
// length; fills up to cap-1 + NUL when out/cap given. Call with cap==0 to size the buffer.
int copy_json(const std::string& s, char* out, int cap) {
    int need = (int) s.size();
    if (out && cap > 0) {
        int n = need < cap - 1 ? need : cap - 1;
        std::memcpy(out, s.data(), (size_t) n);
        out[n] = '\0';
    }
    return need;
}

} // namespace

extern "C" {

ffkggml_set* ffkggml_load(const char* root, const char* quant_tag,
                          const int32_t* layers, const int32_t* experts, int n_pairs,
                          int repack, char* errbuf, int errlen) {
    try {
        if (!root || !quant_tag) { set_err(errbuf, errlen, "ffkggml_load: null root/quant_tag"); return nullptr; }
        if (n_pairs < 0 || (n_pairs > 0 && (!layers || !experts))) {
            set_err(errbuf, errlen, "ffkggml_load: null layers/experts with n_pairs>0");
            return nullptr;
        }
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve((size_t) n_pairs);
        for (int i = 0; i < n_pairs; ++i) pairs.emplace_back((int) layers[i], (int) experts[i]);

        auto mode = repack ? ff::kggml::BufferMode::Repack : ff::kggml::BufferMode::Plain;
        auto* h = new (std::nothrow) ffkggml_set();
        if (!h) { set_err(errbuf, errlen, "ffkggml_load: out of memory"); return nullptr; }
        std::string err;
        if (!h->es.load(std::string(root), std::string(quant_tag), pairs, mode, &err)) {
            set_err(errbuf, errlen, err.empty() ? "ffkggml_load: shard load failed" : err);
            delete h;
            return nullptr;
        }
        return h;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_load: exception: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_load: unknown exception");
        return nullptr;
    }
}

// todo-2-6 (D-b5, additive): the device-parametrized load. Guard set mirrors ffkggml_load
// (lesson-34: ABI guards on day one for new entry points) + a device-name sanity guard.
ffkggml_set* ffkggml_load_dev(const char* root, const char* quant_tag,
                              const int32_t* layers, const int32_t* experts, int n_pairs,
                              int repack, const char* device, char* errbuf, int errlen) {
    try {
        if (!root || !quant_tag) { set_err(errbuf, errlen, "ffkggml_load_dev: null root/quant_tag"); return nullptr; }
        if (n_pairs < 0 || (n_pairs > 0 && (!layers || !experts))) {
            set_err(errbuf, errlen, "ffkggml_load_dev: null layers/experts with n_pairs>0");
            return nullptr;
        }
        if (device && std::strlen(device) > 128) {
            set_err(errbuf, errlen, "ffkggml_load_dev: device name longer than 128 bytes (not a registry name)");
            return nullptr;
        }
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve((size_t) n_pairs);
        for (int i = 0; i < n_pairs; ++i) pairs.emplace_back((int) layers[i], (int) experts[i]);

        auto mode = repack ? ff::kggml::BufferMode::Repack : ff::kggml::BufferMode::Plain;
        auto* h = new (std::nothrow) ffkggml_set();
        if (!h) { set_err(errbuf, errlen, "ffkggml_load_dev: out of memory"); return nullptr; }
        std::string err;
        if (!h->es.load(std::string(root), std::string(quant_tag), pairs, mode, device, &err)) {
            set_err(errbuf, errlen, err.empty() ? "ffkggml_load_dev: shard load failed" : err);
            delete h;
            return nullptr;
        }
        return h;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_load_dev: exception: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_load_dev: unknown exception");
        return nullptr;
    }
}

// Introspection accessors: effectively non-throwing today (trivial reads on shared_ptr
// state), but they cross the ABI, so they get the same containment as every other entry
// point — the "never throw across the ABI" claim holds without exception (codex NIT).
int ffkggml_hidden(const ffkggml_set* set) {
    try { return set ? set->es.hidden() : 0; } catch (...) { return 0; }
}
int ffkggml_inter(const ffkggml_set* set) {
    try { return set ? set->es.inter() : 0; } catch (...) { return 0; }
}

int64_t ffkggml_nbytes_resident(const ffkggml_set* set) {
    try { return set ? (int64_t) set->es.nbytes_resident() : 0; } catch (...) { return 0; }
}

int ffkggml_repack_available(const ffkggml_set* set) {
    try { return (set && set->es.repack_available()) ? 1 : 0; } catch (...) { return 0; }
}

int ffkggml_activation_fn(const ffkggml_set* set) {
    try {
        if (!set) { return -1; }
        switch (set->es.activation()) {
            case ff::kggml::Activation::Silu: return 0;
            case ff::kggml::Activation::Gelu: return 1;
            case ff::kggml::Activation::Relu: return 2;
            case ff::kggml::Activation::SwigluOai: return 3;   // 2-20a (gpt-oss)
            case ff::kggml::Activation::ReluSqr: return 4;     // 2-20b (nemotron_h_moe, ungated)
        }
        return -1;
    } catch (...) { return -1; }
}

int ffkggml_loaded_pairs(const ffkggml_set* set,
                         int32_t* out_layers, int32_t* out_experts, int cap) {
    if (!set) return 0;
    try {
        // First pass: count resident (layer, expert_id) pairs (ascending layer, then id).
        int total = 0;
        for (int layer : set->es.layers()) {
            const ff::kggml::LayerTensors* lt = set->es.get(layer);
            if (!lt) continue;
            for (size_t eid = 0; eid < lt->slot_of_expert.size(); ++eid)
                if (lt->slot_of_expert[eid] >= 0) ++total;
        }
        if (cap < total || !out_layers || !out_experts) return total;  // size-only / too small
        int w = 0;
        for (int layer : set->es.layers()) {
            const ff::kggml::LayerTensors* lt = set->es.get(layer);
            if (!lt) continue;
            for (size_t eid = 0; eid < lt->slot_of_expert.size(); ++eid) {
                if (lt->slot_of_expert[eid] >= 0) {
                    out_layers[w]  = layer;
                    out_experts[w] = (int32_t) eid;
                    ++w;
                }
            }
        }
        return total;
    } catch (...) {
        return 0;
    }
}

ffkggml_ctx* ffkggml_ctx_new(int num_threads) {
    try {
        auto* c = new (std::nothrow) ffkggml_ctx(num_threads);
        if (!c || !c->cmp.ok()) { delete c; return nullptr; }
        return c;
    } catch (...) {
        return nullptr;
    }
}

// todo-2-6 (D-b5): NULL/"CPU" == ffkggml_ctx_new exactly; unknown device => NULL
// (Compute::ok()==false; the resolver printed the registered device list on stderr).
ffkggml_ctx* ffkggml_ctx_new_dev(const char* device, int num_threads) {
    try {
        if (device && std::strlen(device) > 128) { return nullptr; }
        auto* c = new (std::nothrow) ffkggml_ctx(device, num_threads);
        if (!c || !c->cmp.ok()) { delete c; return nullptr; }
        return c;
    } catch (...) {
        return nullptr;
    }
}

// todo-2-6: describe-support ("CPU"/"CUDA0"/...). Owned by the set; NULL handle => "CPU".
const char* ffkggml_device(const ffkggml_set* set) {
    try { return set ? set->es.device() : "CPU"; } catch (...) { return "CPU"; }
}

void ffkggml_ctx_free(ffkggml_ctx* ctx) { try { delete ctx; } catch (...) {} }

int ffkggml_compute(const ffkggml_set* set, ffkggml_ctx* ctx, int layer_idx,
                    const float* activation, int n_tokens, int hidden,
                    const uint32_t* token_idx, const uint32_t* expert_id,
                    const float* weight, int n_assignments,
                    float* out, char* errbuf, int errlen) {
    try {
        if (!set || !ctx) { set_err(errbuf, errlen, "ffkggml_compute: null set/ctx"); return 1; }
        if (!activation || !token_idx || !expert_id || !weight || !out) {
            set_err(errbuf, errlen, "ffkggml_compute: null buffer");
            return 1;
        }
        // todo-2-29 (D-240 (placement measurement)): the REAL-trace capture harness. When FF_KCACHE_TRACE=<path> is set, dump
        // each request's per-token expert selections as JSONL — the §9.1 selection-observer signal at
        // the worker's non-cache compute entry (where the gate21 CPU worker computes the intercepted
        // FFN). Env-gated, additive, zero behavior change when unset (no fork, no ABI change). The
        // hermetic replay (test-ff-roster-policy-e2e) consumes this fixture; synthetic ids have no
        // routing locality, so a real decode trace is mandatory for the release claim.
        {
            static const char * trace_path = std::getenv("FF_KCACHE_TRACE");
            if (trace_path && trace_path[0] && n_tokens > 0 && n_assignments > 0) {
                static std::mutex trace_mu;
                static std::ofstream trace_out(trace_path, std::ios::app);
                std::lock_guard<std::mutex> lk(trace_mu);
                if (trace_out) {
                    trace_out << "{\"layer\":" << layer_idx << ",\"n_tokens\":" << n_tokens
                              << ",\"n_assignments\":" << n_assignments << ",\"experts\":[";
                    for (int a = 0; a < n_assignments; ++a) { if (a) trace_out << ','; trace_out << expert_id[a]; }
                    trace_out << "],\"tokens\":[";
                    for (int a = 0; a < n_assignments; ++a) { if (a) trace_out << ','; trace_out << token_idx[a]; }
                    trace_out << "]}\n";
                    trace_out.flush();
                }
            }
        }
        std::string err;
        bool ok = ff::kggml::compute_request(set->es, ctx->cmp, layer_idx,
                                             activation, n_tokens, hidden,
                                             token_idx, expert_id, weight,
                                             n_assignments, out, &err);
        if (!ok) {
            set_err(errbuf, errlen, err.empty() ? "ffkggml_compute: structural error" : err);
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_compute: exception: ") + e.what());
        return 3;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_compute: unknown exception");
        return 3;
    }
}

void ffkggml_compute_profile_enable(int enabled) {
    try { ff::kggml::set_compute_profile_enabled(enabled != 0); } catch (...) {}
}

int ffkggml_compute_profile_last(ffkggml_compute_profile* out) {
    try {
        if (!out) { return 0; }
        ff::kggml::ComputeProfile p;
        if (!ff::kggml::last_compute_profile(&p)) { return 0; }
        out->setup_start_ns = p.setup_start_ns;
        out->setup_end_ns = p.setup_end_ns;
        out->compute_start_ns = p.compute_start_ns;
        out->compute_end_ns = p.compute_end_ns;
        out->output_start_ns = p.output_start_ns;
        out->output_end_ns = p.output_end_ns;
        return 1;
    } catch (...) {
        return 0;
    }
}

void ffkggml_free(ffkggml_set* set) { try { delete set; } catch (...) {} }

// ---------------------------------------------------------------------------
// todo-2-23 (D-173 (additive cache C ABI)): the HotExpertCache handle. Same ABI containment as every symbol above.
// ---------------------------------------------------------------------------
ffkggml_cache* ffkggml_cache_new(const char* root, const char* quant_tag,
                                 const int32_t* layers, const int32_t* experts, int n_pairs,
                                 const char* device, int num_threads, int64_t layer_budget_bytes,
                                 const int32_t* prewarm_layers, const int32_t* prewarm_experts,
                                 int n_prewarm, char* errbuf, int errlen) {
    // todo-2-28: delegate to _ex with full-resident (ram_budget=0) + buffered (o_direct=0) —
    // byte-compatible with the pre-2-28 behavior.
    return ffkggml_cache_new_ex(root, quant_tag, layers, experts, n_pairs, device, num_threads,
                                layer_budget_bytes, /*ram_budget_bytes*/ 0, /*o_direct*/ 0,
                                prewarm_layers, prewarm_experts, n_prewarm, errbuf, errlen);
}

ffkggml_cache* ffkggml_cache_new_ex(const char* root, const char* quant_tag,
                                    const int32_t* layers, const int32_t* experts, int n_pairs,
                                    const char* device, int num_threads, int64_t layer_budget_bytes,
                                    int64_t ram_budget_bytes, int o_direct,
                                    const int32_t* prewarm_layers, const int32_t* prewarm_experts,
                                    int n_prewarm, char* errbuf, int errlen) {
    try {
        if (!root || !quant_tag) { set_err(errbuf, errlen, "ffkggml_cache_new: null root/quant_tag"); return nullptr; }
        if (n_pairs < 0 || (n_pairs > 0 && (!layers || !experts))) {
            set_err(errbuf, errlen, "ffkggml_cache_new: null layers/experts with n_pairs>0"); return nullptr;
        }
        if (n_prewarm < 0 || (n_prewarm > 0 && (!prewarm_layers || !prewarm_experts))) {
            set_err(errbuf, errlen, "ffkggml_cache_new: null prewarm arrays with n_prewarm>0"); return nullptr;
        }
        if (device && std::strlen(device) > 128) {
            set_err(errbuf, errlen, "ffkggml_cache_new: device name longer than 128 bytes"); return nullptr;
        }
        if (layer_budget_bytes <= 0) {
            set_err(errbuf, errlen, "ffkggml_cache_new: layer_budget_bytes must be > 0"); return nullptr;
        }
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve((size_t) n_pairs);
        for (int i = 0; i < n_pairs; ++i) pairs.emplace_back((int) layers[i], (int) experts[i]);
        std::vector<std::pair<int, int>> prewarm;
        prewarm.reserve((size_t) n_prewarm);
        for (int i = 0; i < n_prewarm; ++i) prewarm.emplace_back((int) prewarm_layers[i], (int) prewarm_experts[i]);

        auto* h = new (std::nothrow) ffkggml_cache();
        if (!h) { set_err(errbuf, errlen, "ffkggml_cache_new: out of memory"); return nullptr; }
        std::string err;
        if (!h->cache.init(std::string(root), std::string(quant_tag), pairs, device,
                           num_threads, layer_budget_bytes, prewarm, &err,
                           ram_budget_bytes, o_direct != 0)) {
            set_err(errbuf, errlen, err.empty() ? "ffkggml_cache_new: init failed" : err);
            delete h;
            return nullptr;
        }
        return h;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_cache_new: exception: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_cache_new: unknown exception");
        return nullptr;
    }
}

int ffkggml_cache_compute(ffkggml_cache* cache, int layer_idx, const float* activation,
                          int n_tokens, int hidden, const uint32_t* token_idx,
                          const uint32_t* expert_id, const float* weight, int n_assignments,
                          float* out, char* errbuf, int errlen) {
    try {
        if (!cache) { set_err(errbuf, errlen, "ffkggml_cache_compute: null cache"); return 1; }
        if (!activation || !token_idx || !expert_id || !weight || !out) {
            set_err(errbuf, errlen, "ffkggml_cache_compute: null buffer"); return 1;
        }
        std::string err;
        bool ok = cache->cache.compute(layer_idx, activation, n_tokens, hidden,
                                       token_idx, expert_id, weight, n_assignments, out, &err);
        if (!ok) { set_err(errbuf, errlen, err.empty() ? "ffkggml_cache_compute: structural error" : err); return 2; }
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_cache_compute: exception: ") + e.what());
        return 3;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_cache_compute: unknown exception");
        return 3;
    }
}

int ffkggml_cache_stats_json(const ffkggml_cache* cache, char* out, int cap) {
    try {
        if (!cache) return 0;
        std::string s = const_cast<ffkggml_cache*>(cache)->cache.stats_json();
        int need = (int) s.size();
        if (out && cap > 0) {
            int n = need < cap - 1 ? need : cap - 1;
            std::memcpy(out, s.data(), (size_t) n);
            out[n] = '\0';
        }
        return need;
    } catch (...) { return 0; }
}

// todo-2-3 (D-197 (pinned static-residency mode)): additive pinned/static-residency toggle.
void ffkggml_cache_set_pinned(ffkggml_cache* cache, int pinned) {
    try { if (cache) cache->cache.set_pinned(pinned != 0); } catch (...) {}
}

void ffkggml_cache_free(ffkggml_cache* cache) { try { delete cache; } catch (...) {} }

// ---------------------------------------------------------------------------
// todo-2-3a (D-201 (kggml host-residency ABI)): CPU weight residency policy + page-cache disposition. Same ABI containment as
// every symbol above (no exception crosses C). NOT "pin" (D-197 (pinned static-residency mode) collision).
// ---------------------------------------------------------------------------
int ffkggml_set_residency(int mode, int drop_after_load, char* errbuf, int errlen) {
    try {
        ff::kggml::Residency r;
        switch (mode) {
            case FFKGGML_RESIDENCY_LEGACY:            r = ff::kggml::Residency::Legacy;          break;
            case FFKGGML_RESIDENCY_PREFAULT:          r = ff::kggml::Residency::Prefault;        break;
            case FFKGGML_RESIDENCY_MLOCK_BEST_EFFORT: r = ff::kggml::Residency::MlockBestEffort; break;
            case FFKGGML_RESIDENCY_MLOCK_REQUIRED:    r = ff::kggml::Residency::MlockRequired;   break;
            default:
                set_err(errbuf, errlen, "ffkggml_set_residency: invalid mode code (0..3)");
                return 1;
        }
        ff::kggml::set_global_residency_policy(r, drop_after_load != 0);
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, std::string("ffkggml_set_residency: exception: ") + e.what());
        return 2;
    } catch (...) {
        set_err(errbuf, errlen, "ffkggml_set_residency: unknown exception");
        return 2;
    }
}

int ffkggml_residency_json(const ffkggml_set* set, char* out, int cap) {
    try {
        if (!set) return 0;
        return copy_json(ff::kggml::residency_report_json(set->es.residency_report()), out, cap);
    } catch (...) { return 0; }
}

int ffkggml_cache_residency_json(const ffkggml_cache* cache, char* out, int cap) {
    try {
        if (!cache) return 0;
        return copy_json(ff::kggml::residency_report_json(cache->cache.residency_report()), out, cap);
    } catch (...) { return 0; }
}

int64_t ffkggml_cache_cpu_nbytes_resident(const ffkggml_cache* cache) {
    try { return cache ? cache->cache.cpu_nbytes_resident() : 0; } catch (...) { return 0; }
}

// todo-2-20f gap-fix-1 (G3): the dispatch witness across the ABI (mirror-vs-reuse, never silent).
int ffkggml_dispatch_witness_json(char* out, int cap) {
    try {
        return copy_json(ff::kggml::dispatch_witness_json(), out, cap);
    } catch (...) { return 0; }
}

void ffkggml_reset_dispatch_witness(void) {
    try { ff::kggml::reset_dispatch_witness(); } catch (...) {}
}

} // extern "C"
