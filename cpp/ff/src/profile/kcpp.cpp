// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. The naive fp32 kcpp path is superseded by
// ff::kggml (Q4) and kept only as profiling anti-strawman + golden-vector substrate; declared
// "scaffolding not product surface" at the todo-20 closeout (parkinglot T20 proposal 4,
// 2026-07-06; built by todo-21). (tech-debt C-7/C-8, 2026-07-08.)
// ff_kcpp — naive native fp32 expert-FFN kernel + `.gguf_ff` loader. See ff/kcpp.h.
//
// Mirrors python/ff_backends/pytorch_cpu exactly (hld §6 / D-d). Dequant-to-fp32 at load via
// ggml type traits; orientation by (hidden, inter) metadata (D-027 (weight orientation by metadata)). Zmq-free (links ggml only).

#include "ff/kcpp.h"
#include "ff/metadata_ns.h"

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ff {
namespace kcpp {

namespace {

// --- gguf KV readers (thin; mirror ghost/metadata.cpp patterns) ------------------------
bool kv_u32(const gguf_context * m, const char * key, uint32_t * out) {
    int64_t id = gguf_find_key(m, key);
    if (id < 0) { return false; }
    if (gguf_get_kv_type(m, id) != GGUF_TYPE_UINT32) { return false; }
    *out = gguf_get_val_u32(m, id);
    return true;
}
bool kv_str(const gguf_context * m, const char * key, std::string * out) {
    int64_t id = gguf_find_key(m, key);
    if (id < 0) { return false; }
    if (gguf_get_kv_type(m, id) != GGUF_TYPE_STRING) { return false; }
    *out = gguf_get_val_str(m, id);
    return true;
}

// Dequantize a 2-D ggml tensor to a flat fp32 buffer in numpy row-major order (row = ne[1],
// col = ne[0]; element[r][c] at r*cols + c) — the same layout gguf-py's dequantize returns,
// so orientation logic matches the Python backend. Returns false if the type is unsupported.
bool dequant_2d(const ggml_tensor * t, std::vector<float> * flat,
                int64_t * rows, int64_t * cols, std::string * err) {
    if (ggml_n_dims(t) > 2) {
        *err = std::string("tensor ") + t->name + " is not 2-D";
        return false;
    }
    *cols = t->ne[0];
    *rows = t->ne[1] == 0 ? 1 : t->ne[1];
    const int64_t n = (*rows) * (*cols);
    flat->resize((size_t) n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(flat->data(), t->data, (size_t) n * sizeof(float));
        return true;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) {
        *err = std::string("tensor ") + t->name + ": no to_float for type "
               + std::to_string((int) t->type);
        return false;
    }
    tr->to_float(t->data, flat->data(), n);
    return true;
}

// Orient a flat numpy-(r,c) buffer into a logical (want_r, want_c) row-major buffer.
// Direct copy if already (want_r,want_c); transpose if (want_c,want_r); else error.
bool orient(const std::vector<float> & flat, int64_t r, int64_t c,
            int want_r, int want_c, const char * name,
            std::vector<float> * out, std::string * err) {
    out->resize((size_t) want_r * want_c);
    if (r == want_r && c == want_c) {
        std::memcpy(out->data(), flat.data(), out->size() * sizeof(float));
        return true;
    }
    if (r == want_c && c == want_r) {
        // transpose: out[i][j] = flat[j][i]
        for (int i = 0; i < want_r; ++i) {
            for (int j = 0; j < want_c; ++j) {
                (*out)[(size_t) i * want_c + j] = flat[(size_t) j * c + i];
            }
        }
        return true;
    }
    *err = std::string("tensor ") + name + " numpy shape (" + std::to_string(r) + ","
           + std::to_string(c) + ") matches neither (" + std::to_string(want_r) + ","
           + std::to_string(want_c) + ") nor its transpose";
    return false;
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
// exact gelu (torch default): 0.5*x*(1+erf(x/sqrt(2)))
inline float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }
// relu (todo-2-4 gap-fix-1 §1: keep kcpp's vocabulary aligned with ff::kggml's {silu,gelu,relu})
inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

// The kcpp-supported activation vocabulary — MUST stay aligned with ff::kggml's Activation enum
// (kggml.h). An unknown or missing value is a structural load error (fail closed, never a silent
// silu default — the kggml U-TOPO-2/4 contract, applied here after review-1 A-1 found kcpp
// silently computing silu for relu artifacts).
bool activation_supported(const std::string & s) {
    return s == "silu" || s == "gelu" || s == "relu";
}

} // namespace

bool load_shard(const std::string & path, ExpertWeights * out, std::string * err) {
    ggml_context * data_ctx = nullptr;
    gguf_init_params ip;
    ip.no_alloc = false;      // allocate + load tensor data into data_ctx
    ip.ctx = &data_ctx;
    gguf_context * gg = gguf_init_from_file(path.c_str(), ip);
    if (!gg) {
        *err = "gguf_init_from_file failed for " + path + " (not a readable .gguf_ff?)";
        return false;
    }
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
        uint32_t hidden = 0, inter = 0, layer = 0, expert = 0;
        if (!kv_u32(gg, NK("hidden_size").c_str(), &hidden)) { *err = path + ": missing " + NK("hidden_size"); break; }
        if (!kv_u32(gg, NK("ffn_intermediate_size").c_str(), &inter)) { *err = path + ": missing " + NK("ffn_intermediate_size"); break; }
        (void) kv_u32(gg, NK("layer_idx").c_str(), &layer);
        (void) kv_u32(gg, NK("expert_id").c_str(), &expert);
        if (hidden == inter) {
            *err = path + ": hidden_size == ffn_intermediate_size == " + std::to_string(hidden)
                   + " makes orientation ambiguous (v0 rejects square expert shapes, D6)";
            break;
        }
        out->layer_idx = (int) layer;
        out->expert_id = (int) expert;
        out->hidden = (int) hidden;
        out->inter  = (int) inter;
        out->metadata_ns = pfx;   // SI-056: retained for the cross-shard uniformity check
        // activation_fn: REQUIRED + validated (todo-2-4 gap-fix-1 §1; review-1 A-1 / codex M3).
        // Pre-2-4 this silent-defaulted to silu and dispatched "gelu else silu" — a relu artifact
        // through ff-worker-cpp --mode kernel silently computed the WRONG function. Fail closed.
        if (!kv_str(gg, NK("activation_fn").c_str(), &out->activation_fn) ||
            out->activation_fn.empty()) {
            *err = path + ": missing " + NK("activation_fn") + " (required; regenerate the split)";
            break;
        }
        if (!activation_supported(out->activation_fn)) {
            *err = path + ": unknown " + NK("activation_fn") + " value '" + out->activation_fn
                   + "' (kcpp supports silu|gelu|relu)";
            break;
        }
        (void) kv_str(gg, NK("source_model_identity").c_str(), &out->source_identity);

        struct Spec { const char * name; std::vector<float> * dst; int want_r, want_c; };
        Spec specs[3] = {
            { "ffn_gate", &out->gate, (int) hidden, (int) inter },
            { "ffn_up",   &out->up,   (int) hidden, (int) inter },
            { "ffn_down", &out->down, (int) inter,  (int) hidden },
        };
        bool tensor_ok = true;
        for (const Spec & s : specs) {
            ggml_tensor * t = ggml_get_tensor(data_ctx, s.name);
            if (!t) { *err = path + ": missing tensor " + s.name; tensor_ok = false; break; }
            std::vector<float> flat; int64_t r = 0, c = 0;
            if (!dequant_2d(t, &flat, &r, &c, err)) { tensor_ok = false; break; }
            if (!orient(flat, r, c, s.want_r, s.want_c, s.name, s.dst, err)) { tensor_ok = false; break; }
        }
        if (!tensor_ok) { break; }
        ok = true;
    } while (false);

    gguf_free(gg);
    if (data_ctx) { ggml_free(data_ctx); }
    return ok;
}

bool ExpertSet::load(const std::string & root, const std::string & quant_tag,
                     const std::vector<std::pair<int, int>> & pairs, std::string * err) {
    for (const auto & p : pairs) {
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                      root.c_str(), p.first, p.second, quant_tag.c_str());
        ExpertWeights w;
        if (!load_shard(fn, &w, err)) { return false; }
        if (experts_.empty()) { hidden_ = w.hidden; inter_ = w.inter; ns_ = w.metadata_ns; }
        else if (w.hidden != hidden_ || w.inter != inter_) {
            *err = std::string(fn) + ": (hidden,inter)=(" + std::to_string(w.hidden) + ","
                   + std::to_string(w.inter) + ") disagrees with the set's ("
                   + std::to_string(hidden_) + "," + std::to_string(inter_) + ")";
            return false;
        }
        // One-namespace-per-artifact-SET (SI-056/D-337 (metadata namespace dual-read window)): each shard is single-namespace
        // (load_shard rejects a mixed file), but the bank must ALSO be uniform across shards —
        // a legacy-expert + new-expert pair is a smuggled mixed set. Fail loud.
        else if (w.metadata_ns != ns_) {
            *err = std::string(fn) + ": metadata namespace '" + w.metadata_ns
                   + "' disagrees with the set's '" + ns_
                   + "' (a shard bank must be single-namespace, SI-056/D-337 (metadata namespace dual-read window))";
            return false;
        }
        experts_[{w.layer_idx, w.expert_id}] = std::move(w);
    }
    return true;
}

std::vector<int> ExpertSet::present_ascending(int layer) const {
    std::vector<int> ids;
    for (const auto & kv : experts_) {
        if (kv.first.first == layer) { ids.push_back(kv.first.second); }
    }
    // std::map iterates keys ascending, so ids is already ascending by expert_id.
    return ids;
}

size_t ExpertSet::nbytes() const {
    size_t n = 0;
    for (const auto & kv : experts_) { n += kv.second.nbytes(); }
    return n;
}

bool compute(const ExpertSet & experts, int layer_idx,
             const float * activation, int n_tokens, int hidden,
             const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
             int n_assignments, float * out, int num_threads, std::string * err) {
    if (hidden != experts.hidden()) {
        *err = "compute: request hidden=" + std::to_string(hidden)
               + " != loaded hidden=" + std::to_string(experts.hidden());
        return false;
    }
    const int inter = experts.inter();
    // out.zero_() — D-026 (preallocated out buffer): clear then accumulate.
    std::memset(out, 0, (size_t) n_tokens * hidden * sizeof(float));

    for (int eid : experts.present_ascending(layer_idx)) {
        const ExpertWeights * ew = experts.get(layer_idx, eid);
        if (!ew) { continue; }
        // Three-way dispatch aligned with ff::kggml's Activation enum (todo-2-4 gap-fix-1 §1).
        // load_shard already validated the value, so an unmatched string here is unreachable;
        // the function-pointer form makes the dispatch total (no silent else-silu).
        float (*act_fn)(float) = ew->activation_fn == "gelu" ? gelu
                               : ew->activation_fn == "relu" ? relu
                                                             : silu;
        const float * gate = ew->gate.data();
        const float * up   = ew->up.data();
        const float * down = ew->down.data();
        // Process assignments routed to this expert in frame (k ascending) order.
        for (int k = 0; k < n_assignments; ++k) {
            if ((int) expert_id[k] != eid) { continue; }
            const uint32_t row = token_idx[k];
            if ((int) row >= n_tokens) {
                *err = "compute: assignment " + std::to_string(k) + " token_idx="
                       + std::to_string(row) + " >= n_tokens=" + std::to_string(n_tokens);
                return false;
            }
            const float w = weight[k];
            const float * act = activation + (size_t) row * hidden;
            std::vector<float> hid((size_t) inter);
            // gate/up GEMV over the inter (output) dimension — parallel-safe (independent i;
            // each i's sum over hidden is a fixed order → deterministic under threading).
#ifdef _OPENMP
            #pragma omp parallel for num_threads(num_threads > 0 ? num_threads : 1) schedule(static)
#endif
            for (int i = 0; i < inter; ++i) {
                float g = 0.0f, u = 0.0f;
                for (int h = 0; h < hidden; ++h) {
                    const float a = act[h];
                    g += a * gate[(size_t) h * inter + i];
                    u += a * up[(size_t) h * inter + i];
                }
                hid[(size_t) i] = act_fn(g) * u;
            }
            float * outr = out + (size_t) row * hidden;
            // down GEMV over the hidden (output) dimension; accumulate w*expert_out into out.
#ifdef _OPENMP
            #pragma omp parallel for num_threads(num_threads > 0 ? num_threads : 1) schedule(static)
#endif
            for (int h = 0; h < hidden; ++h) {
                float acc = 0.0f;
                for (int i = 0; i < inter; ++i) {
                    acc += hid[(size_t) i] * down[(size_t) i * hidden + h];
                }
                outr[h] += w * acc;
            }
            (void) num_threads;
        }
    }
    return true;
}

} // namespace kcpp
} // namespace ff
