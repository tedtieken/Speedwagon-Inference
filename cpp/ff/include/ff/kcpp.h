// SPDX-License-Identifier: MIT
// SCAFFOLDING — not the deployed product/perf surface. The naive fp32 kcpp path is superseded by
// ff::kggml (Q4) and kept only as profiling anti-strawman + golden-vector substrate; declared
// "scaffolding not product surface" at the todo-20 closeout (parkinglot T20 proposal 4,
// 2026-07-06; built by todo-21). (tech-debt C-7/C-8, 2026-07-08.)
// Speedwagon — ff_kcpp: the naive native fp32 expert-FFN kernel (T21 profiling / T20 seed).
//
// A zmq-FREE static lib: a C++ `.gguf_ff` expert-shard loader (dequant-to-fp32 at load via
// ggml type traits) + an ExpertBackend-faithful fp32 compute that MIRRORS the shipped
// `python/ff_backends/pytorch_cpu` math EXACTLY (ascending-expert iteration, fp32 gate/up/
// act/down, weighted accumulate in frame order). It is the K_cpp datum in the T21 kernel
// verdict and the seed of the todo-10 fused kernel. NO wire code here (the REOP framing lives
// in the profile handlers, hld §6) — this operates on plain fp32 buffers + assignment arrays.
//
// Faithfulness spec: hld §6 (kernel_variant: naive-v1). Anti-strawman both directions — no Q4
// fusion (that is K_ggml's row), no deliberate pessimization (vectorizable GEMV loops).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ff {
namespace kcpp {

// One expert's weights, dequantized to fp32 and oriented (D-027 (weight orientation by metadata)) into the "act @ W" layout:
//   gate/up : row-major [hidden][inter]  (index h*inter + i)  — act[N,hidden] @ W -> [N,inter]
//   down    : row-major [inter][hidden]  (index i*hidden + h) — [N,inter] @ W -> [N,hidden]
struct ExpertWeights {
    int layer_idx = -1;
    int expert_id = -1;
    int hidden = 0;
    int inter  = 0;
    std::string activation_fn;      // "silu" | "gelu" | "relu" — REQUIRED + validated at load
                                    // (fail closed; aligned with ff::kggml, todo-2-4 gap-fix §1)
    std::string source_identity;    // speedwagon.source_model_identity (cross-check, log-only)
    std::string metadata_ns;        // SI-056 dual-read: this shard's ONE detected namespace
                                    // ("speedwagon." | "frankenfence."). ExpertSet::load cross-
                                    // checks it so a shard bank cannot mix namespaces (D-337 (metadata namespace dual-read window)).
    std::vector<float> gate;        // [hidden*inter]
    std::vector<float> up;          // [hidden*inter]
    std::vector<float> down;        // [inter*hidden]

    size_t nbytes() const {
        return (gate.size() + up.size() + down.size()) * sizeof(float);
    }
};

// Load ONE `.gguf_ff` expert shard. Reads speedwagon.hidden_size / ffn_intermediate_size /
// layer_idx / expert_id / activation_fn, reads ffn_gate/ffn_up/ffn_down, dequants each to fp32
// via ggml type traits, and orients by (hidden, inter). Square (hidden == inter) is rejected
// (ambiguous, D6). On any failure sets *err (never throws) and returns false.
bool load_shard(const std::string & path, ExpertWeights * out, std::string * err);

// A layer's (or lane's) loaded experts, keyed by (layer_idx, expert_id).
class ExpertSet {
public:
    // Load shards for the given (layer, expert) pairs from `root`
    // (model-layer-{L}-expert-{E}.{quant}.gguf_ff). Cross-checks hidden/inter agree across
    // shards. Returns false + *err on the first failure.
    bool load(const std::string & root, const std::string & quant_tag,
              const std::vector<std::pair<int, int>> & pairs, std::string * err);

    // Insert a pre-loaded expert (used by the golden fixture path).
    void insert(ExpertWeights w) { experts_[{w.layer_idx, w.expert_id}] = std::move(w); }

    const ExpertWeights * get(int layer, int expert) const {
        auto it = experts_.find({layer, expert});
        return it == experts_.end() ? nullptr : &it->second;
    }
    // Present expert ids for a layer, ASCENDING (the deterministic iteration order).
    std::vector<int> present_ascending(int layer) const;

    int hidden() const { return hidden_; }
    int inter()  const { return inter_; }
    size_t nbytes() const;
    bool empty() const { return experts_.empty(); }

private:
    std::map<std::pair<int, int>, ExpertWeights> experts_;
    int hidden_ = 0;
    int inter_  = 0;
    std::string ns_;   // SI-056: the set's namespace, taken from the first shard; all others must match
};

// The naive-v1 kernel. Mirrors pytorch_cpu.compute EXACTLY:
//   out (n_tokens*hidden) is ZEROED first, then for each present expert in ASCENDING id order,
//   the rows assigned to it are gathered, act@gate and act@up computed (fp32), act_fn(gate)*up,
//   @down, scaled by the fp32 routing weight, and accumulated into out. Assignment arrays are
//   parallel: assignment k routes token_idx[k] to expert_id[k] with weight[k] (frame order).
//   num_threads > 0 parallelizes each GEMV over its OUTPUT dimension (independent columns) —
//   the per-output accumulation order is fixed, so the result is deterministic under threading.
// Returns false + *err only on a structural error (assignment references an absent expert or an
// out-of-range token). The out buffer must be n_tokens*hidden floats.
bool compute(const ExpertSet & experts, int layer_idx,
             const float * activation, int n_tokens, int hidden,
             const uint32_t * token_idx, const uint32_t * expert_id, const float * weight,
             int n_assignments, float * out, int num_threads, std::string * err);

} // namespace kcpp
} // namespace ff
