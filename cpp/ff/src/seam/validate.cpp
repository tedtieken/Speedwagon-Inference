// SPDX-License-Identifier: MIT
// Speedwagon v0 — Seam pure validation + SoA construction (todo-8 / T6).
// Unit-routable free functions (seam §4 steps 1-6). No allocation proportional to
// n_tokens except the SoA output vectors themselves.

#include "ff/seam.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ff {

// seam §4 step 3 — size bounds with overflow-safe (uint64 widened) arithmetic.
bool seam_validate_bounds(int64_t n_tokens, int64_t router_top_k, int64_t hidden_dim,
                          const SeamArchParams & arch, std::string * token) {
    auto fail = [&](const char * why) {
        if (token) { *token = std::string("[seam_bounds] ") + why; }
        return false;
    };
    if (n_tokens < 0 || router_top_k < 0 || hidden_dim < 0) {
        return fail("negative dimension");
    }
    if (n_tokens > (int64_t) arch.max_tokens_per_request) {
        return fail("n_tokens > max_tokens_per_request");
    }
    if (hidden_dim != arch.hidden_dim) {
        return fail("hidden_dim mismatch vs model metadata");
    }
    // n_assignments = n_tokens * router_top_k, overflow-safe (widened uint64 + check).
    const uint64_t a = (uint64_t) n_tokens;
    const uint64_t b = (uint64_t) router_top_k;
    if (b != 0 && a > UINT64_MAX / b) {
        return fail("n_tokens*router_top_k overflow");
    }
    const uint64_t n_assign = a * b;
    if (n_assign > (uint64_t) arch.max_assignments_per_request) {
        return fail("n_assignments > max_assignments_per_request");
    }
    // Guard the downstream byte computation too: n_tokens*hidden_dim*esize.
    const uint64_t esize = (uint64_t) ggml_type_size(arch.activation_dtype);
    const uint64_t hd    = (uint64_t) hidden_dim;
    if (hd != 0 && a > UINT64_MAX / hd) {
        return fail("n_tokens*hidden_dim overflow");
    }
    const uint64_t hcells = a * hd;
    if (esize != 0 && hcells > UINT64_MAX / esize) {
        return fail("n_tokens*hidden_dim*esize overflow");
    }
    return true;
}

// seam §4 step 1 — shape/dtype/layer validation through ggml tensor metadata.
bool seam_validate_shapes(int layer_idx, const SeamArchParams & arch,
                          const ggml_tensor * activation,
                          const ggml_tensor * topk,
                          const ggml_tensor * weights,
                          std::string * token) {
    auto fail = [&](const char * why) {
        if (token) { *token = std::string("[seam_validate] ") + why; }
        return false;
    };
    if (layer_idx < 0 || layer_idx >= arch.n_layers) {
        return fail("layer_idx out of range");
    }
    if (!activation || !topk || !weights) {
        return fail("null input tensor");
    }
    // activation: ggml ne{hidden_dim, n_tokens} (logical [n_tokens, hidden_dim]).
    if (activation->ne[0] != arch.hidden_dim) {
        return fail("activation hidden_dim mismatch");
    }
    if (activation->type != arch.activation_dtype) {
        return fail("activation dtype mismatch");
    }
    // topk: i32, inner dim == router_top_k.
    if (topk->type != GGML_TYPE_I32) {
        return fail("topk not i32");
    }
    if (topk->ne[0] != arch.router_top_k) {
        return fail("topk router_top_k mismatch");
    }
    // weights: f32; b9867 layout is 3D ne{1, router_top_k, n_tokens} after norm, but
    // read the top-k count through whichever axis carries it (ne[0]==1 ⇒ axis 1).
    if (weights->type != GGML_TYPE_F32) {
        return fail("weights not f32");
    }
    const int64_t w_topk = (weights->ne[0] == 1) ? weights->ne[1] : weights->ne[0];
    if (w_topk != arch.router_top_k) {
        return fail("weights router_top_k mismatch");
    }
    // n_tokens agreement between activation and topk (last logical axis).
    const int64_t act_ntok  = activation->ne[1];
    const int64_t topk_ntok = topk->ne[1];
    if (act_ntok != topk_ntok) {
        return fail("n_tokens mismatch activation vs topk");
    }
    return true;
}

// seam §4 steps 4-6 — SoA assignment construction, read through strides.
bool seam_build_assignments(const ggml_tensor * topk, const ggml_tensor * weights,
                            const SeamArchParams & arch, AssignmentArrays * out,
                            std::string * token) {
    auto fail = [&](const char * why) {
        if (token) { *token = std::string("[seam_validate] ") + why; }
        return false;
    };
    if (!topk || !weights || !out) { return fail("null argument"); }

    const int64_t top_k    = topk->ne[0];
    const int64_t n_tokens = topk->ne[1];
    if (top_k != arch.router_top_k) { return fail("router_top_k mismatch"); }

    // weights layout: 3D ne{1, top_k, n_tokens} at b9867 — but derive strides so a
    // transposed/strided variant is read correctly (seam §4 step 1 / test-plan
    // seam_unit_soa strided fixture).
    const bool w_is_3d = (weights->ne[0] == 1);
    if (w_is_3d) {
        if (weights->ne[1] != top_k || weights->ne[2] != n_tokens) {
            return fail("weights shape mismatch (3D)");
        }
    } else {
        if (weights->ne[0] != top_k || weights->ne[1] != n_tokens) {
            return fail("weights shape mismatch (2D)");
        }
    }

    const char * topk_base = (const char *) topk->data;
    const char * w_base    = (const char *) weights->data;
    if (!topk_base || !w_base) { return fail("routing tensor not materialized"); }

    out->token_idx.clear();
    out->expert_id.clear();
    out->weight.clear();
    out->token_idx.reserve((size_t) n_tokens * top_k);
    out->expert_id.reserve((size_t) n_tokens * top_k);
    out->weight.reserve((size_t) n_tokens * top_k);

    for (int64_t t = 0; t < n_tokens; ++t) {           // token-row order
        for (int64_t k = 0; k < top_k; ++k) {          // then top-k rank
            const int32_t eid = *(const int32_t *)
                (topk_base + t * topk->nb[1] + k * topk->nb[0]);
            float w;
            if (w_is_3d) {
                w = *(const float *)
                    (w_base + t * weights->nb[2] + k * weights->nb[1] + 0 * weights->nb[0]);
            } else {
                w = *(const float *)
                    (w_base + t * weights->nb[1] + k * weights->nb[0]);
            }
            if (eid < 0 || eid >= arch.n_routed_experts) {
                return fail("expert id out of range");
            }
            if (!std::isfinite(w)) {
                return fail("non-finite weight");
            }
            out->token_idx.push_back((uint32_t) t);
            out->expert_id.push_back((uint32_t) eid);
            out->weight.push_back(w);
        }
    }
    return true;
}

// seam §7 — conditional zero-copy activation view.
ActivationView seam_make_activation_view(const ggml_tensor * activation,
                                         const SeamArchParams & arch,
                                         std::vector<uint8_t> & staging) {
    ActivationView v;
    v.dtype      = activation->type;
    v.hidden_dim = activation->ne[0];
    v.n_tokens   = activation->ne[1];
    const bool ok = ggml_is_contiguous(activation) &&
                    activation->type == arch.activation_dtype;
    if (ok) {
        v.data                 = activation->data;
        v.nbytes               = ggml_nbytes(activation);
        v.contiguous_zero_copy = true;
        return v;
    }
    // Fallback: materialize a contiguous staging buffer (seam §7). For a strided/
    // transposed source we copy element-by-element in ggml logical order.
    const size_t esize = ggml_type_size(activation->type);
    staging.resize((size_t) activation->ne[0] * activation->ne[1] * esize);
    const char * base = (const char *) activation->data;
    char * dst = (char *) staging.data();
    for (int64_t t = 0; t < activation->ne[1]; ++t) {
        for (int64_t h = 0; h < activation->ne[0]; ++h) {
            std::memcpy(dst, base + t * activation->nb[1] + h * activation->nb[0], esize);
            dst += esize;
        }
    }
    v.data                 = staging.data();
    v.nbytes               = staging.size();
    v.contiguous_zero_copy = false;
    return v;
}

} // namespace ff
