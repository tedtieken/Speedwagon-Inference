// SPDX-License-Identifier: MIT
// todo-2-4 — ff::kggml parametric-activation topology unit tier (test-plan §1, U-TOPO-*).
// HERMETIC (no staged model): writes tiny synthetic `.gguf_ff` shard sets with
// speedwagon.activation_fn in {silu, gelu, relu} (+ malformed variants) via the gguf C API,
// then exercises the parametric mirror:
//
//   U-TOPO-1a/b/c  per-activation parity: compute_request output == a hand-built reference
//                  ggml graph (mul_mat_id -> {swiglu,geglu,reglu}_split -> mul_mat_id -> mul
//                  -> ascending slot-view adds) — bit-exact (engine==engine, binary).
//                  Cross-guard: relu output != the silu reference (the switch is load-bearing).
//   U-TOPO-2       unknown activation value ("tanh") -> load false; error names value + path.
//   U-TOPO-3       cross-shard disagreement (silu + relu in one set) -> load false; names both.
//   U-TOPO-4       missing speedwagon.activation_fn -> load false (never a silent silu default).
//   U-TOPO-5       silu regression: a silu set's output is bit-exact to a reference built with the
//                  literal ggml_swiglu_split (the pre-change hardcoded op) — the incumbent path.
//
// PN-6 self-audit is driven externally (the writer defeats each U-TOPO-2/3/4 guard once and
// observes the matching test fail; recorded in lab-notes) — this binary is the observer.
//
// gap-fix-1 additions (review-1 REJECT items):
//   U-KCPP-1a/b/c  kcpp activation parity: ff::kcpp::compute on {silu,gelu,relu} sets == an
//                  exact same-loop-order reference (bit-exact); relu != the silu reference on
//                  IDENTICAL weights (the switch is load-bearing — pre-fix kcpp silently ran
//                  silu for relu artifacts, review-1 A-1 / codex M3).
//   U-KCPP-2       kcpp load_shard: unknown activation value -> false; names value + path.
//   U-KCPP-4       kcpp load_shard: MISSING activation_fn -> false (no silent silu default).
//   U-RPK-1        Q8_0 repack-probe pin (review-1 A-2 / issue-4): a synthetic Q8_0 shard set
//                  loads under BufferMode::Repack WITHOUT crashing (pre-fix: x86 null-deref in
//                  repack set_tensor), its tensors stay PLAIN on x86 (debug_read works — it
//                  errors on repack-buffer tensors), and repack-mode == plain-mode bit-exact.

#include "ff/kggml.h"
#include "ff/kcpp.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static void ensure_dir(const std::string & d) { std::filesystem::create_directories(d); }

using ff::kggml::ExpertSet;
using ff::kggml::BufferMode;
using ff::kggml::Activation;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static const int HID = 4;    // hidden_size
static const int NFF = 6;    // ffn_intermediate_size
static const int NEXP = 3;   // experts per layer (resident)

// Write ONE synthetic .gguf_ff shard (F32 gate/up/down) with the speedwagon.* keys the loader
// reads. `act` == nullptr omits the activation_fn key entirely (U-TOPO-4). Deterministic per seed.
static std::string write_shard(const std::string & root, int L, int E, const char * act, uint32_t seed) {
    ggml_init_params ip; ip.mem_size = (size_t) 8 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    // gate/up: [hidden, n_ff]; down: [n_ff, hidden]  (ne0, ne1) — matches the head's expert shapes.
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);   // centred at 0 -> gate has negatives (silu/gelu/relu differ)
    for (ggml_tensor * t : { gate, up, down }) {
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng);
    }
    gguf_context * gg = gguf_init_empty();
    // gap-fix-1 (F2): real v2 shards carry the schema key + ffn_layout; the reader now
    // REQUIRES them (schema key required at the reader; ffn_layout required at v2). Emit
    // a conformant gated_separate v2 shard so these hermetic cells stay valid.
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
    // todo-2-20g gap-fix-1 (G1): compute_request now fatals an inadmissible/absent source arch on BOTH
    // legs (never assume an arch). Real ff-split shards carry general.architecture; these synthetic
    // shards must too. qwen3moe maps to the neutral expert-FFN tuple (mapper cares only llama4/deepseek4).
    gguf_set_val_str(gg, "general.architecture", "qwen3moe");
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) NFF);
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t) L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t) E);
    if (act) { gguf_set_val_str(gg, "speedwagon.activation_fn", act); }
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.f32.gguf_ff", root.c_str(), L, E);
    gguf_write_to_file(gg, fn, false);
    gguf_free(gg);
    ggml_free(ctx);
    return fn;
}

static std::vector<std::pair<int,int>> pairs_layer(int L, int n) {
    std::vector<std::pair<int,int>> v;
    for (int e = 0; e < n; ++e) v.push_back({L, e});
    return v;
}

// rename-ff gap-fix (GPT M1): write ONE synthetic .gguf_ff shard under an ARBITRARY metadata
// namespace prefix ("speedwagon." | "frankenfence.") so a shard bank can be forged with mixed
// per-shard namespaces — the legacy-expert-0 + new-expert-1 pair GPT reproduced. Otherwise
// identical to write_shard (conformant gated_separate v2, silu).
static std::string write_shard_ns(const std::string & root, int L, int E, uint32_t seed,
                                  const std::string & pfx) {
    ggml_init_params ip; ip.mem_size = (size_t) 8 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    for (ggml_tensor * t : { gate, up, down }) {
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng);
    }
    auto K = [&](const char * suffix) { return pfx + suffix; };
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_u32(gg, K("shard_schema_version").c_str(), 2u);
    gguf_set_val_str(gg, K("ffn_layout").c_str(), "gated_separate");
    gguf_set_val_str(gg, "general.architecture", "qwen3moe");
    gguf_set_val_u32(gg, K("hidden_size").c_str(), (uint32_t) HID);
    gguf_set_val_u32(gg, K("ffn_intermediate_size").c_str(), (uint32_t) NFF);
    gguf_set_val_u32(gg, K("layer_idx").c_str(), (uint32_t) L);
    gguf_set_val_u32(gg, K("expert_id").c_str(), (uint32_t) E);
    gguf_set_val_str(gg, K("activation_fn").c_str(), "silu");
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.f32.gguf_ff", root.c_str(), L, E);
    gguf_write_to_file(gg, fn, false);
    gguf_free(gg);
    ggml_free(ctx);
    return fn;
}

// gap-fix-1 (F2): write ONE synthetic .gguf_ff shard with fine-grained control for the
// U-V2-REJECT cells — the C++ half of the runtime-reader alignment negatives (the Python
// half lives in tests/test_shard_io.py). Each knob defeats one v2 reader guard.
struct RejectOpts {
    bool      with_schema  = true;               // false: omit shard_schema_version entirely
    uint32_t  schema       = 2;                  // value when emitted
    bool      with_layout  = true;               // false: omit speedwagon.ffn_layout
    const char * layout    = "gated_separate";
    bool      extra_gate_up = false;             // add an unexpected fused ffn_gate_up tensor
    bool      clamp        = false;              // add the reserved speedwagon.swiglu_clamp key
    bool      canonical    = false;              // emit explicit canonical contract + role IDs
    bool      omit_dense_id = false;
    bool      malformed_bank_id = false;
    bool      bad_role = false;
    bool      ids_without_contract = false;
};

static std::string write_reject_shard(const std::string & dir, const RejectOpts & o, uint32_t seed) {
    ggml_init_params ip; ip.mem_size = (size_t) 8 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NFF);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NFF, HID);
    ggml_tensor * gup  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, 2 * NFF);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    ggml_set_name(gup, "ffn_gate_up");
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    for (ggml_tensor * t : { gate, up, down, gup }) {
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = nd(rng);
    }
    gguf_context * gg = gguf_init_empty();
    if (o.with_schema) { gguf_set_val_u32(gg, "speedwagon.shard_schema_version", o.schema); }
    if (o.with_layout) { gguf_set_val_str(gg, "speedwagon.ffn_layout", o.layout); }
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) HID);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) NFF);
    gguf_set_val_u32(gg, "speedwagon.layer_idx", 3u);
    gguf_set_val_u32(gg, "speedwagon.expert_id", 0u);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    const std::string role_id = std::string("sha256:") + std::string(64, 'a');
    if (o.canonical) {
        gguf_set_val_str(gg, "speedwagon.artifact_contract", "ff-canonical-cut-v1");
        gguf_set_val_str(gg, "speedwagon.file_kind", o.bad_role ? "head_ghost" : "expert_shard");
    }
    if ((o.canonical && !o.omit_dense_id) || o.ids_without_contract) {
        gguf_set_val_str(gg, "speedwagon.dense_head_id", role_id.c_str());
    }
    if (o.canonical || o.ids_without_contract) {
        gguf_set_val_str(gg, "speedwagon.expert_bank_id",
                         o.malformed_bank_id ? "sha256:not-an-id" : role_id.c_str());
    }
    if (o.clamp) { gguf_set_val_f32(gg, "speedwagon.swiglu_clamp", 7.0f); }
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    if (o.extra_gate_up) { gguf_add_tensor(gg, gup); }
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-3-expert-0.f32.gguf_ff", dir.c_str());
    gguf_write_to_file(gg, fn, false);
    gguf_free(gg);
    ggml_free(ctx);
    return fn;
}

// Load a single-shard reject set; returns true iff ExpertSet::load FAILED (the reject) and
// records the error string in *err for a fragment assertion.
static bool reject_load(const std::string & base, const char * sub, const RejectOpts & o,
                        std::string * err) {
    std::string dir = base + "/" + sub; ensure_dir(dir);
    write_reject_shard(dir, o, 900u);
    ExpertSet es;
    return !es.load(dir, "f32", {{3, 0}}, BufferMode::Plain, err);
}

static std::vector<float> make_activation(int hidden, int n_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> a((size_t) hidden * n_tokens);
    for (auto & x : a) x = u(rng);
    return a;
}

static void make_soa(int n_tokens, int k, int n_present,
                     std::vector<uint32_t> * tok, std::vector<uint32_t> * eid, std::vector<float> * w) {
    tok->clear(); eid->clear(); w->clear();
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            tok->push_back((uint32_t) t);
            eid->push_back((uint32_t) ((t + j) % n_present));
            w->push_back(0.05f + 0.1f * (float) j + 0.01f * (float) t);
        }
}

// Independent reference graph over the resident tensors, with an EXPLICIT activation op.
static std::vector<float> reference(const ExpertSet & es, int layer, int hidden, int n_tokens,
                                    const std::vector<float> & act, const std::vector<uint32_t> & eid,
                                    const std::vector<float> & w, int k, Activation a) {
    const ff::kggml::LayerTensors * lt = es.get(layer);
    std::vector<int32_t> ids((size_t) k * n_tokens);
    std::vector<float>   wsel((size_t) k * n_tokens);
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            size_t idx = (size_t) t * k + j;
            ids[idx]  = lt->slot_of_expert[eid[idx]];
            wsel[idx] = w[idx];
        }
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * (size_t)(4 * k + 48) + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, n_tokens); ggml_set_input(cur);
    ggml_tensor * idt = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens); ggml_set_input(idt);
    ggml_tensor * wst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens); ggml_set_input(wst);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, lt->up,   cur, idt);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, lt->gate, cur, idt);
    ggml_tensor * a2   = a == Activation::Silu ? ggml_swiglu_split(ctx, gate, up)
                       : a == Activation::Gelu ? ggml_geglu_split(ctx, gate, up)
                                               : ggml_reglu_split(ctx, gate, up);
    ggml_tensor * dn   = ggml_mul_mat_id(ctx, lt->down, a2, idt);
    ggml_tensor * wgt  = ggml_mul(ctx, dn, wst);
    ggml_tensor * moe  = ggml_view_2d(ctx, wgt, hidden, n_tokens, wgt->nb[2], 0);
    for (int i = 1; i < k; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, wgt, hidden, n_tokens, wgt->nb[2], (size_t) i * wgt->nb[1]));
    moe = ggml_cont(ctx, moe); ggml_set_output(moe);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, moe);
    ggml_gallocr_alloc_graph(galloc, gf);
    ggml_backend_tensor_set(cur, act.data(), 0, act.size() * sizeof(float));
    ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(wst, wsel.data(), 0, wsel.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) hidden * n_tokens);
    ggml_backend_tensor_get(moe, out.data(), 0, out.size() * sizeof(float));
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return out;
}

// Write a uniform shard set (all experts same activation) under root/sub; returns the dir.
static std::string write_set(const std::string & base, const char * sub, const char * act) {
    std::string dir = base + "/" + sub;
    ensure_dir(dir);
    for (int e = 0; e < NEXP; ++e) write_shard(dir, 3, e, act, 1000u + (uint32_t) e);
    return dir;
}

static void topo_parity(const std::string & base, const char * sub, const char * act_str, Activation act) {
    std::string dir = write_set(base, sub, act_str);
    ExpertSet es; std::string err;
    bool ok = es.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err);
    CHECK(ok, (std::string("U-TOPO-1 load ") + act_str).c_str());
    if (!ok) { std::fprintf(stderr, "  load err: %s\n", err.c_str()); return; }
    CHECK(es.activation() == act, (std::string("U-TOPO-1 activation() == ") + act_str).c_str());
    const int n_tokens = 2, k = 2;
    auto a = make_activation(HID, n_tokens, 55);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(n_tokens, k, NEXP, &tok, &eid, &w);
    ff::kggml::Compute cmp(1);
    std::vector<float> got((size_t) HID * n_tokens);
    bool cok = ff::kggml::compute_request(es, cmp, 3, a.data(), n_tokens, HID,
                                          tok.data(), eid.data(), w.data(), (int) tok.size(), got.data(), &err);
    CHECK(cok, (std::string("U-TOPO-1 compute ") + act_str).c_str());
    auto ref = reference(es, 3, HID, n_tokens, a, eid, w, k, act);
    CHECK(got == ref, (std::string("U-TOPO-1 compute==reference (bit-exact) ") + act_str).c_str());
    // Cross-guard: for a non-silu activation, the output must DIFFER from the silu reference
    // (proves the activation switch is load-bearing, not a hardcoded silu).
    if (act != Activation::Silu) {
        auto silu_ref = reference(es, 3, HID, n_tokens, a, eid, w, k, Activation::Silu);
        CHECK(got != silu_ref, (std::string("U-TOPO-1 ") + act_str + " != silu reference (switch matters)").c_str());
    }
}

// --- gap-fix-1 §1: kcpp activation legs (U-KCPP) -------------------------------------------

// Exact same-loop-order replica of ff::kcpp::compute (ascending experts, frame-order
// assignments, gate/up GEMV -> act(g)*u -> down GEMV, weighted accumulate) with an EXPLICIT
// activation — the bit-exact reference for U-KCPP-1 (fp32, identical summation order).
static std::vector<float> kcpp_reference(const ff::kcpp::ExpertSet & es, int layer,
                                         const std::vector<float> & act, int n_tokens,
                                         const std::vector<uint32_t> & tok, const std::vector<uint32_t> & eid,
                                         const std::vector<float> & w, float (*act_fn)(float)) {
    const int hidden = es.hidden(), inter = es.inter();
    std::vector<float> out((size_t) n_tokens * hidden, 0.0f);
    for (int e : es.present_ascending(layer)) {
        const ff::kcpp::ExpertWeights * ew = es.get(layer, e);
        for (size_t k = 0; k < eid.size(); ++k) {
            if ((int) eid[k] != e) { continue; }
            const uint32_t row = tok[k];
            const float * a = act.data() + (size_t) row * hidden;
            std::vector<float> hid((size_t) inter);
            for (int i = 0; i < inter; ++i) {
                float g = 0.0f, u = 0.0f;
                for (int h = 0; h < hidden; ++h) {
                    g += a[h] * ew->gate[(size_t) h * inter + i];
                    u += a[h] * ew->up[(size_t) h * inter + i];
                }
                hid[(size_t) i] = act_fn(g) * u;
            }
            float * outr = out.data() + (size_t) row * hidden;
            for (int h = 0; h < hidden; ++h) {
                float acc = 0.0f;
                for (int i = 0; i < inter; ++i) { acc += hid[(size_t) i] * ew->down[(size_t) i * hidden + h]; }
                outr[h] += w[k] * acc;
            }
        }
    }
    return out;
}

static float ref_silu(float x) { return x / (1.0f + std::exp(-x)); }
static float ref_gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }
static float ref_relu(float x) { return x > 0.0f ? x : 0.0f; }

static void kcpp_parity(const std::string & base, const char * sub, const char * act_str,
                        float (*act_fn)(float)) {
    // The same synthetic F32 sets the kggml legs use (identical weights per seed across acts).
    std::string dir = base + "/" + sub;   // already written by write_set in main
    ff::kcpp::ExpertSet es; std::string err;
    bool ok = es.load(dir, "f32", pairs_layer(3, NEXP), &err);
    CHECK(ok, (std::string("U-KCPP-1 load ") + act_str).c_str());
    if (!ok) { std::fprintf(stderr, "  kcpp load err: %s\n", err.c_str()); return; }
    const int n_tokens = 2, k = 2;
    auto a = make_activation(HID, n_tokens, 55);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(n_tokens, k, NEXP, &tok, &eid, &w);
    std::vector<float> got((size_t) HID * n_tokens);
    bool cok = ff::kcpp::compute(es, 3, a.data(), n_tokens, HID, tok.data(), eid.data(), w.data(),
                                 (int) tok.size(), got.data(), 1, &err);
    CHECK(cok, (std::string("U-KCPP-1 compute ") + act_str).c_str());
    auto ref = kcpp_reference(es, 3, a, n_tokens, tok, eid, w, act_fn);
    CHECK(got == ref, (std::string("U-KCPP-1 compute==reference (bit-exact) ") + act_str).c_str());
    // Cross-guard on IDENTICAL weights: relu/gelu must differ from the silu formula —
    // the exact defect A-1 shipped (kcpp silently ran silu for relu artifacts).
    if (act_fn != ref_silu) {
        auto silu_ref = kcpp_reference(es, 3, a, n_tokens, tok, eid, w, ref_silu);
        CHECK(got != silu_ref, (std::string("U-KCPP-1 ") + act_str + " != silu formula (A-1 pin)").c_str());
    }
}

// --- gap-fix-1 §2: Q8_0 repack-probe pin (U-RPK-1, issue-4) --------------------------------

static const int QHID = 32;   // Q8_0 block size = 32 -> ne0 must be a multiple
static const int QNFF = 64;

static std::string write_q8_shard(const std::string & dir, int L, int E, uint32_t seed) {
    ggml_init_params ip; ip.mem_size = (size_t) 8 * 1024 * 1024; ip.mem_buffer = nullptr; ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, QHID, QNFF);
    ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, QHID, QNFF);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, QNFF, QHID);
    ggml_set_name(gate, "ffn_gate"); ggml_set_name(up, "ffn_up"); ggml_set_name(down, "ffn_down");
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    for (ggml_tensor * t : { gate, up, down }) {
        const int64_t ne0 = t->ne[0], ne1 = t->ne[1];
        std::vector<float> f((size_t) ne0 * ne1);
        for (auto & x : f) x = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), t->data, 0, ne1, ne0, nullptr);
    }
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);   // gap-fix-1 (F2)
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
    gguf_set_val_str(gg, "general.architecture", "qwen3moe");         // 2-20g gap-fix-1 G1 (arch admissibility)
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t) QHID);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t) QNFF);
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t) L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t) E);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    gguf_add_tensor(gg, gate); gguf_add_tensor(gg, up); gguf_add_tensor(gg, down);
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/model-layer-%d-expert-%d.q8_0.gguf_ff", dir.c_str(), L, E);
    gguf_write_to_file(gg, fn, false);
    gguf_free(gg);
    ggml_free(ctx);
    return fn;
}

static void rpk_q8_pin(const std::string & base) {
    std::string dir = base + "/q8repack"; ensure_dir(dir);
    for (int e = 0; e < NEXP; ++e) write_q8_shard(dir, 3, e, 5000u + (uint32_t) e);
    std::string err;
    ExpertSet plain, repack;
    CHECK(plain.load(dir, "q8_0", pairs_layer(3, NEXP), BufferMode::Plain, &err), "U-RPK-1 plain load");
    // Pre-fix this CRASHED on x86 (null tensor_traits deref in repack set_tensor): the type-only
    // allowlist forced Q8_0 into the repack buffer where ggml has no x86 kernel (issue-4).
    CHECK(repack.load(dir, "q8_0", pairs_layer(3, NEXP), BufferMode::Repack, &err),
          "U-RPK-1 repack-mode load survives Q8_0 (probe declines, no null-deref)");
    if (g_fail) { std::fprintf(stderr, "  rpk err: %s\n", err.c_str()); return; }
    // On x86 the probe must have left Q8_0 tensors PLAIN: debug_read errors on repack-buffer
    // tensors, so a successful read proves plain placement (matches the head: zero q8_0 repacks).
    std::vector<uint8_t> bytes; std::string derr;
    bool readable = repack.debug_read_layer_bytes(3, 0, &bytes, &derr) &&
                    repack.debug_read_layer_bytes(3, 2, &bytes, &derr);
    CHECK(readable, "U-RPK-1 q8_0 tensors stayed PLAIN under repack mode (debug_read ok)");
    // And compute parity: repack-mode set == plain-mode set bit-exact (identical placement).
    const int n_tokens = 2, k = 2;
    auto a = make_activation(QHID, n_tokens, 77);
    std::vector<uint32_t> tok, eid; std::vector<float> w;
    make_soa(n_tokens, k, NEXP, &tok, &eid, &w);
    ff::kggml::Compute cmp(1);
    std::vector<float> o1((size_t) QHID * n_tokens), o2((size_t) QHID * n_tokens);
    bool c1 = ff::kggml::compute_request(plain, cmp, 3, a.data(), n_tokens, QHID,
                                         tok.data(), eid.data(), w.data(), (int) tok.size(), o1.data(), &err);
    bool c2 = ff::kggml::compute_request(repack, cmp, 3, a.data(), n_tokens, QHID,
                                         tok.data(), eid.data(), w.data(), (int) tok.size(), o2.data(), &err);
    CHECK(c1 && c2, "U-RPK-1 both modes compute");
    CHECK(o1 == o2, "U-RPK-1 repack-mode == plain-mode (bit-exact; q8_0 placement identical)");
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <scratch-dir>\n", argv[0]); return 2; }
    std::string base = argv[1];
    ensure_dir(base);

    // U-TOPO-1a/b/c + U-TOPO-5 (silu leg's reference IS the literal ggml_swiglu_split).
    topo_parity(base, "silu", "silu", Activation::Silu);
    topo_parity(base, "gelu", "gelu", Activation::Gelu);
    topo_parity(base, "relu", "relu", Activation::Relu);

    // U-TOPO-2: unknown activation value.
    {
        std::string dir = write_set(base, "unknown", "tanh");
        ExpertSet es; std::string err;
        bool ok = es.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err);
        CHECK(!ok, "U-TOPO-2 unknown activation -> load false");
        CHECK(err.find("tanh") != std::string::npos, "U-TOPO-2 error names the value");
        CHECK(err.find(".gguf_ff") != std::string::npos, "U-TOPO-2 error names the shard path");
    }

    // U-TOPO-3: cross-shard disagreement (expert 0 silu, expert 1 relu, expert 2 silu).
    {
        std::string dir = base + "/mixed"; ensure_dir(dir);
        write_shard(dir, 3, 0, "silu", 1);
        write_shard(dir, 3, 1, "relu", 2);
        write_shard(dir, 3, 2, "silu", 3);
        ExpertSet es; std::string err;
        bool ok = es.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err);
        CHECK(!ok, "U-TOPO-3 cross-shard disagreement -> load false");
        CHECK(err.find("relu") != std::string::npos && err.find("silu") != std::string::npos,
              "U-TOPO-3 error names both activations");
    }

    // U-TOPO-4: missing activation_fn key.
    {
        std::string dir = base + "/missing"; ensure_dir(dir);
        for (int e = 0; e < NEXP; ++e) write_shard(dir, 3, e, nullptr, 10u + (uint32_t) e);
        ExpertSet es; std::string err;
        bool ok = es.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err);
        CHECK(!ok, "U-TOPO-4 missing activation_fn -> load false (no silent silu default)");
        CHECK(err.find("activation_fn") != std::string::npos, "U-TOPO-4 error names the missing key");
    }

    // --- gap-fix-1 §1: kcpp legs (reuse the silu/gelu/relu sets written above) ---
    kcpp_parity(base, "silu", "silu", ref_silu);
    kcpp_parity(base, "gelu", "gelu", ref_gelu);
    kcpp_parity(base, "relu", "relu", ref_relu);
    // U-KCPP-2: unknown value (the "unknown"/tanh set) -> load_shard false, names value + path.
    {
        ff::kcpp::ExpertSet es; std::string err;
        bool ok = es.load(base + "/unknown", "f32", pairs_layer(3, NEXP), &err);
        CHECK(!ok, "U-KCPP-2 unknown activation -> kcpp load false");
        CHECK(err.find("tanh") != std::string::npos, "U-KCPP-2 error names the value");
        CHECK(err.find(".gguf_ff") != std::string::npos, "U-KCPP-2 error names the shard path");
    }
    // U-KCPP-4: missing key (the "missing" set) -> load_shard false (no silent silu default).
    {
        ff::kcpp::ExpertSet es; std::string err;
        bool ok = es.load(base + "/missing", "f32", pairs_layer(3, NEXP), &err);
        CHECK(!ok, "U-KCPP-4 missing activation_fn -> kcpp load false (no silent default)");
        CHECK(err.find("activation_fn") != std::string::npos, "U-KCPP-4 error names the missing key");
    }

    // --- rename-ff gap-fix (GPT M1): one-namespace-per-artifact-SET on BOTH native mirrors ---
    // Each shard is already single-namespace (a mixed FILE is rejected in read_shard_specs/
    // load_shard); this pins the SET-level rule: a legacy-expert-0 + new-expert-1 bank must fail
    // loud rather than load silently. Positive control: a uniform LEGACY set still loads (dual-read).
    {
        // Mixed bank: expert 0 legacy (frankenfence.), expert 1 new (speedwagon.), expert 2 legacy.
        std::string mix = base + "/ns_mixed_set"; ensure_dir(mix);
        write_shard_ns(mix, 3, 0, 401u, "frankenfence.");
        write_shard_ns(mix, 3, 1, 402u, "speedwagon.");
        write_shard_ns(mix, 3, 2, 403u, "frankenfence.");
        {
            ExpertSet es; std::string err;
            bool ok = es.load(mix, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err);
            CHECK(!ok, "U-NS-SET kggml: mixed-namespace shard bank -> load false");
            CHECK(err.find("namespace") != std::string::npos, "U-NS-SET kggml: error names the namespace rule");
        }
        {
            ff::kcpp::ExpertSet es; std::string err;
            bool ok = es.load(mix, "f32", pairs_layer(3, NEXP), &err);
            CHECK(!ok, "U-NS-SET kcpp: mixed-namespace shard bank -> load false");
            CHECK(err.find("namespace") != std::string::npos, "U-NS-SET kcpp: error names the namespace rule");
        }
        // Positive control: a UNIFORM legacy bank loads through the dual reader (RESTAMP NOTHING).
        std::string leg = base + "/ns_legacy_set"; ensure_dir(leg);
        for (int e = 0; e < NEXP; ++e) write_shard_ns(leg, 3, e, 410u + (uint32_t) e, "frankenfence.");
        {
            ExpertSet es; std::string err;
            CHECK(es.load(leg, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err),
                  "U-NS-SET kggml: uniform legacy bank loads (dual-read)");
        }
        {
            ff::kcpp::ExpertSet es; std::string err;
            CHECK(es.load(leg, "f32", pairs_layer(3, NEXP), &err),
                  "U-NS-SET kcpp: uniform legacy bank loads (dual-read)");
        }
    }

    // --- gap-fix-1 §2: Q8_0 repack-probe pin (issue-4) ---
    rpk_q8_pin(base);

    // --- gap-fix-1 (F2): U-V2-REJECT — runtime-reader alignment negatives (C++ half). Each
    //     forces read_shard_specs to REJECT; the matching Python negatives live in
    //     tests/test_shard_io.py so BOTH readers give the same verdict (SI-022 divergence fix). ---
    {
        std::string err;
        // (a) missing schema key -> reject (the OLD C++ default-to-v1 is killed).
        RejectOpts o_noschema; o_noschema.with_schema = false;
        CHECK(reject_load(base, "v2rej_noschema", o_noschema, &err),
              "U-V2-REJECT-a missing shard_schema_version -> load false (no default-to-v1)");
        CHECK(err.find("shard_schema_version") != std::string::npos,
              "U-V2-REJECT-a error names the missing schema key");
        // (b) schema v2 with NO ffn_layout -> reject (required at v2, never legacy-defaulted).
        err.clear();
        RejectOpts o_nolayout; o_nolayout.schema = 2; o_nolayout.with_layout = false;
        CHECK(reject_load(base, "v2rej_nolayout", o_nolayout, &err),
              "U-V2-REJECT-b schema v2 without ffn_layout -> load false");
        CHECK(err.find("ffn_layout") != std::string::npos,
              "U-V2-REJECT-b error names the required ffn_layout");
        // (c) exact-inventory: a fused ffn_gate_up smuggled beside the 3 planes -> reject.
        err.clear();
        RejectOpts o_extra; o_extra.extra_gate_up = true;
        CHECK(reject_load(base, "v2rej_extra", o_extra, &err),
              "U-V2-REJECT-c unexpected ffn_gate_up tensor -> load false (exact inventory)");
        CHECK(err.find("ffn_gate_up") != std::string::npos || err.find("unexpected") != std::string::npos,
              "U-V2-REJECT-c error names the unexpected tensor");
        // (d) reserved clamp axis present -> reject loudly (compute unwired, SI-028).
        err.clear();
        RejectOpts o_clamp; o_clamp.clamp = true;
        CHECK(reject_load(base, "v2rej_clamp", o_clamp, &err),
              "U-V2-REJECT-d reserved swiglu_clamp key -> load false (unwired compute)");
        CHECK(err.find("clamp") != std::string::npos,
              "U-V2-REJECT-d error names the clamp axis");
        // Canonical contract/role/ID branch: all fields are mandatory together.
        err.clear();
        RejectOpts o_canon_missing; o_canon_missing.canonical = true; o_canon_missing.omit_dense_id = true;
        CHECK(reject_load(base, "v2rej_canon_missing", o_canon_missing, &err),
              "U-V2-REJECT-e canonical shard missing dense_head_id -> load false");
        CHECK(err.find("dense_head_id") != std::string::npos,
              "U-V2-REJECT-e error names dense_head_id");
        err.clear();
        RejectOpts o_canon_badid; o_canon_badid.canonical = true; o_canon_badid.malformed_bank_id = true;
        CHECK(reject_load(base, "v2rej_canon_badid", o_canon_badid, &err),
              "U-V2-REJECT-f malformed canonical expert_bank_id -> load false");
        CHECK(err.find("expert_bank_id") != std::string::npos,
              "U-V2-REJECT-f error names expert_bank_id");
        err.clear();
        RejectOpts o_canon_role; o_canon_role.canonical = true; o_canon_role.bad_role = true;
        CHECK(reject_load(base, "v2rej_canon_role", o_canon_role, &err),
              "U-V2-REJECT-g canonical non-shard role -> load false");
        CHECK(err.find("artifact role") != std::string::npos,
              "U-V2-REJECT-g error names artifact role");
        err.clear();
        RejectOpts o_mixed; o_mixed.ids_without_contract = true;
        CHECK(reject_load(base, "v2rej_canon_mixed", o_mixed, &err),
              "U-V2-REJECT-h canonical IDs without contract -> load false");
        CHECK(err.find("without artifact_contract") != std::string::npos,
              "U-V2-REJECT-h error names mixed contract state");
        err.clear();
        RejectOpts o_canon_ok; o_canon_ok.canonical = true;
        CHECK(!reject_load(base, "v2rej_canon_ok", o_canon_ok, &err),
              "U-V2-REJECT canonical positive control LOADS");
        // Positive control: a conformant gated_separate v2 legacy shard LOADS (proves the guards
        // above reject the malformation, not the shard shape).
        err.clear();
        RejectOpts o_ok;   // all defaults: schema 2 + gated_separate + 3 planes, no clamp
        CHECK(!reject_load(base, "v2rej_ok", o_ok, &err),
              "U-V2-REJECT positive control: conformant v2 gated_separate shard LOADS");
    }

    // --- todo-2-6 (V-b1.1): the _dev surface, hermetic CPU-reachable cells ------------
    // (a) device=nullptr and device="CPU" reproduce the legacy load BIT-EXACTLY.
    {
        ExpertSet legacy, dev_null, dev_cpu; std::string err;
        std::string dir = base + "/silu";   // written above
        CHECK(legacy.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, &err),
              "U-DEV-1 legacy load");
        CHECK(dev_null.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, nullptr, &err),
              "U-DEV-1 device=nullptr load");
        CHECK(dev_cpu.load(dir, "f32", pairs_layer(3, NEXP), BufferMode::Plain, "CPU", &err),
              "U-DEV-1 device=\"CPU\" load");
        CHECK(std::strcmp(dev_null.device(), "CPU") == 0 && std::strcmp(dev_cpu.device(), "CPU") == 0,
              "U-DEV-1 device() echoes CPU on the legacy path");
        const int n_tokens = 2, k = 2;
        auto a = make_activation(HID, n_tokens, 99);
        std::vector<uint32_t> tok, eid; std::vector<float> w;
        make_soa(n_tokens, k, NEXP, &tok, &eid, &w);
        ff::kggml::Compute c_legacy(1), c_null(nullptr, 1), c_cpu("CPU", 1);
        CHECK(c_null.ok() && c_cpu.ok(), "U-DEV-1 Compute(nullptr/\"CPU\") ok");
        std::vector<float> o1((size_t) HID * n_tokens), o2 = o1, o3 = o1;
        CHECK(ff::kggml::compute_request(legacy, c_legacy, 3, a.data(), n_tokens, HID,
              tok.data(), eid.data(), w.data(), (int) tok.size(), o1.data(), &err), "U-DEV-1 legacy compute");
        CHECK(ff::kggml::compute_request(dev_null, c_null, 3, a.data(), n_tokens, HID,
              tok.data(), eid.data(), w.data(), (int) tok.size(), o2.data(), &err), "U-DEV-1 nullptr compute");
        CHECK(ff::kggml::compute_request(dev_cpu, c_cpu, 3, a.data(), n_tokens, HID,
              tok.data(), eid.data(), w.data(), (int) tok.size(), o3.data(), &err), "U-DEV-1 CPU compute");
        CHECK(o1 == o2 && o1 == o3, "U-DEV-1 nullptr/\"CPU\" == legacy BIT-EXACT (D-b1 byte-preservation)");
    }
    // (b) unknown device name -> STRUCTURAL error naming the device + the registry list.
    {
        ExpertSet es; std::string err;
        bool ok = es.load(base + "/silu", "f32", pairs_layer(3, NEXP), BufferMode::Plain,
                          "BOGUS9", &err);
        CHECK(!ok, "U-DEV-2 unknown device -> load false (fail-fast, no fallback)");
        CHECK(err.find("BOGUS9") != std::string::npos && err.find("registry") != std::string::npos,
              "U-DEV-2 error names the device + the registry");
        ff::kggml::Compute c("BOGUS9", 1);
        CHECK(!c.ok(), "U-DEV-2 Compute(unknown device) -> ok()==false");
    }

    std::fprintf(stdout, "test-ff-kggml-topology: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
