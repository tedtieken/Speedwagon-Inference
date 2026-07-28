// SPDX-License-Identifier: MIT
// todo-2-20g — the TRUE shape-aware universal reuse fallback: the WIDENED axes + AUTO-ENGAGE.
//
// 2-20f installed a VALIDATED single-family reuse path + a fail-loud guard, and honestly retracted the
// "new arch/shape supported the moment upstream is" contract (mirror_covers keyed on ACTIVATION alone;
// build_reuse_moe_graph hardcoded the qwen3moe/separate/no-clamp/no-scale tuple). 2-20g makes the
// contract REAL: build_reuse_moe_graph now drives the FULL tuple (mapped arch x layout{separate/fused/
// ungated} x clamp x per-expert scale x bias), the resident loader ADMITS the axes it used to reject,
// and mirror_covers is shape-tuple-aware so a mirror-LACKING shape AUTO-ENGAGES reuse with NO force.
//
//   U-20G-SCALE      reuse WITH per-expert scale == a scale-folded-into-weights reference (functional).
//   U-20G-CLAMP      reuse WITH SwiGLU clamp == a hand clamp reference, BIT-EXACT (both modes:
//                    activated_gate_upper (neutral arch) and raw_gate_upper (deepseek4)).
//   U-20G-FUSED      reuse of a gated_fused gate_up == build_fused_moe_graph (the hand mirror's fused
//                    path), BIT-EXACT — the mirror-vs-reuse byte-exact for the fused axis.
//   U-20G-COVERAGE   mirror_covers()/select_reuse_path() are TUPLE-aware: false (auto-reuse, NO force)
//                    for a scale/clamp/fused shape; true (mirror) for a plain shape.
//   U-20G-LOAD       the widened resident loader ADMITS scale/fused/clamp synthetic shards + surfaces
//                    them on LayerTensors (has_scale, gate_up, clamp_limit).
//   U-20G-AUTOENGAGE THE HEADLINE: a synthetic scale-sidecar split the mirror GENUINELY lacks routes to
//                    reuse through compute_request WITHOUT FF_KGGML_FORCE_REUSE, computes correctly vs an
//                    independent reference, and the dispatch witness shows reuse_count>0 / mirror_count==0
//                    for that shape — the existence proof of the retracted contract, now real.

#include "ff/kggml.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>   // getpid

using ff::kggml::Activation;
using ff::kggml::LayerTensors;
using ff::kggml::build_reuse_moe_graph;
using ff::kggml::build_fused_moe_graph;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s\n", msg); ++g_fail; } \
                              else { std::fprintf(stdout, "ok: %s\n", msg); } } while (0)

static const int HID  = 64;   // n_embd
static const int NFF  = 48;   // n_ff
static const int NEXP = 8;    // resident experts (n_present)
static const int NTOK = 2;    // tokens
static const int K    = 4;    // experts used per token

static std::vector<float> randf(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> v(n);
    for (auto & x : v) { x = nd(rng); }
    return v;
}

// One ggml context + CPU buffer of resident tensors and a LayerTensors view of them.
struct ResidentSet {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    LayerTensors lt;
    ~ResidentSet() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

// Generic resident-set builder: gate/up [HID,NFF,NEXP] (gate optional), down [NFF,HID,NEXP], optional
// per-expert scale [NEXP], optional fused gate_up [HID,2*NFF,NEXP]. Sets the corresponding LayerTensors.
struct SetSpec {
    const std::vector<float> * gate = nullptr;   // [HID*NFF*NEXP] or null
    const std::vector<float> * up   = nullptr;   // [HID*NFF*NEXP] or null (null when fused)
    const std::vector<float> * down = nullptr;   // [NFF*HID*NEXP]
    const std::vector<float> * gate_up = nullptr;// [HID*2*NFF*NEXP] or null
    const std::vector<float> * gs = nullptr;     // [NEXP] scale
    const std::vector<float> * us = nullptr;
    const std::vector<float> * ds = nullptr;
    float clamp = 0.0f; bool clamp_raw = false;
};
static void make_set(ResidentSet & r, const SetSpec & s) {
    ggml_init_params wp; wp.mem_buffer = nullptr; wp.no_alloc = true;
    wp.mem_size = ggml_tensor_overhead() * 16;
    r.ctx = ggml_init(wp);
    ggml_tensor *g=nullptr,*u=nullptr,*d=nullptr,*gu=nullptr,*gst=nullptr,*ust=nullptr,*dst=nullptr;
    if (s.gate)    g  = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    if (s.up)      u  = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, NFF, NEXP);
    d  = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, NFF, HID, NEXP);
    if (s.gate_up) gu = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, HID, 2*NFF, NEXP);
    if (s.gs)      gst = ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, NEXP);
    if (s.us)      ust = ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, NEXP);
    if (s.ds)      dst = ggml_new_tensor_1d(r.ctx, GGML_TYPE_F32, NEXP);
    r.buf = ggml_backend_alloc_ctx_tensors_from_buft(r.ctx, ggml_backend_cpu_buffer_type());
    auto set = [](ggml_tensor * t, const std::vector<float> * v) {
        if (t && v) { ggml_backend_tensor_set(t, v->data(), 0, v->size()*sizeof(float)); }
    };
    set(g,s.gate); set(u,s.up); set(d,s.down); set(gu,s.gate_up);
    set(gst,s.gs); set(ust,s.us); set(dst,s.ds);
    r.lt.gate = g; r.lt.up = u; r.lt.down = d; r.lt.gate_up = gu;
    r.lt.gate_s = gst; r.lt.up_s = ust; r.lt.down_s = dst; r.lt.has_scale = (gst||ust||dst);
    r.lt.clamp_limit = s.clamp; r.lt.clamp_raw_gate = s.clamp_raw;
    r.lt.n_present = NEXP;
    r.lt.slot_of_expert.assign(NEXP, 0);
    for (int i = 0; i < NEXP; ++i) r.lt.slot_of_expert[i] = i;
}

// Run a builder graph. cur2d selects the 2-D cur shape (reuse) vs 3-D (hand ref). Returns [HID*NTOK].
template <typename BuildFn>
static std::vector<float> run(const std::vector<float> & cur_data, const std::vector<int32_t> & ids_data,
                              const std::vector<float> & wsel_data, bool cur2d, BuildFn build) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * cur = cur2d ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, NTOK)
                              : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, HID, 1, NTOK);
    ggml_set_input(cur);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, NTOK); ggml_set_input(ids);
    ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, NTOK); ggml_set_input(wsel);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * moe = build(ctx, gf, cur, ids, wsel);
    std::vector<float> out;
    if (moe) {
        ggml_set_output(moe);
        ggml_build_forward_expand(gf, moe);
        ggml_gallocr_alloc_graph(galloc, gf);
        ggml_backend_tensor_set(cur,  cur_data.data(),  0, cur_data.size()  * sizeof(float));
        ggml_backend_tensor_set(ids,  ids_data.data(),  0, ids_data.size()  * sizeof(int32_t));
        ggml_backend_tensor_set(wsel, wsel_data.data(), 0, wsel_data.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        out.resize((size_t) HID * NTOK);
        ggml_backend_tensor_get(moe, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_free(ctx); ggml_gallocr_free(galloc); ggml_backend_free(backend);
    return out;
}

// Hand reference: separate gate/up path (op-for-op), no scale/clamp. Used for the fold-into-weights
// scale oracle (weights pre-scaled on host -> this unscaled path is the independent computation).
static ggml_tensor * ref_separate(ggml_context * ctx, const LayerTensors & lt,
                                  ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * wsel, Activation act) {
    ggml_tensor * u = ggml_mul_mat_id(ctx, lt.up, cur, ids);
    ggml_tensor * g = ggml_mul_mat_id(ctx, lt.gate, cur, ids);
    ggml_tensor * a = act == Activation::Silu ? ggml_swiglu_split(ctx, g, u)
                    : act == Activation::Gelu ? ggml_geglu_split(ctx, g, u)
                                              : ggml_reglu_split(ctx, g, u);
    ggml_tensor * d = ggml_mul_mat_id(ctx, lt.down, a, ids);
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], (size_t) i*weighted->nb[1]));
    return ggml_cont(ctx, moe);
}

// Hand clamp reference — op-for-op ff_build_moe_ffn's LLM_FFN_SILU clamp branch (both modes).
static ggml_tensor * ref_clamp(ggml_context * ctx, const LayerTensors & lt, ggml_tensor * cur,
                               ggml_tensor * ids, ggml_tensor * wsel, float limit, bool raw_gate) {
    ggml_tensor * up = ggml_mul_mat_id(ctx, lt.up, cur, ids);
    up = ggml_clamp(ctx, up, -limit, limit);                    // both modes: up clamped first
    ggml_tensor * gate = ggml_mul_mat_id(ctx, lt.gate, cur, ids);
    ggml_tensor * a;
    if (raw_gate) {                                             // deepseek4: clamp raw gate then swiglu
        gate = ggml_clamp(ctx, gate, -INFINITY, limit);
        a = ggml_swiglu_split(ctx, gate, up);
    } else {                                                    // activated_gate_upper: silu, clamp, mul
        ggml_tensor * ga = ggml_silu(ctx, gate);
        ga = ggml_clamp(ctx, ga, -INFINITY, limit);
        a = ggml_mul(ctx, ga, up);
    }
    ggml_tensor * d = ggml_mul_mat_id(ctx, lt.down, a, ids);
    ggml_tensor * weighted = ggml_mul(ctx, d, wsel);
    ggml_tensor * moe = ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], 0);
    for (int i = 1; i < K; ++i)
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, weighted, HID, NTOK, weighted->nb[2], (size_t) i*weighted->nb[1]));
    return ggml_cont(ctx, moe);
}

static void inputs(uint32_t seed, std::vector<float> & cur, std::vector<float> & wsel,
                   std::vector<int32_t> & ids) {
    cur  = randf((size_t) HID*NTOK, seed+7);
    wsel = randf((size_t) K*NTOK,   seed+8);
    ids.assign((size_t) K*NTOK, 0);
    std::mt19937 rng(seed+9); for (auto & x : ids) x = (int32_t)(rng() % NEXP);
}
static bool bitexact(const std::vector<float> & a, const std::vector<float> & b) {
    return !a.empty() && a.size()==b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float))==0;
}
static float maxabsdiff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size()!=b.size()) return 1e30f;
    float m = 0; for (size_t i=0;i<a.size();++i) m = std::max(m, std::fabs(a[i]-b[i])); return m;
}

// U-20G-SCALE: reuse with per-expert scale == the SAME model with scale FOLDED into the weight rows
// (an independent host-side computation), functional (float rounding differs between s*(W@x) and
// (s*W)@x). This proves the scale axis is wired + numerically correct through the reuse builder.
static void oracle_scale(uint32_t seed) {
    auto g = randf((size_t)HID*NFF*NEXP, seed+1), u = randf((size_t)HID*NFF*NEXP, seed+2),
         d = randf((size_t)NFF*HID*NEXP, seed+3);
    auto gs = randf(NEXP, seed+4), us = randf(NEXP, seed+5), ds = randf(NEXP, seed+6);
    for (auto & x : gs) x = 0.5f + std::fabs(x); for (auto & x : us) x = 0.5f + std::fabs(x);
    for (auto & x : ds) x = 0.5f + std::fabs(x);   // positive scales
    std::vector<float> cur, wsel; std::vector<int32_t> ids; inputs(seed, cur, wsel, ids);

    SetSpec ss; ss.gate=&g; ss.up=&u; ss.down=&d; ss.gs=&gs; ss.us=&us; ss.ds=&ds;
    ResidentSet R; make_set(R, ss);
    std::string e;
    auto reuse = run(cur, ids, wsel, true,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            return build_reuse_moe_graph(c, gf, &R.lt, cu, id, ws, Activation::Silu, "qwen3moe", HID, K, NTOK, &e); });
    CHECK(!reuse.empty(), "U-20G-SCALE reuse graph built + computed");
    if (reuse.empty()) std::fprintf(stderr, "  err: %s\n", e.c_str());

    // Fold scale into weights (per expert): gate_row[e]*=gs[e], up_row[e]*=us[e], down_row[e]*=ds[e].
    auto gf=g, uf=u, df=d;
    for (int e2=0;e2<NEXP;++e2){
        for (int i=0;i<HID*NFF;++i){ gf[(size_t)e2*HID*NFF+i]*=gs[e2]; uf[(size_t)e2*HID*NFF+i]*=us[e2]; }
        for (int i=0;i<NFF*HID;++i){ df[(size_t)e2*NFF*HID+i]*=ds[e2]; }
    }
    SetSpec fs; fs.gate=&gf; fs.up=&uf; fs.down=&df; ResidentSet F; make_set(F, fs);
    auto ref = run(cur, ids, wsel, false,
        [&](ggml_context*c, ggml_cgraph*gf2, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            (void)gf2; return ref_separate(c, F.lt, cu, id, ws, Activation::Silu); });
    float md = maxabsdiff(reuse, ref);
    CHECK(md < 1e-4f, "U-20G-SCALE reuse(scale) ~= scale-folded reference (functional, max|diff|<1e-4)");
    std::fprintf(stdout, "  (scale max|diff| = %.2e)\n", md);
}

// U-20G-CLAMP: reuse with clamp == hand clamp reference, BIT-EXACT (both modes).
static void oracle_clamp(uint32_t seed, bool raw_gate, const char * arch, const char * label) {
    auto g = randf((size_t)HID*NFF*NEXP, seed+1), u = randf((size_t)HID*NFF*NEXP, seed+2),
         d = randf((size_t)NFF*HID*NEXP, seed+3);
    std::vector<float> cur, wsel; std::vector<int32_t> ids; inputs(seed, cur, wsel, ids);
    const float limit = 0.3f;
    SetSpec ss; ss.gate=&g; ss.up=&u; ss.down=&d; ss.clamp=limit; ss.clamp_raw=raw_gate;
    ResidentSet R; make_set(R, ss);
    std::string e;
    auto reuse = run(cur, ids, wsel, true,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            return build_reuse_moe_graph(c, gf, &R.lt, cu, id, ws, Activation::Silu, arch, HID, K, NTOK, &e); });
    CHECK(!reuse.empty(), (std::string("U-20G-CLAMP ")+label+" reuse graph built").c_str());
    if (reuse.empty()) std::fprintf(stderr, "  err: %s\n", e.c_str());
    auto ref = run(cur, ids, wsel, false,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            (void)gf; return ref_clamp(c, R.lt, cu, id, ws, limit, raw_gate); });
    CHECK(bitexact(reuse, ref), (std::string("U-20G-CLAMP ")+label+" reuse(clamp)==hand clamp ref (BIT-EXACT)").c_str());
    // negative: the OTHER mode must differ (the mode is real, not ignored).
    auto ref_other = run(cur, ids, wsel, false,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            (void)gf; return ref_clamp(c, R.lt, cu, id, ws, limit, !raw_gate); });
    CHECK(!bitexact(reuse, ref_other), (std::string("U-20G-CLAMP ")+label+" != the other clamp mode (mode is real)").c_str());
}

// U-20G-FUSED: reuse of a gated_fused gate_up == build_fused_moe_graph, BIT-EXACT.
static void oracle_fused(uint32_t seed) {
    auto gu = randf((size_t)HID*2*NFF*NEXP, seed+1), d = randf((size_t)NFF*HID*NEXP, seed+3);
    std::vector<float> cur, wsel; std::vector<int32_t> ids; inputs(seed, cur, wsel, ids);
    SetSpec ss; ss.gate_up=&gu; ss.down=&d; ResidentSet R; make_set(R, ss);
    std::string e;
    auto reuse = run(cur, ids, wsel, true,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            return build_reuse_moe_graph(c, gf, &R.lt, cu, id, ws, Activation::Silu, "qwen35moe", HID, K, NTOK, &e); });
    CHECK(!reuse.empty(), "U-20G-FUSED reuse graph built + computed");
    if (reuse.empty()) std::fprintf(stderr, "  err: %s\n", e.c_str());
    auto mirror = run(cur, ids, wsel, false,
        [&](ggml_context*c, ggml_cgraph*gf, ggml_tensor*cu, ggml_tensor*id, ggml_tensor*ws){
            std::string fe; return build_fused_moe_graph(c, R.lt.gate_up, R.lt.down, cu, id, ws, Activation::Silu, HID, K, NTOK, &fe); });
    CHECK(bitexact(reuse, mirror), "U-20G-FUSED reuse(gate_up)==build_fused_moe_graph (mirror fused, BIT-EXACT)");
}

// ---- synthetic-shard writers (real F32 weights) for loader admission + auto-engage ---------------
// A gated_separate silu shard for expert E with optional per-expert scale sidecars. Weights are the
// per-expert slice of the provided full arrays.
static bool write_gated_shard(const std::string & path, const char * arch, int hid, int ff, int L, int E,
                              const std::vector<float> & gate, const std::vector<float> & up,
                              const std::vector<float> & down, const float * gs, const float * us, const float * ds) {
    ggml_init_params ip; ip.mem_buffer=nullptr; ip.no_alloc=false;
    ip.mem_size = ggml_tensor_overhead()*12 + (size_t)(2*hid*ff + ff*hid + 3)*sizeof(float) + 8192;
    ggml_context * c = ggml_init(ip); if (!c) return false;
    ggml_tensor * g = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(g, "ffn_gate");
    ggml_tensor * u = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(u, "ffn_up");
    ggml_tensor * d = ggml_new_tensor_2d(c, GGML_TYPE_F32, ff,  hid); ggml_set_name(d, "ffn_down");
    std::memcpy(g->data, gate.data()+(size_t)E*hid*ff, (size_t)hid*ff*sizeof(float));
    std::memcpy(u->data, up.data()  +(size_t)E*hid*ff, (size_t)hid*ff*sizeof(float));
    std::memcpy(d->data, down.data()+(size_t)E*ff*hid, (size_t)ff*hid*sizeof(float));
    ggml_tensor *gst=nullptr,*ust=nullptr,*dst=nullptr;
    if (gs) { gst = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(gst,"ffn_gate_scale"); ((float*)gst->data)[0]=gs[E]; }
    if (us) { ust = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(ust,"ffn_up_scale");   ((float*)ust->data)[0]=us[E]; }
    if (ds) { dst = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(dst,"ffn_down_scale"); ((float*)dst->data)[0]=ds[E]; }
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_str(gg, "general.architecture", arch);
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t)hid);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t)ff);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t)L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t)E);
    gguf_add_tensor(gg, g); gguf_add_tensor(gg, u); gguf_add_tensor(gg, d);
    if (gst) gguf_add_tensor(gg, gst); if (ust) gguf_add_tensor(gg, ust); if (dst) gguf_add_tensor(gg, dst);
    bool ok = gguf_write_to_file(gg, path.c_str(), false);
    gguf_free(gg); ggml_free(c); return ok;
}
// A gated_fused shard: one ffn_gate_up [hid, 2*ff] + ffn_down.
static bool write_fused_shard(const std::string & path, const char * arch, int hid, int ff, int L, int E) {
    ggml_init_params ip; ip.mem_buffer=nullptr; ip.no_alloc=false;
    ip.mem_size = ggml_tensor_overhead()*8 + (size_t)(hid*2*ff + ff*hid)*sizeof(float) + 8192;
    ggml_context * c = ggml_init(ip); if (!c) return false;
    ggml_tensor * gu = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, 2*ff); ggml_set_name(gu, "ffn_gate_up");
    ggml_tensor * d  = ggml_new_tensor_2d(c, GGML_TYPE_F32, ff, hid);   ggml_set_name(d, "ffn_down");
    std::memset(gu->data, 0, ggml_nbytes(gu)); std::memset(d->data, 0, ggml_nbytes(d));
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_str(gg, "general.architecture", arch);
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t)hid);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t)ff);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_fused");
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t)L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t)E);
    gguf_add_tensor(gg, gu); gguf_add_tensor(gg, d);
    bool ok = gguf_write_to_file(gg, path.c_str(), false);
    gguf_free(gg); ggml_free(c); return ok;
}

// ---- gap-fix-1 (G4/G5/G6): a FLEXIBLE gated_separate shard writer -------------------------------
// Writes one expert's gated_separate silu shard with any combination of per-expert scale sidecars,
// per-component bias sidecars, and the paired SwiGLU-clamp keys. `mode_only` writes swiglu_clamp_mode
// WITHOUT swiglu_clamp (the G6 paired-key negative). Weights are the per-expert slice of full arrays.
struct FullShard {
    const char * arch = "qwen3moe";
    int hid, ff, L, E;
    const std::vector<float> * gate = nullptr;   // [hid*ff*nexp]
    const std::vector<float> * up   = nullptr;
    const std::vector<float> * down = nullptr;   // [ff*hid*nexp]
    const float * gs = nullptr, * us = nullptr, * ds = nullptr;      // per-expert scale [nexp]
    const std::vector<float> * gb = nullptr;     // gate bias [ff*nexp]
    const std::vector<float> * ub = nullptr;     // up   bias [ff*nexp]
    const std::vector<float> * db = nullptr;     // down bias [hid*nexp]
    bool  has_clamp = false; float clamp = 0.0f; const char * clamp_mode = nullptr;
    bool  mode_only = false;                     // G6: write swiglu_clamp_mode without swiglu_clamp
};
static bool write_full_shard(const std::string & path, const FullShard & s) {
    const int hid = s.hid, ff = s.ff, E = s.E;
    ggml_init_params ip; ip.mem_buffer=nullptr; ip.no_alloc=false;
    ip.mem_size = ggml_tensor_overhead()*20 + (size_t)(2*hid*ff + ff*hid + 2*ff + hid + 3)*sizeof(float) + 16384;
    ggml_context * c = ggml_init(ip); if (!c) return false;
    ggml_tensor * g = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(g, "ffn_gate");
    ggml_tensor * u = ggml_new_tensor_2d(c, GGML_TYPE_F32, hid, ff); ggml_set_name(u, "ffn_up");
    ggml_tensor * d = ggml_new_tensor_2d(c, GGML_TYPE_F32, ff,  hid); ggml_set_name(d, "ffn_down");
    std::memcpy(g->data, s.gate->data()+(size_t)E*hid*ff, (size_t)hid*ff*sizeof(float));
    std::memcpy(u->data, s.up->data()  +(size_t)E*hid*ff, (size_t)hid*ff*sizeof(float));
    std::memcpy(d->data, s.down->data()+(size_t)E*ff*hid, (size_t)ff*hid*sizeof(float));
    gguf_context * gg = gguf_init_empty();
    gguf_set_val_str(gg, "general.architecture", s.arch);
    gguf_set_val_u32(gg, "speedwagon.hidden_size", (uint32_t)hid);
    gguf_set_val_u32(gg, "speedwagon.ffn_intermediate_size", (uint32_t)ff);
    gguf_set_val_str(gg, "speedwagon.activation_fn", "silu");
    gguf_set_val_u32(gg, "speedwagon.shard_schema_version", 2u);
    gguf_set_val_str(gg, "speedwagon.ffn_layout", "gated_separate");
    gguf_set_val_u32(gg, "speedwagon.layer_idx", (uint32_t)s.L);
    gguf_set_val_u32(gg, "speedwagon.expert_id", (uint32_t)E);
    if (s.has_clamp) { gguf_set_val_f32(gg, "speedwagon.swiglu_clamp", s.clamp); }
    if (s.clamp_mode) { gguf_set_val_str(gg, "speedwagon.swiglu_clamp_mode", s.clamp_mode); }
    if (s.mode_only) { gguf_set_val_str(gg, "speedwagon.swiglu_clamp_mode", "activated_gate_upper"); }
    gguf_add_tensor(gg, g); gguf_add_tensor(gg, u); gguf_add_tensor(gg, d);
    // bias sidecars (gate/up [ff], down [hid]) — uniform all-or-none per shard.
    if (s.gb && s.ub && s.db) {
        ggml_tensor * gbt = ggml_new_tensor_1d(c, GGML_TYPE_F32, ff);  ggml_set_name(gbt, "ffn_gate_bias");
        ggml_tensor * ubt = ggml_new_tensor_1d(c, GGML_TYPE_F32, ff);  ggml_set_name(ubt, "ffn_up_bias");
        ggml_tensor * dbt = ggml_new_tensor_1d(c, GGML_TYPE_F32, hid); ggml_set_name(dbt, "ffn_down_bias");
        std::memcpy(gbt->data, s.gb->data()+(size_t)E*ff,  (size_t)ff*sizeof(float));
        std::memcpy(ubt->data, s.ub->data()+(size_t)E*ff,  (size_t)ff*sizeof(float));
        std::memcpy(dbt->data, s.db->data()+(size_t)E*hid, (size_t)hid*sizeof(float));
        gguf_add_tensor(gg, gbt); gguf_add_tensor(gg, ubt); gguf_add_tensor(gg, dbt);
    }
    // scale sidecars ([1] per expert) — uniform all-or-none per shard.
    if (s.gs && s.us && s.ds) {
        ggml_tensor * gst = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(gst,"ffn_gate_scale"); ((float*)gst->data)[0]=s.gs[E];
        ggml_tensor * ust = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(ust,"ffn_up_scale");   ((float*)ust->data)[0]=s.us[E];
        ggml_tensor * dst = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1); ggml_set_name(dst,"ffn_down_scale"); ((float*)dst->data)[0]=s.ds[E];
        gguf_add_tensor(gg, gst); gguf_add_tensor(gg, ust); gguf_add_tensor(gg, dst);
    }
    bool ok = gguf_write_to_file(gg, path.c_str(), false);
    gguf_free(gg); ggml_free(c); return ok;
}

// U-20G-COMPOSED (G4): the composed scale+bias axis. A spec-legal gated_separate layer carrying BOTH
// per-component bias AND per-expert scale needs 9 tensors/layer (3 weights + 3 bias + 3 scale) — the
// prior `6*layers+8` metadata-context budget under-sized it (3 such layers -> 27 needed, 26 given ->
// ggml_init OOM at tensor creation). This loads a 3-LAYER composed set (the capacity regression that
// would have caught the bug) AND computes one layer through the reuse leg (composed -> mirror-uncovered).
static void composed_scale_bias() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int hid = 16, ff = 12, nexp = 4, k = 2, ntok = 1;
    const int layers[3] = {2, 5, 9};
    fs::path dir = fs::temp_directory_path() / ("ff-20g-composed-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    auto gate = randf((size_t)hid*ff*nexp, 21), up = randf((size_t)hid*ff*nexp, 22), down = randf((size_t)ff*hid*nexp, 23);
    auto gb = randf((size_t)ff*nexp, 24), ub = randf((size_t)ff*nexp, 25), db = randf((size_t)hid*nexp, 26);
    std::vector<float> gs(nexp), us(nexp), ds(nexp);
    { auto a=randf(nexp,27),b=randf(nexp,28),cc=randf(nexp,29);
      for(int i=0;i<nexp;++i){gs[i]=0.5f+std::fabs(a[i]); us[i]=0.5f+std::fabs(b[i]); ds[i]=0.5f+std::fabs(cc[i]);} }
    bool wrote = true;
    std::vector<std::pair<int,int>> pairs;
    for (int li=0; li<3; ++li) { int L = layers[li];
        for (int e=0;e<nexp;++e) {
            FullShard s; s.hid=hid; s.ff=ff; s.L=L; s.E=e;
            s.gate=&gate; s.up=&up; s.down=&down;
            s.gs=gs.data(); s.us=us.data(); s.ds=ds.data();
            s.gb=&gb; s.ub=&ub; s.db=&db;
            std::string p = (dir / ("model-layer-"+std::to_string(L)+"-expert-"+std::to_string(e)+".f32.gguf_ff")).string();
            wrote = wrote && write_full_shard(p, s);
            pairs.push_back({L,e});
        }
    }
    CHECK(wrote, "U-20G-COMPOSED synthetic 3-layer composed scale+bias split written");
    ExpertSet es; std::string err;
    bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
    CHECK(loaded, "U-20G-COMPOSED 3-layer composed scale+bias set LOADS (capacity regression: 9 tensors/layer, "
                  "was `6*layers+8` -> alloc abort at >=3 composed layers)");
    if (!loaded) std::fprintf(stderr, "  load err: %s\n", err.c_str());
    if (loaded) {
        const LayerTensors * lt = es.get(layers[0]);
        CHECK(lt && lt->has_bias && lt->has_scale && lt->gate_b && lt->up_s,
              "U-20G-COMPOSED composed layer surfaces has_bias + has_scale together");
        CHECK(lt && !mirror_covers(*lt, Activation::Silu),
              "U-20G-COMPOSED composed shape is mirror-uncovered (routes to reuse)");
        Compute compute(1);
        std::vector<float> act = randf((size_t)hid*ntok, 55), out((size_t)hid*ntok, 0.0f);
        uint32_t tok[2]={0,0}, exp[2]={0,2}; float w[2]={0.6f,0.4f};
        reset_dispatch_witness();
        std::string cerr;
        bool ok = compute_request(es, compute, layers[0], act.data(), ntok, hid, tok, exp, w, 2, out.data(), &cerr);
        CHECK(ok, "U-20G-COMPOSED compute_request SUCCEEDS on the composed scale+bias layer (reuse leg)");
        if (!ok) std::fprintf(stderr, "  compute err: %s\n", cerr.c_str());
        DispatchWitness wit = dispatch_witness();
        CHECK(wit.reuse_count > 0 && wit.mirror_count == 0,
              "U-20G-COMPOSED composed layer dispatched to reuse (witness reuse>0, mirror==0)");
    }
    fs::remove_all(dir, ec);
}

// U-20G-MIXED (G5): per-LAYER uniformity. ff-split v0v9 §3.2.2 requires the layout/scale/clamp axes be
// uniform among the experts OF A LAYER, NOT across the whole split. A spec-valid mixed model — one
// scale-bearing layer beside a plain layer, and two layers with DIFFERING legal clamp limits — must
// LOAD and dispatch EACH LAYER by its own tuple. (The prior code enforced whole-set uniformity and
// rejected such a model.) Also keeps intra-LAYER inconsistency fail-loud (the real invariant).
static void mixed_per_layer() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int hid = 16, ff = 12, nexp = 4, k = 2, ntok = 1;
    const int L_scale = 4, L_plain = 8, L_clamp = 12;   // scale / plain / clamp(0.5) layers
    fs::path dir = fs::temp_directory_path() / ("ff-20g-mixed-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    auto gate = randf((size_t)hid*ff*nexp, 31), up = randf((size_t)hid*ff*nexp, 32), down = randf((size_t)ff*hid*nexp, 33);
    std::vector<float> gs(nexp), us(nexp), ds(nexp);
    { auto a=randf(nexp,34),b=randf(nexp,35),cc=randf(nexp,36);
      for(int i=0;i<nexp;++i){gs[i]=0.5f+std::fabs(a[i]); us[i]=0.5f+std::fabs(b[i]); ds[i]=0.5f+std::fabs(cc[i]);} }
    std::vector<std::pair<int,int>> pairs;
    bool wrote = true;
    for (int e=0;e<nexp;++e) {
        FullShard sc; sc.hid=hid; sc.ff=ff; sc.L=L_scale; sc.E=e; sc.gate=&gate; sc.up=&up; sc.down=&down;
        sc.gs=gs.data(); sc.us=us.data(); sc.ds=ds.data();
        FullShard pl; pl.hid=hid; pl.ff=ff; pl.L=L_plain; pl.E=e; pl.gate=&gate; pl.up=&up; pl.down=&down;
        FullShard cl; cl.hid=hid; cl.ff=ff; cl.L=L_clamp; cl.E=e; cl.gate=&gate; cl.up=&up; cl.down=&down;
        cl.has_clamp=true; cl.clamp=0.5f; cl.clamp_mode="activated_gate_upper";
        auto pth=[&](int L){ return (dir/("model-layer-"+std::to_string(L)+"-expert-"+std::to_string(e)+".f32.gguf_ff")).string(); };
        wrote = wrote && write_full_shard(pth(L_scale), sc)
                      && write_full_shard(pth(L_plain), pl)
                      && write_full_shard(pth(L_clamp), cl);
        pairs.push_back({L_scale,e}); pairs.push_back({L_plain,e}); pairs.push_back({L_clamp,e});
    }
    CHECK(wrote, "U-20G-MIXED mixed per-layer split written (scale layer + plain layer + clamp layer)");
    ExpertSet es; std::string err;
    bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
    CHECK(loaded, "U-20G-MIXED spec-valid mixed model LOADS (per-LAYER uniformity, ff-split v0v9 §3.2.2 — "
                  "was whole-SET uniformity, rejected)");
    if (!loaded) std::fprintf(stderr, "  load err: %s\n", err.c_str());
    if (loaded) {
        const LayerTensors * lts = es.get(L_scale);
        const LayerTensors * ltp = es.get(L_plain);
        const LayerTensors * ltc = es.get(L_clamp);
        CHECK(lts && lts->has_scale && ltp && !ltp->has_scale,
              "U-20G-MIXED scale layer has_scale=true, plain layer has_scale=false (per-layer tuple)");
        CHECK(ltc && std::fabs(ltc->clamp_limit - 0.5f) < 1e-6f && (!ltp || ltp->clamp_limit == 0.0f),
              "U-20G-MIXED clamp layer carries its OWN clamp limit (0.5), plain layer none (per-layer)");
        unsetenv("FF_KGGML_FORCE_REUSE");
        CHECK(lts && select_reuse_path(*lts, Activation::Silu) &&
              ltp && !select_reuse_path(*ltp, Activation::Silu) &&
              ltc && select_reuse_path(*ltc, Activation::Silu),
              "U-20G-MIXED each layer dispatches by its OWN tuple (scale->reuse, plain->mirror, clamp->reuse)");
        // compute both a reuse layer AND the mirror layer -> witness shows BOTH legs served.
        Compute compute(1);
        std::vector<float> act = randf((size_t)hid*ntok, 66), out((size_t)hid*ntok, 0.0f);
        uint32_t tok[2]={0,0}, exp[2]={0,2}; float w[2]={0.6f,0.4f};
        reset_dispatch_witness();
        std::string ce1, ce2;
        bool ok1 = compute_request(es, compute, L_scale, act.data(), ntok, hid, tok, exp, w, 2, out.data(), &ce1);
        bool ok2 = compute_request(es, compute, L_plain, act.data(), ntok, hid, tok, exp, w, 2, out.data(), &ce2);
        CHECK(ok1 && ok2, "U-20G-MIXED compute_request SUCCEEDS on both the scale (reuse) and plain (mirror) layers");
        if (!ok1) std::fprintf(stderr, "  scale-layer err: %s\n", ce1.c_str());
        if (!ok2) std::fprintf(stderr, "  plain-layer err: %s\n", ce2.c_str());
        DispatchWitness wit = dispatch_witness();
        CHECK(wit.reuse_count > 0 && wit.mirror_count > 0,
              "U-20G-MIXED witness shows BOTH legs served (scale layer reuse, plain layer mirror)");
        std::fprintf(stdout, "  (mixed witness: reuse=%llu mirror=%llu)\n",
                     (unsigned long long)wit.reuse_count, (unsigned long long)wit.mirror_count);
    }
    fs::remove_all(dir, ec);

    // NEGATIVE (per-layer invariant preserved): intra-LAYER scale inconsistency stays fail-loud —
    // expert 0 scale-bearing, expert 1 plain, SAME layer -> load must fail (the real uniformity rule).
    fs::path bdir = fs::temp_directory_path() / ("ff-20g-mixbad-" + std::to_string((long) getpid()));
    fs::create_directories(bdir, ec);
    const int Lb = 3;
    FullShard s0; s0.hid=hid; s0.ff=ff; s0.L=Lb; s0.E=0; s0.gate=&gate; s0.up=&up; s0.down=&down;
    s0.gs=gs.data(); s0.us=us.data(); s0.ds=ds.data();               // expert 0: scale-bearing
    FullShard s1; s1.hid=hid; s1.ff=ff; s1.L=Lb; s1.E=1; s1.gate=&gate; s1.up=&up; s1.down=&down;  // expert 1: plain
    bool bw = write_full_shard((bdir/("model-layer-"+std::to_string(Lb)+"-expert-0.f32.gguf_ff")).string(), s0)
           && write_full_shard((bdir/("model-layer-"+std::to_string(Lb)+"-expert-1.f32.gguf_ff")).string(), s1);
    CHECK(bw, "U-20G-MIXED-NEG intra-layer inconsistent split written");
    ExpertSet esb; std::string berr;
    std::vector<std::pair<int,int>> bpairs = {{Lb,0},{Lb,1}};
    bool bloaded = bw && esb.load(bdir.string(), "f32", bpairs, BufferMode::Plain, &berr);
    CHECK(!bloaded, "U-20G-MIXED-NEG intra-LAYER scale inconsistency stays FAIL-LOUD (per-layer uniformity)");
    if (bloaded) std::fprintf(stderr, "  (unexpected load ok)\n");
    fs::remove_all(bdir, ec);
}

// U-20G-PAIRED (G6/R6): the SwiGLU-clamp keys are PAIRED — present-or-absent TOGETHER (ff-split v0v9
// §3.2.2). BOTH unpaired directions are fatal:
//   * swiglu_clamp_mode WITHOUT swiglu_clamp previously loaded SILENTLY as unclamped (the mode was only
//     read inside the clamp-present branch) — G6 made it fatal (kggml.cpp: the have_mode branch).
//   * swiglu_clamp WITHOUT swiglu_clamp_mode is fatal too (the runtime requires the mode inside the
//     clamp-present branch — kggml.cpp:~323/:334). gap-fix-2 (R6) adds this direction; the old test
//     only exercised mode-only, though the comment claimed both.
static void paired_clamp_keys() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int hid = 16, ff = 12;
    auto gate = randf((size_t)hid*ff, 41), up = randf((size_t)hid*ff, 42), down = randf((size_t)ff*hid, 43);
    fs::path dir = fs::temp_directory_path() / ("ff-20g-paired-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    const int L = 6;
    // Direction 1: mode present, clamp ABSENT.
    {
        FullShard s; s.hid=hid; s.ff=ff; s.L=L; s.E=0; s.gate=&gate; s.up=&up; s.down=&down;
        s.mode_only = true;   // swiglu_clamp_mode present, swiglu_clamp ABSENT
        std::string p = (dir/("model-layer-"+std::to_string(L)+"-expert-0.f32.gguf_ff")).string();
        bool wrote = write_full_shard(p, s);
        CHECK(wrote, "U-20G-PAIRED mode-only (no clamp) shard written");
        ExpertSet es; std::string err;
        std::vector<std::pair<int,int>> pairs = {{L,0}};
        bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
        CHECK(!loaded, "U-20G-PAIRED swiglu_clamp_mode WITHOUT swiglu_clamp is FATAL (paired keys, ff-split v0v9 §3.2.2)");
        CHECK(!loaded && err.find("swiglu_clamp_mode") != std::string::npos,
              "U-20G-PAIRED (mode-only) the fatal error names the unpaired mode key");
        if (loaded) std::fprintf(stderr, "  (unexpected: mode-only loaded silently as unclamped)\n");
    }
    // Direction 2 (R6): clamp present, mode ABSENT. write_full_shard writes swiglu_clamp iff has_clamp and
    // swiglu_clamp_mode iff clamp_mode!=nullptr — so has_clamp + clamp_mode=nullptr emits the clamp key with
    // NO mode key. The runtime (read_shard_specs clamp-present branch) requires the mode -> fatal.
    {
        std::error_code ec2; fs::create_directories(dir, ec2);
        FullShard s; s.hid=hid; s.ff=ff; s.L=L; s.E=0; s.gate=&gate; s.up=&up; s.down=&down;
        s.has_clamp = true; s.clamp = 0.5f; s.clamp_mode = nullptr;   // clamp present, mode ABSENT
        std::string p = (dir/("model-layer-"+std::to_string(L)+"-expert-0.f32.gguf_ff")).string();
        bool wrote = write_full_shard(p, s);
        CHECK(wrote, "U-20G-PAIRED clamp-only (no mode) shard written");
        ExpertSet es; std::string err;
        std::vector<std::pair<int,int>> pairs = {{L,0}};
        bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
        CHECK(!loaded, "U-20G-PAIRED swiglu_clamp WITHOUT swiglu_clamp_mode is FATAL (paired keys, ff-split v0v9 §3.2.2)");
        CHECK(!loaded && err.find("swiglu_clamp_mode") != std::string::npos,
              "U-20G-PAIRED (clamp-only) the fatal error names the missing mode key");
        if (loaded) std::fprintf(stderr, "  (unexpected: clamp-only loaded)\n");
    }
    fs::remove_all(dir, ec);
}

// U-20G-CLAMP-LEGAL (R4): the resident clamp LIMIT must be finite and > 1e-6 (ff-split v0v9 §3.2.2 —
// the splitter emits the key only for a finite >1e-6 limit; 0/negative/NaN/Inf are malformed). Each
// illegal value loads a paired clamp+mode shard and asserts fail-loud at read.
static void clamp_legality() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int hid = 16, ff = 12;
    auto gate = randf((size_t)hid*ff, 61), up = randf((size_t)hid*ff, 62), down = randf((size_t)ff*hid, 63);
    const int L = 4;
    struct Case { const char * name; float v; };
    const Case cases[] = {
        {"zero", 0.0f}, {"negative", -1.0f}, {"tiny(<=1e-6)", 1e-7f},
        {"NaN", std::numeric_limits<float>::quiet_NaN()},
        {"Inf", std::numeric_limits<float>::infinity()},
    };
    for (const Case & c : cases) {
        fs::path dir = fs::temp_directory_path() / ("ff-20g-clampleg-" + std::string(c.name) + "-" + std::to_string((long) getpid()));
        // sanitize dir (drop the '<=' / '(' chars) — keep it filesystem-safe.
        std::string ds = dir.string(); for (char & ch : ds) if (ch=='<'||ch=='='||ch=='('||ch==')') ch='_';
        dir = ds;
        std::error_code ec; fs::create_directories(dir, ec);
        FullShard s; s.hid=hid; s.ff=ff; s.L=L; s.E=0; s.gate=&gate; s.up=&up; s.down=&down;
        s.has_clamp = true; s.clamp = c.v; s.clamp_mode = "activated_gate_upper";   // paired keys present
        std::string p = (dir/("model-layer-"+std::to_string(L)+"-expert-0.f32.gguf_ff")).string();
        bool wrote = write_full_shard(p, s);
        CHECK(wrote, (std::string("U-20G-CLAMP-LEGAL ")+c.name+" shard written").c_str());
        ExpertSet es; std::string err;
        std::vector<std::pair<int,int>> pairs = {{L,0}};
        bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
        CHECK(!loaded, (std::string("U-20G-CLAMP-LEGAL illegal clamp '")+c.name+"' is FATAL at load (finite & >1e-6, v0v9 §3.2.2)").c_str());
        CHECK(!loaded && err.find("swiglu_clamp") != std::string::npos,
              (std::string("U-20G-CLAMP-LEGAL ")+c.name+" fatal names swiglu_clamp").c_str());
        if (loaded) std::fprintf(stderr, "  (unexpected: illegal clamp %s loaded)\n", c.name);
        fs::remove_all(dir, ec);
    }
    // Positive control: a LEGAL clamp (finite, >1e-6) still loads (the guard is not over-broad).
    {
        fs::path dir = fs::temp_directory_path() / ("ff-20g-clampleg-ok-" + std::to_string((long) getpid()));
        std::error_code ec; fs::create_directories(dir, ec);
        FullShard s; s.hid=hid; s.ff=ff; s.L=L; s.E=0; s.gate=&gate; s.up=&up; s.down=&down;
        s.has_clamp = true; s.clamp = 0.5f; s.clamp_mode = "activated_gate_upper";
        std::string p = (dir/("model-layer-"+std::to_string(L)+"-expert-0.f32.gguf_ff")).string();
        bool wrote = write_full_shard(p, s);
        ExpertSet es; std::string err;
        std::vector<std::pair<int,int>> pairs = {{L,0}};
        bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
        CHECK(loaded, "U-20G-CLAMP-LEGAL positive control: a finite >1e-6 clamp (0.5) LOADS");
        if (!loaded) std::fprintf(stderr, "  load err: %s\n", err.c_str());
        fs::remove_all(dir, ec);
    }
}

// U-20G-LOAD + U-20G-AUTOENGAGE: the widened loader admits a scale split, and compute_request routes
// it to reuse WITHOUT force + computes correctly + witnesses reuse-only.
static void auto_engage_scale() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int L = 5, hid = 16, ff = 12, nexp = 4, k = 2, ntok = 1;
    fs::path dir = fs::temp_directory_path() / ("ff-20g-scale-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    auto gate = randf((size_t)hid*ff*nexp, 11), up = randf((size_t)hid*ff*nexp, 12), down = randf((size_t)ff*hid*nexp, 13);
    std::vector<float> gs(nexp), us(nexp), ds(nexp);
    { auto a=randf(nexp,14),b=randf(nexp,15),cc=randf(nexp,16);
      for(int i=0;i<nexp;++i){gs[i]=0.5f+std::fabs(a[i]); us[i]=0.5f+std::fabs(b[i]); ds[i]=0.5f+std::fabs(cc[i]);} }
    bool wrote = true;
    for (int e=0;e<nexp;++e) {
        std::string p = (dir / ("model-layer-"+std::to_string(L)+"-expert-"+std::to_string(e)+".f32.gguf_ff")).string();
        wrote = wrote && write_gated_shard(p, "qwen3moe", hid, ff, L, e, gate, up, down, gs.data(), us.data(), ds.data());
    }
    CHECK(wrote, "U-20G-AUTOENGAGE synthetic scale-sidecar split written");
    std::vector<std::pair<int,int>> pairs; for (int e=0;e<nexp;++e) pairs.push_back({L,e});
    ExpertSet es; std::string err;
    bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
    CHECK(loaded, "U-20G-LOAD widened loader ADMITS the scale-sidecar split (was rejected pre-2-20g)");
    if (!loaded) std::fprintf(stderr, "  load err: %s\n", err.c_str());
    if (loaded) {
        const LayerTensors * lt = es.get(L);
        CHECK(lt && lt->has_scale && lt->up_s && lt->down_s && lt->gate_s,
              "U-20G-LOAD loaded LayerTensors surfaces has_scale + the 3 scale sidecars");
        // the scale shape is mirror-UNCOVERED and auto-routes to reuse with NO force.
        unsetenv("FF_KGGML_FORCE_REUSE");
        CHECK(lt && !mirror_covers(*lt, Activation::Silu) && select_reuse_path(*lt, Activation::Silu),
              "U-20G-AUTOENGAGE mirror_covers()==false + select_reuse_path()==true (NO force) for the scale shape");

        Compute compute(1);
        // fixed assignment: token 0 -> experts {0,2} with weights {0.7, 0.3}.
        std::vector<float> act = randf((size_t)hid*ntok, 99);
        std::vector<float> out((size_t)hid*ntok, 0.0f);
        uint32_t tok[2] = {0,0}, exp[2] = {0,2}; float w[2] = {0.7f, 0.3f};
        reset_dispatch_witness();
        std::string cerr;
        bool ok = compute_request(es, compute, L, act.data(), ntok, hid, tok, exp, w, 2, out.data(), &cerr);
        CHECK(ok, "U-20G-AUTOENGAGE compute_request SUCCEEDS on the scale shape without force");
        if (!ok) std::fprintf(stderr, "  compute err: %s\n", cerr.c_str());
        DispatchWitness wit = dispatch_witness();
        CHECK(wit.reuse_count > 0 && wit.mirror_count == 0,
              "U-20G-AUTOENGAGE dispatch witness: reuse_count>0 AND mirror_count==0 (reuse auto-engaged, mirror never ran)");
        std::fprintf(stdout, "  (witness: reuse=%llu mirror=%llu)\n",
                     (unsigned long long)wit.reuse_count, (unsigned long long)wit.mirror_count);

        // Independent correctness reference: fold scale into weights on the host + compute the 2 experts
        // by hand (silu(gate@x)*(up@x) -> down@ -> weight-sum). Functional tolerance (float rounding).
        auto matvec = [&](const std::vector<float>&W, int e, int rows, int cols, const std::vector<float>&x, float sc){
            // W is [cols, rows, nexp] ggml (ne0=cols innermost) -> out[r] = sum_c W[e,r,c]*x[c] * sc
            std::vector<float> o(rows);
            for (int r=0;r<rows;++r){ double s=0; for(int cc=0;cc<cols;++cc) s += (double)W[((size_t)e*rows+r)*cols+cc]*x[cc]; o[r]=(float)(s*sc);} return o;
        };
        std::vector<float> ref(hid, 0.0f);
        for (int j=0;j<k;++j){ int e=exp[j];
            auto gvec = matvec(gate, e, ff, hid, act, gs[e]);
            auto uvec = matvec(up,   e, ff, hid, act, us[e]);
            std::vector<float> a2(ff); for(int r=0;r<ff;++r){ float s=gvec[r]; float sil=s/(1.0f+std::exp(-s)); a2[r]=sil*uvec[r]; }
            auto dvec = matvec(down, e, hid, ff, a2, ds[e]);
            for (int r=0;r<hid;++r) ref[r] += w[j]*dvec[r];
        }
        float md=0; for(int r=0;r<hid;++r) md=std::max(md,std::fabs(ref[r]-out[r]));
        CHECK(md < 1e-3f, "U-20G-AUTOENGAGE reuse output ~= independent hand reference (functional, max|diff|<1e-3)");
        std::fprintf(stdout, "  (auto-engage correctness max|diff| = %.2e)\n", md);
    }
    fs::remove_all(dir, ec);
}

// U-20G-LOAD (fused): the widened loader admits a fused split + surfaces lt->gate_up (gate NULL).
static void load_fused() {
    using namespace ff::kggml;
    namespace fs = std::filesystem;
    const int L = 7, hid = 16, ff = 12, nexp = 3;
    fs::path dir = fs::temp_directory_path() / ("ff-20g-fused-" + std::to_string((long) getpid()));
    std::error_code ec; fs::create_directories(dir, ec);
    bool wrote = true;
    for (int e=0;e<nexp;++e) {
        std::string p = (dir / ("model-layer-"+std::to_string(L)+"-expert-"+std::to_string(e)+".f32.gguf_ff")).string();
        wrote = wrote && write_fused_shard(p, "qwen35moe", hid, ff, L, e);
    }
    CHECK(wrote, "U-20G-LOAD synthetic gated_fused split written");
    std::vector<std::pair<int,int>> pairs; for (int e=0;e<nexp;++e) pairs.push_back({L,e});
    ExpertSet es; std::string err;
    bool loaded = wrote && es.load(dir.string(), "f32", pairs, BufferMode::Plain, &err);
    CHECK(loaded, "U-20G-LOAD widened loader ADMITS the gated_fused split (SI-034 unit-only deferral lifted for reuse)");
    if (!loaded) std::fprintf(stderr, "  load err: %s\n", err.c_str());
    if (loaded) {
        const LayerTensors * lt = es.get(L);
        CHECK(lt && lt->gate_up != nullptr && lt->gate == nullptr && lt->down != nullptr,
              "U-20G-LOAD fused LayerTensors: gate_up present, gate NULL, down present");
        CHECK(lt && !mirror_covers(*lt, Activation::Silu),
              "U-20G-LOAD fused shape is mirror-uncovered (routes to reuse)");
    }
    fs::remove_all(dir, ec);
}

int main() {
    oracle_scale(1000);
    oracle_clamp(2000, /*raw_gate*/false, "qwen35moe", "activated_gate_upper");
    oracle_clamp(3000, /*raw_gate*/true,  "deepseek4",  "raw_gate_upper");
    oracle_fused(4000);

    // U-20G-COVERAGE: the tuple predicate (sentinel LayerTensors).
    {
        using namespace ff::kggml;
        LayerTensors plain; plain.gate=(ggml_tensor*)0x1; plain.up=(ggml_tensor*)0x1; plain.down=(ggml_tensor*)0x1;
        LayerTensors sc = plain; sc.has_scale = true;
        LayerTensors cl = plain; cl.clamp_limit = 0.3f;
        LayerTensors fu; fu.gate_up=(ggml_tensor*)0x1; fu.down=(ggml_tensor*)0x1;
        unsetenv("FF_KGGML_FORCE_REUSE");
        CHECK(mirror_covers(plain, Activation::Silu), "U-20G-COVERAGE plain silu is mirror-covered");
        CHECK(!mirror_covers(sc, Activation::Silu) && !mirror_covers(cl, Activation::Silu) &&
              !mirror_covers(fu, Activation::Silu),
              "U-20G-COVERAGE scale/clamp/fused shapes are mirror-UNCOVERED");
        CHECK(select_reuse_path(sc, Activation::Silu) && select_reuse_path(cl, Activation::Silu) &&
              select_reuse_path(fu, Activation::Silu),
              "U-20G-COVERAGE scale/clamp/fused AUTO-ENGAGE reuse (no force)");
        CHECK(!select_reuse_path(plain, Activation::Silu), "U-20G-COVERAGE plain shape stays on the mirror");
    }

    load_fused();
    auto_engage_scale();

    // gap-fix-1: the composed-axis capacity, per-layer uniformity, and paired-clamp-key rules.
    composed_scale_bias();   // G4
    mixed_per_layer();       // G5
    paired_clamp_keys();     // G6 + R6 (both unpaired directions)
    clamp_legality();        // R4 (finite & >1e-6)

    if (g_fail) { std::fprintf(stderr, "test-ff-kggml-reuse-2-20g: %d CHECK(s) failed\n", g_fail); return 1; }
    std::fprintf(stdout, "test-ff-kggml-reuse-2-20g: all 2-20g universal-reuse checks passed\n");
    return 0;
}
