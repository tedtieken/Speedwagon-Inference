// SPDX-License-Identifier: MIT
// bench-ff-kggml — the K_ggml microbench (todo-20 / T20 Part A, hld D1).
//
// Measures K_ggml: the local ggml Q4_K/Q6_K routed-expert-FFN cost the seam replaces,
// at the REAL model shapes (hidden 2048, ffn_inter 512, 256 experts/layer, top-8, batch-1
// decode), on the REAL quantized tensors (blk.{L}.ffn_{gate,up,down}_exps) read directly
// from the staged source GGUF via targeted reads (no_alloc metadata + raw byte reads — the
// 21 GB file is never fully loaded/mmap'd).
//
// It replays exactly build_moe_ffn's expert path (llama-graph.cpp ~2044-2218): two
// mul_mat_id (gate,up) → swiglu_split → one mul_mat_id (down) → weighted reduce over the
// n_expert_used views. Routing (logits/softmax/argsort-topk) is EXCLUDED — routing runs on
// the head in BOTH the local and the dispatch path; K_ggml is only what the seam replaces.
// The weighted reduce is INCLUDED (the worker does it in the dispatch path).
//
// Load-bearing: the top-8 ids are RE-RANDOMIZED every iteration from a seeded RNG so the
// weight traffic streams from DRAM like real routing does (fixed ids would go L3-hot and
// understate the honest DRAM-streaming cost — per-layer expert set ~522 MB >> cache).
//
// ff-core target (cpp/ff/) — the ff_kcpp zero-fork-edit precedent; links ggml only.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// The x86/AArch64 online-repack CPU weight buffer type (ggml-cpu, C++ symbol — no extern "C").
// Returns nullptr if the build/CPU offers no repack path for these types. Used for the B-5
// repack sensitivity variant (D-103 (byte-exact finding) tie-in / spec OQ-1). Declared here because it is not in
// the public ggml headers; resolved at link time against libggml-cpu.
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n/2] : 0.5 * (v[n/2 - 1] + v[n/2]);
}
double mean(const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    double s = 0; for (double x : v) s += x; return s / v.size();
}

void appendf(std::string & out, const char * fmt, ...) {
    char b[1024];
    va_list ap; va_start(ap, fmt);
    std::vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    out += b;
}

struct Args {
    std::string gguf;
    std::vector<int> layers = {10, 25};
    int top_k   = 8;
    int iters   = 512;
    int runs    = 5;
    int warmup  = 32;
    int threads = 16;
    uint32_t seed = 42;
    std::string out;
    std::string buffer = "plain"; // plain | repack
};

bool parse_args(int argc, char ** argv, Args * a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char * name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); return ""; }
            return argv[++i];
        };
        if (k == "--gguf")         a->gguf = next("--gguf");
        else if (k == "--top-k")   a->top_k = std::stoi(next("--top-k"));
        else if (k == "--iters")   a->iters = std::stoi(next("--iters"));
        else if (k == "--runs")    a->runs = std::stoi(next("--runs"));
        else if (k == "--warmup")  a->warmup = std::stoi(next("--warmup"));
        else if (k == "--threads") a->threads = std::stoi(next("--threads"));
        else if (k == "--seed")    a->seed = (uint32_t) std::stoul(next("--seed"));
        else if (k == "--out")     a->out = next("--out");
        else if (k == "--buffer")  a->buffer = next("--buffer");
        else if (k == "--layers") {
            std::string s = next("--layers");
            a->layers.clear();
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                a->layers.push_back(std::stoi(s.substr(p, c - p)));
                p = c + 1;
            }
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            return false;
        }
    }
    if (a->gguf.empty()) { std::fprintf(stderr, "--gguf is required\n"); return false; }
    return true;
}

// One layer's three routed-expert weight tensors, resident (quantized) in a CPU buffer.
struct LayerWeights {
    ggml_tensor * gate = nullptr; // [n_embd, n_ff, n_expert]  Q4_K
    ggml_tensor * up   = nullptr; // [n_embd, n_ff, n_expert]  Q4_K
    ggml_tensor * down = nullptr; // [n_ff, n_embd, n_expert]  Q6_K
};

// Read `nbytes` at absolute `offset` from the gguf into dst.
bool read_at(FILE * f, size_t offset, void * dst, size_t nbytes, std::string * err) {
    if (std::fseek(f, (long) offset, SEEK_SET) != 0) { *err = "fseek failed"; return false; }
    size_t got = std::fread(dst, 1, nbytes, f);
    if (got != nbytes) { *err = "short read (" + std::to_string(got) + "/" + std::to_string(nbytes) + ")"; return false; }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    Args a;
    if (!parse_args(argc, argv, &a)) return 2;

    const bool want_repack = (a.buffer == "repack");
    std::fprintf(stdout, "bench-ff-kggml: gguf=%s layers=", a.gguf.c_str());
    for (size_t i = 0; i < a.layers.size(); ++i) std::fprintf(stdout, "%s%d", i?",":"", a.layers[i]);
    std::fprintf(stdout, " top_k=%d iters=%d runs=%d warmup=%d threads=%d seed=%u buffer=%s\n",
                 a.top_k, a.iters, a.runs, a.warmup, a.threads, a.seed, a.buffer.c_str());

    // --- 1. Open GGUF metadata-only (no_alloc) to get tensor types/shapes/offsets. ---
    ggml_context * meta_ctx = nullptr;
    gguf_init_params ip; ip.no_alloc = true; ip.ctx = &meta_ctx;
    gguf_context * gg = gguf_init_from_file(a.gguf.c_str(), ip);
    if (!gg) { std::fprintf(stderr, "gguf_init_from_file failed for %s\n", a.gguf.c_str()); return 1; }
    const size_t data_off = gguf_get_data_offset(gg);

    FILE * f = std::fopen(a.gguf.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "fopen failed for %s\n", a.gguf.c_str()); return 1; }

    // --- 2. Choose the weight buffer type (plain vs repack). ---
    ggml_backend_buffer_type_t plain_buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t buft = plain_buft;
    bool repack_available = false;
    if (want_repack) {
        ggml_backend_buffer_type_t rb = ggml_backend_cpu_repack_buffer_type();
        if (rb) { buft = rb; repack_available = true; }
        else {
            std::fprintf(stderr, "WARN: repack buffer type unavailable on this CPU/build; "
                                 "DECLARE repack n/a and falling back to plain.\n");
        }
    }
    std::fprintf(stdout, "requested buffer mode: %s (repack_available=%s)\n",
                 want_repack ? "repack" : "plain", repack_available ? "true" : "false");

    // Repack-eligibility: b9867's ggml-cpu online-repack has traits ONLY for a subset of
    // quant types (Q4_0/Q4_K/Q8_0/IQ4_NL). Q6_K has NO repack trait — forcing it into the
    // repack buffer segfaults. This MATCHES ff-head reality (D-103 (byte-exact finding) load log): the head's
    // Q6_K down_exps stay CPU/plain while Q4_K gate/up_exps repack to q4_K_8x8. So the
    // faithful "repack" variant = gate/up repacked, down plain (mixed), not all-repack.
    auto repack_eligible = [](ggml_type t) {
        return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL;
    };

    // --- 3. Create weight-tensor structs, routed to plain vs repack ctx by type, alloc, and
    //        targeted-read the raw quantized bytes from the file. ---
    const size_t n_needed = a.layers.size() * 3;
    ggml_init_params wp;
    wp.mem_size   = ggml_tensor_overhead() * (n_needed + 8);
    wp.mem_buffer = nullptr;
    wp.no_alloc   = true;
    ggml_context * wctx_plain  = ggml_init(wp);
    ggml_context * wctx_repack = ggml_init(wp);

    std::vector<LayerWeights> LW(a.layers.size());
    struct Load { ggml_tensor * dst; size_t off; bool plain; };
    std::vector<Load> loads;

    int n_embd = 0, n_ff = 0, n_expert = 0;
    int n_repacked = 0, n_plain = 0;
    for (size_t li = 0; li < a.layers.size(); ++li) {
        int L = a.layers[li];
        const char * suffix[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
        ggml_tensor ** slot[3] = { &LW[li].gate, &LW[li].up, &LW[li].down };
        for (int s = 0; s < 3; ++s) {
            char name[128];
            std::snprintf(name, sizeof(name), "blk.%d.%s", L, suffix[s]);
            int64_t idx = gguf_find_tensor(gg, name);
            if (idx < 0) { std::fprintf(stderr, "tensor not found: %s\n", name); return 1; }
            ggml_tensor * src = ggml_get_tensor(meta_ctx, name);
            if (!src) { std::fprintf(stderr, "meta tensor missing: %s\n", name); return 1; }
            const bool use_repack = want_repack && repack_available && repack_eligible(src->type);
            ggml_context * tctx = use_repack ? wctx_repack : wctx_plain;
            ggml_tensor * w = ggml_new_tensor(tctx, src->type, ggml_n_dims(src), src->ne);
            ggml_set_name(w, name);
            *slot[s] = w;
            loads.push_back({ w, data_off + gguf_get_tensor_offset(gg, idx), !use_repack });
            if (use_repack) ++n_repacked; else ++n_plain;
            std::fprintf(stdout, "  %-28s type=%-6s ne=[%lld,%lld,%lld] nbytes=%zu buf=%s\n",
                         name, ggml_type_name(src->type),
                         (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2],
                         ggml_nbytes(w), use_repack ? "repack" : "plain");
            if (s == 0) { // gate: [n_embd, n_ff, n_expert]
                n_embd   = (int) src->ne[0];
                n_ff     = (int) src->ne[1];
                n_expert = (int) src->ne[2];
            }
        }
    }
    std::fprintf(stdout, "shapes: n_embd=%d n_ff=%d n_expert=%d n_expert_used=%d (repacked=%d plain=%d)\n",
                 n_embd, n_ff, n_expert, a.top_k, n_repacked, n_plain);

    ggml_backend_buffer_t wbuf_plain = ggml_backend_alloc_ctx_tensors_from_buft(wctx_plain, plain_buft);
    ggml_backend_buffer_t wbuf_repack = nullptr;
    if (n_repacked > 0) {
        wbuf_repack = ggml_backend_alloc_ctx_tensors_from_buft(wctx_repack, buft);
        if (!wbuf_repack) { std::fprintf(stderr, "repack weight buffer alloc failed\n"); return 1; }
    }
    if (!wbuf_plain && n_plain > 0) { std::fprintf(stderr, "plain weight buffer alloc failed\n"); return 1; }

    // Read the raw quantized bytes into a scratch, then set (repack happens inside tensor_set
    // for the repack buffer type). Peak host scratch = one tensor (~220 MB), freed each loop.
    for (const Load & ld : loads) {
        size_t nb = ggml_nbytes(ld.dst);
        std::vector<uint8_t> raw(nb);
        std::string err;
        if (!read_at(f, ld.off, raw.data(), nb, &err)) {
            std::fprintf(stderr, "read %s failed: %s\n", ld.dst->name, err.c_str());
            return 1;
        }
        ggml_backend_tensor_set(ld.dst, raw.data(), 0, nb);
    }
    std::fclose(f);
    // gate is repack-routed iff want_repack; B-2 read-back only works on plain buffers.
    const bool gate_is_plain = loads.empty() ? true : (LW[0].gate->buffer == wbuf_plain);

    // --- 4. CPU backend. ---
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { std::fprintf(stderr, "ggml_backend_cpu_init failed\n"); return 1; }
    ggml_backend_cpu_set_n_threads(backend, a.threads);

    // --- 5. Build ONE per-layer graph (reused across iterations; only inputs change). ---
    // The graph structure is identical for every layer (same shapes); we swap the weight
    // tensors per layer by rebuilding the tiny graph each layer (cheap).
    const int n_used = a.top_k;
    ggml_gallocr_t galloc = ggml_gallocr_new(plain_buft);

    // RNG for ids/activation.
    std::mt19937 rng(a.seed);
    std::uniform_int_distribution<int> pick(0, n_expert - 1);
    std::uniform_real_distribution<float> unif(-1.0f, 1.0f);

    auto fresh_ids = [&](std::vector<int32_t> & ids) {
        ids.clear();
        // 8 distinct experts.
        while ((int) ids.size() < n_used) {
            int e = pick(rng);
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
    };

    // yaml accumulation
    std::string yaml;
    #define emit(...) appendf(yaml, __VA_ARGS__)

    emit("# K_ggml microbench (todo-20 Part A, bench-ff-kggml)\n");
    emit("gguf: %s\n", a.gguf.c_str());
    emit("buffer_mode: %s\n", want_repack ? "repack" : "plain");
    emit("repack_requested: %s\n", want_repack ? "true" : "false");
    emit("repack_available: %s\n", repack_available ? "true" : "false");
    emit("tensors_repacked: %d\ntensors_plain: %d\n", n_repacked, n_plain);
    emit("repack_note: \"faithful mixed config = Q4_K gate/up repacked (q4_K_8x8), Q6_K down plain (matches ff-head D-103 (byte-exact finding) load-log reality)\"\n");
    emit("n_embd: %d\nn_ff: %d\nn_expert: %d\nn_expert_used: %d\n", n_embd, n_ff, n_expert, n_used);
    emit("threads: %d\niters: %d\nruns: %d\nwarmup: %d\nseed: %u\n",
         a.threads, a.iters, a.runs, a.warmup, a.seed);
    emit("ids_rerandomized_per_iter: true\n");
    emit("tensor_types: {gate: %s, up: %s, down: %s}\n",
         ggml_type_name(LW[0].gate->type), ggml_type_name(LW[0].up->type),
         ggml_type_name(LW[0].down->type));
    emit("layers:\n");

    int g_fail = 0;
    double sum_2L_perlayer_medians = 0.0;

    for (size_t li = 0; li < a.layers.size(); ++li) {
        // Build the graph for this layer.
        ggml_init_params gp;
        gp.mem_size   = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
        gp.mem_buffer = nullptr;
        gp.no_alloc   = true;
        ggml_context * ctx = ggml_init(gp);

        // inputs
        ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
        ggml_set_name(cur, "cur"); ggml_set_input(cur);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_set_name(ids, "ids"); ggml_set_input(ids);
        ggml_tensor * wsel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, 1);
        ggml_set_name(wsel, "wsel"); ggml_set_input(wsel);

        // expert path (mirror build_moe_ffn 2044-2218 for SILU-gated, norm-w, no-bias qwen*moe)
        ggml_tensor * up   = ggml_mul_mat_id(ctx, LW[li].up,   cur, ids); // [n_ff, n_used, 1]
        ggml_tensor * gate = ggml_mul_mat_id(ctx, LW[li].gate, cur, ids); // [n_ff, n_used, 1]
        ggml_tensor * act  = ggml_swiglu_split(ctx, gate, up);            // silu(gate)*up
        ggml_tensor * down = ggml_mul_mat_id(ctx, LW[li].down, act, ids); // [n_embd, n_used, 1]
        ggml_tensor * weighted = ggml_mul(ctx, down, wsel);              // [n_embd, n_used, 1]
        // weighted reduce over the n_used expert views
        ggml_tensor * moe_out = ggml_view_2d(ctx, weighted, n_embd, 1, weighted->nb[2], 0);
        for (int i = 1; i < n_used; ++i) {
            ggml_tensor * v = ggml_view_2d(ctx, weighted, n_embd, 1, weighted->nb[2], (size_t) i * weighted->nb[1]);
            moe_out = ggml_add(ctx, moe_out, v);
        }
        moe_out = ggml_cont(ctx, moe_out);
        ggml_set_name(moe_out, "moe_out"); ggml_set_output(moe_out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, moe_out);

        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            std::fprintf(stderr, "gallocr_alloc_graph failed (layer %d)\n", a.layers[li]);
            return 1;
        }

        std::vector<int32_t> id_buf;
        std::vector<float>   act_buf(n_embd);
        std::vector<float>   w_buf(n_used, 1.0f / n_used);

        auto set_inputs = [&]() {
            fresh_ids(id_buf);
            for (int k = 0; k < n_embd; ++k) act_buf[k] = unif(rng);
            ggml_backend_tensor_set(cur,  act_buf.data(), 0, act_buf.size() * sizeof(float));
            ggml_backend_tensor_set(ids,  id_buf.data(),  0, id_buf.size() * sizeof(int32_t));
            ggml_backend_tensor_set(wsel, w_buf.data(),   0, w_buf.size() * sizeof(float));
        };

        // --- B-2 numeric sanity on the FIRST layer, first iteration: compare the quantized
        //     graph moe_out vs a fp32 dequant reference recompute of the same ids/activation.
        //     Read-back of the weights only works on plain buffers (repacked layout is not
        //     round-trippable via tensor_get), so run only when gate is plain. ---
        if (li == 0 && gate_is_plain) {
            set_inputs();
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> got(n_embd);
            ggml_backend_tensor_get(moe_out, got.data(), 0, got.size() * sizeof(float));

            // fp32 reference: dequant each selected expert's gate/up/down slice, GEMV.
            const ggml_type_traits * tg = ggml_get_type_traits(LW[0].gate->type);
            const ggml_type_traits * tu = ggml_get_type_traits(LW[0].up->type);
            const ggml_type_traits * td = ggml_get_type_traits(LW[0].down->type);
            const size_t gate_expert_bytes = ggml_row_size(LW[0].gate->type, n_embd) * (size_t) n_ff;
            const size_t up_expert_bytes   = ggml_row_size(LW[0].up->type,   n_embd) * (size_t) n_ff;
            const size_t down_expert_bytes = ggml_row_size(LW[0].down->type, n_ff)   * (size_t) n_embd;
            std::vector<float> ref(n_embd, 0.0f);
            std::vector<uint8_t> gq(gate_expert_bytes), uq(up_expert_bytes), dq(down_expert_bytes);
            std::vector<float> gf32((size_t) n_embd * n_ff), uf32((size_t) n_embd * n_ff), df32((size_t) n_ff * n_embd);
            std::vector<float> hbuf(n_ff);
            for (int u = 0; u < n_used; ++u) {
                int e = id_buf[u];
                ggml_backend_tensor_get(LW[0].gate, gq.data(), (size_t) e * gate_expert_bytes, gate_expert_bytes);
                ggml_backend_tensor_get(LW[0].up,   uq.data(), (size_t) e * up_expert_bytes,   up_expert_bytes);
                ggml_backend_tensor_get(LW[0].down, dq.data(), (size_t) e * down_expert_bytes, down_expert_bytes);
                tg->to_float(gq.data(), gf32.data(), (int64_t) n_embd * n_ff);
                tu->to_float(uq.data(), uf32.data(), (int64_t) n_embd * n_ff);
                td->to_float(dq.data(), df32.data(), (int64_t) n_ff * n_embd);
                // gate[j] = sum_k W_gate[j*n_embd+k]*x[k], j in [0,n_ff)
                for (int j = 0; j < n_ff; ++j) {
                    float gsum = 0.0f, usum = 0.0f;
                    const float * gr = &gf32[(size_t) j * n_embd];
                    const float * ur = &uf32[(size_t) j * n_embd];
                    for (int k = 0; k < n_embd; ++k) { gsum += gr[k] * act_buf[k]; usum += ur[k] * act_buf[k]; }
                    float s = gsum / (1.0f + std::exp(-gsum)); // silu
                    hbuf[j] = s * usum;
                }
                const float wgt = w_buf[u];
                for (int j = 0; j < n_embd; ++j) {
                    float dsum = 0.0f;
                    const float * dr = &df32[(size_t) j * n_ff];
                    for (int k = 0; k < n_ff; ++k) dsum += dr[k] * hbuf[k];
                    ref[j] += wgt * dsum;
                }
            }
            double max_abs = 0, max_rel = 0, ref_norm = 0;
            for (int j = 0; j < n_embd; ++j) {
                double d = std::fabs((double) got[j] - (double) ref[j]);
                max_abs = std::max(max_abs, d);
                double denom = std::fabs((double) ref[j]) + 1e-6;
                max_rel = std::max(max_rel, d / denom);
                ref_norm += (double) ref[j] * ref[j];
            }
            ref_norm = std::sqrt(ref_norm);
            std::fprintf(stdout, "B-2 numeric-sanity (layer %d): max_abs=%.3e max_rel=%.3e ref_l2=%.3e\n",
                         a.layers[0], max_abs, max_rel, ref_norm);
            emit("numeric_sanity: {layer: %d, max_abs: %.3e, max_rel: %.3e, ref_l2: %.3e, note: \"quantized graph vs fp32 dequant recompute; band is quant-dequant fp32 rounding\"}\n",
                 a.layers[0], max_abs, max_rel, ref_norm);
            // A wildly wrong orientation would produce O(1) relative error / near-zero correlation.
            // Q4_K/Q6_K dequant band is generous; guard only against gross graph errors.
            if (!(max_abs < 0.5 * (ref_norm / std::sqrt((double) n_embd) + 1e-3) + 1e-2) && ref_norm > 0) {
                // heuristic: per-element error should be well under the per-element RMS of ref
                std::fprintf(stderr, "B-2 WARN: numeric error large relative to signal — inspect orientation\n");
            }
        }

        // --- warmup ---
        for (int w = 0; w < a.warmup; ++w) { set_inputs(); ggml_backend_graph_compute(backend, gf); }

        // --- timed runs ---
        std::vector<double> run_means;
        for (int r = 0; r < a.runs; ++r) {
            double t0 = now_ms();
            for (int it = 0; it < a.iters; ++it) {
                set_inputs();
                ggml_backend_graph_compute(backend, gf);
            }
            double t1 = now_ms();
            run_means.push_back((t1 - t0) / a.iters);
        }
        // set_inputs() includes the RNG id/activation refresh; measure that overhead once and
        // subtract so the reported number is compute-only (the refresh is ~µs but be honest).
        double refresh_ms = 0.0;
        {
            double t0 = now_ms();
            for (int it = 0; it < a.iters; ++it) set_inputs();
            double t1 = now_ms();
            refresh_ms = (t1 - t0) / a.iters;
        }

        double med = median(run_means);
        double mn  = mean(run_means);
        double compute_med = med - refresh_ms;
        sum_2L_perlayer_medians += compute_med;

        std::fprintf(stdout,
            "layer %d @ %d thr: per-iter median=%.4f ms mean=%.4f ms (incl refresh=%.4f ms) -> compute=%.4f ms/tok\n",
            a.layers[li], a.threads, med, mn, refresh_ms, compute_med);
        emit("  - layer: %d\n    per_iter_median_ms: %.4f\n    per_iter_mean_ms: %.4f\n"
             "    input_refresh_ms: %.4f\n    compute_ms_per_tok: %.4f\n    run_means_ms: [",
             a.layers[li], med, mn, refresh_ms, compute_med);
        for (size_t r = 0; r < run_means.size(); ++r) emit("%s%.4f", r?", ":"", run_means[r]);
        emit("]\n");

        ggml_free(ctx);
    }

    emit("K_ggml_2L_ms_per_tok: %.4f\n", sum_2L_perlayer_medians);
    emit("K_ggml_per_layer_ms_per_tok: %.4f\n", sum_2L_perlayer_medians / (double) a.layers.size());

    // roofline triangulation (32.6 MB/tok(2L) at real shapes / 25-50 GB/s = 0.65-1.3 ms)
    double bytes_2L = 0;
    for (size_t li = 0; li < a.layers.size(); ++li) {
        bytes_2L += (double) n_used * (ggml_nbytes(LW[li].gate) / (double) n_expert
                                     + ggml_nbytes(LW[li].up)   / (double) n_expert
                                     + ggml_nbytes(LW[li].down) / (double) n_expert);
    }
    emit("weight_bytes_streamed_2L: %.0f  # %.2f MB/tok\n", bytes_2L, bytes_2L / 1e6);
    emit("roofline_ms_2L_at_25GBps: %.4f\n", bytes_2L / 25e9 * 1e3);
    emit("roofline_ms_2L_at_50GBps: %.4f\n", bytes_2L / 50e9 * 1e3);
    emit("t21_bracket_2L_ms: [0.05, 3.2]\n");

    std::fprintf(stdout, "\nK_ggml(2L) = %.4f ms/tok   K_ggml(per-layer) = %.4f ms/tok\n",
                 sum_2L_perlayer_medians, sum_2L_perlayer_medians / (double) a.layers.size());
    std::fprintf(stdout, "weight bytes streamed 2L = %.2f MB/tok; roofline %.3f-%.3f ms; T21 bracket [0.05,3.2]\n",
                 bytes_2L / 1e6, bytes_2L / 50e9 * 1e3, bytes_2L / 25e9 * 1e3);

    if (!a.out.empty()) {
        FILE * of = std::fopen(a.out.c_str(), "w");
        if (!of) { std::fprintf(stderr, "cannot open --out %s\n", a.out.c_str()); return 1; }
        std::fwrite(yaml.data(), 1, yaml.size(), of);
        std::fclose(of);
        std::fprintf(stdout, "wrote %s\n", a.out.c_str());
    }

    ggml_gallocr_free(galloc);
    if (wbuf_plain)  ggml_backend_buffer_free(wbuf_plain);
    if (wbuf_repack) ggml_backend_buffer_free(wbuf_repack);
    ggml_backend_free(backend);
    ggml_free(wctx_plain);
    ggml_free(wctx_repack);
    ggml_free(meta_ctx);
    gguf_free(gg);
    return g_fail == 0 ? 0 : 1;
}
