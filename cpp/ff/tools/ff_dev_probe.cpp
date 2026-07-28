// SPDX-License-Identifier: MIT
// ff-dev-probe — todo-2-6 leg (b) increment b-0 evidence tool (V-b0b..V-b0f).
//
// Zero fork edits (lives in cpp/ff/, ggml public API + ff_kggml only). Subcommands:
//   registry                                   — V-b0b: enumerate the ggml device registry
//                                                (name, description, memory free/total).
//   ops <device>                               — V-b0c: the D-b2 op-support probe, standalone:
//                                                every mirror op x the quant triples we ship
//                                                ({Q4_K,Q4_K,Q6_K} 3.5, {Q4_K,Q4_K,Q8_0} DS2,
//                                                {F32,F32,F32}) x {silu,gelu,relu}.
//   parity <root> <tag> <device> <pairs> [k]   — V-b0d/e: load the set on CPU(plain) AND on
//                                                <device>, run seeded compute_request on both,
//                                                report the FULL ULP/rel-err distribution
//                                                (max/p95/p50, n_nonzero — the ffn_numerics_probe
//                                                pattern; a FINDING to record, not a gate) +
//                                                5x on-device byte-determinism (byte-exact-
//                                                expected; a diff is E-a2-class).
//   sweep <root> <tag> <device> <pairs> [k] [reps] — V-b0f: the isolation K-sweep (no wire):
//                                                compute_request K in {1,2,4,8,16}, per-call
//                                                wall-time p50/mean — the pure compute(K) curve.
//
// <pairs> syntax: "L:a-b[,L:a-b...]" e.g. "10:0-63" (layer 10, experts 0..63).

#include "ff/kggml.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ff::kggml::Activation;
using ff::kggml::BufferMode;
using ff::kggml::Compute;
using ff::kggml::ExpertSet;

static int cmd_registry() {
    const size_t n = ggml_backend_dev_count();
    std::printf("ggml device registry: %zu device(s)\n", n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        std::printf("  [%zu] name=%s type=%d desc=\"%s\" mem free/total = %zu / %zu MiB\n",
                    i, ggml_backend_dev_name(d), (int) ggml_backend_dev_type(d),
                    ggml_backend_dev_description(d),
                    free_b / (1024 * 1024), total_b / (1024 * 1024));
    }
    return n > 0 ? 0 : 1;
}

// Build the mirror graph meta and per-node supports_op — the standalone D-b2 evidence.
static bool probe_one(ggml_backend_dev_t dev, ggml_type tg, ggml_type tu, ggml_type td,
                      Activation act, bool verbose) {
    ggml_init_params gp; gp.mem_buffer = nullptr; gp.no_alloc = true;
    gp.mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) { std::fprintf(stderr, "probe: ggml_init failed\n"); return false; }
    const int64_t n_embd = 2048, n_ff = 512;   // 3.5/DS2-representative shapes
    const int n_present = 8, k = 8, n_tokens = 1;
    ggml_tensor * gate_w = ggml_new_tensor_3d(ctx, tg, n_embd, n_ff, n_present);
    ggml_tensor * up_w   = ggml_new_tensor_3d(ctx, tu, n_embd, n_ff, n_present);
    ggml_tensor * down_w = ggml_new_tensor_3d(ctx, td, n_ff, n_embd, n_present);
    ggml_tensor * cur    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * ids_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens);
    ggml_tensor * wsel_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, up_w,   cur, ids_t);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, cur, ids_t);
    ggml_tensor * a = nullptr;
    switch (act) {
        case Activation::Silu: a = ggml_swiglu_split(ctx, gate, up); break;
        case Activation::Gelu: a = ggml_geglu_split(ctx, gate, up); break;
        case Activation::Relu: a = ggml_reglu_split(ctx, gate, up); break;
    }
    ggml_tensor * down = ggml_mul_mat_id(ctx, down_w, a, ids_t);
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
        const bool ok = ggml_backend_dev_supports_op(dev, node);
        if (verbose || !ok) {
            std::string srcs;
            for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
                if (!srcs.empty()) srcs += ",";
                srcs += ggml_type_name(node->src[s]->type);
            }
            std::printf("    node %-24s src(%s) -> %s\n", ggml_op_desc(node), srcs.c_str(),
                        ok ? "SUPPORTED" : "UNSUPPORTED");
        }
        all_ok = all_ok && ok;
    }
    ggml_free(ctx);
    return all_ok;
}

static int cmd_ops(const char * device) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(device);
    if (!dev) { std::fprintf(stderr, "ops: device '%s' not in registry\n", device); return 1; }
    struct Row { const char * label; ggml_type g, u, d; };
    const Row rows[] = {
        { "3.5  (Q4_K,Q4_K,Q6_K)", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K },
        { "DS2  (Q4_K,Q4_K,Q8_0)", GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 },
        { "fp32 (F32,F32,F32)",    GGML_TYPE_F32,  GGML_TYPE_F32,  GGML_TYPE_F32  },
    };
    const Activation acts[] = { Activation::Silu, Activation::Gelu, Activation::Relu };
    int rc = 0;
    for (const auto & r : rows) {
        for (Activation act : acts) {
            std::printf("probe %s act=%s on %s:\n", r.label, ff::kggml::activation_name(act), device);
            const bool ok = probe_one(dev, r.g, r.u, r.d, act, true);
            std::printf("  => %s\n", ok ? "ALL-SUPPORTED" : "UNSUPPORTED (E-b1 — design fact)");
            if (!ok) rc = 2;
        }
    }
    return rc;
}

// ---- parity / sweep shared plumbing ------------------------------------------------------

static bool parse_pairs(const char * s, std::vector<std::pair<int,int>> * out) {
    // "L:a-b[,L:a-b...]"
    std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t comma = str.find(',', pos);
        std::string tok = str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        int L = 0, a = 0, b = 0;
        if (std::sscanf(tok.c_str(), "%d:%d-%d", &L, &a, &b) != 3 || b < a) { return false; }
        for (int e = a; e <= b; ++e) out->emplace_back(L, e);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out->empty();
}

struct Request {
    std::vector<float>    activation;
    std::vector<uint32_t> token_idx, expert_id;
    std::vector<float>    weight;
    int n_tokens = 0, k = 0;
};

// Seeded request over the RESIDENT expert ids (token-major, rank-order, weights ~ 1/k jitter).
static Request make_request(const ExpertSet & es, int layer, int n_tokens, int k, uint32_t seed) {
    Request r; r.n_tokens = n_tokens; r.k = k;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int hidden = es.hidden();
    r.activation.resize((size_t) hidden * n_tokens);
    for (auto & v : r.activation) v = nd(rng);
    const ff::kggml::LayerTensors * lt = es.get(layer);
    std::vector<int> resident;
    for (size_t e = 0; e < lt->slot_of_expert.size(); ++e)
        if (lt->slot_of_expert[e] >= 0) resident.push_back((int) e);
    std::uniform_real_distribution<float> wd(0.5f, 1.5f);
    for (int t = 0; t < n_tokens; ++t) {
        // k distinct resident experts per token (shuffle prefix)
        std::vector<int> pool = resident;
        for (int j = 0; j < k; ++j) {
            std::uniform_int_distribution<int> pick(j, (int) pool.size() - 1);
            std::swap(pool[j], pool[pick(rng)]);
        }
        float wsum = 0; std::vector<float> ws(k);
        for (int j = 0; j < k; ++j) { ws[j] = wd(rng); wsum += ws[j]; }
        for (int j = 0; j < k; ++j) {
            r.token_idx.push_back((uint32_t) t);
            r.expert_id.push_back((uint32_t) pool[j]);
            r.weight.push_back(ws[j] / wsum);
        }
    }
    return r;
}

static bool run_req(const ExpertSet & es, Compute & cmp, int layer, const Request & r,
                    std::vector<float> * out) {
    out->assign((size_t) es.hidden() * r.n_tokens, 0.0f);
    std::string err;
    if (!ff::kggml::compute_request(es, cmp, layer, r.activation.data(), r.n_tokens, es.hidden(),
                                    r.token_idx.data(), r.expert_id.data(), r.weight.data(),
                                    (int) r.token_idx.size(), out->data(), &err)) {
        std::fprintf(stderr, "compute_request failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

static int32_t ulp_dist(float a, float b) {
    if (a == b) return 0;
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4); std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = INT32_MIN - ia;   // map to a monotonic ordering
    if (ib < 0) ib = INT32_MIN - ib;
    int64_t d = (int64_t) ia - (int64_t) ib;
    if (d < 0) d = -d;
    return d > INT32_MAX ? INT32_MAX : (int32_t) d;
}

static void dist_report(const char * label, const std::vector<float> & ref,
                        const std::vector<float> & got) {
    std::vector<int32_t> ulps; ulps.reserve(ref.size());
    std::vector<double> rels; rels.reserve(ref.size());
    size_t n_nonzero = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ulps.push_back(ulp_dist(ref[i], got[i]));
        const double denom = std::max(std::fabs((double) ref[i]), 1e-30);
        rels.push_back(std::fabs((double) ref[i] - (double) got[i]) / denom);
        if (ref[i] != 0.0f) ++n_nonzero;
    }
    std::sort(ulps.begin(), ulps.end());
    std::sort(rels.begin(), rels.end());
    const size_t n = ulps.size();
    std::printf("%s: n=%zu n_nonzero=%zu | ULP p50=%d p95=%d max=%d | rel-err p50=%.3g p95=%.3g max=%.3g\n",
                label, n, n_nonzero,
                ulps[n / 2], ulps[(size_t)(n * 0.95)], ulps[n - 1],
                rels[n / 2], rels[(size_t)(n * 0.95)], rels[n - 1]);
}

static int cmd_parity(const char * root, const char * tag, const char * device,
                      const char * pairs_s, int k) {
    std::vector<std::pair<int,int>> pairs;
    if (!parse_pairs(pairs_s, &pairs)) { std::fprintf(stderr, "bad pairs spec\n"); return 1; }
    const int layer = pairs[0].first;
    std::string err;
    ExpertSet cpu_set, dev_set;
    if (!cpu_set.load(root, tag, pairs, BufferMode::Plain, &err)) {
        std::fprintf(stderr, "CPU load failed: %s\n", err.c_str()); return 1;
    }
    if (!dev_set.load(root, tag, pairs, BufferMode::Plain, device, &err)) {
        std::fprintf(stderr, "device load failed: %s\n", err.c_str()); return 1;
    }
    std::printf("loaded: %zu pairs layer %d | cpu dev=%s | dev dev=%s nbytes_resident=%zu\n",
                pairs.size(), layer, cpu_set.device(), dev_set.device(), dev_set.nbytes_resident());
    Compute cpu_cmp(nullptr, 8), dev_cmp(device, 0);
    if (!cpu_cmp.ok() || !dev_cmp.ok()) { std::fprintf(stderr, "Compute init failed\n"); return 1; }

    // V-b0d: parity distribution at n_tokens in {1, 8} (batch-1 + a batch shape).
    for (int n_tokens : { 1, 8 }) {
        Request r = make_request(cpu_set, layer, n_tokens, k, 1234 + n_tokens);
        std::vector<float> out_cpu, out_dev;
        if (!run_req(cpu_set, cpu_cmp, layer, r, &out_cpu)) return 1;
        if (!run_req(dev_set, dev_cmp, layer, r, &out_dev)) return 1;
        char label[128];
        std::snprintf(label, sizeof(label), "parity n_tokens=%d k=%d CPU(plain) vs %s", n_tokens, k, device);
        dist_report(label, out_cpu, out_dev);
    }

    // V-b0e: 5x on-device byte-determinism (byte-exact-expected; a diff is a FINDING).
    {
        Request r = make_request(dev_set, layer, 4, k, 777);
        std::vector<float> ref, got;
        if (!run_req(dev_set, dev_cmp, layer, r, &ref)) return 1;
        for (int i = 0; i < 5; ++i) {
            if (!run_req(dev_set, dev_cmp, layer, r, &got)) return 1;
            if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                std::printf("determinism: repeat %d DIFFERS (E-a2-class FINDING)\n", i + 1);
                return 3;
            }
        }
        std::printf("determinism: 5x repeat on %s byte-identical PASS\n", device);
    }
    return 0;
}

static int cmd_sweep(const char * root, const char * tag, const char * device,
                     const char * pairs_s, int k, int reps) {
    std::vector<std::pair<int,int>> pairs;
    if (!parse_pairs(pairs_s, &pairs)) { std::fprintf(stderr, "bad pairs spec\n"); return 1; }
    const int layer = pairs[0].first;
    std::string err;
    ExpertSet es;
    // Device-honest buffers: CPU lane loads with the deployed default (repack); device lanes plain.
    const bool is_cpu = (std::strcmp(device, "CPU") == 0);
    if (!es.load(root, tag, pairs, is_cpu ? BufferMode::Repack : BufferMode::Plain,
                 is_cpu ? nullptr : device, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1;
    }
    Compute cmp(is_cpu ? nullptr : device, is_cpu ? 8 : 0);
    if (!cmp.ok()) { std::fprintf(stderr, "Compute init failed\n"); return 1; }
    std::printf("sweep device=%s repack_available=%d nbytes_resident=%zu reps=%d k=%d\n",
                es.device(), es.repack_available() ? 1 : 0, es.nbytes_resident(), reps, k);
    for (int K : { 1, 2, 4, 8, 16 }) {
        Request r = make_request(es, layer, K, k, 4242 + K);
        std::vector<float> out;
        // warmup (cold ctx/kernel init dropped — R-7)
        for (int i = 0; i < 20; ++i) { if (!run_req(es, cmp, layer, r, &out)) return 1; }
        std::vector<double> us; us.reserve(reps);
        for (int i = 0; i < reps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!run_req(es, cmp, layer, r, &out)) return 1;
            const auto t1 = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        double mean = 0; for (double v : us) mean += v; mean /= us.size();
        std::printf("  K=%-2d per-call us: p50=%.1f mean=%.1f p95=%.1f min=%.1f max=%.1f\n",
                    K, us[us.size() / 2], mean, us[(size_t)(us.size() * 0.95)],
                    us.front(), us.back());
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: ff-dev-probe registry\n"
            "       ff-dev-probe ops <device>\n"
            "       ff-dev-probe parity <shards-root> <quant_tag> <device> <pairs> [k]\n"
            "       ff-dev-probe sweep  <shards-root> <quant_tag> <device> <pairs> [k] [reps]\n");
        return 2;
    }
    const std::string sub = argv[1];
    if (sub == "registry") { return cmd_registry(); }
    if (sub == "ops"    && argc >= 3) { return cmd_ops(argv[2]); }
    if (sub == "parity" && argc >= 6) {
        return cmd_parity(argv[2], argv[3], argv[4], argv[5], argc > 6 ? std::atoi(argv[6]) : 8);
    }
    if (sub == "sweep"  && argc >= 6) {
        return cmd_sweep(argv[2], argv[3], argv[4], argv[5],
                         argc > 6 ? std::atoi(argv[6]) : 8, argc > 7 ? std::atoi(argv[7]) : 200);
    }
    std::fprintf(stderr, "ff-dev-probe: bad arguments\n");
    return 2;
}
