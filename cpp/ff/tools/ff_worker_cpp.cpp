// SPDX-License-Identifier: MIT
// ff-worker-cpp — the T21 C++ REOP worker binary (P2 null / P4 kernel transport instrument).
// Thin main over ff::profile::WorkerCpp. Launched by run_profile.sh (setsid; killed via the
// process group at teardown, like run_ff44_live.sh's Python ff-worker).
//
//   ff-worker-cpp --management ipc://... --reop ipc://... --preload ipc://...
//                 --mode {null|kernel} --hidden N
//                 [--shards <root> --quant q4_k_m --experts L:E,L:E,...] [--threads N] [--name S]
//
// null mode needs --hidden (response sizing). kernel mode loads the ExpertSet from --shards and
// takes hidden from the loaded shards (--hidden then cross-checks).

#include "ff/worker_cpp.h"
#include "ff/kcpp.h"
#include "ff/kggml.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::atomic<bool> g_stop{false};
static void on_sig(int) { g_stop.store(true); }

static bool parse_pairs(const std::string & s, std::vector<std::pair<int, int>> * out) {
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto colon = item.find(':');
        if (colon == std::string::npos) { return false; }
        out->push_back({ std::atoi(item.substr(0, colon).c_str()),
                         std::atoi(item.substr(colon + 1).c_str()) });
    }
    return !out->empty();
}

// Parse "A" or "A-B" into [lo, hi] inclusive; false on malformed / hi<lo.
static bool parse_range(const std::string & s, int * lo, int * hi) {
    auto dash = s.find('-');
    if (dash == std::string::npos) {
        if (s.empty()) { return false; }
        *lo = *hi = std::atoi(s.c_str());
    } else {
        std::string a = s.substr(0, dash), b = s.substr(dash + 1);
        if (a.empty() || b.empty()) { return false; }
        *lo = std::atoi(a.c_str()); *hi = std::atoi(b.c_str());
    }
    return *hi >= *lo && *lo >= 0;
}

// Parse the ggml-mode --experts range grammar: comma-list of "L:E", "L:E0-E1", "L0-L1:E0-E1".
// Expands to (layer,expert) pairs. false on any malformed clause / empty result.
static bool parse_expert_ranges(const std::string & s, std::vector<std::pair<int, int>> * out) {
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto colon = item.find(':');
        if (colon == std::string::npos) { return false; }
        int ll, lh, el, eh;
        if (!parse_range(item.substr(0, colon), &ll, &lh)) { return false; }
        if (!parse_range(item.substr(colon + 1), &el, &eh)) { return false; }
        for (int L = ll; L <= lh; ++L) {
            for (int E = el; E <= eh; ++E) { out->push_back({ L, E }); }
        }
    }
    return !out->empty();
}

int main(int argc, char ** argv) {
    std::string mgmt, reop, preload, mode = "null", shards, quant = "q4_k_m", experts, name = "ff-worker-cpp";
    std::string buffer = "repack";   // ggml mode: repack (D-103 (byte-exact finding) head reality) | plain
    std::string device;              // todo-2-6 (D-b1): ggml mode registry device ("CUDA0"); empty = CPU
    int hidden = 0, threads = 1;
    auto val = [&](int & i) -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--management") { mgmt = val(i); }
        else if (k == "--reop") { reop = val(i); }
        else if (k == "--preload") { preload = val(i); }
        else if (k == "--mode") { mode = val(i); }
        else if (k == "--hidden") { hidden = std::atoi(val(i).c_str()); }
        else if (k == "--shards") { shards = val(i); }
        else if (k == "--quant") { quant = val(i); }
        else if (k == "--experts") { experts = val(i); }
        else if (k == "--buffer") { buffer = val(i); }
        else if (k == "--device") { device = val(i); }   // todo-2-6 (D-b1)
        else if (k == "--threads") { threads = std::atoi(val(i).c_str()); }
        else if (k == "--name") { name = val(i); }
        else { std::fprintf(stderr, "ff-worker-cpp: unknown arg %s\n", k.c_str()); return 2; }
    }
    if (mgmt.empty() || reop.empty() || preload.empty()) {
        std::fprintf(stderr, "ff-worker-cpp: --management/--reop/--preload required\n");
        return 2;
    }

    ff::profile::Handler handler = ff::profile::Handler::make_null((uint32_t) hidden, name);
    if (mode == "kernel") {
        std::vector<std::pair<int, int>> pairs;
        if (shards.empty() || !parse_pairs(experts, &pairs)) {
            std::fprintf(stderr, "ff-worker-cpp: kernel mode needs --shards and --experts L:E,...\n");
            return 2;
        }
        ff::kcpp::ExpertSet set; std::string err;
        if (!set.load(shards, quant, pairs, &err)) {
            std::fprintf(stderr, "ff-worker-cpp: shard load failed: %s\n", err.c_str());
            return 1;
        }
        if (hidden != 0 && hidden != set.hidden()) {
            std::fprintf(stderr, "ff-worker-cpp: --hidden %d != loaded hidden %d\n", hidden, set.hidden());
            return 1;
        }
        std::fprintf(stderr, "ff-worker-cpp: loaded %s experts, hidden=%d inter=%d rss~%.1fMB\n",
                     experts.c_str(), set.hidden(), set.inter(), set.nbytes() / 1e6);
        handler = ff::profile::Handler::make_kcpp(std::move(set), threads, name);
    } else if (mode == "ggml") {
        std::vector<std::pair<int, int>> pairs;
        if (shards.empty() || !parse_expert_ranges(experts, &pairs)) {
            std::fprintf(stderr, "ff-worker-cpp: ggml mode needs --shards and --experts "
                                 "(L:E | L:E0-E1 | L0-L1:E0-E1, comma-list)\n");
            return 2;
        }
        if (buffer != "plain" && buffer != "repack") {
            std::fprintf(stderr, "ff-worker-cpp: --buffer must be plain|repack (got %s)\n", buffer.c_str());
            return 2;
        }
        ff::kggml::BufferMode bm = (buffer == "repack") ? ff::kggml::BufferMode::Repack
                                                        : ff::kggml::BufferMode::Plain;
        ff::kggml::ExpertSet set; std::string err;
        // todo-2-6 (D-b1): device lanes load through the registry (op probe + plain buffers
        // + VRAM residency inside kggml); empty device = the exact legacy CPU path.
        const char * dev = device.empty() ? nullptr : device.c_str();
        if (!set.load(shards, quant, pairs, bm, dev, &err)) {
            std::fprintf(stderr, "ff-worker-cpp: ggml shard load failed: %s\n", err.c_str());
            return 1;
        }
        if (hidden != 0 && hidden != set.hidden()) {
            std::fprintf(stderr, "ff-worker-cpp: --hidden %d != loaded hidden %d\n", hidden, set.hidden());
            return 1;
        }
        std::fprintf(stderr, "ff-worker-cpp: ggml loaded %zu experts over %zu layers, hidden=%d inter=%d "
                             "buffer=%s repack_available=%s device=%s resident~%.1fMB\n",
                     pairs.size(), set.layers().size(), set.hidden(), set.inter(), buffer.c_str(),
                     set.repack_available() ? "true" : "false", set.device(),
                     set.nbytes_resident() / 1e6);
        handler = dev ? ff::profile::Handler::make_ggml_dev(std::move(set), dev, threads, name)
                      : ff::profile::Handler::make_ggml(std::move(set), threads, name);
    } else if (mode != "null") {
        std::fprintf(stderr, "ff-worker-cpp: unknown --mode %s (null|kernel|ggml)\n", mode.c_str());
        return 2;
    }

    std::signal(SIGTERM, on_sig);
    std::signal(SIGINT, on_sig);

    zmq::context_t ctx{ 1 };
    ff::profile::WorkerCppConfig cfg{ mgmt, reop, preload };
    ff::profile::WorkerCpp worker(ctx, cfg, std::move(handler));
    worker.bind();
    std::fprintf(stderr, "ff-worker-cpp: READY mode=%s name=%s hidden=%d mgmt=%s reop=%s\n",
                 mode.c_str(), name.c_str(), (int) handler.hidden_dim(), mgmt.c_str(), reop.c_str());
    std::fflush(stderr);
    worker.serve_forever(&g_stop);
    worker.close();
    std::fprintf(stderr, "ff-worker-cpp: STOP\n");
    return 0;
}
