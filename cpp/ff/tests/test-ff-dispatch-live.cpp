// SPDX-License-Identifier: MIT
// Speedwagon v0 — the LIVE C++<->Python round-trip (todo-9 / T8, test-plan T-24..T-28).
// FIRST live wire contact: C++ Dispatcher (ff_core) <-> real Python ff-worker Receiver on
// toy `ff split` shards. Driven by scripts/run_ff44_live.sh (artifact gen + worker launch +
// this binary + teardown). Reads a flat facts.txt (no YAML dep in C++ — spec OQ3).
//
// Usage: test-ff-dispatch-live <facts.txt> <mode> [kill_pgid]
//   mode = single | split | crash   (crash needs the worker process-group id to SIGKILL)

#include "ff/seam.h"
#include "ff/dispatch.h"
#include "ff/reop_wire.h"
#include "ff_test_util.h"
#include "ff_seam_mock.h"

#include "ggml.h"
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace fftest;
LogCapture * LogCapture::active = nullptr;

// -------------------- facts.txt --------------------
struct Facts {
    std::string head_path, source_path, dtype = "fp32", repo_root, swarm_path, meta_package;
    int n_layers = 0, hidden = 0, top_k = 0, n_experts = 0;
    std::vector<ff::LayerMode> modes;
    std::vector<ff::ReceiverEndpoints> receivers;
    std::vector<std::unordered_map<uint32_t, size_t>> owners;  // per layer
};

// -------------------- worker subprocess management --------------------
// The Bash/ctest process model cannot host lingering background jobs, so this binary
// owns the ff-worker lifecycle: fork + setsid (own process group) + exec
// `uv run --frozen ff-worker --from-swarm <swarm> --as <node>`. Cleanly killed via the
// group at the end (or SIGKILLed mid-session for the crash leg).
static pid_t spawn_worker(const Facts & f, const std::string & node, const std::string & logpath) {
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);                    // new process group (same session); pgid == getpid()
        int fd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        if (setenv("FF_META_PACKAGE", f.meta_package.c_str(), 1) != 0) { _exit(126); }
        std::string cmd = "cd '" + f.repo_root + "/python' && exec uv run --frozen ff-worker "
                          "--from-swarm '" + f.swarm_path + "' --as '" + node + "'";
        execlp("bash", "bash", "-lc", cmd.c_str(), (char *) nullptr);
        _exit(127);
    }
    return pid;   // parent
}
static void kill_worker(pid_t pid) {
    if (pid <= 0) { return; }
    kill(-pid, SIGTERM);
    for (int i = 0; i < 20; ++i) {
        int st; if (waitpid(pid, &st, WNOHANG) == pid) { return; }
        struct timespec ts{ 0, 100 * 1000 * 1000 }; nanosleep(&ts, nullptr);
    }
    kill(-pid, SIGKILL);
    int st; waitpid(pid, &st, 0);
}

// Graceful teardown (test-plan §4 step 4): SIGTERM the worker's process group and wait up
// to 10s for a CLEAN exit(0). Returns true iff the worker reaped with exit status 0 within
// the window (no SIGKILL needed); on timeout SIGKILLs and returns false. setpgid children
// are reaped here via waitpid regardless of this container's non-reaping PID 1 (the
// <defunct> zombies future reviewers see are unrelated reparented orphans).
static bool kill_worker_graceful(pid_t pid) {
    if (pid <= 0) { return false; }
    kill(-pid, SIGTERM);
    for (int i = 0; i < 100; ++i) {          // up to 10s (100 * 100ms)
        int st;
        if (waitpid(pid, &st, WNOHANG) == pid) { return WIFEXITED(st) && WEXITSTATUS(st) == 0; }
        struct timespec ts{ 0, 100 * 1000 * 1000 }; nanosleep(&ts, nullptr);
    }
    kill(-pid, SIGKILL);
    int st; waitpid(pid, &st, 0);
    return false;
}

// A worker's three ipc bind paths (management/reop/preload) with the ipc:// scheme stripped.
static std::vector<std::string> ipc_paths(const ff::ReceiverEndpoints & ep) {
    std::vector<std::string> out;
    for (const std::string & url : { ep.management, ep.reop, ep.preload }) {
        const std::string pfx = "ipc://";
        out.push_back(url.rfind(pfx, 0) == 0 ? url.substr(pfx.size()) : url);
    }
    return out;
}

// Teardown assertions (test-plan §4 step 4): SIGTERM → exit 0 within 10s, AND every ipc
// socket path the worker bound is unlinked afterwards (todo-6 shutdown behavior).
static void assert_worker_teardown(pid_t pid, const ff::ReceiverEndpoints & ep) {
    bool clean = kill_worker_graceful(pid);
    FF_CHECK(clean, ("teardown: worker '" + ep.name + "' SIGTERM -> exit 0 within 10s").c_str());
    for (const std::string & path : ipc_paths(ep)) {
        struct stat sb;
        bool gone = (stat(path.c_str(), &sb) != 0 && errno == ENOENT);
        FF_CHECK(gone, ("teardown: ipc path unlinked after exit: " + path).c_str());
    }
}

static std::vector<pid_t> spawn_all(const Facts & f, const std::string & logdir) {
    std::vector<pid_t> workers;
    for (size_t i = 0; i < f.receivers.size(); ++i) {
        std::string log = logdir + "/worker-" + std::to_string(i) + ".log";
        pid_t pid = spawn_worker(f, f.receivers[i].name, log);
        std::fprintf(stderr, "LIVE: spawned worker '%s' pid=%d (log %s)\n",
                     f.receivers[i].name.c_str(), pid, log.c_str());
        workers.push_back(pid);
    }
    return workers;
}

static std::string logdir_of(const std::string & swarm_path) {
    return swarm_path.substr(0, swarm_path.find_last_of('/'));
}

static Facts load_facts(const std::string & path) {
    Facts f;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string key; ss >> key;
        if (key == "repo_root") { ss >> f.repo_root; }
        else if (key == "swarm_path") { ss >> f.swarm_path; }
        else if (key == "meta_package") { ss >> f.meta_package; }
        else if (key == "head_path") { ss >> f.head_path; }
        else if (key == "source_path") { ss >> f.source_path; }
        else if (key == "n_layers") { ss >> f.n_layers; }
        else if (key == "hidden") { ss >> f.hidden; }
        else if (key == "top_k") { ss >> f.top_k; }
        else if (key == "n_experts") { ss >> f.n_experts; }
        else if (key == "activation_dtype") { ss >> f.dtype; }
        else if (key == "layer_mode") {
            int L; std::string m; ss >> L >> m;
            if ((int) f.modes.size() <= L) { f.modes.resize(L + 1, ff::LayerMode::DECLINE); }
            f.modes[L] = (m == "intercept") ? ff::LayerMode::INTERCEPT : ff::LayerMode::DECLINE;
        }
        else if (key == "receiver") {
            size_t i; ff::ReceiverEndpoints e; ss >> i >> e.name >> e.management >> e.reop >> e.preload;
            if (f.receivers.size() <= i) { f.receivers.resize(i + 1); }
            f.receivers[i] = e;
        }
        else if (key == "owner") {
            int L; uint32_t e; size_t r; ss >> L >> e >> r;
            if ((int) f.owners.size() <= L) { f.owners.resize(L + 1); }
            f.owners[L][e] = r;
        }
    }
    if ((int) f.modes.size() < f.n_layers) { f.modes.resize(f.n_layers, ff::LayerMode::DECLINE); }
    if ((int) f.owners.size() < f.n_layers) { f.owners.resize(f.n_layers); }
    return f;
}

static ff::PlacementPlan make_placement(const Facts & f) {
    ff::PlacementPlan p;
    p.receivers = f.receivers;
    p.modes = f.modes;
    p.expert_owner = f.owners;
    return p;
}
static ff::SeamPlan make_seam_plan(const Facts & f) {
    ff::SeamPlan p; p.modes = f.modes;
    p.max_tokens_per_request = 8192; p.max_assignments_per_request = 65536;
    return p;
}
static ff::SeamArchParams make_arch(const Facts & f) {
    ff::SeamArchParams a;
    a.n_layers = f.n_layers; a.n_routed_experts = f.n_experts; a.router_top_k = f.top_k;
    a.hidden_dim = f.hidden; a.activation_dtype = GGML_TYPE_F32;
    a.max_tokens_per_request = 8192; a.max_assignments_per_request = 65536;
    return a;
}
static int count_intercept(const Facts & f) {
    int n = 0; for (auto m : f.modes) if (m == ff::LayerMode::INTERCEPT) ++n; return n;
}

static uint64_t fnv1a(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
    return llama_init_from_model(m, cp);
}

struct Step { llama_token tok; uint64_t fnv; std::vector<float> logits; };

// One live session: load head, build the dispatch stack, install, describe-probe
// readiness, greedy decode `steps`. Returns transcript + the recorder for structural asserts.
static bool run_session(const Facts & f, int steps, int timeout_ms,
                        std::vector<Step> * out, RecordingScheduler ** rec_out,
                        std::string * err,
                        std::vector<ff::Dispatcher::PartObservation> * obs_out = nullptr) {
    llama_model * m = load_model(f.head_path, true);
    if (!m) { *err = "load head failed"; return false; }

    auto plan = make_placement(f);
    static ff::DispatcherConfig cfg;  cfg.intercept_timeout_ms = timeout_ms;
    // NOTE: these must all live on this (decode) thread — arch §3 thread-affinity.
    auto * planner = new ff::Planner(plan);
    auto * disp    = new ff::Dispatcher(ff::net::process_context(), f.receivers, cfg);
    disp->observe_parts(obs_out);   // test-only per-part (receiver, request_id) sink (T-26)
    disp->connect();

    // readiness: describe-probe every receiver under a 120s deadline (torch import).
    const char * pt = std::getenv("FF44_PROBE_TRIES");
    const int64_t deadline_probes = pt ? std::atoi(pt) : 600;   // 600 * 200ms = 120s
    for (size_t r = 0; r < f.receivers.size(); ++r) {
        bool ready = false; std::string perr;
        for (int64_t a = 0; a < deadline_probes; ++a) {
            if (disp->describe_probe(r, 200, &perr)) { ready = true; break; }
            if (a % 25 == 24) {
                std::fprintf(stderr, "LIVE: probing receiver %s (try %lld) last=%s\n",
                             f.receivers[r].name.c_str(), (long long) a + 1, perr.c_str());
            }
        }
        if (!ready) { *err = "receiver " + f.receivers[r].name + " never ready: " + perr;
                      return false; }
    }
    std::fprintf(stderr, "LIVE: all %zu receiver(s) ready (describe probe)\n", f.receivers.size());

    auto * sched = new ff::Scheduler(*planner, *disp);
    auto * rec   = new RecordingScheduler(sched);
    ff::seam_install(*m, make_seam_plan(f), make_arch(f), ff::FileKind::HEAD_GHOST, rec);
    *rec_out = rec;

    llama_context * ctx = make_ctx(m);
    if (!ctx) { *err = "ctx failed"; return false; }
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);

    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token tok = llama_vocab_bos(vocab); if (tok < 0) { tok = 0; }
    for (int s = 0; s < steps; ++s) {
        llama_batch b = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, b) != 0) { *err = "decode failed at step " + std::to_string(s);
                                         return false; }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { *err = "no logits"; return false; }
        llama_token am = 0; float best = logits[0];
        for (int i = 1; i < n_vocab; ++i) { if (logits[i] > best) { best = logits[i]; am = i; } }
        Step st;
        st.tok = am;
        st.fnv = fnv1a(logits, (size_t) n_vocab * sizeof(float));
        st.logits.assign(logits, logits + n_vocab);   // full vector for the T-26 tolerance oracle
        out->push_back(std::move(st));
        tok = am;
    }
    // keep ctx/model alive intentionally leaked for simplicity within the short test run;
    // dispatcher sockets close at process exit (LINGER=0). (This is a test binary.)
    disp->close();
    return true;
}

// -------------------- T-24 + T-25 (+T-27) single-lane --------------------
static void leg_single(const Facts & f) {
    const int STEPS = 4;
    const int n_int = count_intercept(f);

    std::vector<Step> run1, run2; RecordingScheduler * r1 = nullptr, * r2 = nullptr;
    std::string e1, e2;
    bool ok1 = run_session(f, STEPS, 5000, &run1, &r1, &e1);
    FF_CHECK(ok1, ("T-24: single-lane session 1 completes: " + e1).c_str());
    if (!ok1) { return; }
    // T-24: rc==0 every step (implied by ok1); >=1 dispatch per intercept layer per step;
    // bytes_written==expected + frames accepted are implied by rc==0 (a rejected frame ->
    // error frame -> [disp_panic_error_frame] -> decode<0).
    FF_CHECK((int) r1->calls.size() >= n_int * STEPS,
             "T-24: >=1 dispatch per intercepted layer per step (recorder)");
    std::fprintf(stderr, "LIVE T-24: %zu dispatches over %d steps x %d intercept layers\n",
                 r1->calls.size(), STEPS, n_int);

    bool ok2 = run_session(f, STEPS, 5000, &run2, &r2, &e2);
    FF_CHECK(ok2, ("T-25: single-lane session 2 completes: " + e2).c_str());
    if (!ok2) { return; }
    // T-25 (BINDING): per-step logits byte-identical across two fresh runs.
    bool det = (run1.size() == run2.size());
    for (size_t i = 0; i < run1.size() && i < run2.size(); ++i) {
        if (run1[i].tok != run2[i].tok || run1[i].fnv != run2[i].fnv) { det = false; }
        std::fprintf(stderr, "LIVE T-25 step %zu: r1{tok=%d fnv=%016llx} r2{tok=%d fnv=%016llx}\n",
                     i, run1[i].tok, (unsigned long long) run1[i].fnv,
                     run2[i].tok, (unsigned long long) run2[i].fnv);
    }
    FF_CHECK(det, "T-25: run-to-run logits byte-identical (BINDING determinism pin)");

    // T-27 (advisory, OQ2): numerical sanity vs an in-process STOCK load of the unsplit
    // source (local ggml compute, no seam). Token agreement RECORDED, not pinned; ggml-vs
    // -torch low-bit numerics differ legitimately (lesson-1).
    llama_model * sm = load_model(f.source_path, true);
    if (sm) {
        llama_context * sc = make_ctx(sm);
        if (sc) {
            llama_ff_set_pass(sc, (int) ff::ff_pass_type::DECODE);
            const llama_vocab * vocab = llama_model_get_vocab(sm);
            const int n_vocab = llama_vocab_n_tokens(vocab);
            llama_token tok = llama_vocab_bos(vocab); if (tok < 0) { tok = 0; }
            int agree = 0;
            for (int s = 0; s < STEPS; ++s) {
                llama_batch b = llama_batch_get_one(&tok, 1);
                if (llama_decode(sc, b) != 0) { break; }
                const float * lg = llama_get_logits_ith(sc, -1);
                llama_token am = 0; float best = lg[0];
                for (int i = 1; i < n_vocab; ++i) { if (lg[i] > best) { best = lg[i]; am = i; } }
                if (s < (int) run1.size() && am == run1[s].tok) { ++agree; }
                tok = am;
            }
            std::fprintf(stderr, "LIVE T-27 (advisory): dispatched-vs-local greedy token "
                         "agreement %d/%d (OQ2 — recorded, not pinned)\n", agree, STEPS);
            llama_free(sc);
        }
        llama_model_free(sm);
    }
}

// -------------------- T-26 split-lane --------------------
// Owns the split-pair worker lifecycle AND (in spawn mode) a sequential single-lane
// reference: the split pair and the single worker SHARE the per-run ipc namespace
// (0r/1r vs 0r), so the reference can only spawn AFTER the split workers exit and unlink
// their sockets — which is exactly the teardown the assertions verify.
static void leg_split(const Facts & f, const std::string & facts_path,
                      bool no_spawn, const std::vector<pid_t> & shell_pids) {
    const int STEPS = 4;
    std::vector<pid_t> workers = no_spawn ? shell_pids : spawn_all(f, logdir_of(f.swarm_path));

    std::vector<Step> run1, run2; RecordingScheduler * r1 = nullptr, * r2 = nullptr;
    std::string e1, e2;
    std::vector<ff::Dispatcher::PartObservation> obs;   // per-part (receiver, request_id) sink
    bool ok1 = run_session(f, STEPS, 5000, &run1, &r1, &e1, &obs);
    FF_CHECK(ok1, ("T-26: split-lane session 1 completes: " + e1).c_str());
    if (!ok1) { if (!no_spawn) { for (pid_t p : workers) { kill_worker(p); } } return; }
    FF_CHECK((int) r1->calls.size() >= STEPS, "T-26: >=1 dispatch per step");
    std::fprintf(stderr, "LIVE T-26: %zu dispatches over %d steps (split-lane, %zu receivers)\n",
                 r1->calls.size(), STEPS, f.receivers.size());

    // T-26 assertion #1 — per-receiver hotness: each receiver dispatched >=1 across the run.
    std::vector<bool> hot(f.receivers.size(), false);
    for (const auto & o : obs) { if (o.receiver < hot.size()) { hot[o.receiver] = true; } }
    bool all_hot = !hot.empty();
    for (bool h : hot) { all_hot = all_hot && h; }
    { std::string s; for (size_t i = 0; i < hot.size(); ++i) { s += std::to_string(i) + "=" + (hot[i] ? "hot " : "COLD "); }
      std::fprintf(stderr, "LIVE T-26 hotness: %s(%zu parts observed)\n", s.c_str(), obs.size()); }
    FF_CHECK(all_hot, "T-26: each receiver dispatched >=1 across the run (per-receiver hotness)");

    // T-26 assertion #2 — fan-out intercepts share request_id: at least one request_id fans
    // out to >=2 receivers. Every observation carrying a given request_id is one part of that
    // intercept, so a request_id reaching >=2 distinct receivers witnesses the single shared
    // id spanning the live fan-out (a step routing to one receiver only exercises T-17 live).
    std::map<uint64_t, std::set<size_t>> by_rid;
    for (const auto & o : obs) { by_rid[o.request_id].insert(o.receiver); }
    size_t max_fanout = 0;
    for (const auto & kv : by_rid) { max_fanout = std::max(max_fanout, kv.second.size()); }
    std::fprintf(stderr, "LIVE T-26: %zu distinct request_ids, max fan-out %zu receiver(s)\n",
                 by_rid.size(), max_fanout);
    FF_CHECK(max_fanout >= 2,
             "T-26: >=1 fan-out intercept spans >=2 receivers under a single shared request_id");

    // determinism (existing pin): run 2 vs run 1, byte-identical.
    bool ok2 = run_session(f, STEPS, 5000, &run2, &r2, &e2);
    FF_CHECK(ok2, ("T-26: split-lane session 2 completes: " + e2).c_str());
    if (!ok2) { if (!no_spawn) { for (pid_t p : workers) { kill_worker(p); } } return; }
    bool det = (run1.size() == run2.size());
    for (size_t i = 0; i < run1.size() && i < run2.size(); ++i) {
        if (run1[i].tok != run2[i].tok || run1[i].fnv != run2[i].fnv) { det = false; }
    }
    FF_CHECK(det, "T-26: split-lane run-to-run logits byte-identical");

    // Teardown the split pair (with assertions) BEFORE the single reference — frees 0r/1r.
    if (no_spawn) {
        std::fprintf(stderr, "LIVE T-26: single-lane recombine oracle + teardown asserts "
                     "skipped in FF44_NO_SPAWN mode (shell owns workers; cannot respawn) — "
                     "DEVIATION\n");
        return;
    }
    for (size_t i = 0; i < workers.size(); ++i) { assert_worker_teardown(workers[i], f.receivers[i]); }

    // T-26 assertion #3 — cross-partition recombine oracle: split-lane logits within a
    // documented tolerance of a single-RECEIVER run of the same prompt (same total
    // computation, different partition). Sibling <art>/single/facts.txt (ff44_gen writes
    // both profiles), own worker spawn.
    std::string art = facts_path.substr(0, facts_path.find_last_of('/'));   // <art>/split
    art = art.substr(0, art.find_last_of('/'));                             // <art>
    Facts sf = load_facts(art + "/single/facts.txt");
    std::vector<pid_t> sworkers = spawn_all(sf, logdir_of(sf.swarm_path));
    std::vector<Step> sref; RecordingScheduler * sr = nullptr; std::string se;
    bool oks = run_session(sf, STEPS, 5000, &sref, &sr, &se);
    FF_CHECK(oks, ("T-26: single-lane reference session completes: " + se).c_str());
    if (oks) {
        FF_CHECK(run1.size() == sref.size(), "T-26: split/single step counts match");
        // Documented tolerance: 1e-3 absolute. Cross-receiver summation order legitimately
        // differs from single-lane lane order, so this is NOT pinned to zero; the observed
        // FNV bit-equality is recorded as EVIDENCE only (the plan reserves bit-equality).
        double max_abs = 0.0; int bitmatch = 0;
        for (size_t i = 0; i < run1.size() && i < sref.size(); ++i) {
            if (run1[i].fnv == sref[i].fnv) { ++bitmatch; }
            const size_t n = std::min(run1[i].logits.size(), sref[i].logits.size());
            for (size_t j = 0; j < n; ++j) {
                max_abs = std::max(max_abs, (double) std::fabs(run1[i].logits[j] - sref[i].logits[j]));
            }
        }
        std::fprintf(stderr, "LIVE T-26 recombine oracle: max|split-single| logit diff %.3e; "
                     "%d/%zu steps FNV-bit-identical (evidence, not pinned)\n",
                     max_abs, bitmatch, run1.size());
        FF_CHECK(max_abs <= 1e-3,
                 "T-26: split-lane logits within tolerance (1e-3) of the single-lane recombine oracle");
    }
    for (size_t i = 0; i < sworkers.size(); ++i) { assert_worker_teardown(sworkers[i], sf.receivers[i]); }
}

// -------------------- T-28 worker crash panic --------------------
static void leg_crash(const Facts & f, int kill_pgid) {
    llama_model * m = load_model(f.head_path, true);
    FF_CHECK(m != nullptr, "T-28: load head");
    if (!m) { return; }
    auto plan = make_placement(f);
    ff::DispatcherConfig cfg; cfg.intercept_timeout_ms = 1500;   // bound the post-kill panic
    auto * planner = new ff::Planner(plan);
    auto * disp = new ff::Dispatcher(ff::net::process_context(), f.receivers, cfg);
    disp->connect();
    for (size_t r = 0; r < f.receivers.size(); ++r) {
        bool ready = false; std::string perr;
        for (int64_t a = 0; a < 600; ++a) { if (disp->describe_probe(r, 200, &perr)) { ready = true; break; } }
        FF_CHECK(ready, "T-28: receiver ready before crash");
        if (!ready) { return; }
    }
    auto * sched = new ff::Scheduler(*planner, *disp);
    auto * rec = new RecordingScheduler(sched);
    ff::seam_install(*m, make_seam_plan(f), make_arch(f), ff::FileKind::HEAD_GHOST, rec);
    llama_context * ctx = make_ctx(m);
    FF_CHECK(ctx != nullptr, "T-28: ctx");
    if (!ctx) { return; }
    llama_ff_set_pass(ctx, (int) ff::ff_pass_type::DECODE);

    const llama_vocab * vocab = llama_model_get_vocab(m);
    llama_token tok = llama_vocab_bos(vocab); if (tok < 0) { tok = 0; }
    // one healthy decode
    llama_batch b0 = llama_batch_get_one(&tok, 1);
    FF_CHECK(llama_decode(ctx, b0) == 0, "T-28: healthy decode before crash");

    // SIGKILL the worker process group mid-session.
    std::fprintf(stderr, "LIVE T-28: SIGKILL worker pgid %d\n", kill_pgid);
    kill(-kill_pgid, SIGKILL);

    LogCapture log; log.install();
    llama_token t2 = tok;
    llama_batch b1 = llama_batch_get_one(&t2, 1);
    const int64_t t0 = ggml_time_us();
    int rc = llama_decode(ctx, b1);
    const int64_t elapsed_ms = (ggml_time_us() - t0) / 1000;
    FF_CHECK(rc != 0, "T-28: post-crash decode fails (llama_decode < 0)");
    FF_CHECK(log.has("[disp_panic_timeout]"), "T-28: [disp_panic_timeout] drained");
    FF_CHECK(elapsed_ms < 8000, "T-28: bounded wall-clock (no hang)");
    LogCapture::off();
    std::fprintf(stderr, "LIVE T-28: post-crash decode failed in %lldms (bounded)\n",
                 (long long) elapsed_ms);
    disp->close();
    llama_free(ctx);
    llama_model_free(m);
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <facts.txt> <single|split|crash> [kill_pgid]\n", argv[0]); return 2; }
    const std::string facts_path = argv[1];
    const std::string mode = argv[2];
    llama_log_set(&LogCapture::silence, nullptr);
    llama_backend_init();
    Facts f = load_facts(facts_path);

    // Worker lifecycle: by default this binary spawns/owns one ff-worker per receiver
    // (self-contained for ctest/CI). If FF44_NO_SPAWN is set the workers are assumed
    // already running (shell-managed) and their pids are passed as argv[3..] — used where
    // the host process model cannot host a self-spawned subprocess tree.
    const bool no_spawn = std::getenv("FF44_NO_SPAWN") != nullptr;
    std::vector<pid_t> shell_pids;   // no_spawn: pids passed as argv[3..]
    for (int i = 3; i < argc; ++i) { shell_pids.push_back((pid_t) std::atoi(argv[i])); }

    // split owns its full worker lifecycle (split pair + sequential single-lane reference,
    // shared ipc namespace); single/crash spawn here and tear down below.
    if (mode == "split") {
        leg_split(f, facts_path, no_spawn, shell_pids);
    } else if (mode == "single" || mode == "crash") {
        std::vector<pid_t> workers = no_spawn ? shell_pids : spawn_all(f, logdir_of(f.swarm_path));
        if (mode == "single") {
            leg_single(f);
            // Teardown assertions (test-plan §4 step 4): SIGTERM -> exit 0 within 10s, ipc unlinked.
            if (!no_spawn) {
                for (size_t i = 0; i < workers.size(); ++i) { assert_worker_teardown(workers[i], f.receivers[i]); }
            }
        } else {  // crash: the worker was SIGKILLed mid-session; just reap (no clean-exit assert).
            leg_crash(f, workers.empty() ? 0 : (int) workers[0]);
            if (!no_spawn) { for (pid_t p : workers) { kill_worker(p); } }
        }
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }

    llama_backend_free();
    if (g_failures == 0) { std::printf("test-ff-dispatch-live[%s]: ALL PASS\n", mode.c_str()); return 0; }
    std::fprintf(stderr, "test-ff-dispatch-live[%s]: %d FAILURES\n", mode.c_str(), g_failures);
    return 1;
}
