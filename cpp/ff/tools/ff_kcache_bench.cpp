// SPDX-License-Identifier: MIT
// todo-2-23 — ff-kcache-bench: the clean hit/miss-latency + hit-rate instrument (test-plan §3).
// Replays a ktwind-shape NDJSON routing trace DIRECTLY through ff::kggml::HotExpertCache::compute
// (isolating cache mechanics from the REOP transport), producing the per-request latency profile
// + per-layer hit-rate + async-overlap-friendly counters. Activation contents are NOT in the
// trace, so activations are synthesized from a recorded seed (results are labelled "cache-path
// latency under real routing, synthetic activations", never token-quality). ff_kcache + ggml
// only (zmq-free, the ff-dev-probe precedent). No ctest add_test — an evidence-producing tool.
//
// Modes (same instrument, three measurement cells):
//   --mode cache     : cache-mode at --budget B (cold pass then steady pass)
//   --mode all-cpu   : no cache — compute_request over the full CPU set (the miss floor)
//   --mode all-vram  : cache with a huge budget + prewarm-all (every request hits — the hit
//                      floor); with --resident-layers N only the first N trace-layers are
//                      prewarmed (the -ngl partial-fit framing, human ruling 2026-07-13).
//
// Usage:
//   ff-kcache-bench --shards DIR --quant TAG --trace FILE --device DEV --mode M --budget BYTES
//     [--n-experts N] [--resident-layers N] [--reps R] [--max-records N] [--seed S]
//     [--latency-out FILE.jsonl] [--stats-out FILE.json]
//     [--cold-verify-survey-dir DIR]  (TEST-ONLY, gap-fix-3 R1: survey a dir != loaded shards so the
//                                      verifier's own abort limbs run AFTER a successful init)

#include "ff/kcache.h"
#include "ff/kggml.h"

#include <sys/mman.h>       // mincore (real cold-verify, gap-fix-1 G1)
#include <sys/stat.h>
#include <dirent.h>         // survey-dir enumeration (gap-fix-3 R1 negative override)
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using ff::kggml::HotExpertCache;
using ff::kggml::ExpertSet;
using ff::kggml::Compute;
using ff::kggml::BufferMode;

struct Rec { int layer; int bs; std::vector<uint32_t> tok, eid; std::vector<float> w; };

// Parse one ktwind NDJSON row: {"layer":L,"bs":B,"ids":[[..k..],..bs..],"weights":[[..]..]}.
static bool parse_row(const std::string & line, Rec * r) {
    auto grab_int = [&](const char * key, int * out) -> bool {
        size_t p = line.find(key); if (p == std::string::npos) return false;
        p = line.find(':', p); if (p == std::string::npos) return false;
        *out = std::atoi(line.c_str() + p + 1); return true;
    };
    if (!grab_int("\"layer\"", &r->layer)) return false;
    if (!grab_int("\"bs\"", &r->bs)) return false;
    // ids: flatten all integers inside the "ids":[[...]] block (token-major).
    r->tok.clear(); r->eid.clear(); r->w.clear();
    size_t ip = line.find("\"ids\""); size_t wp = line.find("\"weights\"");
    if (ip == std::string::npos || wp == std::string::npos) return false;
    // ids block spans [ip, wp)
    std::vector<std::vector<int>> ids_rows; std::vector<std::vector<float>> w_rows;
    auto parse_rows_int = [](const std::string & s, size_t a, size_t b, std::vector<std::vector<int>> & rows) {
        int depth = 0; std::vector<int> cur; std::string num;
        for (size_t i = a; i < b; ++i) {
            char c = s[i];
            if (c == '[') { if (++depth == 2) cur.clear(); }
            else if (c == ']') { if (depth == 2) { if (!num.empty()) { cur.push_back(std::atoi(num.c_str())); num.clear(); } rows.push_back(cur); } --depth; }
            else if ((c >= '0' && c <= '9') || c == '-') num += c;
            else if (c == ',') { if (!num.empty()) { cur.push_back(std::atoi(num.c_str())); num.clear(); } }
        }
    };
    auto parse_rows_flt = [](const std::string & s, size_t a, size_t b, std::vector<std::vector<float>> & rows) {
        int depth = 0; std::vector<float> cur; std::string num;
        for (size_t i = a; i < b; ++i) {
            char c = s[i];
            if (c == '[') { if (++depth == 2) cur.clear(); }
            else if (c == ']') { if (depth == 2) { if (!num.empty()) { cur.push_back((float) std::atof(num.c_str())); num.clear(); } rows.push_back(cur); } --depth; }
            else if ((c >= '0' && c <= '9') || c == '-' || c == '.' || c == 'e' || c == 'E' || c == '+') num += c;
            else if (c == ',') { if (!num.empty()) { cur.push_back((float) std::atof(num.c_str())); num.clear(); } }
        }
    };
    parse_rows_int(line, ip, wp, ids_rows);
    parse_rows_flt(line, wp, line.size(), w_rows);
    if (ids_rows.empty() || ids_rows.size() != w_rows.size()) return false;
    for (size_t t = 0; t < ids_rows.size(); ++t) {
        if (ids_rows[t].size() != w_rows[t].size()) return false;
        for (size_t j = 0; j < ids_rows[t].size(); ++j) {
            r->tok.push_back((uint32_t) t); r->eid.push_back((uint32_t) ids_rows[t][j]); r->w.push_back(w_rows[t][j]);
        }
    }
    return !r->tok.empty();
}

static std::string opt(int argc, char** argv, const char* k, const char* dflt) {
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], k)) return argv[i+1];
    return dflt ? dflt : "";
}

// gap-fix-1 G1 — the GENUINELY-cold lever. The bench's cache.init() re-reads every shard to build
// the CPU miss engine (kcache.cpp: cpu_experts_.load with drop-after-load forced OFF), which WARMS
// the page cache. A cold-cell drop must therefore happen HERE — AFTER init, BEFORE the timed
// promotion phase — or the pages are resident again by the time promotions are timed (the review-1
// G1 defect: the harness dropped the cache before the process even started). mincore VERIFIES the
// drop (not a comment): a shard still showing resident data pages is a HARD ABORT (fail-closed).
static std::string shard_path(const std::string & root, const std::string & tag, int layer, int expert) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                  root.c_str(), layer, expert, tag.c_str());
    return std::string(buf);
}

// mincore ONE shard: resident data pages / total pages. mmap+mincore does NOT fault pages in (the
// ff-load-probe precedent), so surveying never warms the cache. Returns false on ANY failure
// (absent file, fstat/mmap/mincore error) — the caller treats a false as a HARD ABORT, never a skip:
// a shard we cannot survey is a shard we cannot certify cold (fail-closed, gap-fix-2 R1).
static bool mincore_shard(const std::string & path, long * resident, long * total) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); return false; }
    size_t len = (size_t) st.st_size;
    void * m = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return false; }
    long pg = ::sysconf(_SC_PAGESIZE);
    long npages = (long) ((len + pg - 1) / pg);
    std::vector<unsigned char> vec(npages);
    long res = 0;
    if (::mincore(m, len, vec.data()) == 0) {
        for (long i = 0; i < npages; ++i) if (vec[i] & 1) ++res;
    } else { ::munmap(m, len); ::close(fd); return false; }
    ::munmap(m, len); ::close(fd);
    *resident = res; *total = npages;
    return true;
}

// Evict every shard the run touches (posix_fadvise DONTNEED), then mincore-VERIFY non-residency.
// COLD_EPS_PAGES tolerates at most one transient page/shard (readahead/metadata at the sampling
// instant) — the ff-load-probe F1 per-shard rule. A shard over the eps is a fail-closed ABORT.
// Emits a witness line per surveyed set to stderr (captured into the committed transcript).
static bool drop_and_verify_cold(const std::vector<std::pair<int,int>> & pairs,
                                 const std::string & root, const std::string & tag) {
    const long COLD_EPS_PAGES = 1;
    // gap-fix-2 R1 — the survey must be FULLY fail-closed. Every step that can fail (open,
    // posix_fadvise, mincore) is an ABORT, never a skip: a shard we cannot evict or cannot certify
    // resident-free is a shard we cannot prove cold, and timing it would launder a non-cold cell.
    // A vacuous survey (zero shards reached) is ALSO an abort — n_warm==0 over an empty set is not
    // "cold", it is "nothing was checked" (the empty-set-vacuous-truth defect).
    // 1) evict — every pair must open + fadvise cleanly
    int n_evict = 0;
    for (const auto & p : pairs) {
        const std::string sp = shard_path(root, tag, p.first, p.second);
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: cannot open shard for eviction: %s (%s) — fail-closed abort (R1)\n",
                sp.c_str(), std::strerror(errno));
            return false;
        }
        int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (rc != 0) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: posix_fadvise(DONTNEED) failed on %s (%s) — fail-closed abort (R1)\n",
                sp.c_str(), std::strerror(rc));
            return false;
        }
        ++n_evict;
    }
    // 2) mincore verify — per-shard fail-closed; a survey miss is an ABORT, not a continue
    long total_res = 0, total_pg = 0; int n_files = 0, n_warm = 0;
    long worst_res = 0; int worst_L = -1, worst_E = -1;
    for (const auto & p : pairs) {
        long r = 0, t = 0;
        const std::string sp = shard_path(root, tag, p.first, p.second);
        if (!mincore_shard(sp, &r, &t)) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: cannot survey (mincore) shard %s — a shard we cannot certify cold "
                "is a fail-closed abort (R1)\n", sp.c_str());
            return false;
        }
        ++n_files; total_res += r; total_pg += t;
        if (r > COLD_EPS_PAGES) {
            ++n_warm;
            if (r > worst_res) { worst_res = r; worst_L = p.first; worst_E = p.second; }
        }
    }
    // zero shards surveyed == vacuous success == abort (R1): n_warm==0 on an empty survey proves nothing
    if (n_files == 0) {
        std::fprintf(stderr,
            "COLD-VERIFY FAILED: zero shards surveyed (empty set) — a vacuous 'cold' is a fail-closed "
            "abort, not success (R1)\n");
        return false;
    }
    double frac = total_pg > 0 ? (double) total_res / (double) total_pg : 0.0;
    std::fprintf(stderr,
        "COLD-VERIFY(post-init): evicted=%d surveyed=%d resident_pages=%ld/%ld frac=%.5f warm_shards=%d",
        n_evict, n_files, total_res, total_pg, frac, n_warm);
    if (n_warm > 0)
        std::fprintf(stderr, " worst=L%dE%d(%ld pages)", worst_L, worst_E, worst_res);
    std::fprintf(stderr, "\n");
    if (n_warm > 0) {
        std::fprintf(stderr,
            "COLD-VERIFY FAILED: %d shard(s) still resident after DONTNEED (worst L%dE%d=%ld pages > eps=%ld) "
            "— refusing to time a non-cold cell (fail-closed, gap-fix-1 G1)\n",
            n_warm, worst_L, worst_E, worst_res, COLD_EPS_PAGES);
        return false;
    }
    return true;
}

// gap-fix-3 R1 — the TEST-ONLY survey override. The pairs-based drop_and_verify_cold above can only
// be reached AFTER a SUCCESSFUL cache.init(); pointing --shards at a bogus root fails at init (rc=2)
// BEFORE the verifier runs, so the verifier's OWN abort limbs (open-failure, n_files==0) go untested.
// This variant surveys a DIFFERENT directory (--cold-verify-survey-dir) than the loaded shards: the
// real shards load and init succeeds, then the verifier is exercised against a controlled dir. It
// enumerates the *.gguf_ff files ACTUALLY present in that dir (not the loaded pairs) and runs the
// identical evict->mincore->abort logic, so:
//   (a) an EMPTY dir  -> zero shards enumerated -> the n_files==0 vacuous-cold abort fires
//   (b) an UNREADABLE shard (chmod 000) -> the open-for-eviction abort fires
// Every abort message names the VERIFIER ("COLD-VERIFY FAILED"), distinguishing it from init's rc=2.
static bool drop_and_verify_cold_dir(const std::string & survey_dir) {
    const long COLD_EPS_PAGES = 1;
    // enumerate the shards physically present in the survey dir (glob *.gguf_ff)
    std::vector<std::string> shards_found;
    DIR * d = ::opendir(survey_dir.c_str());
    if (!d) {
        std::fprintf(stderr,
            "COLD-VERIFY FAILED: cannot open survey dir %s (%s) — fail-closed abort (R1)\n",
            survey_dir.c_str(), std::strerror(errno));
        return false;
    }
    struct dirent * de;
    while ((de = ::readdir(d)) != nullptr) {
        std::string name = de->d_name;
        if (name.size() > 8 && name.compare(name.size() - 8, 8, ".gguf_ff") == 0)
            shards_found.push_back(survey_dir + "/" + name);
    }
    ::closedir(d);
    std::sort(shards_found.begin(), shards_found.end());
    // 1) evict — every enumerated shard must open + fadvise cleanly (open-failure -> ABORT (b))
    int n_evict = 0;
    for (const std::string & sp : shards_found) {
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: cannot open shard for eviction: %s (%s) — fail-closed abort (R1)\n",
                sp.c_str(), std::strerror(errno));
            return false;
        }
        int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (rc != 0) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: posix_fadvise(DONTNEED) failed on %s (%s) — fail-closed abort (R1)\n",
                sp.c_str(), std::strerror(rc));
            return false;
        }
        ++n_evict;
    }
    // 2) mincore verify — per-shard fail-closed
    long total_res = 0, total_pg = 0; int n_files = 0, n_warm = 0;
    long worst_res = 0; std::string worst_path;
    for (const std::string & sp : shards_found) {
        long r = 0, t = 0;
        if (!mincore_shard(sp, &r, &t)) {
            std::fprintf(stderr,
                "COLD-VERIFY FAILED: cannot survey (mincore) shard %s — a shard we cannot certify cold "
                "is a fail-closed abort (R1)\n", sp.c_str());
            return false;
        }
        ++n_files; total_res += r; total_pg += t;
        if (r > COLD_EPS_PAGES) { ++n_warm; if (r > worst_res) { worst_res = r; worst_path = sp; } }
    }
    // (a) zero shards enumerated == vacuous success == abort (R1)
    if (n_files == 0) {
        std::fprintf(stderr,
            "COLD-VERIFY FAILED: zero shards surveyed (empty set) — a vacuous 'cold' is a fail-closed "
            "abort, not success (R1)\n");
        return false;
    }
    double frac = total_pg > 0 ? (double) total_res / (double) total_pg : 0.0;
    std::fprintf(stderr,
        "COLD-VERIFY(survey-dir=%s): evicted=%d surveyed=%d resident_pages=%ld/%ld frac=%.5f warm_shards=%d\n",
        survey_dir.c_str(), n_evict, n_files, total_res, total_pg, frac, n_warm);
    if (n_warm > 0) {
        std::fprintf(stderr,
            "COLD-VERIFY FAILED: %d shard(s) still resident after DONTNEED (worst %s=%ld pages > eps=%ld) "
            "— refusing to time a non-cold cell (fail-closed, gap-fix-1 G1)\n",
            n_warm, worst_path.c_str(), worst_res, COLD_EPS_PAGES);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string shards = opt(argc, argv, "--shards", "");
    std::string quant  = opt(argc, argv, "--quant", "q4_k_m");
    std::string trace  = opt(argc, argv, "--trace", "");
    std::string device = opt(argc, argv, "--device", "CPU");
    std::string mode   = opt(argc, argv, "--mode", "cache");
    int64_t budget     = std::atoll(opt(argc, argv, "--budget", "1073741824").c_str());
    int n_experts      = std::atoi(opt(argc, argv, "--n-experts", "256").c_str());
    int resident_layers= std::atoi(opt(argc, argv, "--resident-layers", "-1").c_str());
    int reps           = std::atoi(opt(argc, argv, "--reps", "1").c_str());
    int max_records    = std::atoi(opt(argc, argv, "--max-records", "0").c_str());
    uint32_t seed      = (uint32_t) std::atoll(opt(argc, argv, "--seed", "1234").c_str());
    std::string lat_out= opt(argc, argv, "--latency-out", "");
    std::string stats_out = opt(argc, argv, "--stats-out", "");
    // todo-2-30 review-1 pass-2 (iii): dump the RAW measured-pass output float bytes so the live rung
    // can `cmp` prefetch-off vs prefetch-on for a REAL byte-for-byte identity proof (replacing the lossy
    // (n,sum,absmax) digest tuple). The bytes are appended in compute order over the steady/measured pass.
    std::string out_dump = opt(argc, argv, "--out-dump", "");
    if (shards.empty() || trace.empty()) { std::fprintf(stderr, "need --shards and --trace\n"); return 2; }

    // Load the trace.
    std::vector<Rec> recs; std::set<int> layers_seen;
    { std::ifstream f(trace); std::string line;
      while (std::getline(f, line)) {
          if (line.size() < 5) continue;
          Rec r; if (parse_row(line, &r)) { layers_seen.insert(r.layer); recs.push_back(std::move(r)); }
          if (max_records > 0 && (int) recs.size() >= max_records) break;
      } }
    if (recs.empty()) { std::fprintf(stderr, "no records parsed from %s\n", trace.c_str()); return 2; }
    std::fprintf(stderr, "loaded %zu records, %zu layers\n", recs.size(), layers_seen.size());

    // all-VRAM -ngl partial fit (human ruling 2026-07-13): restrict the ENTIRE run (loaded
    // layers + trace + prewarm) to the first `resident_layers` layers so the VRAM footprint
    // scales with N — the largest N that fits is the honest "N-of-40 GPU-resident" floor.
    if (mode == "all-vram" && resident_layers >= 0 && resident_layers < (int) layers_seen.size()) {
        std::set<int> keep;
        int li = 0;
        for (int L : layers_seen) { if (li++ >= resident_layers) break; keep.insert(L); }
        std::vector<Rec> filt;
        for (auto & r : recs) if (keep.count(r.layer)) filt.push_back(std::move(r));
        recs.swap(filt);
        layers_seen = keep;
        std::fprintf(stderr, "all-vram -ngl fit: restricted to first %d layers (%zu records)\n",
                     resident_layers, recs.size());
    }

    // --batch B (gap-fix-1 §Step2.3): pack B same-layer records into ONE bs=B request so the run
    // exercises the PREFILL regime (bs>=9 rides ggml-CUDA MMQ mul_mat_id, which — unlike bs=1
    // decode's MMVQ — illegal-accesses on repeated plane ids; the distinct-plane pad fix is what
    // this proves). B<=1 leaves the trace's native bs untouched.
    int batch = std::atoi(opt(argc, argv, "--batch", "1").c_str());
    if (batch > 1) {
        std::map<int, std::vector<const Rec*>> by_layer;
        for (const Rec & r : recs) by_layer[r.layer].push_back(&r);
        std::vector<Rec> batched;
        for (auto & lv : by_layer) {
            for (size_t i = 0; i < lv.second.size(); i += (size_t) batch) {
                Rec b; b.layer = lv.first; b.bs = 0;
                for (size_t j = i; j < i + (size_t) batch && j < lv.second.size(); ++j) {
                    const Rec * s = lv.second[j];
                    int per_tok = (int) s->tok.size() / std::max(1, s->bs);   // usually 8 (top-k)
                    for (int t = 0; t < s->bs; ++t) {
                        for (int c = 0; c < per_tok; ++c) {
                            size_t a = (size_t) t * per_tok + c;
                            b.tok.push_back((uint32_t) b.bs); b.eid.push_back(s->eid[a]); b.w.push_back(s->w[a]);
                        }
                        b.bs++;
                    }
                }
                if (b.bs > 0) batched.push_back(std::move(b));
            }
        }
        recs.swap(batched);
        std::fprintf(stderr, "batched to bs<=%d -> %zu requests\n", batch, recs.size());
    }

    // Build the full (layer, expert) grid the cache loads on CPU (the miss engine = full set).
    std::vector<std::pair<int,int>> pairs;
    for (int L : layers_seen) for (int e = 0; e < n_experts; ++e) pairs.push_back({L, e});

    auto t_load0 = std::chrono::steady_clock::now();

    // Prewarm set for all-vram (every request hits) / -ngl partial fit.
    std::vector<std::pair<int,int>> prewarm;
    if (mode == "all-vram") {
        int li = 0;
        for (int L : layers_seen) {
            if (resident_layers >= 0 && li >= resident_layers) break;
            for (int e = 0; e < n_experts; ++e) prewarm.push_back({L, e});
            ++li;
        }
    }

    std::ofstream lat; if (!lat_out.empty()) lat.open(lat_out);

    // all-cpu mode: no cache, straight compute_request over the full CPU set (the miss floor).
    if (mode == "all-cpu") {
        ExpertSet es; std::string err;
        if (!es.load(shards, quant, pairs, BufferMode::Repack, "CPU", &err)) {
            // fall back to plain if repack path unavailable
            ExpertSet es2; if (!es2.load(shards, quant, pairs, BufferMode::Plain, "CPU", &err)) { std::fprintf(stderr, "all-cpu load failed: %s\n", err.c_str()); return 2; }
            es = es2;
        }
        Compute cmp("CPU", 0);
        std::mt19937 rng(seed);
        for (int rep = 0; rep < reps; ++rep) {
            for (const Rec & r : recs) {
                int n_tokens = r.bs, k = (int) r.tok.size() / std::max(1, r.bs);
                std::vector<float> act((size_t) es.hidden() * n_tokens);
                std::uniform_real_distribution<float> u(-1,1); for (auto & x : act) x = u(rng);
                std::vector<float> out((size_t) es.hidden() * n_tokens);
                auto t0 = std::chrono::steady_clock::now();
                bool ok = ff::kggml::compute_request(es, cmp, r.layer, act.data(), n_tokens, es.hidden(),
                                                     r.tok.data(), r.eid.data(), r.w.data(), (int) r.tok.size(), out.data(), &err);
                double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                if (!ok) { std::fprintf(stderr, "compute fail L%d: %s\n", r.layer, err.c_str()); return 2; }
                if (lat.is_open() && rep == reps-1) lat << "{\"layer\":" << r.layer << ",\"mode\":\"all-cpu\",\"latency_us\":" << us << "}\n";
                (void) k;
            }
        }
        std::fprintf(stdout, "all-cpu done: %zu records x %d reps\n", recs.size(), reps);
        return 0;
    }

    // cache-static mode (crash-free real blended latency): prewarm the HOTTEST-B experts per
    // layer synchronously (like all-vram but partial), then DISABLE async promotion (queue
    // bound 0) so the mover never writes slabs during serving. Hits -> GPU (measured), misses
    // -> CPU (measured) at a FIXED residency B. Isolates the cache's steady-state blend from the
    // async-mover-during-compute ggml-CUDA MMQ fault (E-CACHE-CUDA finding, cache/all-vram cells).
    int resident_per_layer = std::atoi(opt(argc, argv, "--resident-per-layer", "32").c_str());
    if (mode == "cache-static") {
        std::map<int, std::map<int,int>> freq;   // layer -> expert -> count
        for (const Rec & r : recs) for (uint32_t e : r.eid) freq[r.layer][(int)e]++;
        for (auto & lf : freq) {
            std::vector<std::pair<int,int>> ev(lf.second.begin(), lf.second.end());  // (expert,count)
            std::sort(ev.begin(), ev.end(), [](auto&a, auto&b){ return a.second > b.second; });
            for (int i = 0; i < (int)ev.size() && i < resident_per_layer; ++i) prewarm.push_back({lf.first, ev[i].first});
        }
    }

    // cache / all-vram / cache-static mode.
    HotExpertCache cache; std::string err;
    int64_t use_budget = (mode == "all-vram" || mode == "cache-static") ? ((int64_t) 1 << 40) : budget;
    // todo-2-30: --ram-budget engages the config-2 partial RAM tier (select_hot_set anchors), which is
    // the regime the live predictive-prefetch stack constructs in. 0 (default) => config 1 (unchanged).
    int64_t ram_budget = std::atoll(opt(argc, argv, "--ram-budget", "0").c_str());
    if (!cache.init(shards, quant, pairs, device.c_str(), 0, use_budget, prewarm, &err, ram_budget, false)) {
        std::fprintf(stderr, "cache init failed: %s\n", err.c_str()); return 2;
    }
    if (mode == "cache-static") cache.set_queue_bound_for_test(0);   // no async promotion -> no slab writes while serving
    auto t_load1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "cache up in %.1f ms (mode=%s device=%s budget=%lld)\n",
                 std::chrono::duration<double,std::milli>(t_load1-t_load0).count(), mode.c_str(), device.c_str(), (long long) use_budget);

    // gap-fix-1 G1 — --drop-cache-after-init: the ONLY correct place to make the nvme-cold cell
    // genuinely cold. Init just re-read every shard (miss engine); dropping BEFORE the process ran
    // (the review-1 defect) is undone by init. We drop HERE, after init and before the timed rep
    // loop, and mincore-VERIFY the shards are non-resident (fail-closed abort otherwise). The
    // promotions timed below then read from genuinely cold storage (the "NVMe under memory
    // pressure" limb). No-op for the RAM arm (it touches no file) — it applies to the nvme cell.
    if (std::atoi(opt(argc, argv, "--drop-cache-after-init", "0").c_str()) != 0) {
        // gap-fix-3 R1 — TEST-ONLY: --cold-verify-survey-dir points the verifier at a DIFFERENT dir
        // than the loaded shards, so the verifier's OWN abort limbs run AFTER a successful init (the
        // pairs-based path can only be reached post-init; a bogus --shards fails at init, not here).
        // Default (empty) keeps the positive path — survey the loaded shard root — unchanged.
        std::string survey_dir = opt(argc, argv, "--cold-verify-survey-dir", "");
        bool cold_ok = survey_dir.empty()
                     ? drop_and_verify_cold(pairs, shards, quant)
                     : drop_and_verify_cold_dir(survey_dir);
        if (!cold_ok) {
            std::fprintf(stderr, "cold-verify failed after init — aborting (fail-closed)\n");
            return 3;
        }
    }

    // --verify N (gap-fix-1 Step3 correctness): every Nth measured request, compute the CPU
    // whole-set reference (compute_request over the full RAM ExpertSet) on the SAME activation and
    // compare — the mixed hit(GPU)/miss(CPU) sum vs the all-CPU truth (the E-CACHE-NUM envelope,
    // the 2-6 E-b4 prior: |abs| ~3.3e-4, cos ~0.99986). Reports max_abs + min cosine.
    int verify = std::atoi(opt(argc, argv, "--verify", "0").c_str());
    ExpertSet vref; Compute vcmp; bool have_ref = false;
    if (verify > 0) {
        std::string verr;
        if (vref.load(shards, quant, pairs, BufferMode::Repack, "CPU", &verr) ||
            vref.load(shards, quant, pairs, BufferMode::Plain, "CPU", &verr)) {
            vcmp = Compute("CPU", 0); have_ref = vcmp.ok();
        }
        if (!have_ref) std::fprintf(stderr, "verify: reference load failed (%s) — skipping\n", verr.c_str());
    }
    double v_maxabs = 0.0, v_mincos = 2.0; long v_n = 0, v_absent_top1 = 0;
    // todo-2-30 live-active rung: the output accumulator (prefetch on-vs-off comparison, see below).
    double out_digest_sum = 0.0, out_digest_absmax = 0.0; long out_digest_n = 0;
    // todo-2-30 pass-2 (iii): the RAW-byte dump sink for the byte-for-byte identity cmp.
    std::ofstream out_dump_f;
    if (!out_dump.empty()) out_dump_f.open(out_dump, std::ios::binary | std::ios::trunc);

    std::mt19937 rng(seed);
    int hidden = cache.hidden();
    for (int rep = 0; rep < reps; ++rep) {
        bool measured = (rep == reps - 1);   // last rep = steady (warm) measured pass
        long ridx = 0;
        for (const Rec & r : recs) {
            int n_tokens = r.bs;
            std::vector<float> act((size_t) hidden * n_tokens);
            std::uniform_real_distribution<float> u(-1,1); for (auto & x : act) x = u(rng);
            std::vector<float> out((size_t) hidden * n_tokens);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = cache.compute(r.layer, act.data(), n_tokens, hidden,
                                    r.tok.data(), r.eid.data(), r.w.data(), (int) r.tok.size(), out.data(), &err);
            double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if (!ok) { std::fprintf(stderr, "compute fail L%d: %s\n", r.layer, err.c_str()); return 2; }
            // todo-2-30 live-active rung: an order-sensitive output accumulator, so a prefetch-on vs
            // prefetch-off run can be compared at the OUTPUT level. Placement may differ (which tier
            // serves a token), but the routed SELECTIONS are trace-fixed => the compute is the same;
            // the accumulator is compared within the same-tier bit-exact / mixed-tier envelope class.
            if (measured) { for (size_t i = 0; i < out.size(); ++i) { out_digest_sum += (double) out[i]; out_digest_absmax = std::max(out_digest_absmax, (double) std::fabs(out[i])); out_digest_n++; } }
            // (iii): append the RAW output bytes (measured pass) for the byte-for-byte identity cmp.
            if (measured && out_dump_f.is_open()) out_dump_f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)(out.size() * sizeof(float)));
            if (lat.is_open() && measured)
                lat << "{\"layer\":" << r.layer << ",\"mode\":\"" << mode << "\",\"pass\":" << (measured?"\"steady\"":"\"cold\"") << ",\"latency_us\":" << us << "}\n";
            if (measured && have_ref && (ridx % verify) == 0) {
                std::vector<float> ref((size_t) hidden * n_tokens);
                if (ff::kggml::compute_request(vref, vcmp, r.layer, act.data(), n_tokens, hidden,
                                               r.tok.data(), r.eid.data(), r.w.data(), (int) r.tok.size(), ref.data(), &err)) {
                    for (int t = 0; t < n_tokens; ++t) {
                        const float* o = out.data() + (size_t) t*hidden; const float* rf = ref.data() + (size_t) t*hidden;
                        double dot=0, no=0, nr=0; float ma=0; int ao=0, ar=0;
                        for (int h=0; h<hidden; ++h) { double d=o[h]-rf[h]; ma=std::max(ma,(float)std::fabs(d)); dot+=(double)o[h]*rf[h]; no+=(double)o[h]*o[h]; nr+=(double)rf[h]*rf[h]; if(o[h]>o[ao])ao=h; if(rf[h]>rf[ar])ar=h; }
                        double cos = (no>0&&nr>0)? dot/(std::sqrt(no)*std::sqrt(nr)) : 1.0;
                        v_maxabs=std::max(v_maxabs,(double)ma); v_mincos=std::min(v_mincos,cos); if(ao!=ar)v_absent_top1++; v_n++;
                    }
                }
            }
            ridx++;
        }
        if (rep == 0) cache.drain_for_test();   // let promotions from the cold pass settle before steady
    }
    if (verify > 0 && v_n > 0)
        std::fprintf(stderr, "VERIFY n=%ld max_abs=%.3e min_cos=%.6f argmax_mismatch=%ld/%ld\n",
                     v_n, v_maxabs, v_mincos, v_absent_top1, v_n);
    // todo-2-30 live-active rung: emit the output digest so a prefetch-on vs prefetch-off run can be
    // compared at the OUTPUT level (fixed --seed => identical activations; the routed selections are
    // trace-fixed; prefetch changes only WHICH tier serves each token). Printed to stderr as a stable
    // line the rung script greps + diffs.
    std::fprintf(stderr, "OUT-DIGEST n=%ld sum=%.9g absmax=%.9g\n", out_digest_n, out_digest_sum, out_digest_absmax);
    cache.drain_for_test();
    std::string sj = cache.stats_json();
    if (!stats_out.empty()) { std::ofstream sf(stats_out); sf << sj << "\n"; }
    std::fprintf(stdout, "%s\n", sj.c_str());
    return 0;
}
