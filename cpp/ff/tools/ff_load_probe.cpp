// SPDX-License-Identifier: MIT
// ff-load-probe — todo-2-3b loader-isolated cold/warm A/B measurement tool.
//
// The LOAD path ONLY: no REOP, no network, no compute — one ExpertSet::load per process
// (process restart per cell is the driver's job; each invocation IS one rep of one cell).
// Zero fork edits (cpp/ff/, ggml public headers + ff_kggml only; the ff-dev-probe precedent).
//
// The measurement metric is ExpertSet::load wall-clock. Residency mode is set via the SAME
// process-global policy the deployed facade drives (ff::kggml::set_global_residency_policy),
// so the witness the tool emits is the deployed 2-3a witness byte-for-byte.
//
// Cold state is VERIFIED per-shard via mincore (NOT assumed from a process restart): a `load`
// cell that DECLARES cold but mincore shows warm FAILS the assertion and exits nonzero BEFORE
// timing (lesson-57 fail-closed) — a warm cell that shows cold likewise fails. No root here
// (drop_caches needs root); the cold lever is per-shard posix_fadvise(DONTNEED), mincore-checked.
//
// Subcommands (all take <root> <quant_tag> <pairs>; pairs = "L:a-b[,L:a-b...]"):
//   coldcheck                       — mincore-only: report resident pages/fraction over the shard set.
//   evict                           — posix_fadvise(DONTNEED) every shard, then mincore-report the result.
//   prime                           — read every shard fully (warm the page cache), then mincore-report.
//   load <mode> <drop> <expect>     — verify `expect` (cold|warm|any) via mincore (PER-SHARD,
//                                     fail-closed), set the residency policy (mode ∈ legacy|prefault|
//                                     mlock-best-effort|mlock-required; drop ∈ 0|1), then time
//                                     ExpertSet::load(Repack) and emit ONE JSON line: precheck +
//                                     load_us + the residency witness + getrusage major/minor faults +
//                                     /proc/vmstat pswpin/out deltas.
//   selftest <scratch>              — hermetic PN-6 fixture: write a tiny synthetic shard set, then RUN
//                                     the positive legs (all-cold expect-cold, all-warm expect-warm)
//                                     PLUS the forced-FAIL negative (one warm shard among many, expect
//                                     cold -> MUST be rejected by the per-shard rule; the OLD aggregate
//                                     rule accepted it). Exit 0 iff all behave, 77 (ctest SKIP) if the
//                                     filesystem cannot be brought cold.

#include "ff/kggml.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using ff::kggml::BufferMode;
using ff::kggml::ExpertSet;
using ff::kggml::Residency;

// ---- pairs parsing ("L:a-b[,L:a-b...]") — the ff-dev-probe convention -----------------------
static bool parse_pairs(const char * s, std::vector<std::pair<int,int>> * out) {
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

static std::string shard_path(const std::string & root, const std::string & tag, int layer, int expert) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf), "%s/model-layer-%d-expert-%d.%s.gguf_ff",
                  root.c_str(), layer, expert, tag.c_str());
    return std::string(buf);
}

// ---- mincore residency over the whole shard set --------------------------------------------
// Per-shard residency (F1: the cold/warm assertion is per-shard fail-closed, not aggregate).
struct ShardRes { int layer = 0; int expert = 0; long resident = 0; long total = 0; bool present = false; };
struct ColdState {
    long resident_pages = 0; long total_pages = 0; int n_files = 0; int n_missing = 0;
    std::vector<ShardRes> shards;   // per-shard detail, in `pairs` order
};

// mincore one file: count page-cache-resident pages. mmap+mincore does NOT fault data pages in,
// so this NEVER warms the cache (verified empirically: evict->0% stays 0% after a check).
static bool mincore_file(const std::string & path, long * resident, long * total) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { return false; }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); return false; }
    size_t len = (size_t) st.st_size;
    void * m = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return false; }
    long pg = ::sysconf(_SC_PAGESIZE);
    long npages = (long)((len + pg - 1) / pg);
    std::vector<unsigned char> vec(npages);
    long res = 0;
    if (::mincore(m, len, vec.data()) == 0) {
        for (long i = 0; i < npages; ++i) { if (vec[i] & 1) ++res; }
    } else {
        ::munmap(m, len); ::close(fd); return false;
    }
    ::munmap(m, len); ::close(fd);
    *resident = res; *total = npages;
    return true;
}

static ColdState survey(const std::string & root, const std::string & tag,
                        const std::vector<std::pair<int,int>> & pairs) {
    ColdState cs;
    for (const auto & p : pairs) {
        long r = 0, t = 0;
        ShardRes sr; sr.layer = p.first; sr.expert = p.second;
        if (mincore_file(shard_path(root, tag, p.first, p.second), &r, &t)) {
            sr.resident = r; sr.total = t; sr.present = true;
            cs.resident_pages += r; cs.total_pages += t; ++cs.n_files;
        } else {
            sr.present = false;
            ++cs.n_missing;
        }
        cs.shards.push_back(sr);
    }
    return cs;
}

static double frac(const ColdState & cs) {
    return cs.total_pages > 0 ? (double) cs.resident_pages / (double) cs.total_pages : 0.0;
}

// ---- F1 — PER-SHARD fail-closed cold/warm verdict (replaces the aggregate frac<=1% gate) -----
// cold : EVERY present shard must have resident_pages <= COLD_EPS_PAGES. ONE warm shard fails the
//        whole cell — an aggregate frac can hide a fully-warm 499-page shard in a 255 488-page set
//        (0.195% aggregate); the per-shard rule cannot (Codex's one-warm-shard defeat).
// warm : EVERY present shard must have resident_frac >= WARM_MIN.
// COLD_EPS_PAGES tolerates at most ONE transient page per shard (a page pinned by concurrent
// readahead/metadata at the sampling instant); a genuinely warm shard is hundreds of pages (a
// ~2 MB shard is ~499 pages), so eps=1 catches every real warm shard yet never false-FAILs a cold
// tree on a single rounding page. A false-FAIL (refusing to time) is the fail-closed direction.
static const long   COLD_EPS_PAGES = 1;
static const double WARM_MIN       = 0.98;

struct AssertResult {
    bool ok = true;
    int  n_cold_violations = 0;   // shards too warm for `expect==cold`
    int  n_warm_violations = 0;   // shards too cold for `expect==warm`
    ShardRes worst;               // worst offending shard (max resident for cold / min frac for warm)
    double worst_metric = -1.0;
};

static AssertResult assert_residency(const ColdState & cs, const std::string & expect) {
    AssertResult ar;
    for (const auto & s : cs.shards) {
        if (!s.present) continue;   // missing files handled via n_missing below
        if (expect == "cold") {
            if (s.resident > COLD_EPS_PAGES) {
                ++ar.n_cold_violations;
                if ((double) s.resident > ar.worst_metric) { ar.worst_metric = (double) s.resident; ar.worst = s; }
            }
        } else if (expect == "warm") {
            const double f = s.total > 0 ? (double) s.resident / (double) s.total : 1.0;
            if (f < WARM_MIN) {
                ++ar.n_warm_violations;
                if (ar.worst_metric < 0.0 || f < ar.worst_metric) { ar.worst_metric = f; ar.worst = s; }
            }
        }
        // expect=="any": no residency requirement (only n_missing gates below).
    }
    ar.ok = (cs.n_missing == 0) && (ar.n_cold_violations == 0) && (ar.n_warm_violations == 0);
    return ar;
}

// ---- evict / prime -------------------------------------------------------------------------
static void evict_all(const std::string & root, const std::string & tag,
                      const std::vector<std::pair<int,int>> & pairs) {
    for (const auto & p : pairs) {
        int fd = ::open(shard_path(root, tag, p.first, p.second).c_str(), O_RDONLY);
        if (fd < 0) { continue; }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

static void prime_all(const std::string & root, const std::string & tag,
                      const std::vector<std::pair<int,int>> & pairs) {
    std::vector<char> buf(1 << 16);
    for (const auto & p : pairs) {
        int fd = ::open(shard_path(root, tag, p.first, p.second).c_str(), O_RDONLY);
        if (fd < 0) { continue; }
        while (::read(fd, buf.data(), buf.size()) > 0) { /* pull into page cache */ }
        ::close(fd);
    }
}

// ---- /proc/vmstat pswpin/pswpout (system-wide swap counters) --------------------------------
static void read_swap(long long * pswpin, long long * pswpout) {
    *pswpin = -1; *pswpout = -1;
    FILE * f = std::fopen("/proc/vmstat", "r");
    if (!f) { return; }
    char key[64]; long long val;
    while (std::fscanf(f, "%63s %lld", key, &val) == 2) {
        if (std::strcmp(key, "pswpin")  == 0) { *pswpin  = val; }
        if (std::strcmp(key, "pswpout") == 0) { *pswpout = val; }
    }
    std::fclose(f);
}

// ---- /proc/self/smaps_rollup Rss/Pss (post-load resident-set attestation, plan §4b) ---------
static void read_smaps_rollup(long * rss_kb, long * pss_kb) {
    *rss_kb = -1; *pss_kb = -1;
    FILE * f = std::fopen("/proc/self/smaps_rollup", "r");
    if (!f) { return; }
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long v;
        if (std::sscanf(line, "Rss: %ld kB", &v) == 1)      { *rss_kb = v; }
        else if (std::sscanf(line, "Pss: %ld kB", &v) == 1) { *pss_kb = v; }
    }
    std::fclose(f);
}

static int cmd_survey_like(const char * label, const std::string & root, const std::string & tag,
                           const std::vector<std::pair<int,int>> & pairs) {
    ColdState cs = survey(root, tag, pairs);
    std::printf("{\"op\":\"%s\",\"n_files\":%d,\"n_missing\":%d,"
                "\"resident_pages\":%ld,\"total_pages\":%ld,\"resident_frac\":%.6f}\n",
                label, cs.n_files, cs.n_missing, cs.resident_pages, cs.total_pages, frac(cs));
    return cs.n_missing == 0 ? 0 : 1;
}

// ---- the timed load cell -------------------------------------------------------------------
static int cmd_load(const std::string & root, const std::string & tag,
                    const std::vector<std::pair<int,int>> & pairs,
                    const char * mode_s, const char * drop_s, const char * expect_s) {
    Residency mode;
    if (!ff::kggml::parse_residency(mode_s, &mode)) {
        std::fprintf(stderr, "ff-load-probe: bad residency mode '%s'\n", mode_s); return 2;
    }
    const bool drop = (std::strcmp(drop_s, "1") == 0);
    if (!drop && std::strcmp(drop_s, "0") != 0) {
        std::fprintf(stderr, "ff-load-probe: drop must be 0 or 1, got '%s'\n", drop_s); return 2;
    }
    const std::string expect = expect_s;   // cold | warm | any

    // --- cold-verification ASSERTION (fail-closed BEFORE any timing) — PER-SHARD (F1) ---
    ColdState pre = survey(root, tag, pairs);
    const double pf = frac(pre);            // aggregate: REPORTED DIAGNOSTIC ONLY — never the gate.
    const AssertResult ar = assert_residency(pre, expect);
    if (!ar.ok) {
        std::fprintf(stderr,
            "ff-load-probe: ASSERTION FAILED (per-shard) — expect=%s: %d warm-shard / %d cold-shard "
            "violation(s), n_missing=%d. Worst shard L%d.E%d resident=%ld/%ld. Aggregate "
            "resident_frac=%.6f (diagnostic only, NOT the gate). Cell FAILS (no silent proceed).\n",
            expect.c_str(), ar.n_cold_violations, ar.n_warm_violations, pre.n_missing,
            ar.worst.layer, ar.worst.expert, ar.worst.resident, ar.worst.total, pf);
        std::printf("{\"cell_mode\":\"%s\",\"drop\":%d,\"expect\":\"%s\",\"assertion\":\"FAIL\","
                    "\"assert_scope\":\"per-shard\",\"cold_violations\":%d,\"warm_violations\":%d,"
                    "\"worst_shard\":{\"layer\":%d,\"expert\":%d,\"resident\":%ld,\"total\":%ld},"
                    "\"resident_frac_aggregate\":%.6f,\"n_missing\":%d}\n",
                    mode_s, drop ? 1 : 0, expect.c_str(),
                    ar.n_cold_violations, ar.n_warm_violations,
                    ar.worst.layer, ar.worst.expert, ar.worst.resident, ar.worst.total,
                    pf, pre.n_missing);
        return 3;
    }

    // --- set the deployed process-global residency policy ---
    ff::kggml::set_global_residency_policy(mode, drop);

    // --- fault + swap counters before ---
    struct rusage ru0; ::getrusage(RUSAGE_SELF, &ru0);
    long long swin0, swout0; read_swap(&swin0, &swout0);

    // --- THE TIMED LOAD (deployed CPU default = Repack) ---
    ExpertSet es;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool loaded = es.load(root, tag, pairs, BufferMode::Repack, &err);
    const auto t1 = std::chrono::steady_clock::now();
    const double load_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    struct rusage ru1; ::getrusage(RUSAGE_SELF, &ru1);
    long long swin1, swout1; read_swap(&swin1, &swout1);
    long rss_kb, pss_kb; read_smaps_rollup(&rss_kb, &pss_kb);   // plan §4b smaps_rollup attestation

    if (!loaded) {
        std::fprintf(stderr, "ff-load-probe: load FAILED: %s\n", err.c_str());
        std::printf("{\"cell_mode\":\"%s\",\"drop\":%d,\"expect\":\"%s\",\"assertion\":\"PASS\","
                    "\"load_ok\":false,\"load_us\":%.1f,\"error\":\"load-failed\"}\n",
                    mode_s, drop ? 1 : 0, expect.c_str(), load_us);
        return 4;   // mlock-required-fail lands here honestly (fail-before-publish)
    }

    // --- residency witness (the deployed 2-3a witness, byte-for-byte) ---
    std::string witness = ff::kggml::residency_report_json(es.residency_report());

    std::printf(
        "{\"cell_mode\":\"%s\",\"drop\":%d,\"expect\":\"%s\",\"assertion\":\"PASS\","
        "\"assert_scope\":\"per-shard\","
        "\"load_ok\":true,\"load_us\":%.1f,"
        "\"precheck\":{\"resident_pages\":%ld,\"total_pages\":%ld,\"resident_frac\":%.6f,\"n_files\":%d},"
        "\"faults\":{\"majflt_delta\":%ld,\"minflt_delta\":%ld},"
        "\"swap\":{\"pswpin_delta\":%lld,\"pswpout_delta\":%lld},"
        "\"smaps_rollup\":{\"rss_kb\":%ld,\"pss_kb\":%ld},"
        "\"nbytes_resident\":%zu,\"nbytes_resident_alloc\":%zu,\"n_shards\":%zu,"
        "\"residency\":%s}\n",
        mode_s, drop ? 1 : 0, expect.c_str(), load_us,
        pre.resident_pages, pre.total_pages, pf, pre.n_files,
        ru1.ru_majflt - ru0.ru_majflt, ru1.ru_minflt - ru0.ru_minflt,
        (swin0 < 0 ? -1 : swin1 - swin0), (swout0 < 0 ? -1 : swout1 - swout0),
        rss_kb, pss_kb,
        es.nbytes_resident(), es.nbytes_resident_alloc(), pairs.size(),
        witness.c_str());
    return 0;
}

// ---- hermetic PN-6 self-test of the per-shard cold/warm assertion (F1) ----------------------
// Writes a tiny synthetic shard set under <scratch>, then RUNS: (A) all-cold expect-cold MUST pass,
// (B) all-warm expect-warm MUST pass, (C) one-warm-among-many expect-cold MUST FAIL (the Codex
// defeat: the OLD aggregate rule accepted it; the per-shard rule must reject it). Exit 0 iff all
// three behave; 77 (ctest SKIP) if the fs cannot be evicted to cold (fadvise no-op) so the gate is
// not brittle off ext4.
static int cmd_selftest(const std::string & scratch) {
    const std::string tag = "self";
    // 128 shards so one warm shard is ~0.78% of the set — BELOW the OLD aggregate 1% gate. This
    // reproduces the TRUE defeat inside the hermetic fixture: the old rule PASSES the one-warm case,
    // the per-shard rule REJECTS it (legC_old_aggregate_rule_would_pass == true in the emitted line).
    const int NSH = 128;
    std::vector<std::pair<int,int>> pairs;
    for (int e = 0; e < NSH; ++e) { pairs.emplace_back(0, e); }

    if (::mkdir(scratch.c_str(), 0755) != 0 && errno != EEXIST) {
        std::fprintf(stderr, "selftest: cannot mkdir %s\n", scratch.c_str()); return 1;
    }
    // Write NSH files of ~32 KiB each; fsync + close so pages are CLEAN (fadvise-evictable).
    const size_t FSZ = 32 * 1024;
    std::vector<char> wbuf(FSZ, 'x');
    for (const auto & p : pairs) {
        const std::string path = shard_path(scratch, tag, p.first, p.second);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { std::fprintf(stderr, "selftest: cannot create %s\n", path.c_str()); return 1; }
        if (::write(fd, wbuf.data(), wbuf.size()) != (ssize_t) wbuf.size()) { ::close(fd); return 1; }
        ::fsync(fd); ::close(fd);
    }

    // (A) all-cold -> expect cold MUST pass.
    evict_all(scratch, tag, pairs);
    ColdState csA = survey(scratch, tag, pairs);
    AssertResult arA = assert_residency(csA, "cold");
    if (!arA.ok) {
        std::fprintf(stderr, "selftest: SKIP — cannot evict to cold on this fs "
                     "(aggregate frac=%.6f); fadvise(DONTNEED) unsupported here.\n", frac(csA));
        return 77;
    }

    // (B) all-warm -> expect warm MUST pass.
    prime_all(scratch, tag, pairs);
    ColdState csB = survey(scratch, tag, pairs);
    AssertResult arB = assert_residency(csB, "warm");

    // (C) one-warm defeat: evict all, warm EXACTLY ONE shard, expect cold MUST FAIL.
    evict_all(scratch, tag, pairs);
    std::vector<std::pair<int,int>> one(1, pairs[0]);
    prime_all(scratch, tag, one);
    ColdState csC = survey(scratch, tag, pairs);
    AssertResult arC = assert_residency(csC, "cold");
    const double aggC = frac(csC);
    const bool old_aggregate_pass = (aggC <= 0.01);   // the OLD rule (defeat leg) would have accepted

    const bool passA = arA.ok;      // cold accepted
    const bool passB = arB.ok;      // warm accepted
    const bool passC = !arC.ok;     // one-warm cold REJECTED by the per-shard rule

    std::printf("{\"op\":\"selftest\",\"legA_all_cold_ok\":%s,\"legB_all_warm_ok\":%s,"
                "\"legC_one_warm_cold_rejected\":%s,\"legC_cold_violations\":%d,"
                "\"legC_aggregate_frac\":%.6f,\"legC_old_aggregate_rule_would_pass\":%s,"
                "\"verdict\":\"%s\"}\n",
                passA ? "true" : "false", passB ? "true" : "false", passC ? "true" : "false",
                arC.n_cold_violations, aggC, old_aggregate_pass ? "true" : "false",
                (passA && passB && passC) ? "PASS" : "FAIL");

    if (!(passA && passB && passC)) {
        std::fprintf(stderr, "selftest: FAIL — legA(all-cold)=%d legB(all-warm)=%d "
                     "legC(one-warm rejected)=%d\n", passA, passB, passC);
        return 1;
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && std::string(argv[1]) == "selftest") { return cmd_selftest(argv[2]); }
    if (argc < 5) {
        std::fprintf(stderr,
            "usage: ff-load-probe coldcheck <root> <tag> <pairs>\n"
            "       ff-load-probe evict     <root> <tag> <pairs>\n"
            "       ff-load-probe prime     <root> <tag> <pairs>\n"
            "       ff-load-probe load      <root> <tag> <pairs> <mode> <drop 0|1> <expect cold|warm|any>\n"
            "       ff-load-probe selftest  <scratch>\n"
            "  pairs = \"L:a-b[,L:a-b...]\"  mode ∈ legacy|prefault|mlock-best-effort|mlock-required\n");
        return 2;
    }
    const std::string sub = argv[1], root = argv[2], tag = argv[3];
    std::vector<std::pair<int,int>> pairs;
    if (!parse_pairs(argv[4], &pairs)) { std::fprintf(stderr, "bad pairs spec\n"); return 2; }

    if (sub == "coldcheck") { return cmd_survey_like("coldcheck", root, tag, pairs); }
    if (sub == "evict") { evict_all(root, tag, pairs); return cmd_survey_like("evict", root, tag, pairs); }
    if (sub == "prime") { prime_all(root, tag, pairs); return cmd_survey_like("prime", root, tag, pairs); }
    if (sub == "load") {
        if (argc < 8) { std::fprintf(stderr, "load: need <mode> <drop> <expect>\n"); return 2; }
        return cmd_load(root, tag, pairs, argv[5], argv[6], argv[7]);
    }
    std::fprintf(stderr, "ff-load-probe: unknown subcommand '%s'\n", sub.c_str());
    return 2;
}
