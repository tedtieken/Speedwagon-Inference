// SPDX-License-Identifier: MIT
// ff::tier::TierIo — see tier_io.h. The io_uring engine is the vendored colibri header
// (cpp/ff/third_party/colibri/uring.h, Apache-2.0); the pread fallback and all glue are ours (MIT).
//
// gap-fix-1 (G4) NOTE, honest bound: the uring arm is UNEXECUTABLE on the WSL2 5.15 dev box
// (io_uring_setup EPERM), so the error-path hardening below (tail rollback, CQE drain, EINTR
// resubmit, batch cap, ring poison->pread) is read-level-reviewed here and exercised only where a
// uring-capable kernel runs the suite. The pread fallback — the engine this box actually runs — is
// fully test-covered (R-URING-BYTES / R-ODIRECT-ALIGN).

#include "tier_io.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

// The uring engine compiles ONLY where the kernel headers expose io_uring; the pread fallback is
// ALWAYS built (packet §4: "a kernel without the syscalls compiles and links"). __has_include guards
// a box whose libc headers lack <linux/io_uring.h>.
#if defined(__linux__) && defined(__has_include)
#  if __has_include(<linux/io_uring.h>)
#    define FF_TIER_HAVE_URING 1
#  endif
#endif

#ifdef FF_TIER_HAVE_URING
#  include "uring.h"   // cpp/ff/third_party/colibri/uring.h (on ff_kggml's PRIVATE include path)
#endif

namespace ff {
namespace tier {

const char * io_engine_name(IoEngine e) {
    switch (e) { case IoEngine::Uring: return "uring"; case IoEngine::Pread: return "pread"; }
    return "?";
}

static constexpr long kAlign = 4096;   // O_DIRECT staging alignment (>= typical 512 logical block)
static inline size_t round_up(size_t v, long a) { return (v + (size_t) a - 1) & ~((size_t) a - 1); }

TierIo::TierIo(const Config & cfg) : cfg_(cfg) {
    o_direct_effective_.store(cfg_.o_direct, std::memory_order_relaxed);
#ifdef FF_TIER_HAVE_URING
    if (!cfg_.force_pread) {
        ColiUring * r = (ColiUring *) std::calloc(1, sizeof(ColiUring));
        if (r) {
            if (coli_uring_init(r, 256) == 0) {
                // Give the ring a real bounded io-wq worker pool so IOSQE_ASYNC reads overlap
                // (best-effort; a failure here does not disable the ring).
                coli_uring_set_workers(r, 4);
                ring_ = r;
                engine_.store(IoEngine::Uring, std::memory_order_relaxed);
            } else {
                std::free(r);   // io_uring unavailable (WSL2 5.15 EPERM) — the pread dev path
            }
        }
    }
#endif
}

TierIo::~TierIo() {
#ifdef FF_TIER_HAVE_URING
    if (ring_) { coli_uring_close((ColiUring *) ring_); std::free(ring_); ring_ = nullptr; }
#endif
}

void TierIo::poison_ring_locked(const char * why) {
#ifdef FF_TIER_HAVE_URING
    // G4: the ring's kernel-side state can no longer be trusted (enter failed / foreign CQE) —
    // NEVER reuse a dirty ring. Close + free it and fall to the pread engine permanently.
    // Witnessed (stderr + engine_name() flips to "pread"); correctness preserved (pread returns
    // identical bytes; only overlap is lost).
    std::fprintf(stderr, "ff-tier-io: WARN io_uring ring poisoned (%s) — this reader falls back to "
                         "the pread engine (witnessed; bytes identical, overlap lost)\n", why);
    if (ring_) { coli_uring_close((ColiUring *) ring_); std::free(ring_); ring_ = nullptr; }
    engine_.store(IoEngine::Pread, std::memory_order_relaxed);
#else
    (void) why;
#endif
}

bool TierIo::read_all_pread(int fd, ReadRequest * reqs, int n, bool odirect, long blk,
                            bool * einval_odirect, std::string * err) {
    *einval_odirect = false;
    for (int i = 0; i < n; ++i) {
        ReadRequest & rq = reqs[i];
        if (rq.len == 0) continue;
        // G10/R5: the probe BRACKETS each positioned read — fired immediately BEFORE and (below)
        // immediately AFTER the syscall region. HONEST SCOPE: on the single-threaded pread engine
        // the probe cannot observe the instant the thread is inside the syscall itself; a lock
        // scoped strictly WITHIN the syscall window is invisible to it (a regression holding the
        // lock across the read — including one acquired just around the pread — is caught on the
        // exit edge; one released before the exit probe is the documented residual).
        if (cfg_.read_probe) cfg_.read_probe();   // entry edge
        if (!odirect) {
            size_t got = 0;
            while (got < rq.len) {
                ssize_t r = pread(fd, (char *) rq.dst + got, rq.len - got, rq.offset + (int64_t) got);
                if (r < 0) { if (errno == EINTR) continue;
                             *err = std::string("tier_io pread: ") + std::strerror(errno)
                                  + " (req tag " + std::to_string(rq.tag) + ")"; return false; }
                if (r == 0) { *err = "tier_io pread: short read (EOF) before requested length (req tag "
                                   + std::to_string(rq.tag) + ")"; return false; }
                got += (size_t) r;
            }
        } else {
            // O_DIRECT: buffer + offset + length must be block-aligned. Stage the aligned superset
            // span [align_down(offset), align_up(offset+len)) through a posix_memalign'd bounce, then
            // copy the exact sub-span out. ONE aligned pread (no partial-read loop — a partial would
            // desync alignment); a short read only at true EOF, which our in-range ranges never hit.
            int64_t aoff = rq.offset & ~((int64_t) blk - 1);
            size_t head = (size_t) (rq.offset - aoff);
            size_t need = head + rq.len;
            size_t alen = round_up(need, blk);
            void * bounce = nullptr;
            if (posix_memalign(&bounce, (size_t) blk, alen) != 0 || !bounce) {
                *err = "tier_io: posix_memalign failed for O_DIRECT staging"; return false;
            }
            ssize_t r = pread(fd, bounce, alen, aoff);
            if (r < 0) {
                int e = errno; std::free(bounce);
                if (e == EINVAL) { *einval_odirect = true; return false; }   // fs rejected O_DIRECT — caller retries buffered
                *err = std::string("tier_io pread(O_DIRECT): ") + std::strerror(e)
                     + " (req tag " + std::to_string(rq.tag) + ")"; return false;
            }
            if ((size_t) r < need) { std::free(bounce);
                *err = "tier_io pread(O_DIRECT): short read (req tag " + std::to_string(rq.tag) + ")";
                return false; }
            std::memcpy(rq.dst, (char *) bounce + head, rq.len);
            std::free(bounce);
        }
        if (cfg_.read_probe) cfg_.read_probe();   // exit edge (R5: brackets the syscall region)
    }
    return true;
}

bool TierIo::read_all_uring(int fd, ReadRequest * reqs, int n, bool odirect, long blk,
                            bool * einval_odirect, std::string * err) {
    *einval_odirect = false;
#ifdef FF_TIER_HAVE_URING
    std::lock_guard<std::mutex> lk(ring_mu_);   // PER-INSTANCE (G5); guards THIS reader's SQ/CQ only
    ColiUring * r = (ColiUring *) ring_;
    if (!r || engine() != IoEngine::Uring) { *err = "tier_io uring: ring unavailable"; return false; }

    // G4: explicit batch cap — never queue more than the ring holds (a silent partial submit would
    // strand requests; fail loud so the caller splits the batch; 2-30's async API inherits the cap).
    unsigned n_active = 0;
    for (int i = 0; i < n; ++i) if (reqs[i].len > 0) ++n_active;
    if (n_active > *r->sq_entries) {
        *err = "tier_io uring: batch of " + std::to_string(n_active) + " active requests exceeds the "
               "ring capacity " + std::to_string(*r->sq_entries) + " — split the batch (G4 cap)";
        return false;
    }

    std::vector<void *> bounce(n, nullptr);
    std::vector<size_t> head(n, 0), need(n, 0);
    auto free_bounces = [&] { for (int i = 0; i < n; ++i) if (bounce[i]) { std::free(bounce[i]); bounce[i] = nullptr; } };

    // Prep one request's SQE (also used by the EINTR/EAGAIN resubmit). false = prep failure.
    auto prep_one = [&](int i) -> bool {
        void * buf; size_t rlen; int64_t roff;
        if (odirect) {
            int64_t aoff = reqs[i].offset & ~((int64_t) blk - 1);
            head[i] = (size_t) (reqs[i].offset - aoff);
            need[i] = head[i] + reqs[i].len;
            size_t alen = round_up(need[i], blk);
            if (!bounce[i] && (posix_memalign(&bounce[i], (size_t) blk, alen) != 0 || !bounce[i])) {
                bounce[i] = nullptr; return false;
            }
            buf = bounce[i]; rlen = alen; roff = aoff;
        } else {
            buf = reqs[i].dst; rlen = reqs[i].len; roff = reqs[i].offset; need[i] = reqs[i].len;
        }
        return coli_uring_prep_read(r, fd, buf, rlen, roff, (uint64_t) i) == 0;
    };

    // ---- submit. G4: on a prep failure ROLL THE SQ TAIL BACK to its pre-batch value — nothing has
    // been submitted (no enter, no SQPOLL), so the kernel never observed the half-prepped SQEs and
    // the rollback un-queues them (no stale SQE can later fire into a freed buffer).
    unsigned tail_before = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
    unsigned submitted = 0;
    for (int i = 0; i < n; ++i) {
        if (reqs[i].len == 0) continue;
        if (!prep_one(i)) {
            coli_uring_store_release(r->sq_tail, tail_before);   // G4 rollback
            free_bounces();
            *err = "tier_io uring: prep_read failed (req tag " + std::to_string(reqs[i].tag) + ")";
            return false;
        }
        ++submitted;
    }
    if (submitted == 0) return true;
    if (coli_uring_enter(r, 0) < 0) {   // submit-all (syscall-level EINTR retried inside)
        // The kernel may have consumed an unknown prefix — the ring is dirty (G4): poison it.
        int e = errno;
        poison_ring_locked("io_uring_enter(submit) failed");
        free_bounces();
        *err = std::string("tier_io uring: enter(submit): ") + std::strerror(e) + " — ring poisoned";
        return false;
    }
    if (cfg_.read_probe) cfg_.read_probe();   // G10: in-read probe (submitted, not yet reaped)

    // ---- reap. G4: EVERY submitted SQE is accounted for before returning — success, resubmitted
    // (-EINTR/-EAGAIN), or drained-after-error — so no CQE can leak into a later batch whose
    // buffers are freed. A failed CQE keeps DRAINING instead of stranding the loop.
    unsigned outstanding = submitted;
    bool failed = false;
    while (outstanding > 0) {
        struct io_uring_cqe cqe;
        if (!coli_uring_peek(r, &cqe)) {
            if (coli_uring_enter(r, 1) < 0) {   // block for >= 1 completion
                int e = errno;
                poison_ring_locked("io_uring_enter(wait) failed mid-reap");
                free_bounces();
                *err = std::string("tier_io uring: enter(wait): ") + std::strerror(e) + " — ring poisoned";
                return false;
            }
            continue;
        }
        int idx = (int) cqe.user_data;
        --outstanding;
        if (idx < 0 || idx >= n) {   // foreign/stale CQE — must not happen on a clean ring
            poison_ring_locked("foreign CQE user_data");
            free_bounces();
            *err = "tier_io uring: foreign completion reaped — ring poisoned";
            return false;
        }
        if (cqe.res == -EINTR || cqe.res == -EAGAIN) {
            // G4: kernel-side transient — resubmit THIS request (fresh SQE, same buffer).
            unsigned t0 = __atomic_load_n(r->sq_tail, __ATOMIC_RELAXED);
            if (!prep_one(idx)) {
                // Prep failed: NOTHING was submitted (no enter) — the tail rollback un-queues the
                // fresh SQE cleanly; keep DRAINING the other outstanding completions (ring stays
                // clean, gap-fix-2 R4).
                coli_uring_store_release(r->sq_tail, t0);
                failed = true;
                if (err->empty()) *err = "tier_io uring: resubmit prep after EINTR/EAGAIN failed (req tag "
                                       + std::to_string(reqs[idx].tag) + ")";
                continue;
            }
            if (coli_uring_enter(r, 0) < 0) {
                // gap-fix-2 (R4): enter FAILED after a successful prep — the kernel may have
                // consumed the SQE (unknown), so a tail rollback is NOT safe and a later CQE could
                // target this batch's freed buffers. POISON the ring (same as the initial-submit
                // path); run_batch_fd retries the whole batch on pread.
                int e = errno;
                poison_ring_locked("io_uring_enter(resubmit) failed");
                free_bounces();
                *err = std::string("tier_io uring: enter(resubmit): ") + std::strerror(e)
                     + " (req tag " + std::to_string(reqs[idx].tag) + ")";
                return false;
            }
            ++outstanding;
            continue;
        }
        if (cqe.res < 0) {
            int e = -cqe.res;
            if (e == EINVAL && odirect) { *einval_odirect = true; }
            else if (err->empty()) *err = std::string("tier_io uring: read: ") + std::strerror(e)
                                        + " (req tag " + std::to_string(reqs[idx].tag) + ")";
            failed = true;   // keep draining — do NOT break with completions outstanding
            continue;
        }
        if ((size_t) cqe.res < need[idx]) {
            if (err->empty()) *err = "tier_io uring: short read (req tag " + std::to_string(reqs[idx].tag) + ")";
            failed = true;
            continue;
        }
    }
    if (!failed) for (int i = 0; i < n; ++i) if (bounce[i]) std::memcpy(reqs[i].dst, (char *) bounce[i] + head[i], reqs[i].len);
    free_bounces();
    return !failed;
#else
    (void) fd; (void) reqs; (void) n; (void) odirect; (void) blk;
    *err = "tier_io: uring engine not compiled"; return false;
#endif
}

// Run one batch of requests through a raw fd, honoring O_DIRECT + the einval->buffered fallback.
bool TierIo::run_batch_fd(int fd, ReadRequest * reqs, int n, const std::string & path,
                          bool want_odirect, std::string * err) {
    o_direct_effective_.store(want_odirect, std::memory_order_relaxed);
    bool einval = false;
    err->clear();
    // gap-fix-2 (R4): capture the engine BEFORE dispatch. The pread fallback below keys on the
    // STATE FLAG (chose uring, engine is now Pread) — never on error text — so it also covers a
    // CONCURRENT caller that chose uring and then observed the ring poisoned/unavailable after
    // another caller killed it (read_all_uring's entry check returns false in that race).
    const IoEngine eng0 = engine();
    bool ok = (eng0 == IoEngine::Uring)
                  ? read_all_uring(fd, reqs, n, want_odirect, kAlign, &einval, err)
                  : read_all_pread(fd, reqs, n, want_odirect, kAlign, &einval, err);
    if (!ok && !einval && eng0 == IoEngine::Uring && engine() == IoEngine::Pread) {
        // G4/R4: the ring died (poisoned by this batch or a concurrent one) — retry the whole
        // batch on the pread engine. A promotion never fails because the ring died (identical bytes).
        err->clear();
        ok = read_all_pread(fd, reqs, n, want_odirect, kAlign, &einval, err);
    }
    if (!ok && einval && want_odirect) {
        // The fs rejected an O_DIRECT read — reopen buffered and retry (witnessed off). Correctness
        // is identical; only the page-cache-bypass is lost. The uring reap loop drained every
        // outstanding completion before returning (G4), so the ring is clean for this retry.
        close(fd);
        o_direct_effective_.store(false, std::memory_order_relaxed);
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { *err = std::string("tier_io: reopen(buffered) ") + path + ": " + std::strerror(errno); return false; }
        bool e2 = false;
        err->clear();
        ok = (engine() == IoEngine::Uring)
                 ? read_all_uring(fd, reqs, n, false, kAlign, &e2, err)
                 : read_all_pread(fd, reqs, n, false, kAlign, &e2, err);
    }
    close(fd);
    return ok;
}

bool TierIo::read_batch(const std::string & path, ReadRequest * reqs, int n, std::string * err) {
    if (n < 0) { *err = "tier_io: negative request count"; return false; }
    bool want_odirect = cfg_.o_direct;
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (want_odirect) flags |= O_DIRECT;
#else
    want_odirect = false;   // platform without O_DIRECT — buffered, witnessed off
#endif
    int fd = open(path.c_str(), flags);
    if (fd < 0 && want_odirect && (errno == EINVAL)) {
        want_odirect = false;   // fs rejected O_DIRECT at open — buffered fallback, witnessed
        fd = open(path.c_str(), O_RDONLY);
    }
    if (fd < 0) { *err = std::string("tier_io: open ") + path + ": " + std::strerror(errno); return false; }

    // BATCHED submission (packet §4): on the io_uring engine all `n` component reads are queued as
    // SQEs and driven by ONE io_uring_enter() — colibri's single-submission, IOSQE_ASYNC overlap —
    // reading DIRECTLY into the caller's staging buffers (no bounce/scatter copy). On the pread
    // fallback (this WSL2 box) each is a positioned pread into the same staging buffer. We
    // deliberately do NOT byte-coalesce into one span+scatter: for a page-cache-warm promotion the
    // extra 2 MB scatter copy costs more than the syscall it saves; the real off-lock win (the whole
    // read leaves gpu_mu_) and the uring batched overlap stand without it.
    return run_batch_fd(fd, reqs, n, path, want_odirect, err);
}

} // namespace tier
} // namespace ff
