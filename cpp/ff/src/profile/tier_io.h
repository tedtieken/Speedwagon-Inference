// SPDX-License-Identifier: MIT
// ff::tier::TierIo — the batched positioned reader behind the NVMe storage tier (todo-2-28, D-236 (colibri uring.h reader)).
//
// Our MIT glue over the vendored colibri io_uring engine (cpp/ff/third_party/colibri/uring.h,
// Apache-2.0). The interface is transport-agnostic: it reads byte planes from a shard file at
// caller-computed offsets into caller-owned buffers, batched into one submission, with a plain
// positioned-pread fallback when io_uring is unavailable (WSL2 5.15 dev/oracle box — the fallback
// IS the dev path). It knows NOTHING about ggml/gguf: the caller (kcache Phase A / the RAM-tier
// payload reader) computes the offsets/sizes from the shard's gguf metadata and hands them here;
// only the read syscall changes. The byte-exact oracle lives at this layer (R-URING-BYTES):
// tier_io bytes == fopen/fread bytes on every engine.
//
// 2-30 do-not-preclude (packet §9.6a; gap-fix-1 G5, wording corrected gap-fix-2 R6): the API is a
// request-struct + submit/complete shape, NOT a hidden per-call demand serialization. read_batch =
// submit-all + wait-all today. DELIVERED NOW: `tag` is carried into ERROR MESSAGES only; CQE
// user_data carries the request INDEX (the internal completion key of the synchronous batch —
// tags are NOT surfaced in completions today). THE RECORDED 2-30 EXTENSION SEAM (not built): an
// async submit()/poll() pair over the SAME ReadRequest struct whose completions surface `tag` to
// the caller and where priority/cancellation will live. The uring submission ring is guarded by a
// PER-INSTANCE mutex (ring_mu_) — one TierIo's callers serialize on submission only (the
// kernel-side I/O overlaps via IOSQE_ASYNC); independent TierIo instances never contend. The pread
// fallback takes no lock at all (positioned reads are inherently parallel). 2-28 builds ONLY the
// demand path; it does not build, and must not design out, speculative streaming.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

namespace ff {
namespace tier {

enum class IoEngine { Uring, Pread };
const char * io_engine_name(IoEngine e);

// One positioned read: `len` bytes at `offset` in the shard file into `dst` (caller-owned, >= len).
// `tag` is an opaque pass-through carried into ERROR MESSAGES today (surfacing it in completions is
// the recorded 2-30 async-API seam, R6) — never repurposed for correctness.
struct ReadRequest {
    int64_t  offset = 0;
    size_t   len    = 0;
    void *   dst    = nullptr;
    uint64_t tag    = 0;
};

struct Config {
    bool o_direct    = false;   // --kcache-o-direct / FF_KCACHE_O_DIRECT: unbuffered reads (R-ODIRECT-ALIGN)
    bool force_pread = false;   // test seam: force the pread fallback even where io_uring probes OK
    // todo-2-28 gap-fix-1 (G10) / gap-fix-2 (R5, honest scope): the probe BRACKETS the syscall
    // region — on the pread fallback it fires immediately BEFORE and immediately AFTER each
    // positioned read; on the uring path after submission (I/O genuinely in flight) and through
    // the reap. A regression holding a lock across the read — including one taken just around the
    // pread — is caught on the entry or exit edge. RESIDUAL (stated, R5): on the single-threaded
    // pread engine a lock scoped strictly WITHIN the syscall window (taken after the entry probe,
    // released before the exit probe) is not observable from these hooks. Null in production.
    std::function<void()> read_probe;
};

// The reader. Probes io_uring ONCE at construction; on unavailable (setup EPERM/ENOSYS, WSL2 5.15)
// engine()==Pread and every read still returns byte-identical bytes — only compute/I-O overlap is
// lost. A read NEVER fails because io_uring is missing (D-236 (colibri uring.h reader): pread-fallback, never fail-loud).
//
// gap-fix-1 (G4) ring-state hardening: a prep failure rolls the SQ tail back (nothing half-queued);
// a failed/short CQE drains every outstanding completion before returning (no stale CQE can pair
// with a later batch's freed buffer); kernel-side -EINTR/-EAGAIN completions are resubmitted; the
// batch size is capped at the ring capacity (fail-loud, never silent truncation); and any
// unrecoverable ring error POISONS the ring — the instance permanently falls back to the pread
// engine (witnessed via engine_name()) and the in-flight batch is retried on pread, so a dirty
// ring is never reused. NOTE (G4, honest bound): io_uring is unexecutable on the WSL2 dev box
// (setup EPERM) — these paths are read-level-reviewed, not machine-executed here.
class TierIo {
public:
    explicit TierIo(const Config & cfg = Config{});
    ~TierIo();
    TierIo(const TierIo &) = delete;
    TierIo & operator=(const TierIo &) = delete;

    IoEngine     engine() const { return engine_.load(std::memory_order_relaxed); }
    const char * engine_name() const { return io_engine_name(engine()); }
    bool         o_direct_requested() const { return cfg_.o_direct; }
    // Effective O_DIRECT of the LAST read_batch (the fs may reject O_DIRECT for a file -> buffered
    // fallback with a witnessed warning; correctness is identical either way). Atomic (G6): read
    // from stats paths while the mover writes it.
    bool         o_direct_effective() const { return o_direct_effective_.load(std::memory_order_relaxed); }

    // Open `path` once, submit all `n` requests batched (positioned reads — no file-pointer lock, so
    // concurrent promotions never serialize on a shared descriptor), block until every request
    // completes, and copy each into its dst. Returns false + *err on any open/short/failed read
    // (fail-fast: a promotion never serves partial bytes). Byte-identical to fopen/fread of the same
    // offsets on every engine (R-URING-BYTES).
    bool read_batch(const std::string & path, ReadRequest * reqs, int n, std::string * err);

private:
    Config   cfg_;
    std::atomic<IoEngine> engine_{IoEngine::Pread};
    std::atomic<bool> o_direct_effective_{false};
    void *   ring_ = nullptr;   // ColiUring* while engine()==Uring (opaque here; header stays uring-free)
    std::mutex ring_mu_;        // PER-INSTANCE (G5): guards the shared SQ/CQ ring of THIS reader only

    // Read all requests through a raw fd. `odirect` => stage through block-aligned bounce buffers.
    // `blk` is the alignment (fs block size, power of two). Returns false + *err on failure; sets
    // *einval_odirect true if the fs rejected an O_DIRECT read (the caller retries buffered).
    bool read_all_pread(int fd, ReadRequest * reqs, int n, bool odirect, long blk,
                        bool * einval_odirect, std::string * err);
    bool read_all_uring(int fd, ReadRequest * reqs, int n, bool odirect, long blk,
                        bool * einval_odirect, std::string * err);
    // Run one batch through an owned fd (closes it), honoring O_DIRECT + the einval->buffered retry.
    bool run_batch_fd(int fd, ReadRequest * reqs, int n, const std::string & path,
                      bool want_odirect, std::string * err);
    // G4: unrecoverable ring error — close + free the ring and fall to the pread engine permanently
    // (witnessed; never silent, never a reused dirty ring). Called under ring_mu_.
    void poison_ring_locked(const char * why);
};

} // namespace tier
} // namespace ff
