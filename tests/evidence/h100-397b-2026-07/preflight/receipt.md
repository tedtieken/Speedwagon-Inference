# H100 397B campaign — preflight receipt

**Captured:** 2026-07-25 (UTC) · **Executor lane** · **Spec:** `_sahltt/todos/todo-2-47/h100-397b-campaign-spec.md` §1.2 · **Local repo HEAD:** `bfb53b07`

## 1. Identity
- Box: vast.ai container, `ssh -p 3102 root@the-h100-box.example`
- Hostname: `a28ee80450b4`
- Kernel: `Linux 6.8.0-1046-nvidia #49~22.04.1-Ubuntu SMP PREEMPT_DYNAMIC x86_64`
- User: `root` (uid 0) — **unprivileged Docker container** per vast guide: no kernel modules, no perf/eBPF, no sysctl/cgroup changes, no block-device mount. "root" ≠ full host root.
- `$/hr`: **to be confirmed by human** (open item #4). Single H100 ≈ $2–4/hr spot … $8–12/hr on-demand (spec §4).

## 2. CPU / RAM
- **CPU: Intel Xeon Platinum 8480+ (Sapphire Rapids)**, 1 socket, 26 cores, 52 threads (2/core).
- **NUMA: 1 node** (node0 CPU 0-51). `numactl` absent (unprivileged); single node ⇒ no cross-node penalty to pin around.
- ISA: full **AVX-512** incl. `avx512_bf16`, `avx512_fp16`, `avx512_vnni`, `avx512_vbmi2`, `vaes`, `gfni`. **AMX NOT exposed** (`amx_tile/amx_bf16/amx_int8` absent from flags — masked by hypervisor). `avx_vnni` present.
- **RAM: 442 GiB total**, 428 free at rest. **≥256 GB branch ⇒ ALL columns exist** (H2 + H3 full-resident + capacity-capped cells).
- Hugepages: none configured (Hugepagesize 2048 kB, Total 0). Cannot mount hugepages (unprivileged) — best-effort only.

## 3. GPU
- **1× NVIDIA H100 80GB HBM3** (81559 MiB), Bus 00000000:07:00.0, ECC **On**, P0, 700W cap, 25C idle, 0 MiB used at rest.
- Driver **580.126.20**, CUDA runtime **13.0**.
- Single GPU ⇒ H4 distributed = **topology not possible (single box)**; H3 = 1×80 GB as designed.

## 4. CUDA toolchain
- `nvcc` release **13.0**, V13.0.88 (cuda_13.0.r13.0).
- `/usr/local/cuda` → cuda-13.0.
- `gcc (Ubuntu 13.3.0)` 13.3.0 — C++17 OK.
- Build target: **sm_90 (Hopper)**, `CMAKE_CUDA_ARCHITECTURES=90`.

## 5. Disk
- **Single writable overlay `/` = 576 GiB, 43 MiB used at start.** `$WORKSPACE=/workspace` is on this same overlay (`workspace_is_volume=false` ⇒ **nothing survives recycle/destroy** — receipts must be pulled off-box; weights are re-downloadable).
- `/dev/shm` tmpfs 110 GiB. vda1 5.5 TiB is host bind-mounts (nvidia libs), NOT general writable storage.
- **Capacity plan:** source 224.1 GiB + our cut ~218 GiB ≈ 454 GiB on the 576 GiB overlay ⇒ ~120 GiB margin (tight but sufficient; both must coexist — stock cells open the 7-part GGUF, our cells use the cut).
- fio not installed; NVMe model not exposed (container). H6 effective read-rate will be measured empirically at run time if H6 is executed.

## 6. Network
- HF download measured **~1.15 GB/s aggregate** (Xet parallel backend) — far above the ~50 MB/s stall threshold. No throttle contingency needed. 224 GiB set landed in ~4 min.

## 7. Swap posture
- **Swap: 0 (none configured).** `swapon --show` empty. Clean by default — no swap-off needed; T4-s cgroup-cap precedent not required (no swap device to spill to). Per-cell clean-swap gate becomes `swap_start==swap_end==0`.

## 8. RAM residency probe
- To be captured per-cell (pgmajfault/pswpin/out, worker VmSwap) per T4-s discipline. With swap=0, swap pressure cannot occur; OOM would be the failure mode instead — RSS headroom (442 GiB vs ~234 GiB experts + ~7 head + KV) is comfortable for full-resident cells.

## 9. Toolchain installed for the campaign
- `hf` CLI + `huggingface_hub` (Xet) — installed into `/venv/main`.
- `uv` present at `/usr/local/bin/uv`.
- `git`, `cmake`, `ninja`, `rsync` present. `aria2c`, `fio`, `numactl` absent (not needed — Xet download saturated the pipe).

## Preflight → matrix decision (scope contract)
**On THIS box (442 GiB RAM, 1×H100 80 GB, 576 GiB single overlay, swap=0):**
- **H2** (all-experts-in-RAM, degenerate full-residency): **EXISTS** — columns (a) Speedwagon same-box IPC, (c) plain stock `--n-cpu-moe`. Column (b) distributed `-ot`+RPC = **topology not possible (single box)**; optional same-box `localhost` RPC characterization.
- **H3** (expert-ID tier vs whole-layer tier): **EXISTS** — (a) Speedwagon expert-ID VRAM tier, (b) stock `-ot` whole-layer to CUDA0, (c) plain stock no-tier. The granularity-dividend showcase.
- **H6** (RAM-capped NVMe spill): **OPTIONAL** — runs only if disk margin + GPU-hour budget permit after the core matrix; NVMe read-rate measured in situ. Capacity-tier caveat mandatory.
- **H4** (true distributed): **NOT POSSIBLE** — single box. Flagged for human (open item #2).

ISA note (recorded confounder): stock built **native** (AVX-512, no AMX exposed); our fork built **native CUDA** (same AVX-512 CPU ISA for the worker's RAM-serve path) — ISA is matched on the CPU side this campaign, removing the R720-era ISA asymmetry. Recorded per §2 physics-peak law.
