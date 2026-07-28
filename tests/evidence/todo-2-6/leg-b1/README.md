# todo-2-6 leg (b) increment b-1 — productization (V-b1.1..V-b1.4)

## What landed (all additive; zero fork edits)
- **kggml (D-b1, one code path):** `Compute(const char* device, int)` +
  `ExpertSet::load(..., const char* device, ...)` through ggml's OWN device registry
  (`ggml_backend_dev_by_name` → `dev_init`/`dev_buffer_type`) — the legacy 5-arg
  load/int ctor now DELEGATE with device=nullptr (call-for-call identical CPU path).
  Device lanes: op-support probe at load (D-b2, structural fail naming the op), plain
  buffers only (D-b4 declared), VRAM-OOM = structural (D-b3), `device()` accessor.
- **Facade (D-b5, additive ABI):** `ffkggml_load_dev`, `ffkggml_ctx_new_dev`,
  `ffkggml_device`; every pre-existing symbol byte-compatible (all 11 legacy entry points still exported
  + 3 new — GATE-B N-2);
  lesson-34 day-one guards (null/dev-name-length) on the new entry points.
- **Python:** `GgmlCudaBackend(GgmlCpuBackend)` — kind `ggml_cuda`, device
  `CUDA{device_id}` from the lane's D-121 passthrough; ggml_cpu module parametrized by
  class-attr KIND (base ERROR messages unchanged; the CPU-lane load_cfg stderr witness
  line gained a `device=CPU` field — GATE-B N-1, no consumer greps it); `_dev`-ABI-tier fail-fast if the .so
  predates the tier; repack forced 0 + declared on device lanes (D-b4); load_cfg +
  resident-device stderr witnesses (lesson-5).
- **Vocabulary roll-call (lesson-38, all six §7 consumers dispositioned):**
  `_KNOWN_BACKENDS`/`_GPU_BACKENDS` extended (`ggml_cuda` takes device_id);
  `BACKENDS` registry extended (import-safe, D-122 pattern); worker startup —
  no code change (registry-driven; device_id→resource_hints tested); Builder 9.8 —
  no code change (echo-driven; round-trip tested); describe — echoes the new kind;
  swarm yamls land at b-2. Fail-closed regression: unknown kind stays E_BACKEND_UNKNOWN.

## Evidence
- `the-reference-workstation-ggml-cuda-pytest.txt` — the CUDA-required cells ON the 3090 via the banked
  cu130 venv + the CUDA-enabled facade (`FF_KGGML_LIB`): **13/13 passed** —
  load/describe (kind, footprint==nbytes_resident 32,636,928 for 16 experts),
  **E-b4 RECORD** (abs max 3.3e-4, cosine 0.99986/0.99988 vs GgmlCpuBackend — envelope
  vocabulary, no byte-exact language), **5× determinism byte-exact PASS**, fail-fast
  cells (compute-before-load, double-load, wrong dtype), unknown-device (CUDA7)
  structural error naming the registry.
- `dev-b1-tier.txt` — dev box: 31 passed / 9 DECLARED skips (CUDA cells named);
  ctest `test-ff-kggml-topology` + `test-ff-ffkggml-capi` (with the new U-DEV/U-DEV-ABI
  cells) **Passed**; **V-b1.3 G-BYTE**: `test-ff-kggml byteident` **PASS** post-
  parametrization (the CPU path moved zero bytes; U-DEV-1 additionally proves
  nullptr/"CPU" == legacy BIT-EXACT and U-DEV-ABI proves load_dev(NULL)==load
  bit-identical at the ABI). The ci.sh stage-5c repack-off sentinel is the standing
  tripwire on the same surface.

## PN-6 mutation self-audit (V-b1.1, recorded in status/lab-notes + here)
Guard: the D-b1 unknown-device fail-fast (`resolve_device`).
DEFEAT: made unknown names silently resolve to the CPU path (the exact forbidden
silent-fallback). Named cells failed with the expected signatures:
`FAIL: U-DEV-2 unknown device -> load false (fail-fast, no fallback)` +
`FAIL: U-DEV-2 error names the device + the registry` (topology) and
`FAIL: U-DEV-ABI load_dev(unknown device) -> NULL` +
`FAIL: U-DEV-ABI errbuf names the device + the registry` (facade).
RESTORE: both ctests Passed again (100%). The guard is live, the tests are load-bearing.
