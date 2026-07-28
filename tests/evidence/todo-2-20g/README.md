# todo-2-20g evidence — the TRUE shape-aware universal reuse fallback

Commit c546293 (D-223) + gap-fix-1 (D-224; review-1 reconciled REJECT, six fixes — see the gap-fix-1 section
below). ZERO new fork edits (the 2-20g change touches only `cpp/ff/`; `ff_build_moe_ffn` already carried
every param). The contract 2-20f honestly retracted — "a new arch/shape is supported the moment upstream
is" — is now REAL: a shape the hand mirror lacks (fused / per-expert scale / SwiGLU clamp) AUTO-ENGAGES the
fork's own extracted builder, and a non-qwen arch (deepseek2) is admitted.

## gap-fix-1 (review-1 G1–G7, D-224)
- **G1** arch admissibility moved into `compute_request` BEFORE path selection — an inadmissible arch
  (llama4 weight-before-ffn, unknown string, absent) is FATAL on BOTH legs. The llama4 + unknown-arch
  negatives now run through the production entry point WITHOUT `FF_KGGML_FORCE_REUSE` (the pass-1 test
  masked the default-path hole by forcing). `test-ff-kggml-reuse` U-REUSE-DISPATCH-FATAL[llama4|unknown].
- **G2** `arch_to_llm_arch` is an EXPLICIT allowlist (the 8 splitter-admitted arches -> neutral; deepseek4
  special; anything else fatal naming the string + the allowlist). D-223 corrected in place; D-224 records.
- **G4** tensor-context budget 6/layer -> 9/layer: the composed scale+bias axis (spec-legal) loads;
  U-20G-COMPOSED is the 3-layer capacity regression + a composed compute through the reuse leg.
- **G5** fused/scale/clamp/bias uniformity is per-LAYER (ff-split v0v9 §3.2.2), not per-set: U-20G-MIXED
  loads a spec-valid mixed model (scale layer + plain layer + clamp layer), dispatches each layer by its own
  tuple (witness shows BOTH legs), and keeps intra-layer inconsistency fail-loud (negative).
- **G6** paired clamp keys: `swiglu_clamp_mode` without `swiglu_clamp` is FATAL (U-20G-PAIRED; was a silent
  unclamped load).
- **G3 (human-ruled)** the full DS2 A/B was RUN — see Engine rungs below (byte-exact, exclusive witnesses).
- **G7** status.yaml start_commit typo fixed (1724641); per-todo handoff.md added.

## gap-fix-2 (Pass-2 re-review R1–R7, D-225 (cache is the third dispatch entry))
Pass-2 REJECTED gap-fix-1: the arch/scale/clamp guards were built on `compute_request` (the direct
mirror+reuse legs) but the `HotExpertCache` C API is a THIRD, independent dispatch entry that bypasses
them (`ffkggml_cache_compute` → `HotExpertCache::compute` → `compute_over_slabs`). Baseline 93cbdc8.
ZERO new fork edits.
- **R1 (CRITICAL)** cache arch guard. `HotExpertCache::init` rejects an inadmissible-arch set BEFORE any
  slab is built (a prewarmed llama4 expert served rc=0 on a cache HIT while the direct path fatals);
  belt re-check at the compute entry. Regression THROUGH the cache C API: `test-ff-kcache arch` —
  `ffkggml_cache_new` returns nullptr + names llama4 (the reviewer's ctypes-A/B pattern), plus an
  unknown-arch reject and an admissible positive control.
- **R2 (HIGH)** cache vs scale/clamp. The slab hit graph carries gate/up/down weights only, so a
  scale/clamp set would compute silently wrong on a hit (clamp-0.5: cache-vs-direct 7.9e-4). `init`
  now fail-louds scale-sidecar + clamp-bearing sets (honest boundary — slab clamp/scale NOT implemented;
  the direct compute_request path keeps serving them). `test-ff-kcache arch` R2 negatives + positive control.
- **R3 (HIGH)** DS2 A/B re-run WITH provenance — see Engine rungs (`rung-ds2-second-arch-ab-v2.txt`).
- **R4 (MED)** clamp legality at load: `swiglu_clamp` must be finite & >1e-6 (v0v9 §3.2.2); 0/neg/tiny/NaN/Inf
  fatal. `test-ff-kggml-reuse-2-20g` U-20G-CLAMP-LEGAL (5 negatives + positive control).
- **R5 (MED)** allowlist drift lock: `test_ff_arch_allowlist_drift.py` parses the 8-arch set from all three
  sources (source_check.py, kggml.cpp, classify.cpp) and fails RED on drift; the cache inadmissible-arch
  fixture is restored (`test-ff-kcache arch`).
- **R6 (LOW)** U-20G-PAIRED gains the clamp-without-mode direction (both unpaired directions now tested).
- **R7 (LOW)** final gate at true end HEAD (rc + HEAD + fork-state inside); provenance header on the
  qwen35moe rung; stale `/tmp/ffh-*/ps.sock` debris cleaned before the gate (not weakened).

## Tuple coverage map (what routes where)
`mirror_covers(LayerTensors, Activation)` is shape-tuple-aware:
- gated_separate {silu,gelu,relu,swiglu_oai}(+bias) / ungated relu_sqr, NO clamp/scale/fused -> **MIRROR** (default).
- fused (gate_up) OR per-expert scale OR SwiGLU clamp -> mirror-UNCOVERED -> **REUSE auto-engages** (no force).
- arch unmappable (llama4 weight-before-ffn) / absent / layout-inconsistent / clamp-mode-vs-arch mismatch
  -> **FAIL LOUD** (`reuse_can_compute` false; `compute_request` returns the fatal error, never silent).
`arch_to_llm_arch`: deepseek4 -> LLM_ARCH_DEEPSEEK4 (raw_gate_upper clamp); llama4 -> FAIL LOUD; every other
ff-split-admitted arch -> LLM_ARCH_QWEN3MOE (neutral expert-FFN tuple; the routing that differs ran on the head).

## Loader widening (which axes admitted; spec authority)
`read_shard_specs`/`load` ADMIT, ADDITIVELY (a `ShardExtra` out-param so the byte-exact pinned path is untouched):
- `gated_fused` (`ffn_gate_up` [n_embd, 2*n_ff]) — ff-split v0v9 §3.2.2; SI-034 unit-only deferral lifted for reuse.
- per-expert `ffn_{gate,up,down}_scale` sidecars — ff-split v0v9 §3.2.2 (gated_separate/ungated; forbidden on fused).
- `frankenfence.swiglu_clamp[_mode]` — SI-028 axis; legal for gated_separate+silu, mode cross-validated vs arch.
No SPEC_ISSUE filed: these are the ff-split v0v9 spec's own vocabulary (previously reserved/deferred by earlier
todos, not spec conflicts). Fused/scale/clamp are rejected on a non-CPU device lane (reuse is CPU-only in v0).

## Unit evidence — `test-ff-kggml-reuse-2-20g` (ctest LABELS ff;ff-2-20g), all green
- U-20G-SCALE: reuse(scale) == scale-folded-into-weights reference (independent), functional max|diff| 2.7e-5.
- U-20G-CLAMP: reuse(clamp) == hand clamp reference, BIT-EXACT, both modes (activated_gate_upper + raw_gate_upper),
  with the-other-mode-differs negative (the mode is real, not ignored).
- U-20G-FUSED: reuse(gate_up) == `build_fused_moe_graph` (the hand mirror's fused path), BIT-EXACT.
- U-20G-COVERAGE: the tuple predicate (scale/clamp/fused uncovered + auto-engage; plain covered).
- U-20G-LOAD: the widened loader admits synthetic scale + fused splits and surfaces them on LayerTensors.
- **U-20G-AUTOENGAGE** (the headline): a synthetic scale-sidecar split routes through `compute_request` to reuse
  WITHOUT FF_KGGML_FORCE_REUSE; dispatch witness reuse_count=1 / mirror_count=0; output == an independent hand
  reference to 4.8e-7. This is the auto-engage existence proof of the retracted contract, now real (synthetic —
  no real uncovered-shape artifact exists; the cleanest honest construction per the plan).
- `test-ff-kggml-reuse` (2-20f oracle) updated to the new API, still green; full ff ctest 78/78.

## Engine rungs
- `rung-qwen35moe-regression.txt` — the qwen35moe gate21-ggml split (real 35B, layers 10+25 -> ggml_cpu worker
  over REOP), 3 prompts x 256 tok: reuse decode BYTE-EXACT vs the deployed mirror, witness EXCLUSIVE
  (mirror run mirror_count=1530/reuse=0; reuse run reuse_count=1530/mirror=0). Proves the generalization did
  NOT regress the primary path. Script: `scripts/ci_engine_rung_2_20f.sh`.
- SECOND architecture — DeepSeek2-Lite (deepseek2): **FULL A/B MEASURED — PASS** (gap-fix-1, G3 human-ruled;
  supersedes the pass-1 "config proven / decode deferred as redundant" framing, which review-1 correctly
  called an unapproved acceptance-criterion reduction). `rung-ds2-second-arch-ab.txt`:
  `scripts/ci_engine_rung_2_20g_ds2.sh` with the sha-matching split swarm `/path/to/scratch/splits/DS2/swarm_pl.yaml`
  (the head bakes `frankenfence.swarm_yaml_sha256`; pass-1's fresh swarm was REJECTED at plan-sync —
  `ffsw_sha_mismatch` — so pass-1 could never have decoded with that config). 3 prompts x 256 tok greedy x
  2 legs through production dispatch: **decode BYTE-EXACT mirror==reuse on all 3 prompts; dispatch witnesses
  EXCLUSIVE both directions** (mirror leg `{mirror_count:19890, reuse_count:0}`, reuse leg `{mirror_count:0,
  reuse_count:19890}` — 26 intercepted layers x 765 decode forward passes). Exercised for real: DS2 head
  routing (MLA + 64-expert top-6), REOP payloads, the full 8.9 GB 1664-shard set load, expert-ID remap.
  Legs ran sequentially (teardown between) — head ~11.6 GB + worker ~9.6 GB peak, no co-load.
  (`rung-ds2-second-arch.txt` is the pass-1 load-and-serve-only transcript, kept for history.)
  - **gap-fix-2 R3 — `rung-ds2-second-arch-ab-v2.txt` (AUTHORITATIVE):** the SAME 2×3×256 A/B re-run at the
    gap-fix-2 HEAD with PROVENANCE BOUND — the script emits its own sha256, full argv, git HEAD+clean/dirty
    state, ff-head/swarm/head-gguf/libffkggml shas, the head's baked `swarm_yaml_sha256` (plan-sync gate),
    and the per-prompt token-stream sha256 of BOTH legs, all inline. `rung-ds2-second-arch-ab.txt` (gap-fix-1)
    is annotated SUPERSEDED/provenance-deficient (its script sha was unrecorded, its claimed commit predated
    the script, and its raw tokens were trap-deleted) but kept as honest history.

## 3-axis worth-it evaluation
`_sahltt/research/2026-07-16-todo-2-20g-mirror-worth-it.md` — axis-1 perf (dev-CPU warm 0.995; device DEFERRED,
the one outstanding datum), axis-2 maintenance (~22-line rebaseable patch + zero-cost new shapes vs per-arch
hand-ports — reuse wins decisively), axis-3 parent-library independence (2.43 MB closure, only ff_build_moe_ffn
exported, ~2.5 s worker-TU compile, foreign-head feed measured through compute_request). Recommendation: retire
the mirror as the deployed path conditional on a device-backend datum; keep its ops as the P100 kernel oracle.

## Gate
`pn8-ci.txt` — `bash scripts/ci.sh` (the canonical un-narrowable PN-8 gate) at HEAD; rc recorded inside.
