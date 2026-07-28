# Speedwagon 397B topology campaign — harvest README (T5 / T5-B + synthesis, 2026-07-22)

Harvested by the evidence-harvest lane on `sahltt-dev` (repo HEAD `df3742d9` at harvest
time). This is the **Speedwagon-side** receipt set for the v0.1 comparative claim pass
(`_sahltt/release-staging/claim-pass-brief.md`). The matching **stock-side** (`-ot`+RPC and
plain single-box) receipts live under `tests/evidence/spillway-comparison-2026-07-22/`.

> **Note on quoted hashes.** SHA-256 digests quoted inside the captured receipts (and in any manifest table of this README) are pre-transform private-repo originals and are non-normative; see the release-root `REDACTION-NOTE.md`, and treat `SHIPPED-HASHES.sha256` as the sole normative hash source for the shipped bytes.

## Source and what this harvest adds

Source: the si42 worktree evidence root
`/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/` at
worktree HEAD `8bd59d7226c1d9c6528d3f9e07b2518de564fca0` (copied, never moved/modified —
the worktree is a read-only source).

Mainline **already tracked** the `T2/`, `T3/`, and `T4/` cell subtrees of this campaign
(they predate this harvest and are unchanged). This harvest therefore **adds only the
genuinely-not-on-mainline material**:

- `tests/evidence/topology-campaign-2026-07-20/CAMPAIGN_SYNTHESIS.txt` — the T1–T5-B R720
  synthesis (means ± SD, correctness/dispatch witnesses, cost decomposition, comparability
  caveats).
- `tests/evidence/topology-campaign-2026-07-20/MANIFEST.txt` — campaign-wide source
  inventory.
- `tests/evidence/topology-campaign-2026-07-20/T5/` — T5-A striped cell (load-bearing
  subset: `summary.json`, `CAMPAIGN_SUMMARY.txt`, `COMMANDS.txt`, `MANIFEST.txt`,
  `results.tsv`, `coverage.tsv`, per-rep `command.txt` / `run.out` / `validation.json` /
  `sha256.txt` / `gpu.csv`, worker/head `*.stats.json`, shard-verification and network
  receipts, harness `*.py` / `*.sh`, build/source provenance).
- `tests/evidence/topology-campaign-2026-07-20/T5B/` — T5-B contiguous cell, same shape.
- `tests/evidence/397b-combined-results-2026-07-21/` — the combined results packet
  (`RESULTS_PACKET.md`, `results.tsv`, `MANIFEST.txt`, `recomputation-receipt.json`,
  `verify_packet.py`), harvested to its **native** relative path so the packet's internal
  citations resolve.
  [correction 2026-07-23] `verify_packet.py` is a PRIVATE-REPO recomputation harness and is
  EXCLUDED from the public release tree (its inputs — per-run session trees, the profiling
  heatmap — live only in the private repository). Public verification of the shipped artifacts is
  `sha256sum -c SHIPPED-HASHES.sha256` from the tree root; see `REDACTION-NOTE.md`.

### Bulk excluded (per the distill convention — sha256 recorded, retained originals authoritative)

The giant per-cell placement/roster dumps were **not** committed (they are single files up
to ~1.9 MB of routing-table JSON/YAML whose load-bearing content is already summarized in
the committed `summary.json` / `MANIFEST.txt` / `results.tsv`). They remain in the si42
worktree; their sha256 are recorded here so the retained originals stay verifiable:

| Retained original (si42 worktree, absolute path) | sha256 |
|---|---|
| `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/T3/swarm-a-second-box-t3.yaml` | `357160e5740fa51c07e9e27e73ee6f76379f4e1e38c52ff0b854ca9f25c25357` |
| `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/T5/roster.json` | `019b5d2fe36bc3124fca3571dbb5f8c6cbcb613672d3ad8d12dd264cdfb47790` |
| `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/T5/swarm.yaml` | `155364849815b3b48de90207aec5ac019c1db077dcb1433d33c7693e569158cd` |
| `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/T5B/roster.json` | `2e8f44f8391fcc6d5f619b768e6fe2c9fda114079efe799fab79ba0265227e27` |
| `/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/T5B/swarm.yaml` | `575bb3b1d18e8de4d55716cd67a85847f8571ca015fc442021c0a375d8778820` |

[correction 2026-07-23] The four **T5/T5B** entries above (`T5/swarm.yaml`, `T5/roster.json`,
`T5B/swarm.yaml`, `T5B/roster.json`) are **now committed** at their native paths
(`tests/evidence/topology-campaign-2026-07-20/T5/` and `.../T5B/`): the per-cell `MANIFEST.txt`
files advertise them with quoted sha256, so excluding them left manifest references that could
never resolve. Each copy was verified byte-identical against the sha256 recorded in the table
above before commit, and the corresponding declared-not-shipped allowlist entries were removed
from the release assembler's reference-resolution guard — they now resolve as shipped files.
The `T3` row (`swarm-a-second-box-t3.yaml`, first line of the table) is already committed on mainline at
its native path and resolves after the hostname rename; the retained worktree original stays the
verification anchor.

[correction 2026-07-23 — claim-pass gap-fix-9, blocker-8 pass-9] The per-cell `MANIFEST.txt`
"Primary files" / "Primary evidence" sections advertise several receipts by BARE filename (no
directory separator), a reference shape the gap-fix-8 reference-resolution guard skipped. Pass-9
found five such rows advertising receipts that never ship; extending the guard to bare-filename
listing rows surfaced a sixth (T4 `run_head_cells.sh`). Dispositions:

- **`swarm-a-second-box-t5.yaml` (T5) and `swarm-a-second-box-t5b.yaml` (T5B) — HARVESTED, now resolve.** The
  worktree source was checked first (per the harvest precedent): both files DO exist in the si42
  worktree (they are byte-identical NAMED COPIES of the already-committed `swarm.yaml`, so the
  pass-9 review's "never existed in source" reading was incorrect). Each was copied to its native
  committed path and sha256-verified byte-identical against the worktree source AND the swarm hash
  quoted in the owning `MANIFEST.txt` (T5 `1553648498…`; T5B `575bb3b1…`). The rename pass rewrites
  `swarm-a-second-box-t5{,b}.yaml` → `swarm-a-second-box-t5{,b}.yaml` in both the manifest text and the
  on-disk name, so they resolve as shipped files.
- **`run_cells.sh` (T5), `run_head_cells.sh` (T4) — annotated, not shipped.** LAN-orchestration
  drivers embedding raw private worker endpoints; pruned by the D-228 LAN-driver exclusion rule.
  The owning listing rows now carry a dated `[correction 2026-07-23]` not-shipped annotation, and
  the assembler's reference-resolution guard allowlists them with that reason.
- **`restamp.log` (T5, T5B) — annotated, not shipped.** Log-class receipts; `*.log` is gitignored
  transient run noise (.gitignore:62) and was never force-added for T5/T5B, so the committed-HEAD
  export never carries them. (T3/T4 `restamp.log` are pre-existing force-added `.log` files that DO
  ship and resolve — the guard resolves them before consulting the allowlist, so they are untouched.)

The already-tracked `T2/T3/T4` subtrees additionally retain their own raw event/log traces
in-tree (a pre-existing mainline decision, left untouched).

## Speedwagon T5-A pp/tg numbers (recovered — the claim brief flagged these as missing)

The claim brief noted the Speedwagon **T5-A** row was missing from the orchestrator's
table. It is present in the harvested receipts and is stated here explicitly (mean ± sample
SD, tok/s, warmup excluded, `n=5`):

- **T5-A striped: pp512 = `17.1588 ± 1.3994`, tg32 = `3.1753 ± 0.0579` (n=5).**

Source: `tests/evidence/topology-campaign-2026-07-20/T5/summary.json` and
`tests/evidence/397b-combined-results-2026-07-21/results.tsv` (row `R720-T5-A`);
per-repetition pp `15.535942, 18.296434, 16.305985, 16.759426, 18.896187` and tg
`3.113946, 3.137451, 3.157273, 3.256410, 3.211419`. T5-A is presented as its own cell (not
a claim number) — it stripes the tail to exercise both CPU hosts, unlike T5-B's near-local
decode route.

## Cross-check against the claim-pass brief (Speedwagon-side numbers)

Every Speedwagon number the claim brief cites was verified present in the harvested
receipts. **No discrepancies found.** (Stock-side counterparts are cross-checked in the
`spillway-comparison-2026-07-22` README.)

| Claim-brief figure | Cell | Receipt value found | Source receipt | OK |
|---|---|---|---|:--:|
| T2 `13.79 pp / 3.01 tg` | Speedwagon seam local CPU | pp `13.789133`, tg `3.007026` | `tests/evidence/topology-campaign-2026-07-20/T2/results.tsv` | ✅ |
| T3 `15.53 pp / 4.91 tg` | Speedwagon T3 current native | pp `15.534026`, tg `4.909836` | `tests/evidence/topology-campaign-2026-07-20/T3/results.tsv` | ✅ |
| T4 `10.96 pp / 2.13 tg` | Speedwagon remote all-RAM | pp `10.957118`, tg `2.131055` | `tests/evidence/topology-campaign-2026-07-20/T4/results.tsv` | ✅ |
| T5b `18.19 pp / 4.78 tg` | Speedwagon T5-B contiguous | pp `18.190660`, tg `4.782228` | `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json` | ✅ |
| (T5-A `17.16 pp / 3.18 tg`) | Speedwagon T5-A striped (context, not claimed) | pp `17.158795`, tg `3.175300` | `tests/evidence/topology-campaign-2026-07-20/T5/summary.json` | ✅ |

The Speedwagon T5-B figures (`18.190660 / 4.782228`) are additionally corroborated as the
embedded comparator inside the stock `receipts/T5b-s/final-summary.json`, so both
substrates' receipts agree on the T5b comparison pair.

## Comparability posture (carried from the synthesis — do not over-read)

Per `tests/evidence/topology-campaign-2026-07-20/CAMPAIGN_SYNTHESIS.txt` and
`tests/evidence/397b-combined-results-2026-07-21/RESULTS_PACKET.md`: these cells are
PRELIMINARY/WIP low-bound topology records, not a single-variable benchmark. Code revision,
CPU generation, network leg, roster, and harness differ across cells; T3/T5-A/T5-B use an
in-sample fitted hot roster; T5-B's remote tail is nearly idle during decode (0.24% of tg
assignments). Report individual cells with sensitivity, not a ranked leaderboard.

## Storage discipline ([[cross-release-split-storage-and-provenance]])

The full raw campaign tree (including the excluded placement dumps and the T2/T3/T4 raw
traces) is retained in the si42 worktree at
`/path/to/speedwagon/.claude/worktrees/si42/tests/evidence/topology-campaign-2026-07-20/`
(worktree HEAD `8bd59d7226c1d9c6528d3f9e07b2518de564fca0`), and the underlying runs remain
on the R720/worker-box rigs. The committed subset here is the load-bearing set; the retained
originals are the authority for anything not carried in-tree, with the excluded-dump
sha256 above as the verification anchor.
