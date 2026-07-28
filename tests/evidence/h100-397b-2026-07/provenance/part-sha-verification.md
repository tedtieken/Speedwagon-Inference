# Source verification — full re-hash result

**Box:** `/workspace/model/` · **Date:** 2026-07-25 · Raw logs: `verify_parts.log`, `union3.log`.

## Per-part re-hash — PASS (7/7 byte-exact)
Every downloaded part's sha256 equals the frozen manifest value AND the size matches exactly:

| Part | size_bytes | frozen sha256 | re-hash |
|---|---|---|---|
| 1 | 38,737,563,232 | `4ae82c04…aaa168` | **OK** |
| 2 | 39,320,725,216 | `09f77641…8fb708` | **OK** |
| 3 | 39,950,899,456 | `a931b33c…6e28eaa` | **OK** |
| 4 | 39,319,643,872 | `a1b677f4…e128c712` | **OK** |
| 5 | 39,958,223,232 | `6c5eabcc…a4a0adea1` | **OK** |
| 6 | 39,109,518,656 | `9f13bb23…358f9fc0` | **OK** |
| 7 | 4,194,108,128 | `bdaeeb2f…5e43baea` | **OK** |

Total bytes = **240,590,681,792** (exact match to frozen). **The authoritative per-part integrity gate PASSES: the download is byte-identical to the frozen source.** This is also independently corroborated by the fresh cut's `manifest.yaml`, which records these same 7 part shas.

## Union/source-sha — RESOLVED (two-algorithms trap; source is GOOD, triply confirmed)
> **Original in-run flag (kept verbatim, not deleted):** the `verify_parts.sh` script computed `UNION2 = 54c78e77b5042bc82056df796c1c4abfe132df1404e93113af10f1612e8b0968` (a raw `cat part1..part7 | sha256sum`), compared it to the frozen `579a6167…`, and printed **`UNION_MISMATCH` / `UNION2_MISMATCH`** (see `verify_parts.log`, `union3.log`). **That MISMATCH was a cross-algorithm comparison error, NOT a data defect.**

The frozen manifest and this campaign use **two different, both-legitimate whole-source digests**, and the R720 spillway provenance receipt (`tests/evidence/spillway-comparison-2026-07-22/397-topology-spillway-brief.md`, Phase-2 provisioning) explicitly records BOTH and states they are different constructions:

| Digest | Algorithm | Value | Cross-check |
|---|---|---|---|
| **raw-concat** | `sha256( part1 ‖ part2 ‖ … ‖ part7 )` (raw bytes, ordered) | **`54c78e77…8b0968`** | **matches** the spillway brief's authoritative raw-concat digest AND my two independent runs |
| **named source-set** | `sha256( "".join(f"{name}:{part_sha256}\n" for ordered parts) )` | **`579a6167…5c5852`** | **matches** the frozen manifest's `source.sha256` (reproduced in `provenance/` verification script) |

My in-run comparison put the raw-concat value against the named-source-set target — apples to oranges. Both digests are now reproduced exactly from the downloaded parts, so:

**Conclusion — source integrity PROVEN three independent ways:** (1) all 7 per-part sha256 match the frozen parts byte-for-byte; (2) raw-concat `54c78e77` matches the spillway authoritative raw-concat; (3) named source-set `579a6167` matches the frozen manifest. The download is byte-identical to the frozen source. No defect. (The fresh cut's v3 manifest additionally computes its own `source.aggregate_sha256 = 2f398f36…` — a THIRD, cut-schema-specific construction over the same bytes; expected, harmless.)
