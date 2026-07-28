# Redaction note (public release tree)

This tree is assembled from a pinned commit of the private development repository and passed through publish-time transforms (`assemble_release.sh`). The redaction posture has exactly four enumerated dispositions below — **neutralized**, **accepted-shipped hardware**, **non-normative quoted**, and **credential-absent** — there is **no** blanket 'no raw dev-box identifier is knowingly shipped' universal; that earlier claim is replaced by this enumerated structure (human ruling 2026-07-23). The assembler proves the neutralized set clean with a fail-closed, placeholder-aware, per-class residue scan (every neutralized class must scan 0 raw occurrences over the final tree) before it finishes; the accepted-shipped hardware class is enumerated but deliberately not scanned to zero.

## Neutralized classes (rewritten to placeholders; residue scan verified 0)

- Private LAN and Tailscale CGNAT IPv4 addresses -> `expert-box.example` (as `user@expert-box.example` where a login prefix was present). The CGNAT rewrite covers the full Tailscale CGNAT `/10` range (second octet 64 through 127).
- Private dev-box short hostnames -> `the-reference-workstation` / `a-second-box` / `worker-box`. This covers the reference-workstation host and its long alias, the two Xeon fleet boxes (V100 and P100/CPU workers), and their `26-N-<host>-*` fleet-id composites (human ruling 2026-07-23; the `26-N-` prefix is dropped). Receipt **filenames** carrying a worker hostname are renamed with the same map, so the hostname class scans 0 in both file content and the shipped path manifest.
- Developer login name in captured environment / `id`(1) output (the `USER` / `LOGNAME` / `SUDO_USER` assignments and the `uid=` / `gid=` / `groups=` fields) -> `user` (human ruling 2026-07-23). Scoped to those assignment/id contexts; a bare login-name substring in prose or in model-token fixtures is not touched.
- SSH private-key paths -> `/path/to/.ssh/id_key`.
- Developer repository / scratch / model paths on the work volume (both the bare mount and its sub-paths) -> `/path/to/...` (`/path/to/speedwagon`, `/path/to/scratch`, `/path/to/models`). Word-boundary aware, so unrelated identifiers such as worker/worktree names are untouched.
- Any block-device mount path -> `/mnt/storage/...` (the mount name is neutralized; the sub-path is kept so receipts stay readable).
- Developer home directories -> `/home/user/...`.

Wire/code identifiers (REOP, FFSW, `frankenfence.*`, `.gguf_ff`, `LLAMA_SPEEDWAGON`) are never touched.

## Accepted-shipped hardware identifiers (human ruling 2026-07-23)

The following self-published bench-rig **hardware** identifiers ship **raw** and are deliberately **not** scanned to zero — they are enumerated here as an accepted class. Rationale: these are self-published bench-rig hardware identifiers (standard practice in public benchmarking) that identify LAN hardware, not a person. The accepted classes are:

- **GPU serial numbers** — `nvidia-smi` "Serial Number" fields (e.g. the two Tesla V100 serials in the topology-campaign environment capture).
- **GPU UUIDs** — `GPU-xxxxxxxx-....` device UUIDs (repeated across the residency receipts).
- **NIC MAC addresses** — `xx:xx:xx:xx:xx:xx` link-layer addresses in the `network-link-*` captures.
- **Private IPv6 addresses** — ULA (`fdxx:…`) and link-local (`fe80::…`) addresses with EUI-64 interface identifiers in the same `network-link-*` captures.

This replaces the earlier universal 'no raw dev-box identifier is knowingly shipped' claim: the disposition of every surveyed identifier is now one of the four enumerated classes (neutralized / accepted-shipped hardware / non-normative quoted / credential-absent), not a blanket assertion. (An earlier posture shipped developer home directories verbatim; those are now in the neutralized set via the mechanical `/home/user` rewrite.) The per-class residue scan still fails the build on any surviving raw occurrence of a **neutralized** class, so that set's cleanliness remains enforced, not asserted.

## Non-normative quoted class (deliberately NOT rewritten)

SHA-256 digests quoted _inside_ captured receipts/transcripts or inline in prose are pre-transform private-repo originals and are left verbatim (rewriting one would falsify a captured record). They are provenance references to private-repo files, not statements about the bytes shipped here; the full enumeration is under 'Non-normative hashes quoted in captured transcripts and prose' below.

## Verify the shipped hashes

This tree is self-verifying. From the tree root:

```sh
sha256sum -c SHIPPED-HASHES.sha256
```

`SHIPPED-HASHES.sha256` is the post-transform sha256 of every shipped file (present files only; `__pycache__` byte-compile output is excluded as regenerable). The assembler itself re-verifies this manifest and every hash-bearing companion/aggregate below before it finishes, and fails the build on any mismatch. This self-verification covers the **manifest class** — `SHIPPED-HASHES.sha256` plus the `*.sha256` companions and aggregate manifests — i.e. the *bytes* of every shipped file. It makes no claim about SHA-256 values **quoted inside** captured receipts/transcripts or prose; that quoted-digest class is historical, non-normative, and explicitly out of scope of the GREEN self-verify (see 'Non-normative hashes quoted in captured transcripts and prose' below).

## Hash coherence

Because redaction changes content, every shipped hash line whose data file is present is **regenerated post-transform**. This covers both classes: per-file `*.sha256` companions AND aggregate manifests (`*sha256*.txt` such as `artifact-sha256.txt`, and `SHA256SUMS`). Recorded paths are resolved by full path (not basename), so nested and aggregate entries refresh correctly (a manifest that records another hash file is refreshed to a fixpoint). **The shipped hashes are therefore post-transform.** A hash line whose file is genuinely not shipped (gitignored `.log`, pruned LAN `.sh` drivers, host-renamed filenames, private build binaries) keeps its recorded digest as private-original provenance; this run refreshed 98 present-file line(s) and left 69 such not-shipped line(s) as recorded provenance.

The following 86 shipped file(s) were content-transformed and had their hash line(s) regenerated post-transform (98 line(s) total — a file recorded in more than one manifest is refreshed in each):

- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/layer-bytes.json` (pre `29b6940463fc...` -> post `4f744818fb1b...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/placement.json` (pre `26195a649a60...` -> post `ee7bc75f5ec2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/tensor-ownership.json` (pre `c8aeb54f71b7...` -> post `444264117516...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/pp/list-devices-rpc.txt` (pre `3b2ba78f8d9f...` -> post `e58892b287a2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/tensor-ownership.json` (pre `236fb264625a...` -> post `fa2ee9e81edf...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/tg/list-devices-rpc.txt` (pre `3b2ba78f8d9f...` -> post `e58892b287a2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/placement.json` (pre `e53d7e888335...` -> post `a9952b92b344...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/tensor-ownership.json` (pre `72197b2f7161...` -> post `678b0af8c10c...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/final-cleanup-a-second-box.txt` (pre `0ec3a952d1a8...` -> post `ac55d069397a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/final-summary.json` (pre `c5fd6afd9ccf...` -> post `2ca5a48666a7...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/final-summary.sha256` (pre `d229336c30a4...` -> post `bc6181c1eadd...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/head-harness.sha256` (pre `02f17133aafa...` -> post `2dbbd9de114b...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/placement.json` (pre `f85600e41737...` -> post `f5af168c0fe0...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/checkpoint.json` (pre `d391b0dc3511...` -> post `d9243376ddce...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/checkpoint.sha256` (pre `308e03db9c76...` -> post `9bcf2a5493b0...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/command.txt` (pre `b92599cbeea2...` -> post `0547484340e5...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/list-devices-rpc.txt` (pre `3b2ba78f8d9f...` -> post `e58892b287a2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/placement-log.txt` (pre `42447af78a26...` -> post `f92d1469af88...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/preflight.txt` (pre `d2b7b39dc529...` -> post `d92e2a4c9603...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/r1.response.json` (pre `4f1b6e456023...` -> post `30370a342ee8...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/r2.response.json` (pre `7d05ad8e0c46...` -> post `e79dda8ce884...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/r3.response.json` (pre `cf89da2f7396...` -> post `fd60c3275a84...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/r4.response.json` (pre `e06acc7b9bef...` -> post `bebaf183e6c1...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/r5.response.json` (pre `6a1228608dd2...` -> post `13b55272231e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-final.txt` (pre `8294364da12e...` -> post `6cd51d9713e4...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-loaded.txt` (pre `0b40d1d037da...` -> post `dd6e8bf424b2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-r1.txt` (pre `a3ea55ba1b55...` -> post `f0ee2322b41e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-r2.txt` (pre `7ad78d8efbe5...` -> post `5998ea3ed34a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-r3.txt` (pre `9fe4a2f5cea4...` -> post `1b81893abba6...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-r4.txt` (pre `b92ee5ad54fb...` -> post `c75af6b59f20...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-r5.txt` (pre `18cbe898715c...` -> post `469ee2a27409...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/resource-warmup.txt` (pre `bf2573e0b6ba...` -> post `8dafed95a6fa...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/rpc-connections-loaded.txt` (pre `186afba822e3...` -> post `fff8ac2fa417...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/rtt-post-run.json` (pre `2fee82116c58...` -> post `81eec587d68a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/rtt-post-run.txt` (pre `391cb019a671...` -> post `d2f719519d33...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/rtt-pre-run.json` (pre `7507de6a83ab...` -> post `dc03351a3348...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/rtt-pre-run.txt` (pre `fb189f0bdc54...` -> post `9d12c9134c3b...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/warmup.response.json` (pre `297d64eceee3...` -> post `6051ef317181...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/worker-copy/rpc-command.txt` (pre `8f0841d6b0fc...` -> post `0a38cacf709e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/worker-copy/worker-before-stop.txt` (pre `eee378b2118a...` -> post `0f4bc9b24b53...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/worker-copy/worker-preflight.txt` (pre `054620e15257...` -> post `f8a87c73cca6...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/worker-copy/worker-ready.txt` (pre `121e81ea0863...` -> post `c11c6f2ffa6b...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/preflight/a-second-box-live.txt` (pre `39f69fac1442...` -> post `27bf24099a43...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/preflight/model-rehash.json` (pre `98fbea812e78...` -> post `6352298255d4...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/preflight/pre-pp-launch.txt` (pre `1729045ca46c...` -> post `b5ca747d6802...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tensor-ownership.json` (pre `3279dbfeb447...` -> post `5377a8d7b9a9...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/checkpoint.json` (pre `0944ee833ff3...` -> post `6caf36e158f8...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/checkpoint.sha256` (pre `807d07cea234...` -> post `77291f54a9e5...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/command.txt` (pre `26b4975c40ae...` -> post `7b51f3e5b304...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/list-devices-rpc.txt` (pre `3b2ba78f8d9f...` -> post `e58892b287a2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/placement-log.txt` (pre `ba3193b2fba7...` -> post `1d13af30dfb0...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/preflight.txt` (pre `b1c501789dd3...` -> post `9116c4017c61...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/r1.response.json` (pre `955052d1002e...` -> post `e6f04fd5b4ce...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/r2.response.json` (pre `c4d4f70af39b...` -> post `0e00e01ea0c0...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/r3.response.json` (pre `6538eafd8ec4...` -> post `9c273909eb4a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/r4.response.json` (pre `6ac4ceaee37f...` -> post `7caa1119685e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/r5.response.json` (pre `8f5cc3f96ae0...` -> post `36c19821244a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-final.txt` (pre `557b991a47e3...` -> post `f420853ea668...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-loaded.txt` (pre `844612c04b27...` -> post `395d61c94300...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-r1.txt` (pre `29f6186d5f0a...` -> post `994a04d35d24...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-r2.txt` (pre `d2afc40f2bab...` -> post `203d2ff3e6f2...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-r3.txt` (pre `e4eadf982a99...` -> post `b843d19700c7...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-r4.txt` (pre `78719cd8e295...` -> post `d758b14cdd8a...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-r5.txt` (pre `d35917e64462...` -> post `ca214ecb7ac7...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/resource-warmup.txt` (pre `60bda4f93c71...` -> post `59222e181de0...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/rpc-connections-loaded.txt` (pre `58266d51e85e...` -> post `915e2ffa6a30...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/rtt-post-run.json` (pre `665f00dcde14...` -> post `b39f2e9aa719...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/rtt-post-run.txt` (pre `a6275e80faba...` -> post `2dfe7df30c7e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/rtt-pre-run.json` (pre `0b8564d661ef...` -> post `5b2cf1b8968c...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/rtt-pre-run.txt` (pre `26aa69a0c071...` -> post `941b4b2a2736...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/warmup.response.json` (pre `3f0d0d96832d...` -> post `80df25371d7e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/worker-copy/rpc-command.txt` (pre `8f0841d6b0fc...` -> post `0a38cacf709e...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/worker-copy/worker-before-stop.txt` (pre `0dcf45a73574...` -> post `083fb7632427...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/worker-copy/worker-preflight.txt` (pre `d5332cbed2fd...` -> post `cecd0fc98ed1...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/worker-copy/worker-ready.txt` (pre `547715a47e12...` -> post `45d870a0df4c...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/validate-final-attempt2-syntax.py` (pre `c59409fe338f...` -> post `bf263b8f21fd...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/validate-final.py` (pre `2695175101aa...` -> post `d39eaf9cd6e6...`)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/model-provenance.json` (pre `34f4d48b3e8f...` -> post `7554bc4bff81...`)
- `tests/evidence/topology-campaign-2026-07-20/T3/swarm-a-second-box-t3.yaml` (pre `357160e5740f...` -> post `c87d42d89f99...`)
- `tests/evidence/topology-campaign-2026-07-20/T5/roster.json` (pre `019b5d2fe36b...` -> post `aa0afd6499b0...`)
- `tests/evidence/topology-campaign-2026-07-20/T5/swarm.yaml` (pre `155364849815...` -> post `e04b3a2b96a0...`)
- `tests/evidence/topology-campaign-2026-07-20/T5B/roster.json` (pre `2e8f44f8391f...` -> post `01a315624c0e...`)
- `tests/evidence/topology-campaign-2026-07-20/T5B/swarm.yaml` (pre `575bb3b1d18e...` -> post `1f1c687bff19...`)
- `tests/reference/oracle-3.6/PINNING-3.6.yaml` (pre `bb55deb38e24...` -> post `b0f8f0805f5c...`)
- `tests/reference/oracle/PINNING.yaml` (pre `d5cd222a6a5f...` -> post `9e954e0295d9...`)
- `tests/reference/prompt-set/prompts.yaml` (pre `e23eec354e2e...` -> post `f68103fa407c...`)

## Non-normative hashes quoted in captured transcripts and prose

**Any SHA-256 value quoted _inside_ a captured receipt/transcript or inline in prose is non-normative.** This covers captured `sha256sum`-style receipt lines inside run transcripts (e.g. `receipts/*/preflight.txt`, `receipts/*/final-head-hashes.txt`) AND SHA-256 values quoted narratively in evidence writeups (e.g. `spillway-comparison-2026-07-22/397-topology-spillway-brief.md`). Those quoted values are the **pre-transform private-repo originals**: they were captured against the private dev box before publish-time redaction and are deliberately **NOT rewritten** — editing a digest inside a captured transcript would falsify the record. They are provenance references to the private-repo files, not statements about the bytes that ship here.

**The sole normative hash source for the shipped tree is `SHIPPED-HASHES.sha256`** (with the regenerated `*.sha256` companion/aggregate manifests it subsumes). The GREEN self-verification above validates that manifest class only; the quoted-digest transcript class is explicitly out of its scope.

For transparency, the assembler auto-enumerates every shipped file carrying a 64-hex digest that is NOT in the refreshed manifest class. These 222 file(s) are a deliberate mechanical **superset** (so the enumeration can never false-green by omission), and they fall into two distinct classes:

**`[receipt-tree]`** (184 file(s)) — files under the harvested evidence receipt trees (`tests/evidence/...`: `spillway-comparison-2026-07-22`, `topology-campaign-2026-07-20`, `397b-combined-results-2026-07-21`, and any other receipt root). Their quoted digests **are** historical, non-normative pre-transform private-repo originals — captured before publish-time redaction and deliberately NOT rewritten (editing a digest inside a captured transcript would falsify the record). `n_stale` counts machine-shaped `<hash>  <path>` lines whose resolvable shipped target no longer matches its quoted digest (0 where the quotes are prose, or point only at not-shipped private originals); a non-zero `n_stale` is expected and correct for a captured transcript.

**`[active/unrelated]`** (38 file(s)) — files OUTSIDE those trees (e.g. `python/uv.lock` package-integrity hashes, `python/tests/test_reop_4411_no_drift.py` golden wire constants). Their 64-hex values are **ACTIVE and unrelated** to this note — neither pre-transform receipts nor covered by the redaction story — and are normative for their own dependency/test purposes. They are listed only so the enumeration stays a complete superset; this note makes **no** staleness claim about them (no `n_stale`).

`[receipt-tree]` carriers:

- `tests/evidence/397b-combined-results-2026-07-21/RESULTS_PACKET.md` (n_stale=0)
- `tests/evidence/397b-combined-results-2026-07-21/recomputation-receipt.json` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/k3-dryrun/moonlight-cut-manifest.yaml` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/provenance/builds.md` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/provenance/cut-manifest-header.yaml` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/provenance/cut.md` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/provenance/original-quants.md` (n_stale=0)
- `tests/evidence/h100-397b-2026-07/provenance/part-sha-verification.md` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/397-topology-spillway-brief.md` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/HARVEST-README.md` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T2-s/pp/preflight.txt` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T2-s/tg-attempt1-eos/preflight.txt` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T2-s/tg/preflight.txt` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/placement.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/pp/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/tensor-ownership.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T3-s/tg/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/final-head-hashes.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/pp/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/tg-attempt1-swap/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T4-s/tg/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/placement.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/pp/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/tensor-ownership.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5a-s/tg/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/final-summary.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/placement.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/planning-summary.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/checkpoint.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/pp/worker-copy/worker-preflight.txt` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/preflight/a-second-box-live.txt` (n_stale=3)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/preflight/model-rehash.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tensor-ownership.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/checkpoint.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/preflight.txt` (n_stale=2)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/tg/worker-copy/worker-preflight.txt` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/validate-final-attempt2-syntax.py` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/T5b-s/validate-final.py` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/model-provenance.json` (n_stale=0)
- `tests/evidence/spillway-comparison-2026-07-22/receipts/provisioning-attestation.txt` (n_stale=0)
- `tests/evidence/t27-capstone/stamp.yaml` (n_stale=0)
- `tests/evidence/t27-requant-check/stamp.yaml` (n_stale=0)
- `tests/evidence/t27-requant-check/warmup-stamp.yaml` (n_stale=0)
- `tests/evidence/todo-2-15/g-ffsw/stamp.yaml` (n_stale=0)
- `tests/evidence/todo-2-15/g-ffsw/summary.yaml` (n_stale=0)
- `tests/evidence/todo-2-20g/rung-ds2-second-arch-ab-v2.txt` (n_stale=0)
- `tests/evidence/todo-2-20g/rung-ds2-second-arch-ab.txt` (n_stale=0)
- `tests/evidence/todo-2-6/leg-a/gate22-cuda-run/stamp.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-a/gate22-cuda-run/summary.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-b2/README.md` (n_stale=0)
- `tests/evidence/todo-2-6/leg-b2/b2b-summary-C.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-b2/b2b-summary-G.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-b2/ds2-model-sha.txt` (n_stale=0)
- `tests/evidence/todo-2-6/leg-c/f2-e2e/stamp.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-c/f2-e2e/summary.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-c/vk-e2e/stamp.yaml` (n_stale=0)
- `tests/evidence/todo-2-6/leg-c/vk-e2e/summary.yaml` (n_stale=0)
- `tests/evidence/todo-2-8/logs/spillway-full.transcript.txt` (n_stale=0)
- `tests/evidence/todo-2-8/logs/spillway-n128.transcript.txt` (n_stale=0)
- `tests/evidence/todo-2-8/logs/spillway-run.transcript.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/all40/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/local/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/matched/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl2/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/ngl3/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/base/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/base/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/nkvo/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/nkvo/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/nkvo_noop/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/nkvo_noop/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/noop/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway-besteffort/probes/noop/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/all40/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/local/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep1/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep2/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep3/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep4/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep5/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep6/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/rep7/witness.txt` (n_stale=0)
- `tests/evidence/todo-2-8/spillway/matched/warmup1/witness.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/CAMPAIGN_SYNTHESIS.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/HARVEST-README.md` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T3/COMMANDS.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T3/MANIFEST.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T3/restamp.log` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/MANIFEST.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/restamp.log` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/head-build-provenance.txt` (n_stale=1)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r1.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r1.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r2.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r2.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r3.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/pp512-r3.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/smoke.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/smoke.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r1.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r1.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r2.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r2.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r3.after/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/run/worker-snapshots/tg32-r3.before/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/summarize.py` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/summary.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/worker/shard-provenance.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/worker/worker-build-provenance.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/worker/worker-final.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/worker/worker-shutdown.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T4/worker/worker.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/CAMPAIGN_SUMMARY.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/MANIFEST.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/run/a-second-box-cpu-warm.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/run/a-second-box-gpu1-hottest.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/run/a-second-box-gpu2-next.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/run/shard-verification-a-second-box.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/summary.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/worker/shard-verification-worker-box.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5/worker/worker-box-cpu-cold.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/CAMPAIGN_SUMMARY.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/MANIFEST.txt` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/a-second-box-cpu-warm.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/a-second-box-gpu1-hottest.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/a-second-box-gpu2-next.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/baseline/a-second-box-cpu-warm.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/baseline/a-second-box-gpu1-hottest.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/baseline/a-second-box-gpu2-next.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/run/shard-verification-a-second-box.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/summary.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/worker/baseline-worker-box-cpu-cold.stats.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/worker/shard-verification-worker-box.json` (n_stale=0)
- `tests/evidence/topology-campaign-2026-07-20/T5B/worker/worker-box-cpu-cold.stats.json` (n_stale=0)

`[active/unrelated]` carriers (active values, not this note's concern):

- `cpp/fork-patches/ff-fork.patch`
- `python/ff_fixtures/pins.yaml`
- `python/tests/fixtures/qwen35moe_shared_inventory.json`
- `python/tests/test_ff_split_qwen35_shared.py`
- `python/tests/test_reop_4411_no_drift.py`
- `python/uv.lock`
- `scripts/stage_wikitext2.sh`
- `tests/reference/oracle-3.6/PINNING-3.6.yaml`
- `tests/reference/oracle-3.6/README.md`
- `tests/reference/oracle-3.6/determinism.yaml`
- `tests/reference/oracle-3.6/mtp/p1-basic/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p2-medium/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p3-longprefill/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p4-longdecode/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p5-code/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p6-multilingual/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p7-repeat/meta.yaml`
- `tests/reference/oracle-3.6/mtp/p8-bos/meta.yaml`
- `tests/reference/oracle-3.6/p1-basic/meta.yaml`
- `tests/reference/oracle-3.6/p2-medium/meta.yaml`
- `tests/reference/oracle-3.6/p3-longprefill/meta.yaml`
- `tests/reference/oracle-3.6/p4-longdecode/meta.yaml`
- `tests/reference/oracle-3.6/p5-code/meta.yaml`
- `tests/reference/oracle-3.6/p6-multilingual/meta.yaml`
- `tests/reference/oracle-3.6/p7-repeat/meta.yaml`
- `tests/reference/oracle-3.6/p8-bos/meta.yaml`
- `tests/reference/oracle-3.6/v4-target-invariance.yaml`
- `tests/reference/oracle/PINNING.yaml`
- `tests/reference/oracle/determinism.yaml`
- `tests/reference/oracle/p1-basic/meta.yaml`
- `tests/reference/oracle/p2-medium/meta.yaml`
- `tests/reference/oracle/p3-longprefill/meta.yaml`
- `tests/reference/oracle/p4-longdecode/meta.yaml`
- `tests/reference/oracle/p5-code/meta.yaml`
- `tests/reference/oracle/p6-multilingual/meta.yaml`
- `tests/reference/oracle/p7-repeat/meta.yaml`
- `tests/reference/oracle/p8-bos/meta.yaml`
- `tests/reference/prompt-set/prompts.yaml`

## Note on `verify_packet.py`

The 397B packet's `verify_packet.py` is a **private-repo recomputation harness**: several of its inputs (per-run session trees, the profiling heatmap) live only in the private repository and are not part of this public subset, so a literal run against the shipped tree cannot reach a verdict. It is therefore **excluded from this public tree**; every shipped reference to it is annotated or corrected to say so (`RESULTS_PACKET.md` and the 397B packet `MANIFEST.txt` are annotated inline at publish time; the root `README.md` and the topology-campaign `MANIFEST.txt` / `HARVEST-README.md` carry corrected/dated wording). It remains valid in the private repository, where its inputs exist. Public verification of the shipped artifacts is the `sha256sum -c SHIPPED-HASHES.sha256` command above.
