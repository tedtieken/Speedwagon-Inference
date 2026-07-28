# `tests/reference/` — Speedwagon v0 correctness oracle (T11)

This tree is the **reference oracle**: the single-process, token-for-token ground
truth every ship gate (§2.1/2.2/2.3, the 48 gate runs) compares a distributed run
against (`v0_test_plan_v0_v6` §1). It was produced **once** from a fresh **stock**
llama.cpp built at the upstream pin and is committed **once**. See
`IMPLEMENTATION_DECISIONS.md` (the todo-3 oracle entries) and
`_sahltt/todos/todo-3/hld.md` (D-1…D-7) for the full rationale.

## Layout

```
prompt-set/                 # the frozen input prompts (ffseam-prompts-v1)
  VERSION                   # "ffseam-prompts-v1"
  prompts.yaml              # manifest: name, file, n_predict, regime, measured
                            #   prompt_tokens, text-file sha256 (JSON-encoded YAML)
  p1-basic.txt … p7-repeat.txt   # exact prompt bytes (p8 is BOS-only, no file)
oracle/
  PINNING.yaml              # the full §1.1 pinning record (provenance)
  determinism.yaml          # run A vs run B token-hash tables + verdict
  SHA256SUMS                # manifest over oracle/ + prompt-set/ (transfer proof)
  p1-basic/ … p8-bos/       # per-prompt artifacts:
    tokens.txt              #   generated token IDs, one decimal per line
    tokens.sha256           #   sha256 of tokens.txt (the oracle hash)
    text.txt                #   generated text (diagnostic)
    top5.jsonl              #   per-step top-5 logprobs (diagnostic)
    meta.yaml               #   prompt_tokens, n_generated, stop_reason, timings, params
```

## How a gate consumes this

Reference prompts are named (`p1-basic`, …); tests reference them by name via
`prompt-set/prompts.yaml`. A distributed run replicates the **runtime params
recorded in `PINNING.yaml`** (threads/batch/ctx/sampling, **`ignore_eos: true`**,
`cache_prompt: false`, `flash_attn off`, `seed 42`) and compares its per-prompt
token stream to `oracle/<name>/tokens.txt` — equal iff the `tokens.sha256` match.

## Token-hash serialization convention (normative)

§1.1 says "SHA-256 of the concatenated token IDs" without fixing a serialization.
We define it as **the sha256 over the exact bytes of `tokens.txt`**: ASCII decimal
token IDs, **one per line, each line `\n`-terminated**. This is `sha256sum`-checkable
with zero tooling (`cd oracle/<name> && sha256sum -c tokens.sha256`). **Every
downstream comparison (T14, §5.2.1) MUST serialize token IDs identically** or the
hashes will not match.

## `logprob`, not `logit` (honest labelling)

`top5.jsonl` records **logprobs**, not raw logits — the stock server returns
logprobs under `n_probs` with `post_sampling_probs=false`. This is
information-equivalent where §1.4/§1.5 diagnostics use it: a log-softmax difference
equals the logit difference, so top-1-vs-runner-up *gaps* are exactly the logit
gaps. The field is labelled `logprob` in the artifacts, honestly.

## YAML files are JSON-encoded

`prompts.yaml`, `PINNING.yaml`, `determinism.yaml`, and each `meta.yaml` are written
as pretty **JSON**, which is a valid YAML subset: `yaml.safe_load` parses them, and
the python3-**stdlib** oracle driver (`scripts/oracle/oracle_client.py`, no PyYAML
dependency) reads/writes them with `json`. Extension kept as `.yaml` because they are
consumed as the machine-readable manifests §1 expects.

## p8 (BOS-only) — model BOS finding (corrected 2026-07-04)

This model does **not** auto-prepend a BOS (`/tokenize("", add_special=true)` → `[]`;
tokenizing text is identical with or without `add_special`). **The model declares no
BOS anywhere:** its GGUF header carries **no `tokenizer.ggml.bos_token_id` key**
(51 metadata KVs, verified by direct header parse on the the-reference-workstation) and
`tokenizer.ggml.add_bos_token = false`. **Token id 11** (piece: literal comma `","`,
= `tokens[11]` in the GGUF vocab) is **llama.cpp's hardcoded BPE-default BOS** — set
at the pin (b9867) in `src/llama-vocab.cpp:1996` (`special_bos_id = 11;`, gpt2/BPE
branch), returned by `llama_vocab_bos()` and surfaced by `/props` as `bos_token: ","`.
So p8's prompt `[11]` is **the engine-default BOS at the pin**, not a model-declared
boundary. It is deterministic and is replayed identically by T14 against the *same*
libllama, so every future comparison stays apples-to-apples. Recorded honestly in
`oracle/p8-bos/meta.yaml` (`bos.source: props_bos_token_tokenized`) — the mechanism
was never mis-stated in the artifact. It was **not** invented.

> **Provenance correction & ratification.** An earlier revision of this section (and
> `IMPLEMENTATION_DECISIONS.md` D-016, commit `1306770`) claimed the GGUF metadata
> *declares* a BOS resolving to token 11. That is **false** — see review-1's live
> GGUF-header parse and the dated Correction appended to D-016. Because §1.3's "single
> BOS token only" cannot be taken literally for a model that declares no BOS, the human
> **ratified p8 as-is on 2026-07-04** (orchestrator lab-note): `[11]` = the
> engine-default BOS at the pin stands, provenance corrected, **no regeneration** (the
> token stream and all hashes are unchanged).

## Build note — BLAS / threading (upstream §1.1 completeness)

For the record (§1.1 asks for the BLAS backend and threading library; not in
`PINNING.yaml`'s `cache_flags`, which is byte-frozen under `SHA256SUMS`): the pinned
build has **`GGML_BLAS=OFF`** (no BLAS backend) and **`GGML_OPENMP=ON`** (OpenMP
threading), both read live from the the-reference-workstation `CMakeCache.txt` at the pin. See the D-016
Correction for the same facts in the decision log.

## Regeneration policy (committed ONCE — §1.1 "Oracle artifact pinning")

These artifacts are committed **once**. Any regeneration **must** state the cause and
record **both** the old and the new per-prompt token hashes (the §1.1 auditable-drift
protocol). A silently changed oracle poisons every ship gate. The regeneration rig
lives on the the-reference-workstation at `/mnt/storage/ffseam-oracle/` and is reproduced by
`scripts/oracle/run_remote.sh` (container side) →
`scripts/oracle/gen_oracle_strix.sh` (the-reference-workstation side); `PINNING.yaml` records every input
needed to rebuild the exact toolchain/flags/params.
