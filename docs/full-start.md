**machine written, not yet human edited**

# Speedwagon full start: complete one-box walkthrough

> Looking for the short version? See **[quickstart.md](quickstart.md)** — prerequisites,
> one-line build, and the fewest commands to a running box. This page is the full,
> every-check-explained walkthrough (the stranger-test reference); reach for it when you
> want the reasoning behind each step or are debugging a specific stage.

This guide starts from a fresh clone and one original Qwen MoE GGUF. It creates a
topology-independent canonical head plus complete expert bank, binds that set to a
one-machine IPC deployment, starts one `ggml_cpu` worker, and exercises the terminal,
OpenAI-compatible API, and browser-chat frontends.

The preferred command family is `ff ...`, including `ff worker`. The installed
`ff-worker` command remains only as a compatibility shim.

## 0. Requirements and safety

You need:

- x86-64 Linux, Python 3.12+, `uv`, Git, CMake, a C++ compiler, GNU binutils,
  `curl`, and enough RAM and disk for the original GGUF, dense head, complete
  expert bank, and build tree;
- one directory containing exactly one complete original `.gguf` file; and
- a filesystem location with enough free space for the canonical output.

This guide keeps REOP/control traffic on Unix-domain `ipc://` sockets and binds HTTP
to `127.0.0.1`. REOP and the HTTP API are not authenticated or encrypted. Do not
change the HTTP host to `0.0.0.0` or replace IPC with non-loopback TCP unless you
also provide a trusted network boundary, firewall, or tunnel.

The only values you must choose are the two lines marked `EDIT`. Do not guess model
metadata, layer ranges, expert counts, or artifact IDs.

## 1. Clone the pre-release branch

Until a release tag is published, the stranger-test target is `sahltt-dev`. A
released build should instead be checked out at its immutable release tag; do not
silently substitute another branch or commit.

```bash
set -euo pipefail
export REPO="$HOME/frankenfence-seam"
test ! -e "$REPO" || { printf 'Refusing existing path: %s\n' "$REPO" >&2; exit 1; }
git clone https://github.com/tedtieken/frankenfence-seam.git "$REPO"
git -C "$REPO" switch --track origin/sahltt-dev
git -C "$REPO" status --short --branch
git -C "$REPO" rev-parse HEAD | tee "$HOME/frankenfence-quickstart-commit.txt"
```

If the staging instructions give you an exact tag or commit, replace only the
`git switch` line with `git -C "$REPO" switch --detach TAG_OR_COMMIT`, then record
that resolved commit as above.

If instead you were handed a pre-provisioned or staged tree, use it exactly as
staged rather than pulling the branch forward: such a tree may be pinned to a
specific commit, and that pinned commit — not the current `origin/sahltt-dev`
tip — is then authoritative, because the staged receipts and canonical hashes bind
to it.

## 2. Materialize and build the pinned fork

The fork is recreated from upstream llama.cpp tag `b9867`, commit
`152d337fadb93c2a099653c4072d5512c92c5bfd`. A single configure suffices. The
release cache `portable-x86-64-v2.cmake` pins `LLAMA_BUILD_UI=OFF` and
`LLAMA_USE_PREBUILT_UI=OFF`, so the `llama-ui` target provisions offline and
deterministically — no npm, no Hugging Face fetch, an empty embedded-UI asset
archive — and `_ff_llama-server` links it directly and builds from a clean checkout
with zero network. `ff run chat` serves the bundled Speedwagon UI via
`--path`; `ff run serve` is headless (`--no-webui`). (The upstream embedded web UI
is opt-in for anyone who wants it: reconfigure with `-DLLAMA_BUILD_UI=ON
-DHF_UI_VERSION=b9867`. It is not needed for any `ff` command.)

```bash
set -euo pipefail
export REPO="$HOME/frankenfence-seam"
export BUILD="$REPO/cpp/ff_llama.cpp/build-ff-on"

bash "$REPO/scripts/checkout_fork.sh"
cmake -S "$REPO/cpp/ff_llama.cpp" -B "$BUILD" \
  -C "$REPO/cmake/portable-x86-64-v2.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SPEEDWAGON=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_OPENSSL=OFF
cmake --build "$BUILD" -j --target \
  ff-head ffkggml llama-tokenize _ff_llama-cli _ff_llama-server
bash "$REPO/scripts/check_x86_64_v2.sh" --self-test "$BUILD"

test -x "$BUILD/bin/ff-head"
test -f "$BUILD/bin/libffkggml.so"
test -x "$BUILD/bin/llama-tokenize"
test -x "$BUILD/bin/_ff_llama-cli"
test -x "$BUILD/bin/_ff_llama-server"
uv sync --project "$REPO/python" --frozen
uv run --project "$REPO/python" ff --help >/dev/null
uv run --project "$REPO/python" ff worker --help >/dev/null
```

The release CPU baseline is x86-64-v2. Do not distribute or reuse this build if the
ISA self-test fails.

## 3. Select and inspect exactly one source

Run this section once for the Qwen3.5 base-only directory and, separately, once for
the Qwen3.6 directory whose single original GGUF already contains embedded
MTP/NextN storage.

```bash
set -euo pipefail
export REPO="$HOME/frankenfence-seam"
export SOURCE_DIR="/absolute/path/to/one-original-GGUF-directory"  # EDIT 1 of 2
export WORK_ROOT="/absolute/path/with-enough-space/ff-quickstart"  # EDIT 2 of 2

test -d "$SOURCE_DIR" || { printf 'Not a directory: %s\n' "$SOURCE_DIR" >&2; exit 1; }
mkdir -p "$WORK_ROOT"
SOURCE_DIR="$(realpath "$SOURCE_DIR")"
WORK_ROOT="$(realpath "$WORK_ROOT")"
mapfile -d '' SOURCES < <(find "$SOURCE_DIR" -maxdepth 1 -type f -name '*.gguf' -print0)
(( ${#SOURCES[@]} == 1 )) || {
  printf 'Expected exactly one original .gguf in %s; found %d\n' \
    "$SOURCE_DIR" "${#SOURCES[@]}" >&2
  exit 1
}
export SOURCE="$(realpath "${SOURCES[0]}")"
export MODEL_KEY="$(basename "${SOURCE%.gguf}" | tr -cs 'A-Za-z0-9._-' '_')"
export RUN_ROOT="$WORK_ROOT/$MODEL_KEY"
export CANONICAL="$RUN_ROOT/canonical"
export MANIFEST="$CANONICAL/manifest.yaml"
export SWARM="$RUN_ROOT/swarm.yaml"
export PACKAGE="$RUN_ROOT/deployment-package"
export IPC_DIR="$RUN_ROOT/ipc"
export FF_META_PACKAGE="$PACKAGE/meta-package.yaml"
mkdir -p "$RUN_ROOT"

sha256sum "$SOURCE" | tee "$RUN_ROOT/source.sha256"
uv run --project "$REPO/python" ff model inspect "$SOURCE" \
  | tee "$RUN_ROOT/model-inspect.txt"
```

`ff model inspect` must exit 0 and name an admitted MoE architecture, layout, and
support status. Save that output, but do not copy values from it by hand; the next
step consumes the same source facts mechanically.

Write a small environment file so every later terminal starts from identical,
absolute paths:

```bash
set -euo pipefail
: "${REPO:?run the selection block first}"
: "${SOURCE:?run the selection block first}"
umask 077
{
  printf 'export REPO=%q\n' "$REPO"
  printf 'export SOURCE=%q\n' "$SOURCE"
  printf 'export RUN_ROOT=%q\n' "$RUN_ROOT"
  printf 'export CANONICAL=%q\n' "$CANONICAL"
  printf 'export MANIFEST=%q\n' "$MANIFEST"
  printf 'export SWARM=%q\n' "$SWARM"
  printf 'export PACKAGE=%q\n' "$PACKAGE"
  printf 'export IPC_DIR=%q\n' "$IPC_DIR"
  printf 'export FF_META_PACKAGE=%q\n' "$FF_META_PACKAGE"
} > "$HOME/.frankenfence-quickstart-env"
```

## 4. Split and perform source-complete verification

Canonical splitting takes no swarm, worker, endpoint, placement, or prefill input.
The source is the only input that determines canonical bytes and IDs.

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
test ! -e "$CANONICAL" || {
  printf 'Refusing existing canonical output: %s\n' "$CANONICAL" >&2
  exit 1
}
uv run --project "$REPO/python" ff model split \
  --source "$SOURCE" \
  --out "$CANONICAL" \
  --checksum-manifest \
  --verbose
uv run --project "$REPO/python" ff model verify-split \
  --manifest "$MANIFEST" \
  --source "$SOURCE" \
  2>&1 | tee "$RUN_ROOT/verify-source-complete.txt"
```

The required success marker is:

```text
ff model verify-split: SOURCE-COMPLETE OK [CANONICAL/SOURCE-COMPLETE]
```

The output contains `head.gguf_ff`, the complete routed-expert bank, and deterministic
manifest-v3 object sizes, SHA-256 values, `dense_head_id`, and `expert_bank_id`.
Omitting `--source` would prove copied-set integrity only; it would not prove that the
set is complete relative to the original model.

The split also writes a sidecar `manifest.yaml.sha256` next to the manifest. It is a
bare hex digest with no filename, so `sha256sum -c manifest.yaml.sha256` does not apply
and fails with "no properly formatted checksum lines". Verify it — and capture the
value for the worksheet's `manifest SHA-256` line — by comparing digests directly:

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
computed="$(sha256sum "$MANIFEST" | awk '{print $1}')"
recorded="$(cat "$CANONICAL/manifest.yaml.sha256")"
test "$computed" = "$recorded"
printf 'manifest.yaml SHA-256 OK: %s\n' "$recorded"
```

Check the source's recorded MTP class without inspecting tensor bytes manually:

```bash
source "$HOME/.frankenfence-quickstart-env"
uv run --project "$REPO/python" python - "$MANIFEST" <<'PY'
import sys, yaml
m = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
f = m["source"]["facts"]
print("architecture:", f["architecture"])
print("trunk n_layers:", f["n_layers"])
print("mtp_layers:", f["mtp_layers"])
print("dense_head_id:", m["dense_head_id"])
print("expert_bank_id:", m["expert_bank_id"])
PY
```

For the supplied Qwen3.5 base-only source, `mtp_layers` must be `[]`; no MTP sibling
is required, inferred, or consumed. For the supplied Qwen3.6 embedded source,
`mtp_layers` must be non-empty. Its `blk.N.nextn.*` tensors remain real in the
canonical head, and its routed MTP storage is preserved canonically. This is artifact
and schema support only: v0 does not execute MTP, and MTP placement or worker routing
is rejected. Do not add an MTP placement rule. If the observed class does not match
the directory you were given, stop rather than inventing or pairing a sibling.

## 5. Generate, specialize, and validate `swarm.yaml`

The real scaffold fills every source-derived metadata field and complete routed-expert
coverage. Its generic defaults are then specialized mechanically to one physical box,
three IPC sockets, `ggml_cpu`, and canonical `prefill_local: false`. No model metadata
is hand-edited.

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
uv run --project "$REPO/python" ff yaml scaffold \
  --source "$SOURCE" \
  --worker 127.0.0.1:19001:19002:19003 \
  --head-path "$CANONICAL/head.gguf_ff" \
  --shard-root "$CANONICAL" \
  --identity "$(basename "${SOURCE%.gguf}")@same-box" \
  --config "$SWARM"

uv run --project "$REPO/python" python - "$SWARM" "$SOURCE" "$IPC_DIR" <<'PY'
import os, sys, yaml
path, source, ipc_dir = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    data = yaml.safe_load(f)
heads = [n for b in data["boxes"] for n in b["nodes"] if n["role"] == "head"]
workers = [n for b in data["boxes"] for n in b["nodes"] if n["role"] == "worker"]
assert len(heads) == len(workers) == 1
head, worker = heads[0], workers[0]
head["name"] = "head"
worker["name"] = "worker-0"
worker["transport"] = {
    "management": f"ipc://{ipc_dir}/management.sock",
    "reop": f"ipc://{ipc_dir}/reop.sock",
    "preload": f"ipc://{ipc_dir}/preload.sock",
}
assert len(worker["lanes"]) == 1
old_lane = worker["lanes"][0]["name"]
worker["lanes"][0].update(
    name="lane-0", backend="ggml_cpu",
    num_threads=max(1, (os.cpu_count() or 2) // 2),
)
for rule in data["placement"]["rules"]:
    for experts in rule.get("experts", []):
        assert experts["lane"] == old_lane
        experts["lane"] = "lane-0"
data["boxes"] = [{"name": "same-box", "nodes": [head, worker]}]
data["model"]["full_model_path"] = source
data["operational"]["prefill_local"] = False
with open(path, "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, sort_keys=False)
PY

uv run --project "$REPO/python" ff yaml validate --config "$SWARM"
```

The temporary `127.0.0.1` ports are scaffold inputs only; the validated file no
longer contains TCP endpoints and no process has opened those ports.

## 6. Create and bind the mandatory deployment package

Create the package only after the final `swarm.yaml` exists. The package must be
outside the canonical root. Every canonical worker and every `ff run` process must
receive this exact file through `FF_META_PACKAGE`.

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
test ! -e "$PACKAGE" || {
  printf 'Refusing existing package: %s\n' "$PACKAGE" >&2
  exit 1
}
uv run --project "$REPO/python" ff wip model create-meta-package \
  --manifest "$MANIFEST" \
  --config "$SWARM" \
  --out "$PACKAGE"
test -f "$FF_META_PACKAGE"
printf 'FF_META_PACKAGE=%s\n' "$FF_META_PACKAGE"
```

Changing topology or endpoints means regenerating only `swarm.yaml` and this package.
It never means editing canonical hashes or re-splitting the source.

## 7. Start the same-box worker

Open a new terminal. The binding diagnostic opens no serving socket:

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
rm -rf "$IPC_DIR"
mkdir -p "$IPC_DIR"
uv run --project "$REPO/python" ff worker diagnose-bindings \
  --from-swarm "$SWARM" --as worker-0
uv run --project "$REPO/python" ff worker \
  --from-swarm "$SWARM" --as worker-0 \
  2>&1 | tee "$RUN_ROOT/worker.log"
```

Large banks can take time to hash, load, and repack. Do not start a frontend until
this exact readiness line appears:

```text
ff-worker: serving Node 'worker-0' (box 'same-box')
```

Leave this terminal running. `ff worker` is the preferred spelling; invoking
`ff-worker` directly reaches the same implementation only for compatibility.

## 8. Readiness and terminal chat

In a second terminal, verify the live worker and package-bound deployment:

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
uv run --project "$REPO/python" ff swarm describe --config "$SWARM"
uv run --project "$REPO/python" ff wip doctor \
  --config "$SWARM" --manifest "$MANIFEST"
```

Both commands must exit 0. Then start the terminal frontend:

```bash
source "$HOME/.frankenfence-quickstart-env"
uv run --project "$REPO/python" ff run cli \
  --config "$SWARM" \
  --prompt 'Reply with exactly READY.' \
  --greedy \
  --ctx-size 4096 \
  --ready-wait-ms 300000 \
  --ack-timeout-ms 300000 \
  --intercept-timeout-ms 60000
```

Wait for `ff run cli: plan ACCEPTED` before judging generation. Type `/exit` to end
the REPL. A successful session dispatches both prompt prefill and decode through the
same routed-expert seam; there is no canonical full-head fallback.

## 9. Serve the loopback API and send a request

With the worker still running, start the server in the second terminal:

```bash
source "$HOME/.frankenfence-quickstart-env"
uv run --project "$REPO/python" ff run serve \
  --config "$SWARM" \
  --host 127.0.0.1 \
  --port 8967 \
  --ctx-size 4096 \
  --ready-wait-ms 300000 \
  --ack-timeout-ms 300000 \
  --intercept-timeout-ms 60000 \
  2>&1 | tee "$RUN_ROOT/serve.log"
```

Wait for both `_ff_llama-server` readiness and `ff run serve: plan ACCEPTED`. In a
third terminal, probe health and make one non-streaming OpenAI-compatible request.
(The server carries no embedded upstream web UI, so a browser that hits it before the
model is ready gets a JSON `503`, not a stock HTML loading page; the wrapper only
prints the URL after `plan ACCEPTED`, so this window is not part of the advertised UX.)

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
curl --fail --silent --show-error --max-time 5 \
  http://127.0.0.1:8967/health \
  | tee "$RUN_ROOT/serve-health.json"
curl --fail --silent --show-error --max-time 5 \
  http://127.0.0.1:8967/v1/models \
  | tee "$RUN_ROOT/serve-models.json"
MODEL_ID="$(uv run --project "$REPO/python" python - "$RUN_ROOT/serve-models.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
assert p.get("data") and p["data"][0].get("id")
print(p["data"][0]["id"])
PY
)"
uv run --project "$REPO/python" python - "$MODEL_ID" "$RUN_ROOT/serve-request.json" <<'PY'
import json, sys
request = {
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Reply with exactly READY."}],
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0,
    "max_tokens": 32,
    "stream": False,
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(request, f)
PY
curl --fail --silent --show-error --max-time 300 \
  -H 'Content-Type: application/json' \
  --data-binary "@$RUN_ROOT/serve-request.json" \
  http://127.0.0.1:8967/v1/chat/completions \
  | tee "$RUN_ROOT/serve-response.json"
uv run --project "$REPO/python" python - "$RUN_ROOT/serve-response.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
assert p.get("choices") and p["choices"][0]["message"]["content"].strip()
print(p["choices"][0]["message"]["content"].strip())
PY
```

Health should be `{"status":"ok"}` and the response must contain a non-empty
`choices[0].message.content`. Return to the server terminal and press Ctrl-C once;
wait for the wrapper and `_ff_llama-server` to exit before continuing.

## 10. Start browser chat

With the worker still running, start the branded loopback UI:

```bash
source "$HOME/.frankenfence-quickstart-env"
uv run --project "$REPO/python" ff run chat \
  --config "$SWARM" \
  --host 127.0.0.1 \
  --port 8985 \
  --ctx-size 4096 \
  --ready-wait-ms 300000 \
  --ack-timeout-ms 300000 \
  --intercept-timeout-ms 60000 \
  2>&1 | tee "$RUN_ROOT/chat.log"
```

Wait for `ff run chat: plan ACCEPTED`, then in another terminal verify the bundled UI:

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
curl --fail --silent --show-error --max-time 5 \
  http://127.0.0.1:8985/health \
  | tee "$RUN_ROOT/chat-health.json"
curl --fail --silent --show-error --max-time 30 \
  http://127.0.0.1:8985/ \
  | tee "$RUN_ROOT/chat-index.html" \
  | grep -F 'Speedwagon v0.1 powered by llama.cpp'
# The vendored stock `/llama-chat/` UI was removed in v0.1 — confirm it is gone (404):
test "$(curl --silent --show-error --output /dev/null --write-out '%{http_code}' \
  http://127.0.0.1:8985/llama-chat/)" = 404
```

Open `http://127.0.0.1:8985/` locally and send a message. Press Ctrl-C once in the
chat-server terminal and wait for both processes to exit.

## 11. Shutdown and cleanup

Stop frontends before the worker. In the worker terminal press Ctrl-C once and wait
for it to return. Then inspect and remove only this walkthrough's runtime sockets:

```bash
source "$HOME/.frankenfence-quickstart-env"
set -euo pipefail
if find "$IPC_DIR" -type s -print -quit | grep -q .; then
  printf 'Stale quickstart sockets remain under %s\n' "$IPC_DIR" >&2
  find "$IPC_DIR" -type s -print >&2
fi
rm -rf "$IPC_DIR"
rm -f "$HOME/.frankenfence-quickstart-env"
printf 'Kept canonical artifacts and logs under %s\n' "$RUN_ROOT"
```

Do not use a broad `pkill`; it can terminate unrelated inference sessions. If a
frontend or worker does not stop, identify its exact PID from the terminal/log before
sending `TERM`, then recheck only this run's IPC directory and ports 8967/8985.

## 12. Success markers and fast failure diagnosis

A successful stranger run records all of these:

- one of the two `ff model verify-split` success markers, whichever fits the tree you
  were given (both exit 0):
  - `ff model verify-split: SOURCE-COMPLETE OK [CANONICAL/SOURCE-COMPLETE]` — the cut
    was additionally proven complete against the original source. This requires the
    source `.gguf` and `--source` (the case this walkthrough's §4 flow follows), and is
    the strongest outcome: the copied set is intact *and* complete relative to the
    original model; or
  - `ff model verify-split: INTEGRITY OK [CANONICAL/INTEGRITY-ONLY]` — the cut was
    verified against its own manifest only (verify-split run without `--source`). This
    is the correct, expected success for a cut-only tree that ships no source `.gguf`:
    it proves the copied set is internally intact, but not that it is complete relative
    to the original. Getting `INTEGRITY OK` in that mode is a pass, not a failure;
- `ff yaml validate: OK` and a written `meta-package.yaml`;
- `ff-worker: serving Node 'worker-0' (box 'same-box')`;
- `ff swarm describe` and `ff wip doctor` exit 0;
- each used frontend prints `plan ACCEPTED`;
- `/health` returns `{"status":"ok"}` and `/v1/chat/completions` returns a non-empty choice;
- chat `/` contains `Speedwagon v0.1 powered by llama.cpp` and `GET /llama-chat/` returns 404; and
- shutdown leaves no sockets under this run's `IPC_DIR`.

When one is missing:

1. Read the first fail-fast line, not only the last line of a long load log.
2. Confirm `FF_META_PACKAGE` is set to this run's
   `deployment-package/meta-package.yaml` in the worker and frontend terminals.
3. Re-run `ff model verify-split --manifest "$MANIFEST" --source "$SOURCE"` for a
   source/hash/ID error; never repair a manifest by hand.
4. Re-run `ff worker diagnose-bindings --from-swarm "$SWARM" --as worker-0` for a
   shard or native-library binding error.
5. If a frontend reports `prerequisites not met` or exits 3, wait for the worker's
   `serving Node` marker, then run `ff swarm describe` before retrying.
6. If `_ff_llama-server` is missing, re-run the single configure and build in section 2.
   The `llama-ui` archive is empty and network-free by design; there is no upstream
   asset download to retry.
7. For socket, memory, plan, or HTTP details, see
   [troubleshooting.md](troubleshooting.md). For stronger correctness comparison, see
   [verifying-correctness.md](verifying-correctness.md) and [RESULTS.md](../RESULTS.md).

## 13. Stranger-test worksheet

Copy this checklist into the staging record and fill it from your own run. Preserve
raw command output and errors; do not replace observations with expected values.

```text
[ ] repository commit:
[ ] source filename:
[ ] source byte size:
[ ] source SHA-256:
[ ] ff model inspect output saved at:
[ ] source-complete verification output saved at:
[ ] manifest SHA-256:
[ ] dense_head_id:
[ ] expert_bank_id:
[ ] recorded mtp_layers:
[ ] swarm.yaml SHA-256:
[ ] meta-package.yaml SHA-256:
[ ] worker readiness time and log:
[ ] ff swarm describe return code/output:
[ ] ff wip doctor return code/output:
[ ] ff run cli return code/observed output:
[ ] ff run serve health/request return codes and outputs:
[ ] ff run chat health/index return codes and outputs:
[ ] shutdown residue check:
[ ] first unexpected error, exact command, and full stderr:
```
