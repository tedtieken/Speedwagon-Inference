**machine written, not yet human edited**

# Adding workers to a swarm

There are two ways to bring an Expert Box into a swarm. Read this order deliberately:
the **secure path is first and is the recommended default**; LAN discovery is a
convenience that discovers already-configured endpoint candidates without manual host entry, and this
page says so loudly.

---

## The secure, recommended path: SSH keys + explicit endpoints

This is how you should stand up any swarm you care about — a demo, a shared lab, or
anything reachable by a machine you do not fully trust.

1. **Create/verify an SSH key** (outside Speedwagon), e.g. an Ed25519 key. Pin each
   worker's host-key fingerprint in `known_hosts` — **never** use
   `StrictHostKeyChecking=no`.
2. **Bind the worker's REOP sockets to loopback.** In the worker Node's `transport`
   block, bind `management` / `reop` / `preload` to `127.0.0.1` (object form:
   `bind: tcp://127.0.0.1:5556`).
3. **Forward the ports over SSH** from the head:
   ```sh
   ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes \
     -L 15555:127.0.0.1:5555 \
     -L 15556:127.0.0.1:5556 \
     -L 15557:127.0.0.1:5557 worker-host
   ```
4. **Record the endpoints in `swarm.yaml`** — the worker-side loopback `bind` and the
   head-side forwarded-loopback `connect` — using the endpoint object form.
5. **Start the worker and run:**
   ```sh
   ff worker --from-swarm swarm.yaml --as the-reference-workstation-worker
   ff run --swarm swarm.yaml
   ```

SSH authenticates the user **and** the host and protects confidentiality/integrity when
host-key verification is real. **Merely writing a hostname in `swarm.yaml` is not
authentication.** A VPN is an acceptable equivalent operator-managed transport, but this
guide leads with SSH keys.

> **Non-loopback REOP is loud on purpose.** If a worker binds REOP to a non-loopback
> address (`tcp://*`, `0.0.0.0`, or a routable IP), `ff worker` prints a `SECURITY
> WARNING — NON-LOOPBACK REOP BIND` banner. REOP is not authenticated or encrypted; a
> non-loopback bind lets any LAN host connect and read/inject model activations. The
> warning is not suppressible. Prefer a loopback bind reached over an SSH tunnel.

---

## Diagnose a worker before it serves

`ff worker` runs a binding self-check at startup and refuses to start on a provable
misbinding (wrong device/backend, unreadable shards, a bind conflict) — **there is no
silent fallback** (never GPU → CPU, never one GPU index to another). Run it standalone:

```sh
ff worker diagnose-bindings --from-swarm swarm.yaml --as the-reference-workstation-worker        # human
ff worker diagnose-bindings --from-swarm swarm.yaml --as the-reference-workstation-worker --json # machine
```

The report leads with a single `WORKER BINDING CHECK: PASS|FAIL` line, then the
requested-vs-realized backend/device, host/device memory, shard storage, and endpoint
checks, each tagged `pass` / `warn` / `fail` / `unknown`. `unknown` is never rewritten
as `pass`.

---

## Lab LAN only — INSECURE: endpoint-candidate discovery

> ## ⚠ DANGER — this trusts your entire local network
>
> LAN auto-discovery is the **easy path, and it is the insecure path.** Any device on
> the broadcast domain can advertise itself, and discovery/REOP traffic is
> **unauthenticated and unencrypted**. A hostile host can impersonate a worker, send
> compute requests, read model activations, or disrupt the swarm. **Use this only on a
> lab LAN you fully control.** The correct way to add a worker is the SSH-key path
> above. This convenience is booked as security debt (`TD-W2-5`) and does not become a
> default until authenticated discovery ships.

With eyes open, on a trusted LAN, an interactive TTY shows two consent pages. Page 1 defaults
to **Secure via SSH (suggested)** and also offers **Open discovery** and **Learn how to set up
SSH**. Open discovery alone reaches Page 2, where **I understand this could be dangerous,
still yes** is the only affirmative choice and the SSH education escape remains available.
Non-interactive/piped use refuses unless `--insecure-discovery` is explicit; the flag is the
headless consent.

**On each already-configured worker** (after consent, fires the loud warning, then advertises its
configured TCP ports):
```sh
ff worker --from-swarm swarm.yaml --as the-reference-workstation-worker --insecure-discovery
```
Discovery requires advertisable `tcp://HOST:PORT` management, REOP, and preload endpoints and
fails before serving if any is IPC or malformed. Secure workers may continue to use `ipc://` when
discovery is off.

**On the head** — list what is advertising (read-only; admits nothing, writes no file):
```sh
ff discover --insecure-discovery
```
On a multi-homed head or worker, add `--discovery-interface eth0` (or the intended interface's
IPv4 address) to **both** commands; otherwise the kernel route to the multicast group is selected.
Every row is labelled `UNAUTHENTICATED LAN CANDIDATE` with the source address and
last-seen age; identity is unverified. The browser ignores packet-claimed hosts and constructs
candidate endpoints from the datagram source address, on the selected interface's actual subnet.
That blocks an explicit redirect field but **does not prevent source-IP spoofing** and is not
authentication.

This release only lists endpoint candidates. The draft helpers are not connected to the `ff run`
wizard and do not auto-fill, configure, assign, or admit a worker. Any future generated draft must
still pass the normal `swarm.yaml` validator, canonical `describe`, and Builder validation; those
remain the sole admission gate.

What discovery does **not** do in this release:
- It does **not** auto-assign an *unconfigured* empty worker its layer/expert slice, and it does not
  claim true role negotiation. That requires a pre-placement capability schema that does not exist
  yet (`SI-046`); the owning doc author will decide the schema direction.
- It does **not** wire endpoint auto-fill into the production wizard. The current command is a
  read-only candidate lister.
- It is **not** authenticated. A discovered candidate is a hint, not a trusted peer.

The secure fix for all of the above is the SSH-key path at the top of this page.
