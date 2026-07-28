"""Shared helpers for the ff-split test groups (test-plan §"Existing patterns").

Positive inputs come from ff_fixtures (pinned, deterministic); negative/doctored
inputs are built test-locally here with gguf-py — ff_fixtures itself is never
modified (arch §2). ``render_swarm`` reuses ff_fixtures' swarm emitter for the
positive fixtures; ``write_swarm_dict`` / ``build_gguf`` cover the rest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

import gguf

from ff_fixtures.swarm import PROFILE_SINGLE, build_swarm_dict, write_swarm_yaml
from ff.split import split


def render_swarm(spec, workdir, source, head, out, profile=PROFILE_SINGLE) -> Path:
    sw = Path(workdir) / "swarm.yaml"
    write_swarm_yaml(spec, profile, sw, full_model_path=str(source),
                     head_path=str(head), shard_root=str(out))
    return sw


def swarm_dict(spec, source, head, out, profile=PROFILE_SINGLE) -> dict:
    return build_swarm_dict(spec, profile, full_model_path=str(source),
                            head_path=str(head), shard_root=str(out))


def write_swarm_dict(d: dict, path) -> Path:
    p = Path(path)
    p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def do_split(spec, source, workdir, *, profile=PROFILE_SINGLE, prefill_local=None, **kw):
    """Split a positive fixture into ``workdir`` and return (res, swarm, head, out)."""
    workdir = Path(workdir)
    out = workdir / "out"
    out.mkdir(parents=True, exist_ok=True)
    head = out / "head.gguf_ff"
    sw = render_swarm(spec, workdir, source, head, out, profile)
    # Canonical splitting is source-only.  Keep returning the rendered swarm so
    # deployment/meta-package tests can reuse it, but it is not a writer input.
    if prefill_local not in (None, False):
        kw["prefill_local"] = prefill_local
    res = split(source=source, out_dir=out, **kw)
    return res, sw, head, out


def compat_split(*, source, out_dir, head_out=None, **retired):
    """Migrate older non-artifact tests onto the canonical writer.

    Topology arguments are intentionally ignored here (test fixture plumbing only).
    When an older runtime fixture needs a deployment head path, expose the one
    canonical head through a symlink rather than producing another head artifact.
    """
    retired.pop("swarm_path", None)
    retired.pop("prefill_local", None)
    result = split(source=source, out_dir=out_dir, **retired)
    if head_out is not None:
        deployment_head = Path(head_out)
        if deployment_head.resolve(strict=False) != result.head_path.resolve(strict=False):
            deployment_head.parent.mkdir(parents=True, exist_ok=True)
            deployment_head.symlink_to(result.head_path)
    return result


# -- test-local GGUF builder (negatives / dense-layer / bogus markers) ---------


def build_gguf(path, *, arch="qwen3moe", n_layers=3, n_experts=4, top_k=2,
               hidden=32, n_ff=32, dense_layers=(), bogus_exps_layer=None,
               partial_expert_count=None, mtp_block=False, scale_sidecar_layer=None,
               ungated_layer=None, pattern_a=False, with_bias=False,
               bias_components=("gate", "up", "down"), with_router_bias=False,
               ungated_all=False, exp_probs_b=False, moe_latent_size=None,
               gate_on_ungated_layer=None, fused_exps_layer=None, seed=0,
               omit_kvs=(), endianess=None, shared_experts=False,
               shared_count_kv=None, shared_ff=None, shared_layers=None,
               shared_components=("gate_inp", "gate", "up", "down"),
               shared_indices=None, shared_shape_overrides=None) -> Path:
    """Write a minimal MoE GGUF (Pattern B, F16 experts) with just the KVs the
    §9 cross-check reads. ``n_layers`` is the TRUNK (MoE) block count. Options
    carve out the negative / topology cases:

      * ``dense_layers`` — those layers get plain ffn_{gate,up,down} (no experts,
        no router) instead of MoE tensors.
      * ``bogus_exps_layer`` — add a ``blk.L.ffn_bogus_exps.weight`` (an MoE marker
        that does not classify -> stale-mapping branch).
      * ``partial_expert_count`` — emit only this many per-expert (Pattern A)
        tensors on the MoE layers instead of a packed tensor (incomplete set ->
        coverage branch when < n_experts).
      * ``mtp_block`` (T24 inc-2 / T-7 rider) — append ONE trailing NextN/MTP block
        at index ``n_layers`` (so block_count == n_layers+1): its own MoE FFN +
        router + attn_norm PLUS ``blk.N.nextn.*`` tensors, and set
        ``<arch>.nextn_predict_layers = 1``. The split's evidence-based detector
        (``run._detect_mtp_layers``) picks it up via the nextn.* names.
      * ``scale_sidecar_layer`` (axis-5 pin) — add a ``blk.L.ffn_up_exps.scale``
        per-expert scale sidecar tensor (an ``_exps`` marker that does NOT classify
        -> stale-mapping branch).
      * ``ungated_layer`` (axis-2 pin) — emit only up/down routed experts on this
        layer (no gate_exps). ungated is now an ACCEPTED layout (2-20b).
      * ``ungated_all`` (2-20b) — every MoE layer is ungated (up/down only, no gate);
        a nemotron_h_moe-shaped source. Combine with ``arch="nemotron_h_moe"``.
      * ``exp_probs_b`` (2-20b) — add the nemotron router bias ``blk.L.exp_probs_b.bias``
        (head-side; never a routed sidecar), to exercise its head-side classification.
      * ``moe_latent_size`` (2-20b, SI-026) — set ``<arch>.moe_latent_size`` to force the
        seam-width fail-closed (a latent expert width != the seam width).
      * ``gate_on_ungated_layer`` (2-20b negative) — emit a stray gate_exps on an otherwise
        ungated layer: the layer then classifies as gated_separate, tripping the arch's
        activation↔layout legality check for a relu² arch (malformed source).
      * ``pattern_a`` — emit the FULL per-expert (Pattern A) weight set (0..n_experts-1)
        on every MoE layer instead of one packed Pattern-B tensor per component.
      * ``with_bias`` (SI-023) — emit routed-expert BIAS tensors alongside the weights,
        matching the storage pattern: Pattern B packed ``blk.L.ffn_{comp}_exps.bias``
        (outer n_experts dim) or Pattern A per-expert ``blk.L.ffn_{comp}_exps.M.bias``.
        Exercises the weight-vs-bias distinct-role rule (the try_suffixes collapse).
      * ``omit_kvs`` (2-17a review-1 F1) — hparam KV name SUFFIXES (e.g.
        ``("embedding_length",)``) to NOT write: a valid MoE container missing a
        required source fact, for the ff-inspect missing-KV fail-loud negative.
      * ``endianess`` (2-17a review-1 F3) — a ``gguf.GGUFEndian`` to write the file
        in (default LITTLE); BIG exercises the opposite-endian read fallback.
      * ``shared_experts`` / related kwargs — emit the compact b9867 unindexed
        shared-FFN contract (or explicit mutation: selected layers/components/indexes)
        used by the Qwen3.5 real-inventory regression tests. ``shared_count_kv`` is
        independent so missing and conflicting metadata are both expressible.
    """
    path = Path(path)
    rng = np.random.default_rng(seed)
    wkw = {} if endianess is None else {"endianess": endianess}
    w = gguf.GGUFWriter(path, arch, **wkw)
    block_count = n_layers + (1 if mtp_block else 0)

    def kv_u32(suffix, value):
        if suffix not in omit_kvs:
            w.add_uint32(f"{arch}.{suffix}", value)

    kv_u32("block_count", block_count)
    kv_u32("embedding_length", hidden)
    kv_u32("expert_feed_forward_length", n_ff)
    kv_u32("expert_count", n_experts)
    kv_u32("expert_used_count", top_k)
    if shared_count_kv is not None:
        kv_u32("expert_shared_count", shared_count_kv)
    shared_ff = n_ff if shared_ff is None else shared_ff
    if shared_experts:
        kv_u32("expert_shared_feed_forward_length", shared_ff)
    if mtp_block:
        w.add_uint32(f"{arch}.nextn_predict_layers", 1)
    if moe_latent_size is not None:
        w.add_uint32(f"{arch}.moe_latent_size", moe_latent_size)

    def f16(name, shape):
        w.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float16))

    # per-component intermediate/output widths for weight (2D) and bias (1D) tensors.
    _wshape = {"gate": (n_ff, hidden), "up": (n_ff, hidden), "down": (hidden, n_ff)}
    _bwidth = {"gate": n_ff, "up": n_ff, "down": hidden}

    def routed_component(p, comp):
        """Emit one routed-expert component's weight (+ optional bias) tensors,
        Pattern A (per-expert) or Pattern B (packed), per ``pattern_a``/``with_bias``."""
        exps = f"{p}.ffn_{comp}_exps"
        emit_bias = with_bias and comp in bias_components
        if pattern_a:
            for m in range(n_experts):
                f16(f"{exps}.{m}.weight", _wshape[comp])
                if emit_bias:
                    f16(f"{exps}.{m}.bias", (_bwidth[comp],))
        else:
            f16(f"{exps}.weight", (n_experts, *_wshape[comp]))
            if emit_bias:
                f16(f"{exps}.bias", (n_experts, _bwidth[comp]))

    def moe_ffn(p, *, gate=True):
        f16(f"{p}.ffn_gate_inp.weight", (n_experts, hidden))
        if gate:
            f16(f"{p}.ffn_gate_exps.weight", (n_experts, n_ff, hidden))
        f16(f"{p}.ffn_up_exps.weight", (n_experts, n_ff, hidden))
        f16(f"{p}.ffn_down_exps.weight", (n_experts, hidden, n_ff))

    shared_layer_set = (
        set(range(n_layers)) if shared_layers is None else set(shared_layers))

    def shared_ffn(p):
        indexes = (None,) if shared_indices is None else tuple(shared_indices)
        shapes = {
            "gate_inp": (hidden,),
            "gate": (shared_ff, hidden),
            "up": (shared_ff, hidden),
            "down": (hidden, shared_ff),
        }
        shapes.update(shared_shape_overrides or {})
        for component in shared_components:
            for index in indexes:
                suffix = "" if index is None else f".{index}"
                f16(f"{p}.ffn_{component}_shexp{suffix}.weight", shapes[component])

    for L in range(n_layers):
        p = f"blk.{L}"
        f16(f"{p}.attn_norm.weight", (hidden,))
        if L in dense_layers:
            f16(f"{p}.ffn_gate.weight", (n_ff, hidden))
            f16(f"{p}.ffn_up.weight", (n_ff, hidden))
            f16(f"{p}.ffn_down.weight", (hidden, n_ff))
            continue
        if shared_experts and L in shared_layer_set:
            shared_ffn(p)
        f16(f"{p}.ffn_gate_inp.weight", (n_experts, hidden))
        if with_router_bias:
            # gpt-oss ships a router-side bias (ffn_gate_inp.bias); it is head-side
            # only and must NOT count as a second router gate (v9 §3.2 / §6.1 item 6).
            f16(f"{p}.ffn_gate_inp.bias", (n_experts,))
        if exp_probs_b:
            # nemotron_h_moe ships blk.L.exp_probs_b.bias (router-side sigmoid bias);
            # head-side only, never a routed sidecar (classifies to head_tensors).
            f16(f"{p}.exp_probs_b.bias", (n_experts,))
        if fused_exps_layer == L:
            # 2-20c: a carry-fused gate+up expert tensor [n_e, 2*n_ff, hidden] (+ down, no
            # separate gate/up). Classifies as gated_fused ONLY on a fused-allowlisted arch;
            # on any other arch it trips the classifier's `fused` reject branch.
            f16(f"{p}.ffn_gate_up_exps.weight", (n_experts, 2 * n_ff, hidden))
            f16(f"{p}.ffn_down_exps.weight", (n_experts, hidden, n_ff))
            continue
        if bogus_exps_layer == L:
            f16(f"{p}.ffn_bogus_exps.weight", (n_experts, n_ff, hidden))
        if scale_sidecar_layer == L:
            f16(f"{p}.ffn_up_exps.scale", (n_experts,))
        if ungated_all or ungated_layer == L:
            # up/down only, NO gate_exps -> the ungated layout (2-20b).
            f16(f"{p}.ffn_up_exps.weight", (n_experts, n_ff, hidden))
            f16(f"{p}.ffn_down_exps.weight", (n_experts, hidden, n_ff))
            if gate_on_ungated_layer == L:
                # a stray gate on an ungated layer -> classifies gated_separate (malformed
                # for a relu² arch; the activation↔layout legality check rejects it).
                f16(f"{p}.ffn_gate_exps.weight", (n_experts, n_ff, hidden))
            continue
        if partial_expert_count is not None:
            for m in range(partial_expert_count):
                f16(f"{p}.ffn_gate_exps.{m}.weight", (n_ff, hidden))
                f16(f"{p}.ffn_up_exps.{m}.weight", (n_ff, hidden))
                f16(f"{p}.ffn_down_exps.{m}.weight", (hidden, n_ff))
        else:
            for comp in ("gate", "up", "down"):
                routed_component(p, comp)

    if mtp_block:
        # Trailing NextN/MTP head block (index n_layers): its OWN MoE FFN + router +
        # attn_norm PLUS the nextn.* draft-head tensors. Head-LOCAL; never split.
        N = n_layers
        p = f"blk.{N}"
        f16(f"{p}.attn_norm.weight", (hidden,))
        moe_ffn(p, gate=True)
        f16(f"{p}.nextn.eh_proj.weight", (hidden, 2 * hidden))
        f16(f"{p}.nextn.enorm.weight", (hidden,))
        f16(f"{p}.nextn.hnorm.weight", (hidden,))
        f16(f"{p}.nextn.shared_head_norm.weight", (hidden,))

    w.write_header_to_file(path)
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def minimal_metadata(*, hidden=32, n_ff=32, n_layers=3, n_experts=4, top_k=2,
                     n_shared=0, weight="f16", moe_layers=None) -> dict:
    return {
        "hidden_size": hidden,
        "ffn_intermediate_size": n_ff,
        "activation_fn": "silu",
        "activation_dtype": "fp16",
        "weight_dtype_or_quant": weight,
        "n_layers": n_layers,
        "n_routed_experts_per_layer": n_experts,
        "n_shared_experts_per_layer": n_shared,
        "router_top_k": top_k,
        "moe_layers": moe_layers if moe_layers is not None else list(range(n_layers)),
    }


def intercept_swarm(source, head, out, *, meta, intercept_layers) -> dict:
    """A hand-built swarm intercepting exactly ``intercept_layers`` (each an MoE
    layer of the source), single lane. For hand-built ``build_gguf`` sources that
    are not ff_fixtures (e.g. the T-7 MTP source). ``meta['moe_layers']`` must be
    the classifier's trunk MoE layers."""
    n_experts = meta["n_routed_experts_per_layer"]
    lane = "ic-lane-0"
    worker = {
        "name": "ic-worker-0", "role": "worker",
        "transport": {
            "management": "ipc:///tmp/ff/ic/m.sock",
            "reop": "ipc:///tmp/ff/ic/r.sock",
            "preload": "ipc:///tmp/ff/ic/p.sock",
        },
        "lanes": [{"name": lane, "backend": "pytorch_cpu", "num_threads": 4}],
    }
    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": "mtp-fixture@f16",
            "full_model_path": str(source),
            "head_path": str(head),
            "shard_root": str(out),
            "metadata": meta,
        },
        "boxes": [{"name": "ic-box", "nodes": [{"name": "ic-head", "role": "head"}, worker]}],
        "placement": {"rules": [
            {"layer": L, "mode": "intercept",
             "experts": [{"expert_range": [0, n_experts - 1], "lane": lane}]}
            for L in intercept_layers
        ]},
        "operational": {"prefill_local": False},
    }


def dense_layer_swarm(source, head, out, *, meta) -> dict:
    """A hand-built swarm for the dense-layer fixture: layer 0 dense, layers 1..N
    intercept, single lane (moe_layers = [1..N-1])."""
    n_layers = meta["n_layers"]
    n_experts = meta["n_routed_experts_per_layer"]
    lane = "dl-lane-0"
    worker = {
        "name": "dl-worker-0", "role": "worker",
        "transport": {
            "management": "ipc:///tmp/ff/dl/m.sock",
            "reop": "ipc:///tmp/ff/dl/r.sock",
            "preload": "ipc:///tmp/ff/dl/p.sock",
        },
        "lanes": [{"name": lane, "backend": "pytorch_cpu", "num_threads": 4}],
    }
    return {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": "dense-fixture@f16",
            "full_model_path": str(source),
            "head_path": str(head),
            "shard_root": str(out),
            "metadata": meta,
        },
        "boxes": [{"name": "dl-box", "nodes": [{"name": "dl-head", "role": "head"}, worker]}],
        "placement": {"rules": [
            {"layer": 0, "mode": "dense"},
            {"layer_range": [1, n_layers - 1], "mode": "intercept",
             "experts": [{"expert_range": [0, n_experts - 1], "lane": lane}]},
        ]},
        "operational": {"prefill_local": False},
    }
