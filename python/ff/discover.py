"""todo-2-33 Phase B — head-side LAN discovery roster and unintegrated draft helpers.

SECURITY: every candidate here is an UNAUTHENTICATED LAN CANDIDATE. Discovery finds candidates
only; it never admits one. Connect endpoints use the datagram source address rather than a
packet-claimed host, which blocks an explicit third-party redirect field. It does **not** prevent
source-IP spoofing. Per-interface on-link filtering narrows that unauthenticated trust surface but
is not sender authentication. Canonical ``describe`` + Builder remain the sole admission gate.

``negotiate_draft_swarm`` and ``validate_draft`` have no LAN-discovery-derived production
caller; the separate ``ff swarm generate`` path uses them with explicit operator-supplied endpoints.
They are not a shipped discovery wizard, auto-fill, or role-negotiation path (SI-046). No plan is
built from UDP content.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from ff_worker.discovery import (
    CANDIDATE_EXPIRY_S,
    MAX_CANDIDATES,
    MAX_RETIRED_BOOT_IDS,
    Advert,
    DiscoveryReject,
    decode_advert,
    is_on_link,
)


@dataclass
class Candidate:
    """A live, UNAUTHENTICATED LAN candidate. ``worker_instance_id`` is a dedupe id only —
    identity is unverified until authenticated discovery (TD-W2-5, Phase D)."""

    advert: Advert
    first_seen: float
    last_seen: float

    @property
    def source_ip(self) -> str:
        return self.advert.source_ip

    @property
    def instance_id(self) -> str:
        return self.advert.worker_instance_id

    def age(self, now: float) -> float:
        return now - self.last_seen

    def label(self, now: float) -> str:
        a = self.advert
        return (
            f"UNAUTHENTICATED LAN CANDIDATE  {a.source_ip}  state={a.state}  "
            f"last-seen={self.age(now):.1f}s ago  reop={a.reop_endpoint}  (identity UNVERIFIED)"
        )


@dataclass
class _RosterEntry:
    candidate: Candidate
    boot_id: str
    seq: int
    expiry_at: float
    retired_boots: dict[str, float] = field(default_factory=dict)


class CandidateRoster:
    """Filter, expire, deduplicate, and bound unauthenticated discovery candidates.

    Namespace and expiry filters run before capacity admission. Sources must be on one of the
    selected interface subnets; RFC1918/private status alone is insufficient. Retired boot IDs are
    bounded replay tombstones and are never evicted early merely to accept another claimed restart.
    """

    def __init__(
        self,
        *,
        namespace: str = "default",
        on_link_networks=(),
        expiry_s: float = CANDIDATE_EXPIRY_S,
        cap: int = MAX_CANDIDATES,
        retired_boot_cap: int = MAX_RETIRED_BOOT_IDS,
        require_on_link: bool = True,
    ):
        self._namespace = namespace
        self._on_link_networks = tuple(on_link_networks)
        self._expiry_s = expiry_s
        self._cap = cap
        self._retired_boot_cap = retired_boot_cap
        self._require_on_link = require_on_link
        # identity = (namespace, worker_instance_id, source_ip)
        self._by_identity: dict[tuple, _RosterEntry] = {}
        self.rejects: Counter = Counter()

    def _identity(self, advert: Advert):
        return (advert.namespace, advert.worker_instance_id, advert.source_ip)

    def _advert_lifetime(self, advert: Advert) -> float:
        return min(self._expiry_s, advert.expires_ms / 1000.0)

    def ingest_datagram(
        self, data: bytes, source_ip: str, now: Optional[float] = None
    ) -> Optional[Candidate]:
        """Decode and filter one datagram, returning a candidate or dropping-and-counting it."""
        if now is None:
            now = time.monotonic()
        try:
            advert = decode_advert(data, source_ip, now)
        except DiscoveryReject as reject:
            self.rejects[reject.code] += 1
            return None
        return self.ingest(advert, now)

    def ingest(self, advert: Advert, now: Optional[float] = None) -> Optional[Candidate]:
        if now is None:
            now = time.monotonic()

        # Security/load ordering: reject irrelevant traffic without an O(cap) expiry scan. For
        # relevant on-link traffic, reclaim expired slots before considering roster capacity or
        # allocating identity state.
        if advert.namespace != self._namespace:
            self.rejects["namespace"] += 1
            return None
        if self._require_on_link and not is_on_link(advert.source_ip, self._on_link_networks):
            self.rejects["not_on_link"] += 1
            return None
        self.expire(now)

        ident = self._identity(advert)
        entry = self._by_identity.get(ident)
        expiry_at = now + self._advert_lifetime(advert)
        if entry is not None:
            # Retired IDs remain tombstoned for their full expiry window. Purging by time keeps
            # memory bounded without turning a rapid boot-ID cycle into an eviction/replay bypass.
            entry.retired_boots = {
                boot_id: deadline
                for boot_id, deadline in entry.retired_boots.items()
                if deadline > now
            }
            if advert.boot_id == entry.boot_id:
                if advert.seq <= entry.seq:
                    self.rejects["replay"] += 1
                    return None
            else:
                if advert.boot_id in entry.retired_boots:
                    self.rejects["retired_boot_replay"] += 1
                    return None
                if len(entry.retired_boots) >= self._retired_boot_cap:
                    self.rejects["boot_history_full"] += 1
                    return None
                entry.retired_boots[entry.boot_id] = entry.expiry_at

            entry.candidate.advert = advert
            entry.candidate.last_seen = now
            entry.boot_id = advert.boot_id
            entry.seq = advert.seq
            entry.expiry_at = expiry_at
            return entry.candidate

        if len(self._by_identity) >= self._cap:
            self.rejects["overflow"] += 1
            return None
        candidate = Candidate(advert=advert, first_seen=now, last_seen=now)
        self._by_identity[ident] = _RosterEntry(
            candidate=candidate,
            boot_id=advert.boot_id,
            seq=advert.seq,
            expiry_at=expiry_at,
        )
        return candidate

    def expire(self, now: Optional[float] = None) -> int:
        if now is None:
            now = time.monotonic()
        dead = [key for key, entry in self._by_identity.items() if now >= entry.expiry_at]
        for key in dead:
            del self._by_identity[key]
        return len(dead)

    def candidates(self, now: Optional[float] = None) -> list:
        if now is not None:
            self.expire(now)
        # deterministic order: source_ip then instance id (NOT arrival time — spec-v1 §6)
        return sorted(
            (entry.candidate for entry in self._by_identity.values()),
            key=lambda candidate: (candidate.source_ip, candidate.instance_id),
        )


# ── explicit-endpoint draft helpers (not wired to LAN discovery or Phase C) ─────────────────
class NegotiationError(Exception):
    exit_code = 1


def negotiate_draft_swarm(
    candidates: list,
    *,
    model_facts: dict,
    identity: str,
    head_path: str,
    shard_root: str,
    head_box: str = "head",
    safety_note: bool = True,
) -> dict:
    """Build a static ``swarm.yaml`` draft from explicitly supplied candidate objects.

    ``ff swarm generate`` uses this helper with operator-entered endpoints. The LAN discovery
    lister has no production path into it, so this does not claim discovery wizard auto-fill or
    worker role negotiation. A caller still needs canonical validation and, before inference,
    worker configuration, ``describe``, and Builder admission. SI-046 keeps true negotiation
    deferred.
    """
    if not candidates:
        raise NegotiationError("no candidates selected for placement")

    n_layers = int(model_facts["n_layers"])
    n_experts = int(model_facts["n_routed_experts_per_layer"])
    moe_layers = list(model_facts["moe_layers"])
    if not moe_layers:
        raise NegotiationError("model has no MoE layers to intercept")

    k = len(candidates)
    if k > n_experts:
        raise NegotiationError(f"{k} workers but only {n_experts} experts — cannot give each a slice")

    # contiguous, deterministic expert partition across candidates (declaration order)
    ranges = _partition(n_experts, k)

    boxes = [{"name": head_box, "nodes": [{"name": f"{head_box}-head", "role": "head"}]}]
    expert_assignments = []
    for idx, (cand, (lo, hi)) in enumerate(zip(candidates, ranges)):
        a = cand.advert
        box_name = _box_name(a, idx)
        lane_name = f"{box_name}-lane-0-cpu"
        boxes.append(
            {
                "name": box_name,
                "notes": f"discovered (UNAUTHENTICATED LAN candidate {a.source_ip}); "
                         f"instance {a.worker_instance_id[:8]}",
                "nodes": [
                    {
                        "name": f"{box_name}-worker",
                        "role": "worker",
                        "shard_root": shard_root,
                        "transport": {
                            "management": {"bind": "tcp://*:%d" % a.management_port,
                                           "connect": a.management_endpoint},
                            "reop": {"bind": "tcp://*:%d" % a.reop_port, "connect": a.reop_endpoint},
                            "preload": {"bind": "tcp://*:%d" % a.preload_port,
                                        "connect": a.preload_endpoint},
                        },
                        "lanes": [{"name": lane_name, "backend": "pytorch_cpu"}],
                    }
                ],
            }
        )
        expert_assignments.append({"expert_range": [lo, hi], "lane": lane_name})

    rules = []
    moe_set = set(moe_layers)
    for layer in range(n_layers):
        if layer not in moe_set:
            rules.append({"layer": layer, "mode": "dense"})
    rules.append({"layer_ids": sorted(moe_layers), "mode": "intercept", "experts": expert_assignments})

    draft = {
        "swarm_version": 1,
        "schema_version": 0,
        "model": {
            "identity": identity,
            "head_path": head_path,
            "shard_root": shard_root,
            "metadata": {
                "hidden_size": model_facts["hidden_size"],
                "ffn_intermediate_size": model_facts["ffn_intermediate_size"],
                "activation_fn": model_facts["activation_fn"],
                "activation_dtype": model_facts["activation_dtype"],
                "weight_dtype_or_quant": model_facts["weight_dtype_or_quant"],
                "n_layers": n_layers,
                "n_routed_experts_per_layer": n_experts,
                "n_shared_experts_per_layer": model_facts.get("n_shared_experts_per_layer", 0),
                "router_top_k": model_facts["router_top_k"],
                "moe_layers": sorted(moe_layers),
            },
        },
        "boxes": boxes,
        "placement": {"rules": rules},
        "operational": {"reop_timeout_ms": 500, "prefill_local": True},
    }
    if safety_note:
        # A visible, in-file reminder that this draft came from the insecure LAN path.
        draft["_generated_by"] = (
            "ff swarm discover --insecure-discovery — endpoints from UNAUTHENTICATED LAN "
            "candidates; verify each host before you trust it. The secure path is SSH keys."
        )
    return draft


def validate_draft(draft: dict):
    """Round-trip the proposed draft through the REAL swarm validator (spec-v1 §6 step 6).
    Returns the ``ff_swarm`` LoadResult; raises the validator's error on any problem — the
    draft is NEVER admitted without this."""
    from ff_swarm import validate as _validate

    # strip the cosmetic annotation the validator doesn't know about
    clean = {k: v for k, v in draft.items() if not k.startswith("_")}
    return _validate(clean)


def _partition(n: int, k: int):
    """Split range [0, n) into k contiguous inclusive [lo, hi] ranges, as even as possible."""
    base, extra = divmod(n, k)
    out = []
    start = 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        out.append((start, start + size - 1))
        start += size
    return out


def _box_name(advert: Advert, idx: int) -> str:
    ip_tail = advert.source_ip.replace(".", "-").replace(":", "-")
    return f"disc-{ip_tail}-{idx}"
