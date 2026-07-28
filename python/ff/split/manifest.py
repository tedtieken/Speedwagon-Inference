"""Deterministic canonical manifest and identity helpers (ff-split v0v10)."""

from __future__ import annotations

import hashlib
import json

import yaml

MANIFEST_VERSION = 3
ARTIFACT_CONTRACT = "ff-canonical-cut-v1"
BOUNDARY = "routed-experts-only-v1"

def canonical_json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def compute_role_id(role: str, source_facts: dict) -> str:
    if role not in {"dense_head", "expert_bank"}:
        raise ValueError(f"unknown canonical artifact role {role!r}")
    preimage = {
        "contract": ARTIFACT_CONTRACT,
        "role": role,
        "boundary": BOUNDARY,
        "source": source_facts,
    }
    return "sha256:" + hashlib.sha256(canonical_json(preimage)).hexdigest()


def compute_ids(source_facts: dict) -> tuple[str, str]:
    return (
        compute_role_id("dense_head", source_facts),
        compute_role_id("expert_bank", source_facts),
    )


def pack_source_facts(source_facts: dict) -> dict:
    return {
        "aggregate_sha256": source_facts["aggregate_sha256"],
        "parts": source_facts["parts"],
        "facts": {key: value for key, value in source_facts.items()
                  if key not in {"aggregate_sha256", "parts"}},
    }


def unpack_source_facts(source_block: dict) -> dict:
    return {
        "parts": source_block["parts"],
        "aggregate_sha256": source_block["aggregate_sha256"],
        **source_block["facts"],
    }


def build_manifest(*, dense_head_id: str, expert_bank_id: str,
                   source: dict, head: dict, shards: list) -> dict:
    return {
        "manifest_version": MANIFEST_VERSION,
        "artifact_contract": ARTIFACT_CONTRACT,
        "boundary": BOUNDARY,
        "dense_head_id": dense_head_id,
        "expert_bank_id": expert_bank_id,
        "source": pack_source_facts(source),
        "head": head,
        "shards": sorted(shards, key=lambda item: (item["layer"], item["expert_id"])),
    }


def serialize_manifest(manifest: dict) -> str:
    return yaml.safe_dump(
        manifest,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=120,
    )


def compute_content_id(*_args, **_kwargs):
    raise ValueError(
        "topology-derived content_id was retired by ff-split v0v10; "
        "use dense_head_id and expert_bank_id"
    )


def masked_manifest(_manifest: dict) -> dict:
    raise ValueError(
        "canonical manifests are byte-reproducible and must never be masked"
    )
