"""Canonical head and expert-shard writers (ff-split v0v10)."""

from __future__ import annotations

from dataclasses import dataclass

from gguf import GGUFWriter
from gguf.constants import GGUFValueType, Keys

from .classify import weight_order
from .gguf_io import FFHeadWriter, copy_source_kvs
from .manifest import ARTIFACT_CONTRACT

# Writers emit ONLY the new namespace (SI-056 write-new / read-both). The dual
# reader in ``namespace.py`` still accepts legacy ``frankenfence.*`` artifacts.
FF = "speedwagon."
SCHEMA_VERSION = 2
SHARD_SCHEMA_VERSION = 2
_ZERO_ID = "sha256:" + "0" * 64


@dataclass
class WriteContext:
    arch: str
    dense_head_id: str = _ZERO_ID
    expert_bank_id: str = _ZERO_ID
    source_sha256: str = ""
    weight_dtype_or_quant: str = ""
    hidden_size: int = 0
    ffn_intermediate_size: int = 0
    activation_fn: str = ""
    source_alignment: int | None = None
    n_layers: int = 0
    mtp_layers: list | None = None
    # Accepted for source compatibility with old unit helpers; never serialized.
    split_id: str | None = None
    ff_split_version: str | None = None
    gguf_py_version: str | None = None
    source_model_identity: str | None = None
    swarm_yaml_sha256: str | None = None


def _add_u32_array(writer, key, values) -> None:
    if values:
        writer.add_key_value(key, list(values), GGUFValueType.ARRAY,
                             sub_type=GGUFValueType.UINT32)


def _add_str_array(writer, key, values) -> None:
    if values:
        writer.add_array(key, list(values))


def _common_ids(writer, ctx: WriteContext) -> None:
    writer.add_string(FF + "artifact_contract", ARTIFACT_CONTRACT)
    writer.add_string(FF + "dense_head_id", ctx.dense_head_id)
    writer.add_string(FF + "expert_bank_id", ctx.expert_bank_id)
    writer.add_string(FF + "source_sha256", ctx.source_sha256)
    writer.add_string(FF + "weight_dtype_or_quant", ctx.weight_dtype_or_quant)


def write_head(path, reader, plan, ctx: WriteContext) -> dict:
    by_name = {tensor.name: tensor for tensor in reader.tensors}
    writer = FFHeadWriter(path, ctx.arch)

    # Source KVs are copied verbatim except all inherited namespace keys (both
    # speedwagon.* and legacy frankenfence.* are stripped — see copy_source_kvs).
    copy_source_kvs(reader, writer, ctx.arch)
    writer.add_uint32(FF + "schema_version", SCHEMA_VERSION)
    writer.add_string(FF + "file_kind", "head_ghost")
    _common_ids(writer, ctx)
    _add_str_array(writer, FF + "ghost_tensor_names", plan.ghost_names)
    _add_u32_array(writer, FF + "ghost_tensor_layers", sorted(set(plan.ghost_layers)))
    n_layers = ctx.n_layers or reader.get_field(_llm(ctx.arch, "BLOCK_COUNT")).contents()
    writer.add_uint32(FF + "n_layers", n_layers)
    _add_u32_array(writer, FF + "mtp_layers", ctx.mtp_layers or [])

    for name in plan.head_real_names:
        tensor = by_name[name]
        writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
    for name in plan.ghost_names:
        tensor = by_name[name]
        writer.add_ghost(
            name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes,
            raw_dtype=tensor.tensor_type,
        )

    writer.write_header_to_file(path)
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "real_tensor_count": len(plan.head_real_names),
        "ghost_tensor_count": len(plan.ghost_names),
    }


def write_shard(path, classification, plan, layer: int, expert_id: int,
                ctx: WriteContext) -> None:
    layout = classification.layer_layout(layer)
    writer = GGUFWriter(path, ctx.arch)
    if ctx.source_alignment is not None:
        writer.add_custom_alignment(ctx.source_alignment)

    writer.add_uint32(FF + "shard_schema_version", SHARD_SCHEMA_VERSION)
    writer.add_string(FF + "ffn_layout", layout)
    writer.add_string(FF + "file_kind", "expert_shard")
    _common_ids(writer, ctx)
    writer.add_uint32(FF + "layer_idx", layer)
    writer.add_uint32(FF + "expert_id", expert_id)
    writer.add_uint32(FF + "hidden_size", ctx.hidden_size)
    writer.add_uint32(FF + "ffn_intermediate_size", ctx.ffn_intermediate_size)
    writer.add_string(FF + "activation_fn", ctx.activation_fn)

    groups = classification.routed[layer]
    for component in weight_order(layout):
        group = groups[component]
        writer.add_tensor(
            f"ffn_{component}", group.expert_tensor(expert_id),
            raw_dtype=group.ggml_type(),
        )

    bias_groups = classification.routed_bias.get(layer, {})
    for component in weight_order(layout):
        group = bias_groups.get(component)
        if group is not None:
            writer.add_tensor(
                f"ffn_{component}_bias", group.expert_tensor(expert_id),
                raw_dtype=group.ggml_type(),
            )

    writer.write_header_to_file(path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _llm(arch: str, attr: str) -> str:
    return getattr(Keys.LLM, attr).format(arch=arch)
