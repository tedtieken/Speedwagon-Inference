"""ff42_negatives — build the group-4.2 rejection fixtures by MUTATING real
ff-split head files (test-plan §A2).

Every negative is derived from a *valid* ``ff split`` head so that everything
except the single injected defect stays conformant — synthesis-from-scratch
risks tripping an unintended branch (lesson-13). The mutation engine is a
byte-level GGUF header rewriter: it re-parses the KV + tensor-info sections,
applies one surgical change, and re-appends the ORIGINAL tensor-data blob
verbatim. Because tensor-info offsets are stored relative to the data-section
start, KV-size changes never disturb the data — the blob is padded to alignment
and copied through unchanged. This subsumes the two "byte-splice at equal
length" cases the test-plan calls out (N10 invalid UTF-8, N13 misaligned offset)
as ordinary KV / tensor-info edits.

NOT built here (they come straight from ``ff split`` or a trivial copy): the
positive head_ghost / head_prefill_local heads, the raw source .gguf, the
stray-keys .gguf, and the .gguf-extension-with-valid-kind copy. Those are
assembled by scripts/gen_ff42_artifacts.sh / the F-helpers below.

Never imports the C++ side; never uses stock ``GGUFReader`` (it cannot open a
head_ghost file).
See ffseam _sahltt/IMPLEMENTATION_DECISIONS.md D-041 (4.2 artifact harness).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

GGUF_MAGIC = 0x46554747

# GGUF value-type enum (gguf.constants.GGUFValueType).
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)

_SCALAR_FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
               F32: "<f", U64: "<Q", I64: "<q", F64: "<d"}
_SCALAR_SIZE = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4,
                U64: 8, I64: 8, F64: 8, BOOL: 1}


class KV:
    __slots__ = ("key", "vtype", "value", "itype")

    def __init__(self, key, vtype, value, itype=None):
        self.key = key
        self.vtype = vtype
        self.value = value      # python scalar/str/bytes/list
        self.itype = itype      # element type when vtype == ARRAY


class TI:
    __slots__ = ("name", "dims", "ggml_type", "offset")

    def __init__(self, name, dims, ggml_type, offset):
        self.name = name        # bytes (kept raw so N10 can inject invalid UTF-8)
        self.dims = dims        # list[int]
        self.ggml_type = ggml_type
        self.offset = offset    # relative to data-section start


class Head:
    """Parsed GGUF: header + KV list + tensor-info list + verbatim data blob."""

    def __init__(self):
        self.version = 3
        self.kvs: list[KV] = []
        self.tis: list[TI] = []
        self.alignment = 32
        self.data = b""         # everything from the (padded) data-section start

    # -- parse ---------------------------------------------------------------
    @classmethod
    def load(cls, path) -> "Head":
        b = Path(path).read_bytes()
        h = cls()
        o = 0

        def u32(off):
            return struct.unpack_from("<I", b, off)[0]

        def u64(off):
            return struct.unpack_from("<Q", b, off)[0]

        if u32(0) != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic")
        o = 4
        h.version = u32(o); o += 4
        tensor_count = u64(o); o += 8
        kv_count = u64(o); o += 8

        def read_str(off):
            n = u64(off); off += 8
            return b[off:off + n], off + n

        def read_value(off, vt):
            if vt == STRING:
                s, off = read_str(off)
                return s, off  # keep bytes
            if vt == BOOL:
                return bool(b[off]), off + 1
            if vt == ARRAY:
                it = u32(off); off += 4
                n = u64(off); off += 8
                vals = []
                for _ in range(n):
                    v, off = read_value(off, it)
                    vals.append(v)
                return (it, vals), off
            sz = _SCALAR_SIZE[vt]
            v = struct.unpack_from(_SCALAR_FMT[vt], b, off)[0]
            return v, off + sz

        for _ in range(kv_count):
            key, o = read_str(o)
            vt = u32(o); o += 4
            val, o = read_value(o, vt)
            if vt == ARRAY:
                it, vals = val
                h.kvs.append(KV(key.decode("utf-8"), ARRAY, vals, itype=it))
            else:
                h.kvs.append(KV(key.decode("utf-8"), vt, val))

        for _ in range(tensor_count):
            name, o = read_str(o)
            nd = u32(o); o += 4
            dims = [u64(o + 8 * j) for j in range(nd)]
            o += 8 * nd
            gt = u32(o); o += 4
            off_t = u64(o); o += 8
            h.tis.append(TI(name, dims, gt, off_t))

        # alignment from general.alignment KV (default 32).
        for kv in h.kvs:
            if kv.key == "general.alignment" and kv.vtype == U32:
                h.alignment = int(kv.value)
                break
        pad = o % h.alignment
        data_start = o + (h.alignment - pad if pad else 0)
        h.data = b[data_start:]
        return h

    # -- serialize -----------------------------------------------------------
    def _pack_str(self, s: bytes) -> bytes:
        return struct.pack("<Q", len(s)) + s

    def _pack_value(self, vt, val, itype=None) -> bytes:
        if vt == STRING:
            s = val if isinstance(val, bytes) else str(val).encode("utf-8")
            return self._pack_str(s)
        if vt == BOOL:
            return struct.pack("<B", 1 if val else 0)
        if vt == ARRAY:
            out = struct.pack("<I", itype) + struct.pack("<Q", len(val))
            for e in val:
                out += self._pack_value(itype, e)
            return out
        return struct.pack(_SCALAR_FMT[vt], val)

    def save(self, path) -> Path:
        out = bytearray()
        out += struct.pack("<I", GGUF_MAGIC)
        out += struct.pack("<I", self.version)
        out += struct.pack("<Q", len(self.tis))
        out += struct.pack("<Q", len(self.kvs))
        for kv in self.kvs:
            out += self._pack_str(kv.key.encode("utf-8"))
            out += struct.pack("<I", kv.vtype)
            out += self._pack_value(kv.vtype, kv.value, kv.itype)
        for ti in self.tis:
            out += self._pack_str(ti.name)
            out += struct.pack("<I", len(ti.dims))
            for d in ti.dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<I", ti.ggml_type)
            out += struct.pack("<Q", ti.offset)
        pad = len(out) % self.alignment
        if pad:
            out += b"\x00" * (self.alignment - pad)
        out += self.data
        p = Path(path)
        p.write_bytes(bytes(out))
        return p

    # -- mutation helpers ----------------------------------------------------
    def get_kv(self, key):
        for kv in self.kvs:
            if kv.key == key:
                return kv
        return None

    def del_kv(self, key):
        self.kvs = [kv for kv in self.kvs if kv.key != key]

    def set_kv(self, key, vtype, value, itype=None):
        for kv in self.kvs:
            if kv.key == key:
                kv.vtype, kv.value, kv.itype = vtype, value, itype
                return
        self.kvs.append(KV(key, vtype, value, itype))

    def ghost_names(self) -> list[bytes]:
        kv = self.get_kv("speedwagon.ghost_tensor_names")
        return list(kv.value) if kv else []

    def n_layers(self) -> int:
        kv = self.get_kv("speedwagon.n_layers")
        return int(kv.value) if kv else 0

    def find_ti(self, name_bytes):
        for ti in self.tis:
            if ti.name == name_bytes:
                return ti
        return None


K = "speedwagon."


def _real_tensor_name(head: Head) -> bytes:
    """A REAL (non-ghost) tensor name present in the tensor-info table."""
    ghosts = set(head.ghost_names())
    for ti in head.tis:
        if ti.name not in ghosts:
            return ti.name
    raise AssertionError("no real tensor found")


def build_negatives(head_ghost: Path, head_prefill: Path, shexp_ghost: Path,
                    outdir: Path) -> dict:
    """Write all N-fixtures; return {ctest_id: (relpath, expected_branch)}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, tuple[str, str]] = {}

    def emit(fid, fname, mutate_fn, expected_branch, base=head_ghost):
        h = Head.load(base)
        mutate_fn(h)
        p = outdir / fname
        h.save(p)
        manifest[fid] = (fname, expected_branch)

    # N1 — .gguf_ff with file_kind stripped.
    def n1(h): h.del_kv(K + "file_kind")
    emit("N1", "n01_kind_missing.gguf_ff", n1, "file_kind_missing")

    # N3 — unknown future file_kind.
    def n3(h): h.set_kv(K + "file_kind", STRING, b"head_v2_future")
    emit("N3", "n03_kind_unknown.gguf_ff", n3, "file_kind_unknown")

    # N5 — file_kind as u32 (wrong type).
    def n5(h): h.set_kv(K + "file_kind", U32, 7)
    emit("N5", "n05_kind_wrong_type.gguf_ff", n5, "file_kind_wrong_type")

    # N6 — schema_version 999.
    def n6(h): h.set_kv(K + "schema_version", U32, 999)
    emit("N6", "n06_schema_999.gguf_ff", n6, "schema_version_unsupported")

    # N6b — schema 999 AND a duplicate ghost name (probe: 2b before 2c).
    def n6b(h):
        h.set_kv(K + "schema_version", U32, 999)
        kv = h.get_kv(K + "ghost_tensor_names")
        kv.value.append(kv.value[0])
    emit("N6b", "n06b_schema_first.gguf_ff", n6b, "schema_version_unsupported")

    # N7 — schema_version stripped.
    def n7(h): h.del_kv(K + "schema_version")
    emit("N7", "n07_schema_missing.gguf_ff", n7, "schema_version_wrong_type")

    # Canonical contract/role-ID all-or-nothing reader gates (ghost v0v7 §5).
    def n22(h): h.set_kv(K + "artifact_contract", STRING, b"ff-canonical-cut-v999")
    emit("N22", "n22_contract_unknown.gguf_ff", n22, "canonical_contract_unknown")

    def n23(h): h.del_kv(K + "dense_head_id")
    emit("N23", "n23_dense_id_missing.gguf_ff", n23, "canonical_dense_head_id")

    def n24(h): h.set_kv(K + "expert_bank_id", U32, 7)
    emit("N24", "n24_bank_id_wrong_type.gguf_ff", n24, "canonical_expert_bank_id")

    def n25(h): h.set_kv(K + "file_kind", STRING, b"head_prefill_local")
    emit("N25", "n25_canonical_prefill.gguf_ff", n25, "canonical_role_mismatch")

    def n26(h): h.del_kv(K + "artifact_contract")
    emit("N26", "n26_ids_without_contract.gguf_ff", n26, "canonical_legacy_mixed")

    # N8 — ghost_tensor_names as array<u32>.
    def n8(h): h.set_kv(K + "ghost_tensor_names", ARRAY, [0, 1, 2], itype=U32)
    emit("N8", "n08_names_wrong_type.gguf_ff", n8, "ghost_names_wrong_type")

    # N8b — ghost_tensor_layers as array<string> (wrong element type).
    def n8b(h): h.set_kv(K + "ghost_tensor_layers", ARRAY, [b"1", b"2"], itype=STRING)
    emit("N8b", "n08b_layers_wrong_type.gguf_ff", n8b, "ghost_layers_wrong_type")

    # N9 — one ghost name duplicated.
    def n9(h):
        kv = h.get_kv(K + "ghost_tensor_names")
        kv.value.append(kv.value[0])
    emit("N9", "n09_duplicate_name.gguf_ff", n9, "ghost_names_duplicate")

    # N10 — byte-spliced invalid UTF-8 in a ghost name (equal length).
    def n10(h):
        kv = h.get_kv(K + "ghost_tensor_names")
        bad = bytearray(kv.value[0])
        bad[0] = 0xFF  # 0xFF is never a valid UTF-8 lead byte
        kv.value[0] = bytes(bad)
    emit("N10", "n10_bad_utf8_name.gguf_ff", n10, "ghost_names_bad_utf8")

    # N11 — a REAL non-routed tensor name appended to the ghost list.
    def n11(h):
        real = _real_tensor_name(h)   # e.g. blk.0.attn_norm.weight / token_embd
        kv = h.get_kv(K + "ghost_tensor_names")
        kv.value.append(real)
    emit("N11", "n11_non_routed_name.gguf_ff", n11, "ghost_name_not_routed_expert")

    # N11b — a _shexp name appended (shexp head).
    def n11b(h):
        kv = h.get_kv(K + "ghost_tensor_names")
        # layer 0 is intercepted in the shexp head; craft a shexp name on it.
        kv.value.append(b"blk.0.ffn_gate_shexp.weight")
    emit("N11b", "n11b_shexp_name.gguf_ff", n11b, "ghost_name_not_routed_expert",
         base=shexp_ghost)

    # N12 — valid Pattern-A name not present in tensor-info (layer already ghosted).
    def n12(h):
        kv = h.get_kv(K + "ghost_tensor_names")
        L = h.ghost_names()[0].decode().split(".")[1]
        kv.value.append(f"blk.{L}.ffn_gate_exps.9.weight".encode())
    emit("N12", "n12_name_not_in_ti.gguf_ff", n12, "ghost_name_not_in_tensor_info")

    # N13 — one ghost offset +1 via tensor-info edit. Post SI-006 Option-B
    # (human-5), ghost offsets are contiguous VIRTUAL and
    # D-043 (guarded gguf offset-contiguity relaxation) is REVERTED, so ggml-base is
    # byte-honest stock. A +1 on any ghost
    # breaks the contiguity STOCK gguf_init_from_file enforces (ti.offset ==
    # ctx->size) and the ggml reader rejects it OUTRIGHT — before the FF loader
    # runs. So this row now proves the stock offset-integrity gate is live (no ggml
    # edit): the expected match is the stock message fragment "has offset", asserted
    # via the reject harness's `raw:` (non-token) mode. The ff:: alignment check
    # (ghost §5.8) survives as defense-in-depth but is now shadowed by this gate —
    # a contiguous offset is always a multiple of the alignment, so no loadable file
    # can reach it (lab-noted). lesson-13: verified by execution.
    def n13(h):
        gname = h.ghost_names()[-1]
        ti = h.find_ti(gname)
        ti.offset += 1
    emit("N13", "n13_offset_noncontig.gguf_ff", n13, "raw:has offset")

    # N14 — forward bidirectional: retain a listed layer after removing every
    # ghost-name declaration for that layer. Canonical heads list every routed
    # layer, so there is deliberately no unused in-range layer to append.
    def n14(h):
        kv = h.get_kv(K + "ghost_tensor_names")
        victim = int(h.get_kv(K + "ghost_tensor_layers").value[0])
        kv.value = [name for name in kv.value
                    if not name.decode(errors="ignore").startswith(f"blk.{victim}.")]
        assert kv.value, "N14 must retain names from another ghost layer"
    emit("N14", "n14_bidir_forward.gguf_ff", n14, "ghost_layer_bidirectional")

    # N15 — backward bidirectional: drop one ghosted layer (list stays non-empty).
    def n15(h):
        kv = h.get_kv(K + "ghost_tensor_layers")
        assert len(kv.value) >= 2, "need >=2 ghost layers for N15 (A4)"
        # remove a layer that at least one ghost name still maps to.
        name_layers = set()
        for n in h.ghost_names():
            parts = n.decode(errors="ignore").split(".")
            if len(parts) >= 2 and parts[0] == "blk":
                name_layers.add(int(parts[1]))
        victim = next((int(x) for x in kv.value if int(x) in name_layers), int(kv.value[0]))
        kv.value = [x for x in kv.value if int(x) != victim]
    emit("N15", "n15_bidir_backward.gguf_ff", n15, "ghost_layer_bidirectional")

    # N16 — prefill_local head + non-empty ghost_tensor_names.
    def n16(h):
        h.set_kv(K + "ghost_tensor_names", ARRAY,
                 [b"blk.0.ffn_gate_exps.weight"], itype=STRING)
    emit("N16", "n16_prefill_with_names.gguf_ff", n16, "ghost_names_forbidden",
         base=head_prefill)

    # N17 — prefill_local head + non-empty ghost_tensor_layers only.
    def n17(h):
        h.set_kv(K + "ghost_tensor_layers", ARRAY, [0], itype=U32)
    emit("N17", "n17_prefill_with_layers.gguf_ff", n17, "ghost_layers_forbidden",
         base=head_prefill)

    # N18 — head_ghost with names key stripped, layers kept (2d before 2f).
    def n18(h): h.del_kv(K + "ghost_tensor_names")
    emit("N18", "n18_headghost_empty_names.gguf_ff", n18, "ghost_names_required")

    # N18b — head_ghost with ghost_tensor_layers stripped, names kept (2f).
    def n18b(h): h.del_kv(K + "ghost_tensor_layers")
    emit("N18b", "n18b_headghost_empty_layers.gguf_ff", n18b, "ghost_layers_required")

    # N19 — ghost_tensor_layers gains index >= n_layers (no mtp_layers).
    def n19(h):
        kv = h.get_kv(K + "ghost_tensor_layers")
        kv.value.append(h.n_layers() + 5)
    emit("N19", "n19_range_negative.gguf_ff", n19, "ghost_layers_out_of_range")

    # N21 — n_layers stripped from head_ghost.
    def n21(h): h.del_kv(K + "n_layers")
    emit("N21", "n21_n_layers_missing.gguf_ff", n21, "n_layers_missing")

    return manifest


def build_positive_variants(head_ghost: Path, head_prefill: Path,
                            source_gguf: Path, outdir: Path) -> dict:
    """Positive/adjacent fixtures assembled by mutation or copy."""
    outdir = Path(outdir)
    manifest = {}

    # stray_keys.gguf: raw stock source + stray speedwagon.* keys, NO file_kind.
    h = Head.load(source_gguf)
    h.set_kv(K + "split_id", STRING, b"deadbeef-stray")
    h.set_kv(K + "source_sha256", STRING, b"0" * 64)
    # keep .gguf extension (stock path). Same-length data blob preserved.
    p = outdir / "stray_keys.gguf"
    h.save(p)
    manifest["stray_keys"] = (p.name, "")

    # gguf-extension head with a valid file_kind (should warn, load via FF path):
    # copy head_prefill_local to a .gguf name unchanged.
    import shutil
    dst = outdir / "prefill_local_named.gguf"
    shutil.copyfile(head_prefill, dst)
    manifest["gguf_ext_valid_kind"] = (dst.name, "stock_extension_ff_kind")

    # N20 — mtp positive (unit route): a ghost layer index == n_layers declared in
    # mtp_layers, with a matching ghost name + tensor-info entry so 2c accepts it.
    h = Head.load(head_ghost)
    nl = h.n_layers()
    mtp_idx = nl  # >= n_layers, only valid via the mtp namespace
    h.set_kv(K + "mtp_layers", ARRAY, [mtp_idx], itype=U32)
    gl = h.get_kv(K + "ghost_tensor_layers")
    gl.value.append(mtp_idx)
    gn = h.get_kv(K + "ghost_tensor_names")
    mtp_name = f"blk.{mtp_idx}.ffn_gate_exps.weight".encode()
    gn.value.append(mtp_name)
    # add a ghost tensor-info entry for the mtp name (clone dims/type from an
    # existing ghost so alignment + existence pass). Under SI-006 Option-B ghost
    # offsets are contiguous VIRTUAL, so the appended entry (now LAST in the table)
    # must sit at the running end — the previous last tensor's offset + its padded
    # nbytes — or stock gguf_init_from_file rejects the non-contiguity.
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
    proto = h.find_ti(h.ghost_names()[0])
    last = h.tis[-1]
    _bs, _ts = GGML_QUANT_SIZES[GGMLQuantizationType(last.ggml_type)]
    _n = 1
    for _d in last.dims:
        _n *= _d
    _nb = _n * _ts // _bs
    _next = last.offset + (_nb + h.alignment - 1) // h.alignment * h.alignment
    h.tis.append(TI(mtp_name, list(proto.dims), proto.ggml_type, _next))
    p = outdir / "n20_mtp_positive.gguf_ff"
    h.save(p)
    manifest["N20"] = (p.name, "")

    return manifest


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Build group-4.2 negative fixtures.")
    ap.add_argument("--head-ghost", required=True)
    ap.add_argument("--head-prefill", required=True)
    ap.add_argument("--shexp-ghost", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    m = build_negatives(Path(a.head_ghost), Path(a.head_prefill),
                        Path(a.shexp_ghost), out)
    m.update(build_positive_variants(Path(a.head_ghost), Path(a.head_prefill),
                                     Path(a.source), out))
    # Emit a manifest ctest / the roll-call can read: "id relpath branch".
    lines = [f"{fid}\t{rel}\t{branch}" for fid, (rel, branch) in sorted(m.items())]
    (out / "negatives_manifest.tsv").write_text("\n".join(lines) + "\n")
    print(f"[ff42_negatives] wrote {len(m)} fixtures to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
