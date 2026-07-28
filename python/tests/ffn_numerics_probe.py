#!/usr/bin/env python3
"""todo-2-13 B-2/B-3 — golden FFN numerics dump + cross-run comparer.

Reuses the SHIPPED expert-backend stack (ff_backends.{PytorchCpuBackend,
PytorchCudaBackend} + synthetic_shards.write_lane_shards) to run a fixed golden
FFN compute and dump raw fp32 outputs, then compares two dumps at ULP / rel-err
distribution level. Golden shapes (not real-model scale — V-3c); the real-shard
case lives in Leg 5.

Subcommands:
  gen     <dir>                       write fp32 shards + golden_inputs.json (run ONCE; ship the dir)
  dump    <dir> --backend B --out F   run backend on the golden inputs, reps x, dump %.9g + stamp
  compare A.json B.json               ULP / rel-err distribution between two dumps

Cross-box discipline (V-3a): `gen` is run once on dev; the shard dir + inputs
json are shipped byte-identical to the-reference-workstation (sha256 recorded in each dump stamp).
Both boxes `dump` the identical inputs; `compare` runs offline.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # python/  -> ff_backends
sys.path.insert(0, HERE)                     # python/tests/ -> synthetic_shards

HIDDEN = 128
INTER = 384
PAIRS = [(1, e) for e in range(8)]           # one lane, 8 experts
N_TOK = 64


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _dir_sha(d):
    parts = []
    for root, _, files in os.walk(d):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            parts.append(f"{os.path.relpath(p, d)}:{_sha(p)}")
    return hashlib.sha256("\n".join(sorted(parts)).encode()).hexdigest()


def cmd_gen(a):
    import numpy as np
    from synthetic_shards import write_lane_shards
    os.makedirs(a.dir, exist_ok=True)
    write_lane_shards(a.dir, PAIRS, hidden=HIDDEN, inter=INTER, quant="f32",
                      identity="t213@f32", seed=7)
    rng = np.random.RandomState(2137)
    act = rng.randn(N_TOK, HIDDEN).astype(np.float32)
    # each token routed to 2 experts (top_k=2 style), deterministic assignment
    ti, ei, w = [], [], []
    for t in range(N_TOK):
        for k in range(2):
            e = (t + k) % 8
            ti.append(t); ei.append(e); w.append(0.5 if k else 0.5)
    inputs = {"hidden": HIDDEN, "inter": INTER, "n_tok": N_TOK,
              "activation": act.tolist(), "token_idx": ti,
              "expert_indices": ei, "expert_weights": w}
    with open(os.path.join(a.dir, "golden_inputs.json"), "w") as f:
        json.dump(inputs, f)
    print(f"gen: wrote shards+inputs to {a.dir}")
    print(f"dir_sha256={_dir_sha(a.dir)}")


def _make_backend(root, backend, device_id=0):
    import torch
    from ff_backends import BackendConfig, ModelMetadata, PytorchCpuBackend, PytorchCudaBackend
    cls = PytorchCudaBackend if backend == "pytorch_cuda" else PytorchCpuBackend
    meta = ModelMetadata(hidden_size=HIDDEN, ffn_intermediate_size=INTER,
                         activation_fn="silu", activation_dtype=torch.float32,
                         quant_scheme="f32", n_experts_per_layer=8)
    cfg = BackendConfig(expert_shard_root=str(root), expert_assignment=list(PAIRS),
                        model_metadata=meta, resource_hints={"device_id": device_id},
                        expected_identity="t213@f32")
    be = cls(cfg)
    be.load()
    return be


def _run(be, inp):
    import torch
    act = torch.tensor(inp["activation"], dtype=torch.float32)
    ti = torch.tensor(inp["token_idx"], dtype=torch.int32)
    ei = torch.tensor(inp["expert_indices"], dtype=torch.int32)
    w = torch.tensor(inp["expert_weights"], dtype=torch.float32)
    out = torch.zeros(act.shape[0], HIDDEN, dtype=torch.float32)
    be.compute(act, ti, ei, w, 1, out)
    return out


def cmd_dump(a):
    import torch
    inp = json.load(open(os.path.join(a.dir, "golden_inputs.json")))
    be = _make_backend(a.dir, a.backend, a.device_id)
    outs = []
    for _ in range(a.reps):
        o = _run(be, inp)
        outs.append(o.detach().cpu().contiguous())
    # within-box byte-stability (V-3b / V-6b): all reps must be byte-identical
    stable = all(torch.equal(outs[0], o) for o in outs)
    be.shutdown()
    o0 = outs[0].flatten().tolist()
    stamp = {
        "backend": a.backend, "reps": a.reps, "within_box_byte_stable": stable,
        "box": platform.node(), "cpu": platform.processor() or _cpu_model(),
        "torch": _torch_ver(), "cuda": _cuda_info(a.backend),
        "gcc": _gcc(), "glibc": _glibc(), "python": platform.python_version(),
        "inputs_dir_sha256": _dir_sha(a.dir),
        "shape": [inp["n_tok"], HIDDEN], "n_out": len(o0),
    }
    out_strs = ["%.9g" % x for x in o0]
    # Self-checking hash: sha256 over the canonical one-value-per-line text
    # serialization ("\n".join(out) + "\n"). Recipe documented here AND stamped
    # into the dump so committed evidence is independently re-derivable
    # (todo-2-13 review-1 MINOR-3).
    stamp["out_sha256"] = hashlib.sha256(("\n".join(out_strs) + "\n").encode()).hexdigest()
    stamp["out_sha256_recipe"] = 'sha256(("\\n".join(out) + "\\n").encode())'
    with open(a.out, "w") as f:
        json.dump({"stamp": stamp, "out": out_strs}, f)
    print(f"dump[{a.backend}] box={stamp['box']} stable={stable} n_out={len(o0)} -> {a.out}")
    print(json.dumps(stamp, indent=2))


def _cpu_model():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except Exception:
        pass
    return "?"


def _torch_ver():
    try:
        import torch; return torch.__version__
    except Exception:
        return "?"


def _cuda_info(backend):
    if backend != "pytorch_cuda":
        return None
    try:
        import torch
        return {"available": torch.cuda.is_available(),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "cuda": torch.version.cuda}
    except Exception:
        return None


def _cmd(c):
    try:
        return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip().splitlines()[0]
    except Exception:
        return "?"


def _gcc():
    return _cmd("gcc --version")


def _glibc():
    return _cmd("ldd --version")


def cmd_compare(a):
    A = json.load(open(a.a)); B = json.load(open(a.b))
    import numpy as np
    oa = np.array([float(x) for x in A["out"]], dtype=np.float64)
    ob = np.array([float(x) for x in B["out"]], dtype=np.float64)
    assert oa.shape == ob.shape, f"shape mismatch {oa.shape} {ob.shape}"
    # ULP distance in fp32 space
    fa = np.array([float(x) for x in A["out"]], dtype=np.float32).view(np.int32)
    fb = np.array([float(x) for x in B["out"]], dtype=np.float32).view(np.int32)
    # map to monotone ordering for signed-zero/neg handling
    fa2 = np.where(fa < 0, np.int32(np.int64(0x80000000) - fa.astype(np.int64)).astype(np.int32), fa)
    fb2 = np.where(fb < 0, np.int32(np.int64(0x80000000) - fb.astype(np.int64)).astype(np.int32), fb)
    ulp = np.abs(fa2.astype(np.int64) - fb2.astype(np.int64))
    absd = np.abs(oa - ob)
    denom = np.maximum(np.abs(oa), np.abs(ob))
    rel = np.where(denom > 0, absd / denom, 0.0)
    byte_identical = bool(np.all(ulp == 0))
    def stats(x):
        return {"max": float(np.max(x)), "p95": float(np.percentile(x, 95)),
                "p50": float(np.percentile(x, 50)), "mean": float(np.mean(x))}
    rep = {
        "a": {"box": A["stamp"]["box"], "backend": A["stamp"]["backend"], "torch": A["stamp"]["torch"]},
        "b": {"box": B["stamp"]["box"], "backend": B["stamp"]["backend"], "torch": B["stamp"]["torch"]},
        "inputs_sha_match": A["stamp"]["inputs_dir_sha256"] == B["stamp"]["inputs_dir_sha256"],
        "n": int(oa.size), "byte_identical": byte_identical,
        "ulp": stats(ulp), "rel_err": stats(rel), "abs_err": stats(absd),
        "n_nonzero_ulp": int(np.count_nonzero(ulp)),
    }
    print(json.dumps(rep, indent=2))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("dir"); g.set_defaults(fn=cmd_gen)
    d = sub.add_parser("dump"); d.add_argument("dir")
    d.add_argument("--backend", default="pytorch_cpu", choices=["pytorch_cpu", "pytorch_cuda"])
    d.add_argument("--out", required=True); d.add_argument("--reps", type=int, default=3)
    d.add_argument("--device-id", type=int, default=0); d.set_defaults(fn=cmd_dump)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    c.add_argument("--out", default=None); c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
