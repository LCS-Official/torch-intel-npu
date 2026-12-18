"""Opt-in private cache for compiled inference graphs containing model weights."""
import hashlib
import os
from pathlib import Path
import tempfile

import npunlock as s
import torch_intel_npu as n
from torch_npu_lowbit import dpu_modes

FLAGS = '--config EXECUTION_MODE_HINT="ACCURACY" PERFORMANCE_HINT="LATENCY" NPU_TILES="6"'
_COUNTS = dict(hits=0, builds=0, invalid=0, writes=0, skipped=0)
LIMIT = 256 * 1024**2


def cache_stats():
    return _COUNTS.copy()


def _read(path, key):
    if not path.is_file():
        return None
    if not 32 < path.stat().st_size <= LIMIT:
        raise ValueError("invalid cache size")
    with path.open("rb") as f:
        checksum, blob = f.read(32), f.read(LIMIT+1)
    if hashlib.sha256(key+blob).digest() != checksum:
        raise ValueError("invalid cache digest")
    return blob


def _store(path, key, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    used = sum(p.stat().st_size for p in path.parent.glob("*.dpu") if p!=path)
    if used+len(blob)+32 > LIMIT:
        _COUNTS["skipped"] += 1
        return
    tmp = tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    try:
        with tmp:
            tmp.write(hashlib.sha256(key+blob).digest())
            tmp.write(blob)
        os.replace(tmp.name,path)
        _COUNTS["writes"] += 1
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def recipe(kind, graph, xml, weights, mode, *, timeout_ms=30000):
    info = n._bootstrap_program.ir_provenance
    if info is None or tuple(info.compiler_version) != (8,3):
        raise RuntimeError("Expected NPU compiler 8.3")
    profile = (1,kind,mode,FLAGS,n._info.device_vendor_id,n._info.device_id,
               n._driver_version,tuple(info.compiler_version),len(xml))
    digest = hashlib.sha256(repr(profile).encode())
    digest.update(xml)
    digest.update(weights)
    key = digest.digest()

    def load(blob):
        pairs = {(v["amode"],v["wmode"]) for v in dpu_modes(blob) if not v["elementwise"]}
        allowed = {(0,0)} if mode=="fp16" else {(1,1),(2,1),(2,2),(1,2)}
        if not pairs or not pairs <= allowed:
            raise ValueError(f"Unexpected DPU operand modes {pairs}")
        return s.load_native(blob,graph=graph,libraries=n._native)

    def factory():
        root = os.getenv("TORCH_INTEL_NPU_DPU_CACHE")
        path = Path(root)/"lunar-v1"/(key.hex()+".dpu") if root else None
        if path:
            try:
                blob = _read(path,key)
                if blob is not None:
                    program = load(blob)
                    _COUNTS["hits"] += 1
                    return program
            except (OSError,ValueError,RuntimeError):
                _COUNTS["invalid"] += 1
        c = n._native.compile_ir(xml,weights,build_flags=FLAGS,timeout_ms=timeout_ms)
        if (c.vendor_id,c.device_id,tuple(c.compiler_version)) != (0x8086,0x643e,(8,3)):
            raise RuntimeError("Unexpected DPU profile")
        program = load(c.graph_blob)
        _COUNTS["builds"] += 1
        if path:
            try:
                _store(path,key,c.graph_blob)
            except OSError:
                _COUNTS["skipped"] += 1
        return program
    return (kind,key),factory
