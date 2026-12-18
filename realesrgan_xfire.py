"""Experimental RealESRGAN x2plus NPU + XPU inference benchmark."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from time import perf_counter as now

import numpy as np
import torch
from torch.nn import functional as F

SHAPE = (1, 64, 635, 360)
fmt = torch.channels_last


def build(x, state, block):
    import npunlock as s

    def op(kind, *args, shape, **kwargs):
        return s.op(kind, *args, _shape=shape, _dtype="f16", **kwargs)

    def const(t):
        return s.constant(np.asarray(t, dtype=np.float16))

    def conv(v, name):
        w, b = state[name + ".weight"], state[name + ".bias"]
        shape = (1, w.shape[0], *x.shape[2:])
        y = op(
            "Convolution",
            v,
            const(w),
            shape=shape,
            strides=[1, 1],
            pads_begin=[1, 1],
            pads_end=[1, 1],
            dilations=[1, 1],
            auto_pad="explicit",
        )
        return op(
            "Add", y, const(b.reshape(1, -1, 1, 1)), shape=shape, auto_broadcast="numpy"
        )

    def residual(a, b):
        v = op("Multiply", b, const(0.2), shape=b.shape, auto_broadcast="numpy")
        return op("Add", a, v, shape=a.shape, auto_broadcast="numpy")

    y = x
    for j in range(1, 4):
        vs = [y]
        for i in range(1, 6):
            if i == 1:
                v = vs[0]
            else:
                v = op(
                    "Concat", *vs, shape=(1, 64 + 32 * (i - 1), *x.shape[2:]), axis=1
                )
            z = conv(v, f"body.{block}.rdb{j}.conv{i}")
            if i < 5:
                vs.append(op("PReLU", z, const(0.2), shape=z.shape))
        y = residual(y, z)
    return residual(x, y)


def compile_group(start, count, state):
    import npunlock as s
    from torch_npu_dpu_cache import recipe

    inp = s.input("x", shape=SHAPE, dtype="f16")
    z = inp
    for j in range(start, start + count):
        z = build(z, state, j)
    out = s.op(
        "Reshape",
        z,
        s.constant(np.array(z.shape, dtype=np.int64)),
        special_zero=False,
        _shape=z.shape,
        _dtype="f16",
        _name="y",
    )
    graph = s.Graph([inp], [out], name="rrdb")
    ir = s.serialize_ir(graph)
    key, factory = recipe(
        "rrdb",
        graph,
        ir.xml.encode() if isinstance(ir.xml, str) else ir.xml,
        ir.weights,
        "fp16",
        timeout_ms=120000 if count > 2 else 30000,
    )
    return key, factory


def first(x, p):
    return F.conv2d(
        F.pixel_unshuffle(x, 2), p["conv_first.weight"], p["conv_first.bias"], padding=1
    ).half()


def optimized(weights):
    params = {
        k: v.to(
            "xpu",
            dtype=torch.float16,
            memory_format=fmt if v.ndim == 4 else torch.preserve_format,
        )
        for k, v in weights.items()
    }

    def conv(x, name, activate=False):
        w, b = params[name + ".weight"], params[name + ".bias"]
        if activate:
            return torch.ops.mkldnn._convolution_pointwise(
                x, w, b, [1, 1], [1, 1], [1, 1], 1, "leaky_relu", [0.2], None
            )
        return F.conv2d(x, w, b, padding=1)

    def tail(x, skip):
        x = conv(x, "conv_body").add_(skip)
        for name in ("conv_up1", "conv_up2"):
            x = conv(F.interpolate(x, scale_factor=2, mode="nearest"), name, True)
        return conv(conv(x, "conv_hr", True), "conv_last").clamp_(0, 1)

    def steps(image):
        skip = conv(
            F.pixel_unshuffle(image.half() / 255, 2).contiguous(memory_format=fmt),
            "conv_first",
        )
        x = skip
        for j in range(23):
            outer = x
            for k in range(1, 4):
                layers = [x]
                for layer in range(1, 6):
                    z = conv(
                        x if layer == 1 else torch.cat(layers, 1),
                        f"body.{j}.rdb{k}.conv{layer}",
                        layer < 5,
                    )
                    layers.append(z)
                x = torch.add(x, z, alpha=0.2)
            x = torch.add(outer, x, alpha=0.2)
            if j in (5, 11, 17):
                yield None
        yield tail(x, skip)

    return steps, tail


@torch.inference_mode()
def worker(shm, frames, state):
    steps, tail = optimized(state)
    head = {
        k: v.float().to("xpu") for k, v in state.items() if k.startswith("conv_first.")
    }
    buf = torch.from_numpy(np.ndarray((2, *SHAPE), np.float16, buffer=shm.buf))
    refs, outputs, active = {}, {}, {}
    print("ready", flush=True)
    for line in sys.stdin:
        mode, i, slot = json.loads(line)
        if mode == "check":
            if active or sorted(outputs) != list(range(10)):
                raise RuntimeError("Missing frame or unfinished GPU task")
            errors = [
                float(np.abs(outputs[j].astype(np.int16) - refs[j]).mean())
                for j in range(10)
            ]
            outputs.clear()
            print(json.dumps(errors), flush=True)
            continue
        if i not in active:
            image = torch.from_numpy(frames[i]).permute(2, 0, 1)[None].to("xpu")
        if mode == "tail":
            y = tail(
                buf[slot].to("xpu", memory_format=fmt), first(image.float() / 255, head)
            )
        elif mode == "part":
            if i not in active:
                active[i] = steps(image)
            y = next(active[i])
            if y is None:
                torch.xpu.synchronize()
                print("false", flush=True)
                continue
            del active[i]
        else:
            for y in steps(image):
                pass
        if tuple(y.shape) != (1, 3, 2540, 1440) or not torch.isfinite(y).all().item():
            raise RuntimeError("Invalid RGB output")
        rgb = (
            y[0]
            .mul(255)
            .round()
            .clamp_(0, 255)
            .byte()
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        if mode == "gpu":
            refs[i] = rgb
        outputs[i] = rgb
        print("true", flush=True)


def schedule(mode, pool, npu, gpu):
    """Return wall time spent waiting for NPU results in one 10-frame batch."""
    if mode == "gpu":
        for i in range(10):
            gpu("gpu", i)
        return 0.0
    pending = {i: pool.submit(npu, i, i) for i in range(2)}
    wait = 0.0
    frame = 7
    for i in range(7):
        future = pending.pop(i)
        if mode == "spread" and i in (0, 2, 4):
            gpu("whole", frame)
            frame += 1
        if mode == "parts":
            while frame < 10 and not future.done():
                if gpu("part", frame):
                    frame += 1
        t = now()
        future.result()
        wait += now() - t
        gpu("tail", i, i % 2)
        if i + 2 < 7:
            pending[i + 2] = pool.submit(npu, i + 2, i % 2)
    while frame < 10:
        if gpu("part", frame):
            frame += 1
    return wait


def benchmark(args, shm, frames, state):
    from torch_npu_dpu_cache import n, cache_stats

    buf = torch.from_numpy(np.ndarray((2, *SHAPE), np.float16, buffer=shm.buf))
    keys = []

    def npu(i, slot):
        x = torch.from_numpy(frames[i]).permute(2, 0, 1)[None].float() / 255
        v = first(x, state).contiguous().to("intel_npu")
        for key in keys:
            v = n._run(key, [v], SHAPE, torch.float16)
        n.synchronize()
        buf[slot].copy_(v)

    try:
        t = now()
        v = torch.zeros(SHAPE, dtype=torch.float16).to("intel_npu")
        for j in range(0, 23, 4):
            key, factory = compile_group(j, min(4, 23 - j), state)
            n._register_graph_factory(key, factory)
            v = n._run(key, [v], SHAPE, torch.float16)
            keys.append(key)
            print("resident", len(keys), cache_stats(), flush=True)
        if not all(k in n._sessions for k in keys):
            raise RuntimeError("Insufficient graph cache")
        print("startup", now() - t, flush=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PATH"] = (
            str(args.python.parent)
            + ";"
            + str(args.python.parent / "Library/bin")
            + ";"
            + env["PATH"]
        )
        cmd = [
            str(args.python),
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--worker",
            shm.name,
        ]
        with subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc:

            def gpu(mode, i, slot=0):
                print(json.dumps([mode, i, slot]), file=proc.stdin, flush=True)
                return json.loads(proc.stdout.readline())

            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError("XPU startup failed")
            gpu("whole", 0)
            npu(0, 0)
            gpu("tail", 0)
            with ThreadPoolExecutor(1) as pool:
                for mode in ("gpu", "spread", "parts", "parts", "spread", "gpu"):
                    t = now()
                    wait = schedule(mode, pool, npu, gpu)
                    elapsed = now() - t
                    errors = gpu("check", 0)
                    print(
                        mode,
                        "fps",
                        round(10 / elapsed, 4),
                        "seconds",
                        round(elapsed, 3),
                        "wait",
                        round(wait, 3),
                        "MAE",
                        np.round(errors, 4).tolist(),
                        flush=True,
                    )
                    if max(errors[7:]) > 0:
                        raise RuntimeError("GPU output changed across schedules")
    finally:
        n.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("python", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.python.is_absolute() or not args.python.is_file():
        parser.error("Provide an absolute XPU Python path")
    frames = np.load(args.frames, mmap_mode="c", allow_pickle=False)
    if frames.shape != (10, 1270, 720, 3) or frames.dtype != np.uint8:
        parser.error("Expected 10 RGB uint8 frames of height 1270 and width 720")
    torch.set_num_threads(6)
    state = torch.load(args.weights, weights_only=True, map_location="cpu")[
        "params_ema"
    ]
    shm = (
        SharedMemory(name=args.worker)
        if args.worker
        else SharedMemory(create=True, size=4 * int(np.prod(SHAPE)))
    )
    try:
        if args.worker:
            worker(shm, frames, state)
        else:
            benchmark(args, shm, frames, state)
    finally:
        shm.close()
        if not args.worker:
            shm.unlink()


if __name__ == "__main__":
    main()
