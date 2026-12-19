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


def optimized(weights, mode="base"):
    if mode not in ("base", "reuse"):
        raise ValueError(mode)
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
        # One NHWC allocation per active frame. Prefix views may be repacked by XPU.
        workspace = (
            skip.new_empty((1, *skip.shape[2:], 192)).permute(0, 3, 1, 2)
            if mode == "reuse"
            else None
        )
        x = skip
        for j in range(23):
            outer = x
            for k in range(1, 4):
                layers = [x]
                if workspace is not None:
                    workspace[:, :64].copy_(x)
                for layer in range(1, 6):
                    z = conv(
                        x
                        if layer == 1
                        else (
                            workspace[:, : 32 * (layer + 1)]
                            if workspace is not None
                            else torch.cat(layers, 1)
                        ),
                        f"body.{j}.rdb{k}.conv{layer}",
                        layer < 5,
                    )
                    if workspace is not None:
                        if layer < 5:
                            workspace[:, 32 * (layer + 1) : 32 * (layer + 2)].copy_(z)
                    else:
                        layers.append(z)
                x = torch.add(x, z, alpha=0.2)
            x = torch.add(outer, x, alpha=0.2)
            if j < 22:
                yield None
        del workspace, layers, z, outer
        yield tail(x, skip)

    return steps, tail


@torch.inference_mode()
def worker(shm, frames, state, layout, export):
    steps, tail = optimized(state, layout)
    head = {
        k: v.float().to("xpu") for k, v in state.items() if k.startswith("conv_first.")
    }
    buf = torch.from_numpy(np.ndarray((2, *SHAPE), np.float16, buffer=shm.buf))
    refs, outputs, active = {}, {}, {}
    print("ready", flush=True)
    for line in sys.stdin:
        mode, i, slot = json.loads(line)
        if mode == "flush":
            if active or sorted(outputs) != list(range(i, i + 10)):
                raise RuntimeError("Incomplete batch")
            with export.open("xb" if i == 0 else "ab") as file:
                for j in range(i, i + 10):
                    outputs[j].tofile(file)
            outputs.clear()
            print("true", flush=True)
            continue
        if mode == "check":
            if active or sorted(outputs) != list(range(len(frames))):
                raise RuntimeError("Missing frame or unfinished GPU task")
            errors = [
                float(np.abs(outputs[j].astype(np.int16) - refs[j]).mean())
                for j in range(len(frames))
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
            for _ in range(slot):
                y = next(active[i])
                if y is not None:
                    break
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

    def timed(i, slot):
        npu(i, slot)
        return now()

    pending = {i: pool.submit(timed, i, i) for i in range(2)}
    lag = []
    wait = 0.0
    frame = 7
    for i in range(7):
        future = pending.pop(i)
        if mode == "spread" and i in (0, 2, 4):
            gpu("whole", frame)
            frame += 1
        if mode.startswith("parts"):
            while frame < 10 and not future.done():
                if gpu("part", frame, int(mode[5:] or 6)):
                    frame += 1
        t = now()
        ready = future.result()
        if ready is not None:
            lag.append(max(0, t - ready))
        wait += now() - t
        gpu("tail", i, i % 2)
        if i + 2 < 7:
            pending[i + 2] = pool.submit(timed, i + 2, i % 2)
    while frame < 10:
        if gpu("part", frame, int(mode[5:] or 6)):
            frame += 1
    if lag:
        print("lag_ms", round(1000 * np.mean(lag), 1), end=" ")
    return wait


def adaptive(count, pool, npu, gpu):
    """One owner for the frame queue. Retire a slot only after GPU readback."""
    from collections import deque, Counter

    queue = deque(range(count))
    pending = deque()
    widths = Counter()
    gpu_ids = []
    current = None
    period, block = 1.5, 0.12
    wait = 0.0

    def timed(i, slot):
        start = now()
        npu(i, slot)
        return start, now()

    def submit(slot):
        if queue:
            i = queue.popleft()
            pending.append((i, slot, pool.submit(timed, i, slot)))

    submit(0)
    submit(1)
    deadline = now() + period
    while pending or current is not None:
        if pending:
            i, slot, f = pending[0]
            remaining = deadline - now()
            # Do not launch a whole GPU frame when only one short NPU slot remains.
            can_start = queue and (
                len(queue) > 1 or remaining + (len(pending) - 1) * period > 18 * block
            )
            if f.done() or (current is None and not can_start):
                t = now()
                start, end = f.result()
                wait += now() - t
                period = 0.65 * period + 0.35 * (end - start)
                pending.popleft()
                deadline = end + period
                gpu("tail", i, slot)
                submit(slot)
                continue
        if current is None:
            current = queue.popleft()
            gpu_ids.append(current)
        width = max(1, min(3, int((deadline - now()) / block))) if pending else 3
        widths[width] += 1
        t = now()
        if gpu("part", current, width):
            current = None
        else:
            block = 0.75 * block + 0.25 * (now() - t) / width
    return wait, gpu_ids, dict(widths)


def benchmark(args, shm, frames, state):
    from torch_npu_dpu_cache import n, cache_stats

    buf = torch.from_numpy(np.ndarray((2, *SHAPE), np.float16, buffer=shm.buf))
    keys = []
    scratch = []

    def npu(i, slot):
        x = torch.from_numpy(frames[i]).permute(2, 0, 1)[None].float() / 255
        v = first(x, state).contiguous().to("intel_npu")
        if args.group:
            # One NPU worker, synchronous groups, one extra slot protects each group input.
            plan = []
            for j, key in enumerate(keys):
                out = scratch[j % (args.group + 1)]
                plan.append(
                    n._prepare_many(key, [v], [(SHAPE, torch.float16)], outs=[out])
                )
                v = out
            n._run_chain(plan, args.group)
        else:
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
        if args.group:
            scratch.extend(torch.empty_like(v) for _ in range(args.group + 1))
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
                if args.export:
                    wall = now()
                    total = 0.0
                    for offset in range(0, len(frames), 10):

                        def send(kind, i, slot=0):
                            return gpu(kind, offset + i, slot)

                        def enqueue(i, slot):
                            return npu(offset + i, slot)

                        t = now()
                        wait = schedule("parts2", pool, enqueue, send)
                        end = now()
                        total += end - t
                        gpu("flush", offset)
                        print(
                            "batch",
                            offset,
                            t,
                            end,
                            wait,
                            round((offset + 10) / total, 4),
                            flush=True,
                        )
                    print("inference", total, "with_write", now() - wall, flush=True)
                    return
                for mode in ("gpu", "parts2", "adaptive", "adaptive", "parts2"):
                    t = now()
                    ids = []
                    widths = {}
                    wait = 0.0
                    if mode == "adaptive":
                        wait, ids, widths = adaptive(len(frames), pool, npu, gpu)
                    else:
                        for offset in range(0, len(frames), 10):

                            def dispatch(kind, i, slot=0):
                                return gpu(kind, i + offset, slot)

                            def submit(i, slot):
                                return npu(i + offset, slot)

                            wait += schedule(mode, pool, submit, dispatch)
                            ids.extend(
                                range(
                                    offset if mode == "gpu" else offset + 7, offset + 10
                                )
                            )
                    elapsed = now() - t
                    errors = gpu("check", 0)
                    print(
                        mode,
                        "fps",
                        round(len(frames) / elapsed, 4),
                        ids,
                        widths,
                        "seconds",
                        round(elapsed, 3),
                        "wait",
                        round(wait, 3),
                        "MAE",
                        np.round(errors, 4).tolist(),
                        flush=True,
                    )
                    if any(errors[i] for i in ids):
                        raise RuntimeError("GPU output changed across schedules")
    finally:
        n.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("python", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--layout", choices=("base", "reuse"), default="base")
    parser.add_argument("--group", type=int, choices=(0, 1, 2, 4), default=0)
    parser.add_argument(
        "--export", type=Path, help="Write ordered raw RGB24 frames to a new file"
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.python.is_absolute() or not args.python.is_file():
        parser.error("Provide an absolute XPU Python path")
    frames = np.load(args.frames, mmap_mode="c", allow_pickle=False)
    if (
        frames.shape[1:] != (1270, 720, 3)
        or (not args.export and len(frames) not in (10, 20, 30))
        or not len(frames)
        or len(frames) % 10
        or frames.dtype != np.uint8
    ):
        parser.error(
            "Expected 10, 20 or 30 RGB uint8 frames of height 1270 and width 720"
        )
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
            worker(shm, frames, state, args.layout, args.export)
        else:
            benchmark(args, shm, frames, state)
    finally:
        shm.close()
        if not args.worker:
            shm.unlink()


if __name__ == "__main__":
    main()
