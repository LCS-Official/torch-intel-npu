"""Frozen Llama SwiGLU adapter for Lunar Lake. CPU boundary or resident device input."""
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import torch
import npunlock as s
import torch_intel_npu as n
from torch_npu_lowbit import dpu_modes


def constant(x):
    return s.constant(np.asarray(x, dtype=np.float16))


def quant(t, low, high, a, b):
    return s.op("FakeQuantize", t, *map(constant, (low, high, a, b)), levels=256,
                auto_broadcast="numpy", _shape=t.shape, _dtype="f16")


class DpuSwiGLU(torch.nn.Module):
    """Snapshot three bias-free CPU linear weights. Calibration is independent of evaluation."""
    def __init__(self, mlp, calibration, mode="fp16"):
        super().__init__()
        if mode not in ("u8", "fp16", "w8a8"):
            raise ValueError(mode)
        layers = [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
        if any(l.bias is not None or l.weight.device.type != "cpu" for l in layers):
            raise ValueError("Expected CPU bias-free projections")
        self.mode = mode
        self.width = layers[0].in_features
        self.hidden = layers[0].out_features
        if not isinstance(mlp.act_fn,torch.nn.SiLU) and type(mlp.act_fn).__name__ != "SiLUActivation":
            raise ValueError("Only SiLU gating is supported")
        if any(l.weight.dtype != torch.float32 for l in layers):
            raise ValueError("Prepare from FP32 weights")
        if calibration.ndim < 2 or calibration.shape[-1] != self.width or not calibration.numel() or not torch.isfinite(calibration).all():
            raise ValueError("Expected finite nonempty calibration activations")
        if layers[1].weight.shape != layers[0].weight.shape or layers[2].weight.shape != (self.width, self.hidden):
            raise ValueError("Inconsistent SwiGLU shapes")
        with torch.no_grad():
            x = calibration.float()
            h = torch.nn.functional.silu(layers[0](x)) * layers[1](x)
            self.weights = [l.weight.detach().float().clone() for l in layers]
            self.balance = torch.ones(self.width)
            if mode != "fp16":
                gate, up, down = self.weights
                axes = tuple(range(x.ndim-1))
                if mode == "u8":
                    self.balance = (x.abs().amax(axes).clamp_min(.001) /
                                    torch.maximum(gate.abs(),up.abs()).amax(0).clamp_min(.001)).sqrt()
                    gate.mul_(self.balance)
                    up.mul_(self.balance)
                    x = x/self.balance
                scale = (h.abs().amax(axes).clamp_min(.001) / down.abs().amax(0).clamp_min(.001)).sqrt()
                up.div_(scale[:,None])
                down.mul_(scale)
                h = h/scale
            self.sx = max(x.abs().max().item()/127, 1e-6)
            self.sh = max(h.abs().max().item()/127, 1e-6)
        self.recipes = {}
        self.eval()

    def pack(self, x):
        if self.mode == "u8":
            return (x.float()/(self.balance*self.sx)).round().clamp(-128,127).add(128).byte().contiguous()
        return x.half().contiguous()

    def recipe(self, rows):
        dtype = "u8" if self.mode == "u8" else "f16"
        inp = s.input("x", shape=(rows,self.width), dtype=dtype)
        x = inp
        if dtype == "u8":
            x = s.op("Convert", x, destination_type="f16", _shape=x.shape, _dtype="f16")
            x = quant(x, 0, 255, -128*self.sx, 127*self.sx)
        elif self.mode == "w8a8":
            x = quant(x, -128*self.sx, 127*self.sx, -128*self.sx, 127*self.sx)

        def linear(t, w, name=None):
            weight = constant(w.numpy())
            if self.mode != "fp16":
                scale = (w.abs().amax(1,keepdim=True).clamp_min(.001)/127).half().numpy()
                codes = s.constant((w/torch.from_numpy(scale)).round().clamp(-127,127).to(torch.int8).numpy())
                decoded = s.op("Convert",codes,destination_type="f16",_shape=tuple(w.shape),_dtype="f16")
                weight = s.op("Multiply",decoded,constant(scale),auto_broadcast="numpy",_shape=tuple(w.shape),_dtype="f16")
                weight = quant(weight,-128*scale,127*scale,-128*scale,127*scale)
            return s.op("MatMul", t, weight, transpose_a=False, transpose_b=True,
                        _name=name, _shape=(rows,w.shape[0]), _dtype="f16")
        gate, up, down = self.weights
        a = linear(x,gate)
        act = s.op("Swish",a,_shape=a.shape,_dtype="f16")
        h = s.op("Multiply",act,linear(x,up),auto_broadcast="numpy",_shape=a.shape,_dtype="f16")
        if self.mode != "fp16":
            h = quant(h,-128*self.sh,127*self.sh,-128*self.sh,127*self.sh)
        graph = s.Graph([inp],[linear(h,down,"output")],name="swiglu")
        ir = s.serialize_ir(graph)
        root = ET.fromstring(ir.xml)
        for layer in root.findall("./layers/layer"):
            if layer.attrib["type"]=="Swish":
                layer.set("version","opset4")
        xml = ET.tostring(root)
        key = ("dpu_swiglu",hashlib.sha256(xml+ir.weights).digest())

        def compile_graph():
            flags = '--config EXECUTION_MODE_HINT="ACCURACY" PERFORMANCE_HINT="LATENCY" NPU_TILES="6"'
            c = n._native.compile_ir(xml,ir.weights,build_flags=flags,timeout_ms=30000)
            if (c.device_id,tuple(c.compiler_version)) != (0x643e,(8,3)):
                raise RuntimeError("Unexpected DPU profile")
            pairs = {(v["amode"],v["wmode"]) for v in dpu_modes(c.graph_blob) if not v["elementwise"]}
            if not pairs or not pairs <= ({(0,0)} if self.mode=="fp16" else {(1,1),(2,1),(2,2),(1,2)}):
                raise RuntimeError(f"Unexpected DPU operand modes {pairs}")
            return s.load_native(c.graph_blob,graph=graph,libraries=n._native)
        return key,compile_graph

    def forward(self, x):
        if self.training or (torch.is_grad_enabled() and x.requires_grad):
            raise RuntimeError("Frozen DPU inference only")
        host = x.device.type=="cpu"
        shape = tuple(x.shape)
        if not shape or shape[-1]!=self.width or not x.numel():
            raise ValueError("Invalid SwiGLU input shape")
        if host:
            if x.dtype not in (torch.float32,torch.float16):
                raise ValueError("Expected FP32 or FP16")
            host_dtype = x.dtype
            x = self.pack(x).to("intel_npu")
        with n._lock:
            n._validate(x,storage=True)
            if x.dtype != (torch.uint8 if self.mode=="u8" else torch.float16) or not x.is_contiguous():
                raise ValueError("Expected contiguous packed input")
            rows = x.numel()//self.width
            if rows not in self.recipes:
                self.recipes[rows] = self.recipe(rows)
            key,factory = self.recipes[rows]
            n._register_graph_factory(key,factory)
            out = n._run(key,[x.view(rows,self.width)],(rows,self.width),torch.float16).view(shape)
            return out.cpu().to(host_dtype) if host else out


@torch.no_grad()
def prepare_swiglu(model, calibration_ids, mode="fp16"):
    """Return replacement blocks without mutating the original model."""
    if model.training:
        raise ValueError("Call model.eval() before preparing inference blocks")
    layers = model.model.layers
    values = []
    hooks = [l.mlp.register_forward_pre_hook(lambda m,a: values.append(a[0].clone())) for l in layers]
    try:
        model(calibration_ids, use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    if len(values) != len(layers):
        raise RuntimeError("Expected one MLP call per decoder layer")
    return [DpuSwiGLU(l.mlp,x,mode) for l,x in zip(layers,values)]
