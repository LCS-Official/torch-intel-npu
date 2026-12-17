"""Explicit, frozen FP16 DPU projections for Lunar Lake inference."""
from contextvars import ContextVar
from copy import copy
import hashlib

import torch
from torch import nn
import npunlock as s
import torch_intel_npu as n
from torch_npu_lowbit import dpu_modes


class DpuLinear(nn.Module):
    """Snapshot a CPU Linear. Host inputs return on CPU, resident inputs stay FP16."""
    def __init__(self, linear):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError("Expected nn.Linear")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.recipes = {}

        def snapshot(t):
            if t.device.type != "cpu" or t.dtype not in (torch.float16, torch.float32):
                raise ValueError("Prepare from CPU FP16 or FP32 parameters")
            v = t.detach().half().contiguous().clone()
            if not torch.isfinite(v).all():
                raise ValueError("Nonfinite FP16 parameter")
            return v.numpy()

        self._weight = snapshot(linear.weight)
        self._bias = None if linear.bias is None else snapshot(linear.bias)
        self.eval()

    def _recipe(self, rows):
        x = s.input("x", shape=(rows,self.in_features), dtype="f16")
        shape = (rows,self.out_features)
        y = s.op("MatMul", x, s.constant(self._weight), transpose_a=False, transpose_b=True,
                 _shape=shape, _dtype="f16", _name="projection")
        if self._bias is not None:
            y = s.op("Add", y, s.constant(self._bias), auto_broadcast="numpy",
                     _shape=shape, _dtype="f16", _name="biased")
        graph = s.Graph([x],[y],name="frozen_linear")
        ir = s.serialize_ir(graph)
        xml = ir.xml.encode() if isinstance(ir.xml,str) else ir.xml
        key = ("dpu_linear",hashlib.sha256(xml+ir.weights).digest())

        def compile_graph():
            flags = '--config EXECUTION_MODE_HINT="ACCURACY" PERFORMANCE_HINT="LATENCY" NPU_TILES="6"'
            c = n._native.compile_ir(xml,ir.weights,build_flags=flags,timeout_ms=30000)
            if (c.device_id,tuple(c.compiler_version)) != (0x643e,(8,3)):
                raise RuntimeError("Unexpected device/compiler")
            modes = {(v["amode"],v["wmode"]) for v in dpu_modes(c.graph_blob) if not v["elementwise"]}
            if modes != {(0,0)}:
                raise RuntimeError(f"Expected FP16 DPU, got {modes}")
            return s.load_native(c.graph_blob,graph=graph,libraries=n._native)
        return key,compile_graph

    def forward(self,x):
        if self.training or (torch.is_grad_enabled() and x.requires_grad):
            raise RuntimeError("Frozen DPU inference only")
        if not x.ndim or x.shape[-1]!=self.in_features or not x.numel():
            raise ValueError("Expected nonempty input with matching features")
        host = x.device.type=="cpu"
        dtype = x.dtype
        if host:
            if dtype not in (torch.float16,torch.float32):
                raise ValueError("Expected CPU FP16/FP32")
            x = x.half().contiguous().to("intel_npu")
        with n._lock:
            n._validate(x)
            if x.dtype != torch.float16 or not x.is_contiguous():
                raise ValueError("Expected contiguous resident FP16")
            rows = x.numel()//self.in_features
            if rows not in self.recipes:
                self.recipes[rows] = self._recipe(rows)
            key,factory = self.recipes[rows]
            n._register_graph_factory(key,factory)
            y = n._run(key,[x.view(rows,self.in_features)],(rows,self.out_features),torch.float16)
            y = y.view(*x.shape[:-1],self.out_features)
            return y.cpu().to(dtype) if host else y


class _Part(nn.Module):
    def __init__(self,slot,index):
        super().__init__()
        self.slot,self.index = slot,index

    def forward(self,x):
        original,parts = self.slot.get()
        if x is not original:
            raise RuntimeError("QKV must share one input")
        return parts[self.index]


class DpuAttention(nn.Module):
    """Keep HF Llama attention math and KV handling. Fuse Q/K/V into one DPU call."""
    def __init__(self,attention,output=True):
        super().__init__()
        if attention.training:
            raise ValueError("Call eval() first")
        projections = [attention.q_proj,attention.k_proj,attention.v_proj]
        if any(p.bias is not None for p in projections):
            raise ValueError("Only bias-free QKV supported")
        self.sizes = [p.out_features for p in projections]
        with torch.device("meta"):
            merged = nn.Linear(projections[0].in_features,sum(self.sizes),bias=False)
        merged.weight = nn.Parameter(torch.cat([p.weight.detach() for p in projections]),requires_grad=False)
        self.qkv = DpuLinear(merged)
        self.slot = ContextVar("qkv")
        self.inner = copy(attention)
        self.inner._modules = attention._modules.copy()
        for i,name in enumerate(("q_proj","k_proj","v_proj")):
            setattr(self.inner,name,_Part(self.slot,i))
        if output:
            self.inner.o_proj = DpuLinear(attention.o_proj)
        self.eval()

    def forward(self,hidden_states,*args,**kwargs):
        parts = self.qkv(hidden_states).split(self.sizes,dim=-1)
        token = self.slot.set((hidden_states,parts))
        try:
            return self.inner(hidden_states,*args,**kwargs)
        finally:
            self.slot.reset(token)
