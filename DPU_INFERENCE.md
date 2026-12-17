# Frozen FP16 DPU projections for SmolLM2

This experimental adapter runs SwiGLU, a concatenated Q/K/V projection and optionally the attention output projection on Lunar Lake. The original Transformers implementation handles attention, RoPE and residuals on CPU. The CPU also computes embeddings, normalization and logits. Explicit adapters leave ordinary training and torch.nn.Linear unchanged.

## Reproduce

Build the backend per INSTALL.md and install requirements-models.txt. Supply a local SmolLM2-135M-Instruct checkpoint. The scripts do not download weights.

~~~powershell
.\run_torch_npu.ps1 -Script .\test_dpu_linear.py
.\run_torch_npu.ps1 -Script .\linear_eval.py -ScriptArguments '--model','D:\models\SmolLM2-135M-Instruct'
.\run_torch_npu.ps1 -Script .\linear_eval.py -ScriptArguments '--model','D:\models\SmolLM2-135M-Instruct','--batch'
~~~

## Use

~~~python
import torch
from torch_npu_linear import DpuLinear, DpuAttention
from torch_npu_swiglu import prepare_swiglu

# A standalone frozen projection. Supply a CPU FP32 or FP16 nn.Linear.
projection = DpuLinear(torch.nn.Linear(576, 192).eval())
with torch.no_grad():
    y = projection(torch.randn(1, 256, 576))

# Use a dedicated CPU FP32 SmolLM2 model in eval mode.
# calibration_ids and input_ids are CPU token ID tensors.
model.eval()
blocks = prepare_swiglu(model, calibration_ids)
layers = model.model.layers
original = [(l.mlp, l.self_attn) for l in layers]
try:
    for layer, block in zip(layers, blocks):
        layer.mlp = block
        layer.self_attn = DpuAttention(layer.self_attn, output=True)
    with torch.no_grad():
        logits = model(input_ids, use_cache=False, logits_to_keep=1).logits
finally:
    for layer, (mlp, attn) in zip(layers, original):
        layer.mlp, layer.self_attn = mlp, attn
~~~

Use output=False to keep the output projection on CPU. DpuLinear accepts nonempty CPU FP16/FP32 inputs or contiguous resident FP16 tensors and preserves input device and dtype. Computation uses FP16. The graph compiler must emit FP16 matrix descriptors. Unsupported shapes can fail compilation. Each new flattened row count triggers compilation. Adapters snapshot weights, so rebuild them after weight changes. Restore the original modules before saving or training. Do not move or serialize the wrappers. Use a separate inference model without concurrent module replacement.

## Local measurements

Core Ultra 7 258V, six CPU threads, Transformers 5.18.0, 30 layers. Median warm forward latency includes transfers. Each round randomizes variant order. All runs disable KV caching. Tokenization, calibration and compilation are excluded. The single case evaluates all logits for twelve 256-token excerpts from the English and Chinese READMEs. The batch case uses eight overlapping batches of sixteen 255-token excerpts and evaluates the final logit only.

| FP16 offload | Single ms | Single top-1 agreement | Batch ms | Batch top-1 agreement |
|---|---:|---:|---:|---:|
| CPU FP32 reference | 305.65 | 100% | 3513.34 | 100% |
| SwiGLU | 183.88 | 99.93% | 1627.49 | 100% |
| SwiGLU + QKV | 173.92 | 99.93% | 1339.76 | 100% |
| SwiGLU + QKV + output | 177.00 | 99.84% | 1184.05 | 100% |

Agreement compares to the CPU reference over 3,060 single-case positions and 128 repeated batch observations. Single-case cross entropy was 2.98402 on CPU and 2.98398 with all projections. The batch result is a 2.97x speedup over this CPU baseline. It does not measure autoregressive decoding or task accuracy. The first SwiGLU forward took 10.3 s single and 29.9 s batched. Adding QKV and output each triggered further compilation, sharing already compiled sessions.

SwiGLU also exposes experimental U8 and W8A8 paths. Keep FP16 for quality. An earlier U8-only FFN offload test agreed with CPU at just 73.4% of single-case positions. The attention adapter assumes the tested Llama implementation calls bias-free Q, K and V on the same hidden tensor. Other architectures and KV generation remain unverified.

A second single-case run measured 268.27 / 171.68 / 163.86 / 157.84 ms in table order with unchanged agreement. The relative ranking of QKV and QKV plus output varied across runs.

## Resident 256-token decoder and optional disk cache

For SmolLM2-135M-Instruct, ResidentDecoder keeps hidden states on the NPU across all 30 FP16 decoder layers. Each layer runs one graph. Input must be one unpadded sequence of 256 tokens starting at position zero. Embedding, final normalization and the language head run on CPU. This path does not support training, custom masks, KV caching or incremental generation.

~~~python
import torch
from transformers import AutoModelForCausalLM
from torch_npu_resident import ResidentDecoder

path = "models/SmolLM2-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()
decoder = ResidentDecoder(path)
ids = torch.arange(256)[None] + 1000
with torch.no_grad():
    hidden = decoder(model.model.embed_tokens(ids))
    logits = model.lm_head(model.model.norm(hidden))
~~~

Two warm comparisons using the twelve excerpts described above gave these median full-logit forward times on the 258V.

| Path | Run 1 ms | Run 2 ms | Top-1 agreement | Uploads / downloads / calls |
|---|---:|---:|---:|---:|
| CPU FP32 | 280.91 | 317.95 | 100% | 0 / 0 / 0 |
| FP16 projections and SwiGLU | 171.62 | 199.24 | 99.84% | 90 / 90 / 90 |
| Resident FP16 | 71.24 | 77.57 | 99.67% | 1 / 1 / 30 |

Run these commands after installing the optional model dependencies. Use a private, trusted cache directory. The files contain weights and executable device graphs. Checksums detect corruption but do not authenticate files. Caching is off by default. The single-writer budget is 256 MiB per directory, with no automatic eviction. The resident test uses about 254 MiB. Use separate directories for different workloads.

~~~powershell
.\run_torch_npu.ps1 -Script .\resident_eval.py -ScriptArguments '--model','D:\models\SmolLM2-135M-Instruct'
.\run_torch_npu.ps1 -Script .\test_dpu_cache.py
$env:TORCH_INTEL_NPU_DPU_CACHE = "$PWD\.resident-cache"
.\run_torch_npu.ps1 -Script .\resident_probe.py -ScriptArguments 'D:\models\SmolLM2-135M-Instruct'
.\run_torch_npu.ps1 -Script .\resident_probe.py -ScriptArguments 'D:\models\SmolLM2-135M-Instruct'
~~~

The probe evaluates only the final position after processing all 256 tokens. First forward fell from 14.94 s to 3.31 s in a new process with 30 hits. The logits hashes matched. Model loading is excluded. FP16 prepare_swiglu also accepts just the model now. Quantized modes still require calibration.
