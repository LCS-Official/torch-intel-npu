# Experimental Arc 140V + Lunar Lake NPU request scheduling

This benchmark runs two independent SmolLM2-135M-Instruct replicas. The NPU process uses the resident FP16 decoder with CPU endpoints. A separate XPU Python process runs a PyTorch FP16 implementation with SDPA. Each request processes 256 tokens and returns one greedy next-token ID. This measures prefill throughput, not generation speed, training or splitting a single request.

## Run

Build the NPU backend and install requirements-models.txt. Put the original local checkpoint under models/SmolLM2-135M-Instruct with model.safetensors. Run from the repository root. Pass a trusted XPU Python executable as the first argument. Tested with torch 2.14.1+cpu for the NPU extension and 2.12.0+xpu for the Arc GPU. The GPU worker reads the fixed checkpoint layout directly. Do not substitute arbitrary models.

~~~powershell
.\run_torch_npu.ps1 -Script .\xfire_queue.py -ScriptArguments 'D:\envs\xpu\python.exe'
.\run_torch_npu.ps1 -Script .\xfire_queue.py -ScriptArguments 'D:\envs\xpu\python.exe','--short'
~~~

Four fixed synthetic input sequences repeat in a finite burst. Both devices check final logits against CPU FP32 before timing. All timed token IDs must match the reference in request order. Each device pulls its next job after completing the previous one. GPU timings include pipe transport. Compilation, model loading and queue construction are excluded. Service P95 starts at dequeue. Completion P95 starts at burst launch and includes queueing.

## Local results

Core Ultra 7 258V, medians across three rounds per mode. Each P95 column reports the median of three per-round percentiles.

| Requests | Policy | Requests/s | Service P95 ms | Completion P95 s |
|---:|---|---:|---:|---:|
|192|NPU only|34.54|32.30|5.29|
|192|GPU only|28.84|41.54|6.34|
|192|Equal split|29.75|100.70|6.06|
|192|Dynamic|43.34|77.91|4.20|
|384|NPU only|32.09|35.35|11.37|
|384|Fixed 2 NPU to 1 GPU|39.33|78.03|9.12|
|384|Dynamic|39.36|82.13|9.30|

Dynamic assigned 245, 253 and 262 of 384 requests to the NPU. It improved burst throughput by 22.7% over NPU only and effectively tied the tuned fixed split. Service latency increased. The short runs varied substantially. No package power measurement was available.

## Separate KV generation smoke test

Run the following in the NPU environment. It uses the existing 64-position cache and a fixed short prompt. It does not use the dual-device queue or the 256-token resident path.

~~~powershell
.\run_torch_npu.ps1 -Script .\kv_generate.py
~~~

On the same machine the five warm runs produced identical 24-token continuations. Median first-token time was 19.06 ms and subsequent decode reached 68.22 tokens/s. CPU agreed on 24/24 next-token choices for this prompt.
