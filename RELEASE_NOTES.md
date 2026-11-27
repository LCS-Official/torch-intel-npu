# v0.3.0-alpha.1 Experimental Preview

This preview combines the development work since v0.2.0 into one mainline source snapshot. It adds a classification-loss correctness fix and explicit four-bit SmolLM2 decoder execution, together with the numerical studies and reports.

## Changes

- Classification-loss autograd now preserves the tested source-version behavior after layout copies. Backward rejects mutations of saved original labels or NLL inputs in the same cases as the tested CPU implementation.
- `FrozenSmolLayer` and `FrozenSmolStack` accept `mode="w4a16"` and `mode="nf4a16"`, with group-32 weight preparation or matching explicit packed weights. FP16 activations, outputs and KV remain unchanged.
- DPU evidence validation now follows the weight format. W8 still requires INT8 matrix evidence; four-bit decompression requires FP16 matrix evidence. NF4 single-row projections pad internally to 32 rows and trim to avoid a driver 8.3 compilation failure.
- S47–S59 retain layerwise, attention, activation, weight-decoding and calibration diagnostics. The studies retain the existing default calibration. Subsequent work focuses on model coverage and compatibility.
- The cumulative snapshot includes all previously separate development branches, refreshed source hashes, an English default README and Chinese language button. Reports remain; raw experiment arrays and logs are excluded.

## Execution and quality are separate

The 30-layer SmolLM2-135M decoder passes bounded forward, prefill and decode checks for each format. The frozen adapter decodes packed four-bit weights and computes on the DPU in FP16.

The same eight-prompt S60 corpus scores 257 EOS-bounded positions against the original-weight FP16 CPU model:

| Mode | Original-model quality passes | Matching next token |
|---|---:|---:|
| FP16 | 257/257 | 257/257 |
| Plain per-row RTN W8 | 96/257 | 247/257 |
| Group-32 INT4 | 0/257 | 188/257 |
| Group-32 NF4 | 0/257 | 214/257 |

The gates remain raw-logit relative L2 < 0.03 and KL < 0.02. The W8 control uses plain per-row RTN on the S60 corpus. The older calibration studies use evaluation sets of 142 or 290 positions and different weight configurations. Use FP16 when reference-model quality is required.

NF4's full-stack warm check uses an explicit 1 GiB graph-cache budget; 512 MiB causes LRU eviction and recompilation. The production default remains 512 MiB. Four-bit packing reduces source constant bytes. The compiler may expand these constants when building the graph.

## Validation and upgrade

The reference platform remains Windows x64, Core Ultra 7 258V, NPU4000 `8086:643e`, driver 32.0.100.5540, compiler 8.3, Python 3.12, Torch 2.14.1+cpu. See [release validation](RELEASE_READINESS.md) for the cumulative checkout's offline and real-NPU checks and the reused-host-component boundary.

From v0.2.0, update the complete source snapshot and restart Python. Native sources, kernel files, requirements and host ABI are unchanged; matching v0.2.0 host components can be reused. First installation and upgrades from v0.1.0 still require the build procedure in [INSTALL.md](INSTALL.md). No wheel or model weights are distributed.

This release preserves the earlier tags and commits. The GitHub source archives contain source, licensed source-backed kernel companions, provenance and Markdown reports; they exclude environments, toolchains, host binaries and driver-generated graph data. Run `python -B tools/export_source_release.py --verify .` before creating local build outputs.

## Remaining limits

- PyTorch exposes the backend as `intel_npu` through PrivateUse1. The compatibility matrix lists the status of CUDA runtime, PTX, and XPU integration.
- Four-bit frozen inference does not provide four-bit training, QLoRA, arbitrary checkpoint import or general Hugging Face migration. New modes are validated only at the reported shapes and KV lengths; their free generation, PPL and grouped decode are not certified.
- The [W8 quality regression](npunlock-probe/research/results/w8-guarded-quality/REPORT.md) reproduced the 16 remaining failures for the optional residual correction policy.
- General autograd/layout mutation, higher-order gradients, long-term AMP training, broad optimizer modes and serialization/compile integration remain incomplete.
- Smol KV capacity remains 64 positions. Blockwise attention/NestedTensor support is experimental.
- The native partial-teardown root cause remains unresolved; graph-family retirement and cache budgets retain their documented costs and limits.
- Asynchronous streams/events, distributed execution, GPU+NPU collaboration and arbitrary 14 GiB training remain uncertified or unimplemented.

Full contracts are in [COMPATIBILITY.md](COMPATIBILITY.md). Numerical studies: [S46 loss fix](npunlock-probe/research/results/loss-source-versions/REPORT.md), [S59 closeout](npunlock-probe/research/results/w8-native-down-check/REPORT.md), and [S60 four-bit execution](npunlock-probe/research/results/smollm-lowbit-coverage/REPORT.md). Attribution remains in [REFERENCES.md](REFERENCES.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), NOTICE and LICENSES.

---

本预览修正了分类损失反向中的原始 Tensor 版本检查，并增加 SmolLM2 的 INT4/NF4 解码器入口。两种四位格式均通过局部执行检查，原模型质量通过数均为 0/257，FP16 为 257/257。从 v0.2.0 升级可复用匹配的宿主组件。首次安装和从 v0.1.0 升级需按上文的安装说明构建。
