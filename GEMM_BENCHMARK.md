# Lunar Lake FP32 matrix dispatch

On a Core Ultra 7 258V, the existing eight-worker SHAVE kernel handles selected rectangular products without expanding both operands to M × K × N. It keeps the full K dimension and compensated accumulation. Packed right operands live for one multiplication. Other shapes retain the existing fallback.

A separate unit-stride, unpadded 1×1 convolution path skips unfold and the corresponding input-gradient fold when the workspace fits. This avoids the observed driver failure on the 128×128 segmentation head. The driver failure itself remains unexplained.

## Reproduce

Run from the repository root after building the device backend.

~~~powershell
.\run_torch_npu.ps1 -Script .\test_pointwise_conv.py
.\run_torch_npu.ps1 -Script .\test_rect_dispatch.py
.\run_torch_npu.ps1 -Script .\compare_gemm_models.py
.\run_torch_npu.ps1 -Script .\compare_unet128.py
.\run_torch_npu.ps1 -Script .\unet_probe.py -ScriptArguments 'float32','128'
~~~

The comparisons use the same weights and inputs. Both modes include the pointwise convolution fix. The baseline enables dedicated dispatch only for 128 and 256 squares. Times are synchronized medians of three warm runs after one cold run per mode. Forward plus backward excludes optimizer and loss. The FFN has 32 tokens and two linear layers (128 → 256 → 128) with ReLU. The segmentation network has 7,470 parameters. Results describe these shapes on one machine.

| Workload | Baseline ms | Extended ms | Calls before → after |
|---|---:|---:|---:|
| FFN forward + backward | 1107.32 | 363.46 | 417 → 202 |
| 32×32 U-Net forward + backward | 1209.43 | 1028.30 | 851 → 1020 |
| 128×128 U-Net inference | 4120.26 | 3577.70 | 4519 → 6689 |

The two backward comparisons had zero maximum difference across outputs and parameter gradients. The 128×128 inference comparison alternated modes and checked each output against CPU FP32. More packing and assembly calls remain a cost for U-Net. The final comparison did not repeat 128×128 training or measure a full Transformer.
