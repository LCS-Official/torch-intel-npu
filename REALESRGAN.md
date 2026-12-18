# Real-ESRGAN x2plus on Lunar Lake

Experimental community benchmark for Windows, Core Ultra 7 258V, NPU4000 and Arc 140V. This branch is independent of Intel and the [Real-ESRGAN project](https://github.com/xinntao/Real-ESRGAN). Bring your own trusted RealESRGAN_x2plus.pth with params_ema and a ten-frame RGB clip. No weights, video, native binaries or compiled graphs are included.

## Run from the repository root

Follow [installation](INSTALL.md) to build the NPU extension. The test used torch 2.14.1+cpu on the NPU side and torch 2.12.0+xpu with NumPy in a separate XPU environment. The XPU worker uses a private mkldnn convolution overload. Other releases may differ. Prepare an RGB uint8 NumPy array with exactly ten 1270 by 720 frames (height first). The example below requires OpenCV only for input preparation. Use a clip with this decoded size.

~~~powershell
python -c "import cv2,numpy as np; c=cv2.VideoCapture('clip.mp4'); a=np.stack([cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2RGB) for _ in range(10)]); np.save('frames.npy',a)"
$env:TORCH_INTEL_NPU_DPU_CACHE = "$PWD\.resident-cache\x2plus"
.\run_torch_npu.ps1 -Script .\realesrgan_xfire.py -ScriptArguments 'D:\envs\xpu\python.exe','RealESRGAN_x2plus.pth','frames.npy'
python test_realesrgan_schedule.py
~~~

Choose a trusted absolute interpreter path and a private single-writer cache. Cached programs contain model weights. Allow several minutes for first compilation. Only the NPU graph preparation and first execution are included in the printed startup time. The script returns RGB to host memory and prints timing and errors. It discards outputs after comparison. No video is encoded.

## Scheduling

Five four-block graphs and one three-block graph execute 23 RRDBs. One CPU thread submits NPU work. Two shared FP16 feature slots alternate. Each slot is reused only after the synchronous XPU tail finishes. The GPU recomputes the skip from RGB. Device transfers still occur.

- gpu runs all ten frames through the fused XPU path.
- spread runs seven NPU bodies with XPU tails and interleaves three complete XPU frames.
- parts keeps one XPU generator live across tail calls. It yields after blocks 6, 12 and 18. At each boundary the host synchronizes XPU and checks the pending NPU future. Leftover work drains after the final tail.

The schedule function takes a pool and two callbacks. Reuse requires bounded slot ownership, a synchronous tail callback and a resumable GPU callback returning true on frame completion. Test coverage includes delayed and immediately ready futures. The fixed partition is intended for throughput. Returning frames in order in a player needs an output queue.

## Measurements

Two passes over the same ten decoded frames, input preparation through uint8 host readback. Timings exclude startup, warmup and error comparison. Local development runtime with the same benchmark logic. No clean-machine installation test.

| Mode | Seconds per ten frames | Aggregate FPS | NPU future wait in seconds |
|---|---|---:|---|
| gpu | 13.957 / 18.324 | 0.620 | n/a |
| spread | 11.675 / 12.664 | 0.822 | 0.917 / 0.901 |
| parts | 11.425 / 12.591 | 0.833 | 0.000 / 0.000 |

Parts gained about 1.3% over spread in this run. Variation exceeds that difference. Wait measures time blocked on future.result() only. It cannot establish GPU occupancy or LPDDR saturation. Both hybrid schedules had per-frame mean absolute errors below 0.134 on the 0–255 scale against fused XPU. The three GPU-only frames matched exactly. No temporal quality assessment or sustained performance claim.

The ELF parser now reads each relocation table once per section. All six graph outputs were checked together on a sample frame against the paired graph implementation. The legacy NPU4000 offline suite needs local binary fixtures. With local fixtures the baseline and branch both passed 11 of 16 tests. Existing failures concern broadcast, DMA capacity, matrix concatenation, permutation and kernel size expectations.
