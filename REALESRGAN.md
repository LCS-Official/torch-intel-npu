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

Choose a trusted absolute interpreter path and a private single-writer cache. Cached programs contain model weights. Allow several minutes for first compilation. Only the NPU graph preparation and first execution are included in the printed startup time. The script returns RGB to host memory and prints timing and errors. Benchmark mode discards outputs. Export writes raw frames for external encoding.

## Scheduling

Five four-block graphs and one three-block graph execute 23 RRDBs. One CPU thread submits NPU work. Two shared FP16 feature slots alternate. Each slot is reused only after the synchronous XPU tail finishes. The GPU recomputes the skip from RGB. Device transfers still occur.

- gpu runs all ten frames through the fused XPU path.
- spread runs seven NPU bodies with XPU tails and interleaves three complete XPU frames.
- parts keeps one XPU generator live across tail calls. The parts2 baseline checks every two blocks. At each boundary the host synchronizes XPU and checks the pending NPU future. Leftover work drains after the final tail.

The schedule function takes a mode, a pool and two callbacks. Reuse requires bounded slot ownership, a synchronous tail callback and a resumable GPU callback returning true on frame completion. Test coverage includes delayed and immediately ready futures. The fixed partition is intended for throughput. Returning frames in order in a player needs an output queue.

## Measurements

Two passes over the same ten decoded frames, input preparation through uint8 host readback. Timings exclude startup, warmup and error comparison. Local development runtime with the same benchmark logic. No clean-machine installation test.

| Mode | Seconds per ten frames | Aggregate FPS | NPU future wait in seconds |
|---|---|---:|---|
| gpu | 13.957 / 18.324 | 0.620 | n/a |
| spread | 11.675 / 12.664 | 0.822 | 0.917 / 0.901 |
| parts | 11.425 / 12.591 | 0.833 | 0.000 / 0.000 |

Parts gained about 1.3% over spread in this run. Variation exceeds that difference. Wait measures time blocked on future.result() only. It cannot establish GPU occupancy or LPDDR saturation. Both hybrid schedules had per-frame mean absolute errors below 0.134 on the 0–255 scale against fused XPU. The three GPU-only frames matched exactly. These figures describe the initial short benchmark.

The ELF parser now reads each relocation table once per section. All six graph outputs were checked together on a sample frame against the paired graph implementation. The legacy NPU4000 offline suite needs local binary fixtures. With local fixtures the baseline and branch both passed 11 of 16 tests. Existing failures concern broadcast, DMA capacity, matrix concatenation, permutation and kernel size expectations.

## Adaptive queue experiment

Use 10, 20 or 30 frames in multiples of ten. This revision runs fused GPU first, then fixed two-block scheduling, adaptive twice and fixed again. Fixed scheduling repeats ten-frame windows. Adaptive scheduling shares one FIFO across the clip. It limits outstanding NPU requests to two slots and keeps one resumable XPU frame. Moving averages of NPU service time and XPU block time select one to three blocks between checks. The last frame uses a heuristic threshold of 18 block times to avoid a long GPU drain.

On 20 frames, fixed and adaptive achieved 0.888 and 0.888 FPS respectively. Mean explicit wait fell from 1.578 to 0.609 seconds per clip. This measures blocking on NPU futures only. The two adaptive passes both assigned six frames to GPU and fourteen to the NPU body, with different frame indices. No clear throughput advantage was demonstrated. Output is checked against the fused GPU run by index.
## GPU feature workspace

Append '--layout','reuse' to the PowerShell ScriptArguments list to test the optional NHWC workspace. The default base path uses torch.cat. Each active GPU frame owns one 192-channel buffer for 69 dense blocks. XPU may repack noncontiguous views. Explicit concatenation-related read plus write volume falls from 36.34 to 12.11 GB per GPU-only frame. Actual DRAM traffic is unmeasured. Ten FP16 outputs matched exactly in a local alternating comparison. Median GPU time fell from 1.638 to 1.466 seconds. Two ten-frame runs per configuration showed a 2.2% throughput gain with fixed scheduling and 4.3% with adaptive scheduling.

## Ordered export and graph submission

Append `'--group','2','--layout','reuse','--export','out.rgb'` to the PowerShell argument list for fixed 7:3 scheduling and two-RRDB GPU checkpoints. Export accepts a positive multiple of ten frames. It writes ten frames at a time in input order. Use a new output path and allow 10,972,800 bytes per frame. A failed run can leave a partial file. Inference timing excludes writes, compilation, warmup, input decoding and encoding.

Group 0 submits each graph individually. Group 2 submits pairs of resident graphs synchronously with three rotating buffers. The extra buffer protects the group input. Group sizes 1 and 4 are also accepted.

Example silent encoding at 24000/1001 fps. Adjust the rate to your input.

~~~powershell
ffmpeg -n -f rawvideo -pix_fmt rgb24 -s 1440x2540 -r 24000/1001 -i out.rgb -c:v libx264 -crf 16 -pix_fmt yuv420p out.mp4
~~~


### Local sustained test

On one 240-frame clip, group 2 with the reuse layout completed inference in 194.27 seconds (1.235 FPS). Each successive 60-frame window averaged 1.277, 1.226, 1.229 and 1.211 FPS. Including RGB writes took 195.09 seconds. A separate H.264 encode at 24000/1001 fps decoded to exactly 240 frames of 1440 by 2540. This test used an existing local native build and cached graphs. No simultaneous GPU-only control or perceptual quality evaluation was performed.
