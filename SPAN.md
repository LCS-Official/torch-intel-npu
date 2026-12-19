# LiveAction SPAN ×2 on Intel NPU4000

This branch adds liveaction_span.py. It folds the Conv3XC kernels in FP32 before casting to FP16, runs six SPAB blocks and the reconstruction convolution on the NPU, and uses CPU pixel shuffle. The XPU path uses the same fused weights. [LC ResoX v0.5](https://github.com/LCS-Official/LC-ResoX/tree/v0.5) includes a matching copy and the ordered shared-memory video pipeline.

Follow [INSTALL.md](INSTALL.md). Obtain [2xLiveActionV1 SPAN](https://openmodeldb.info/models/2x-LiveActionV1-SPAN) separately. Use the PyTorch checkpoint, renamed live.pth, and follow the model license. Tested SHA-256 8b166c75831ea7f694d9058ee9c8df8148af8cc1d2b57e69e6581b15cab572f7.

Run the following script in the configured NPU environment with the repository on PYTHONPATH. The input is normalized RGB NCHW. The result is an unclipped CPU tensor. The first run compiles a shape-specific graph.

```python
import torch
from liveaction_span import fuse, graph
with torch.inference_mode():
    run = graph(fuse("live.pth"), 1128, 640)
    y = run(torch.zeros(1, 3, 1128, 640, dtype=torch.float16))
    assert y.shape == (1, 3, 2256, 1280) and torch.isfinite(y).all()
```

Tested on Core Ultra 7 258V with 640×1128 and 720×1270 inputs. Other dimensions may exceed full-frame device limits. Model weights and compiled graphs are excluded.
