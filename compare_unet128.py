"""Interleaved FP32 inference A/B on the same 128x128 grid."""
import time, statistics, torch
from unittest.mock import patch
import torch_intel_npu as n
from unet_probe import UNet

torch.manual_seed(42)
torch.set_num_threads(1)
torch.backends.mkldnn.enabled=False
model=UNet().eval()
x=torch.randn(1,1,128,128)
times={'old':[], 'new':[]}
with torch.no_grad():
    ref=model(x)
    model=model.to('intel_npu')
    x=x.to('intel_npu')
    for mode in ['old','new','new','old','old','new','new','old']:
        shapes={(128,128,128),(256,256,256)} if mode=='old' else n._RECT_GEMM_SHAPES
        tall=set() if mode=='old' else n._TALL_GEMM_KN
        with patch.object(n,'_RECT_GEMM_SHAPES',shapes), patch.object(n,'_TALL_GEMM_KN',tall):
            before=n.stats()
            start=time.perf_counter()
            y=model(x)
            n.synchronize()
            elapsed=time.perf_counter()-start
            after=n.stats()
            if times[mode]:
                assert after['session_creations']==before['session_creations']
            times[mode].append(elapsed)
            torch.testing.assert_close(y.cpu(),ref,atol=1e-5,rtol=1e-5)
            print(mode,elapsed,after['npu_calls']-before['npu_calls'],flush=True)
print({k:statistics.median(v[1:]) for k,v in times.items()})
