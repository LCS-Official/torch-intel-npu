"""Compare the original and extended SHAVE dispatch on identical model inputs."""
import statistics
import time
from unittest.mock import patch
import torch
import torch_intel_npu as n
from unet_probe import UNet

def trial(name, model, x):
    model=model.to('intel_npu')
    x=x.to('intel_npu')
    grad=None
    results={}
    for mode,shapes in [('old',{(128,128,128),(256,256,256)}),('new',n._RECT_GEMM_SHAPES)]:
        with patch.object(n,'_RECT_GEMM_SHAPES',shapes), patch.object(n,'_TALL_GEMM_KN', set() if mode=='old' else n._TALL_GEMM_KN):
            times=[]
            for i in range(4):
                model.zero_grad(set_to_none=True)
                before=n.stats()
                start=time.perf_counter()
                y=model(x)
                if grad is None:
                    grad=torch.randn(y.shape).to('intel_npu')
                y.backward(grad)
                n.synchronize()
                times.append(1000*(time.perf_counter()-start))
                after=n.stats()
                if i:
                    assert before['session_creations']==after['session_creations']
            results[mode]=[v.detach().cpu() for v in [y]+[p.grad for p in model.parameters()]]
            print(name,mode,times,statistics.median(times[1:]),after['npu_calls']-before['npu_calls'],flush=True)
    for a,b in zip(results['old'],results['new']):
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
    print('max diff',max((a-b).abs().max().item() for a,b in zip(results['old'],results['new'])),flush=True)

if __name__=='__main__':
    torch.manual_seed(43)
    torch.set_num_threads(1)
    trial('FFN',torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.ReLU(),torch.nn.Linear(256,128)),torch.randn(1,32,128))
    trial('UNet',UNet(),torch.randn(1,1,32,32))
    n.shutdown()
