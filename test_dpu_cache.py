"""Exercise private DPU cache with fresh processes using the same input."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def worker(seed):
    import torch
    from torch_npu_linear import DpuLinear,n
    from torch_npu_dpu_cache import cache_stats
    torch.manual_seed(seed)
    linear=torch.nn.Linear(576,192)
    x=torch.randn(256,576)
    with torch.no_grad():
        y=DpuLinear(linear)(x)
        torch.testing.assert_close(y,linear(x),atol=.003,rtol=.003)
    print(cache_stats(),flush=True)
    n.shutdown()
    return cache_stats()


if __name__=="__main__":
    if len(sys.argv)>1:
        seed,hits,builds,invalid=map(int,sys.argv[1:])
        stats=worker(seed)
        assert (stats["hits"],stats["builds"],stats["invalid"])==(hits,builds,invalid)
    else:
        with tempfile.TemporaryDirectory() as root:
            def check(*args):
                subprocess.run([sys.executable,__file__,*map(str,args)],check=True,
                    env=dict(os.environ,TORCH_INTEL_NPU_DPU_CACHE=root))
            check(42,0,1,0)
            check(42,1,0,0)
            path,=Path(root).glob("lunar-v1/*.dpu")
            path.write_bytes(b"corrupt")
            check(42,0,1,1)
            check(43,0,1,0)
            check(42,1,0,0)
