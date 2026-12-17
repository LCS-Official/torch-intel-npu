"""Compare output hashes and timings across independent launches."""
import hashlib
import time
import statistics
import sys
import torch
from torch_npu_linear import DpuAttention, n
from torch_npu_swiglu import prepare_swiglu
from torch_npu_dpu_cache import cache_stats
from transformers import AutoModelForCausalLM

@torch.no_grad()
def main():
    torch.set_num_threads(6)
    model = AutoModelForCausalLM.from_pretrained(
        sys.argv[1] if len(sys.argv)>1 and not sys.argv[1].startswith("--") else 'models/SmolLM2-135M-Instruct',
        local_files_only=True,dtype=torch.float32).eval()
    ids = torch.arange(256).view(1,-1)+1000
    start = time.perf_counter()
    for l,b in zip(model.model.layers,prepare_swiglu(model)):
        l.mlp = b
        l.self_attn = DpuAttention(l.self_attn,output="--qkv-only" not in sys.argv)
    print("prepare",time.perf_counter()-start,flush=True)
    times=[]
    for i in range(6):
        before=n.stats()
        start=time.perf_counter()
        y=model(ids,use_cache=False).logits
        times.append(time.perf_counter()-start)
        after=n.stats()
        digest=hashlib.sha256(y.numpy().tobytes()).hexdigest()
        if not i:
            first=digest
        assert first==digest and torch.isfinite(y).all()
    print(cache_stats(),first,times[0],statistics.median(times[1:]),
          {k:after[k]-before[k] for k in ('npu_calls','host_upload_copies','host_download_copies')})

if __name__=='__main__':
    main()
    n.shutdown()
