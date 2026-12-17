"""Full decoder cache and final-position benchmark on 256 contiguous tokens."""
import hashlib
import statistics
import sys
import time
import torch
from transformers import AutoModelForCausalLM
from torch_npu_resident import ResidentDecoder, n
from torch_npu_dpu_cache import cache_stats


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    path = sys.argv[1] if len(sys.argv)>1 else "models/SmolLM2-135M-Instruct"
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32).eval()
    decoder = ResidentDecoder(path)
    ids = torch.arange(256)[None]+1000
    def run(device):
        if device:
            h = decoder(model.model.embed_tokens(ids))
            return model.lm_head(model.model.norm(h[:,-1:]))
        return model(ids,use_cache=False,logits_to_keep=1).logits
    t = time.perf_counter()
    y = run(True)
    print("first",time.perf_counter()-t,cache_stats(),hashlib.sha256(y.numpy().tobytes()).hexdigest(),flush=True)
    run(False)
    times = [[],[]]
    for i in range(12):
        for device in (i%2,1-i%2):
            start=time.perf_counter()
            out=run(device)
            times[device].append(1000*(time.perf_counter()-start))
            if device:
                torch.testing.assert_close(y,out,rtol=0,atol=0)
            else:
                assert y.argmax()==out.argmax()
    print("CPU/resident ms",*[statistics.median(ts) for ts in times])


if __name__=="__main__":
    main()
    n.shutdown()
