"""SmolLM2 64-position greedy generation and synchronized backend timing."""
import time,sys,statistics
from pathlib import Path
import torch
from tokenizers import Tokenizer

path=Path("models/SmolLM2-135M-Instruct")
tok=Tokenizer.from_file(str(path/"tokenizer.json"))
ids=tok.encode("The capital of France is Paris. The capital of Germany is").ids
torch.set_num_threads(6)

@torch.no_grad()
def main():
    import torch_intel_npu
    from torch_npu_smollm import FrozenSmolStack
    from torch_npu_smollm_io import FrozenSmolIO
    io=FrozenSmolIO.from_checkpoint(path).eval()
    stack=FrozenSmolStack(path,num_layers=30,mode="fp16").eval()
    assert len(ids)+24<=64
    def run():
        start=time.perf_counter()
        h,cache=stack.prefill(io.embed_tokens(torch.tensor([ids])).to("intel_npu"))
        tokens=[]
        for i in range(24):
            if i:
                h,cache=stack.decode(io.embed_tokens(torch.tensor([[tokens[-1]]])).to("intel_npu"),cache)
            scores=io.logits(h.cpu()[:,-1:])
            assert torch.isfinite(scores).all()
            tokens.append(int(scores.argmax()))
            if not i:
                first=time.perf_counter()
                print("first",first-start,flush=True)
        end=time.perf_counter()
        assert all(c.length==len(ids)+23 for c in cache)
        return tokens,first-start,end-first
    cold=run()
    print(cold,tok.decode(ids+cold[0]),flush=True)
    warm=[run() for _ in range(5)]
    assert all(v[0]==cold[0] for v in warm)
    print("TTFT",statistics.median(v[1] for v in warm),"tok/s",23/statistics.median(v[2] for v in warm),flush=True)
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32).eval()
    ref=model(torch.tensor([ids+cold[0][:-1]]),use_cache=False).logits[0,len(ids)-1:].argmax(-1)
    print("matched",int((ref==torch.tensor(cold[0])).sum()),"/24",flush=True)

if __name__=="__main__":
    main()
    import gc,torch_intel_npu as n
    gc.collect()
    n.shutdown()
