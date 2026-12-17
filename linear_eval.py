"""Local HF SmolLM2 prefill comparison. No remote downloads."""
import gc
from torch_npu_linear import DpuAttention
import random
import statistics
import time
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch_npu_swiglu import prepare_swiglu, n


@torch.no_grad()
def main():
    batch = "--batch" in sys.argv
    torch.set_num_threads(6)
    path = Path(sys.argv[sys.argv.index("--model")+1]) if "--model" in sys.argv else Path("models/SmolLM2-135M-Instruct")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()
    layers = model.model.layers

    def chunks(name, count):
        root = Path(__file__).resolve().parent
        text = ((root/"source-release" if (root/"source-release").is_dir() else root)/name).read_text(encoding="utf-8")
        ids = tok(text, truncation=True, max_length=count*256, return_tensors="pt").input_ids
        return ids.reshape(count,256)

    samples = list(chunks("README.md",6).split(1)) + list(chunks("README.zh-CN.md",6).split(1))
    if batch:
        data = torch.cat([chunks("README.md",16),chunks("README.zh-CN.md",16)])
        samples = [data.roll(i*2,0)[:16].contiguous() for i in range(8)]
    variants = {"cpu":[l.mlp for l in layers]}
    variants["ffn"] = prepare_swiglu(model,chunks("INSTALL.md",4))
    variants["qkv"] = variants["full"] = variants["ffn"]
    orig = [l.self_attn for l in layers]
    attn = {"cpu":orig,"ffn":orig,"qkv":[DpuAttention(a,False) for a in orig],"full":[DpuAttention(a) for a in orig]}
    def run(mode, ids):
        for l,a in zip(layers,attn[mode]):
            l.self_attn=a
        for layer,block in zip(layers,variants[mode]):
            layer.mlp = block
        start = time.perf_counter()
        if batch:
            y = model(ids[:,:-1],use_cache=False,logits_to_keep=1).logits[:,0]
        else:
            y = model(ids,use_cache=False).logits[0,:-1]
        return y,(time.perf_counter()-start)*1000
    for mode in variants:
        print("first",mode,run(mode,samples[0])[1],flush=True)
    rng = random.Random(42)
    metrics = {mode:[] for mode in variants}
    before = n.stats()
    for ids in samples:
        order = list(variants)
        rng.shuffle(order)
        outputs = {mode:run(mode,ids) for mode in order}
        ref = outputs["cpu"][0]
        for mode,(y,ms) in outputs.items():
            if not torch.isfinite(y).all():
                raise RuntimeError("Nonfinite logits")
            loss = torch.nn.functional.cross_entropy(y,ids[:,-1] if batch else ids[0,1:])
            agree = (y.argmax(-1)==ref.argmax(-1)).float().mean()
            kl = torch.nn.functional.kl_div(y.log_softmax(-1),ref.softmax(-1),reduction="batchmean")
            metrics[mode].append((ms,float(loss),float(agree),float(kl)))
    assert before["session_creations"]==n.stats()["session_creations"]
    for mode,rows in metrics.items():
        times,loss,agree,kl = zip(*rows)
        print(mode,statistics.median(times),statistics.mean(loss),statistics.mean(agree),statistics.mean(kl),flush=True)


if __name__=="__main__":
    main()
    gc.collect()
    n.shutdown()
