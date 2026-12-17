"""Local HF SmolLM2 prefill comparison. No remote downloads."""
import gc
from torch_npu_linear import DpuAttention
from torch_npu_resident import ResidentDecoder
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
    variants = {"cpu":[l.mlp for l in layers]}
    variants["full"] = prepare_swiglu(model)

    variants["resident"]=None
    orig=[l.self_attn for l in layers]
    proj=[DpuAttention(a) for a in orig]
    decoder=ResidentDecoder(path)
    def run(mode, ids):
        if mode=="resident":
            start=time.perf_counter()
            h=decoder(model.model.embed_tokens(ids))
            y=model.lm_head(model.model.norm(h))[0,:-1]
            return y,(time.perf_counter()-start)*1000
        for layer,a in zip(layers,orig if mode=="cpu" else proj):
            layer.self_attn=a
        for layer,block in zip(layers,variants[mode]):
            layer.mlp = block
        start = time.perf_counter()
        y = model(ids,use_cache=False).logits[0,:-1]
        return y,(time.perf_counter()-start)*1000
    for mode in variants:
        b=n.stats()
        y,t=run(mode,samples[0])
        print("first",mode,t,{k:n.stats()[k]-b[k] for k in ("host_upload_copies","host_download_copies","npu_calls")},flush=True)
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
            loss = torch.nn.functional.cross_entropy(y,ids[0,1:])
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
