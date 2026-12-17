"""Two-process, independent SmolLM2 256-token prefill smoke benchmark."""
import sys,time,json,subprocess,statistics,os
from queue import SimpleQueue,Empty
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from torch.nn import functional as F

root=Path("models/SmolLM2-135M-Instruct")
torch.set_num_threads(4)
ids=[torch.arange(256)[None]+j for j in (1000,2000,3000,4000)]

def gpu_model():
    with (root/"model.safetensors").open("rb") as f:
        header=json.loads(f.read(int.from_bytes(f.read(8),"little")))
        offset=f.tell()
        w={}
        for name,d in header.items():
            if name.startswith("model."):
                a,b=d["data_offsets"]
                f.seek(offset+a)
                dtype={"BF16":torch.bfloat16,"F32":torch.float32,"F16":torch.float16}[d["dtype"]]
                w[name]=torch.frombuffer(bytearray(f.read(b-a)),dtype=dtype).reshape(d["shape"]).half().to("xpu")
    angles=torch.outer(torch.arange(256).float(),100000**(-torch.arange(0,64,2).float()/64)).repeat(1,2)
    cos,sin=angles.cos().half().to("xpu"),angles.sin().half().to("xpu")
    def rotate(x):
        return x*cos+torch.cat((-x[...,32:],x[...,:32]),-1)*sin
    def norm(x,name):
        return F.rms_norm(x.float(),(576,),eps=1e-5).half()*w[name+".weight"]
    def run(t):
        emb=w["model.embed_tokens.weight"]
        x=F.embedding(t.to("xpu"),emb)
        for i in range(30):
            p=f"model.layers.{i}."
            h=norm(x,p+"input_layernorm")
            def proj(name,z):
                return F.linear(z,w[p+name+".weight"])
            def heads(name):
                return proj("self_attn."+name+"_proj",h).view(1,256,-1,64).transpose(1,2)
            q,k,v=rotate(heads("q")),rotate(heads("k")),heads("v")
            a=F.scaled_dot_product_attention(q,k.repeat_interleave(3,1),v.repeat_interleave(3,1),is_causal=True)
            x=x+proj("self_attn.o_proj",a.transpose(1,2).reshape(1,256,576))
            h=norm(x,p+"post_attention_layernorm")
            x=x+proj("mlp.down_proj",F.silu(proj("mlp.gate_proj",h))*proj("mlp.up_proj",h))
        return F.linear(norm(x[:,-1:],"model.norm"),emb).cpu().float()
    return run


def dispatch(workers, requests, mode):
    """Drain a finite burst, preserving input order. One synchronous worker per device."""
    if mode not in ("N","G","fixed","weighted","dynamic") or not requests:
        raise ValueError("Invalid queue mode or empty requests")
    active = mode if mode in ("N","G") else "NG"
    shared = SimpleQueue()
    queues = {name: SimpleQueue() if mode in ("fixed","weighted") else shared for name in active}
    results = [None]*len(requests)
    for i, item in enumerate(requests):
        queues["NNG"[i%3] if mode=="weighted" else active[i%len(active)]].put((i,item))

    def drain(name):
        while True:
            try:
                i,item = queues[name].get_nowait()
            except Empty:
                return
            start = time.perf_counter()
            token = workers[name](item)
            end = time.perf_counter()
            results[i] = (token,name,(end-start)*1000,(end-begin)*1000)

    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        begin = time.perf_counter()
        futures = [pool.submit(drain,name) for name in active]
        for future in futures:
            future.result()
        elapsed = time.perf_counter()-begin
    return results,elapsed


@torch.no_grad()
def main():
    if len(sys.argv)<2:
        raise SystemExit("Pass the absolute path of a Python interpreter with PyTorch XPU")
    if sys.argv[1]=="worker":
        fn=gpu_model()
        for t in ids:
            print(json.dumps(fn(t).flatten().tolist()),flush=True)
        for line in sys.stdin:
            t=torch.tensor([json.loads(line)],dtype=torch.long)
            print(int(fn(t).argmax()),flush=True)
        return
    from transformers import AutoModelForCausalLM
    from torch_npu_resident import ResidentDecoder,n
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32).eval()
    decoder=ResidentDecoder(root)

    @torch.no_grad()
    def run(t):
        h=decoder(model.model.embed_tokens(t))
        return model.lm_head(model.model.norm(h[:,-1:]))

    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    env["PATH"]=str(Path(sys.argv[1]).parent)+";"+str(Path(sys.argv[1]).parent/"Library/bin")+";"+env["PATH"]
    with subprocess.Popen([sys.argv[1],__file__,"worker"],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        def gpu(t):
            print(json.dumps(t[0].tolist()),file=child.stdin,flush=True)
            return int(child.stdout.readline())
        try:
            targets=[]
            for t in ids:
                other=torch.tensor(json.loads(child.stdout.readline()))
                cpu=model(t,use_cache=False,logits_to_keep=1).logits.flatten()
                targets.append(int(cpu.argmax()))
                for y in (other,run(t).flatten()):
                    assert float((cpu-y).norm()/cpu.norm())<.05 and int(y.argmax())==targets[-1]
            workers={"N":lambda t:int(run(t).argmax()),"G":gpu}
            short = "--short" in sys.argv
            reps = 48 if short else 96
            modes = ("N","G","fixed","dynamic","dynamic","fixed","G","N","fixed","N","dynamic","G") if short else (
                "N","weighted","dynamic","dynamic","N","weighted","weighted","dynamic","N")
            print("mode requests_per_s npu_count service_p95_ms completion_p95_ms")
            for mode in modes:
                rows,elapsed=dispatch(workers,ids*reps,mode)
                assert [r[0] for r in rows]==targets*reps
                p95=lambda i:statistics.quantiles([r[i] for r in rows],n=100,method="inclusive")[94]
                print(mode,round(len(rows)/elapsed,2),sum(r[1]=="N" for r in rows),
                      round(p95(2),2),round(p95(3),2),flush=True)
        finally:
            child.stdin.close()

if __name__=="__main__":
    main()
    if sys.argv[1]!="worker":
        import torch_intel_npu
        torch_intel_npu.shutdown()
