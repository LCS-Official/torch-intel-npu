"""Small segmentation U-Net, same weights and fixed synthetic batch on CPU/NPU."""
import copy, gc, statistics, sys, time
import torch
from torch import nn
import torch_intel_npu as npu

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a,self.b,self.c=block(1,4),block(4,8),block(8,16)
        self.d,self.e=block(24,8),block(12,4)
        self.pool=nn.MaxPool2d(2)
        self.up=nn.Upsample(scale_factor=2,mode="nearest")
        self.head=nn.Conv2d(4,2,1)

    def forward(self,x):
        a=self.a(x)
        b=self.b(self.pool(a))
        c=self.c(self.pool(b))
        d=self.d(torch.cat([self.up(c),b],1))
        return self.head(self.e(torch.cat([self.up(d),a],1)))

def flat(m,grad=False):
    return torch.cat([(p.grad if grad else p.detach()).cpu().float().flatten() for p in m.parameters()])

def run(dtype):
    torch.manual_seed(42)
    ref=UNet()
    size=int(sys.argv[2]) if len(sys.argv)>2 else 32
    y,x=torch.meshgrid(torch.arange(size),torch.arange(size),indexing="ij")
    label=(((x-14*size/32)**2+(y-17*size/32)**2)<121*(size/32)**2).long()[None]
    data=label[:,None].float()+torch.randn(1,1,size,size)*0.15
    dev="intel_npu"
    model=copy.deepcopy(ref).to(dtype).to(dev)
    inp,target=data.to(dtype).to(dev),label.to(dev)
    print(dtype,flat(ref).numel(),flush=True)
    model.eval()
    with torch.no_grad():
        base=ref(data)
        times=[]
        for i in range(6):
            start=time.perf_counter()
            out=model(inp)
            npu.synchronize()
            times.append(1000*(time.perf_counter()-start))
        assert out.device.type==dev
        pred=out.cpu().float()
        print("cold/warm ms",times[0],statistics.median(times[1:]),"mae/max",(pred-base).abs().mean().item(),(pred-base).abs().max().item(),"agree",(pred.argmax(1)==base.argmax(1)).float().mean().item(),flush=True)
    model.train()
    opts=[torch.optim.SGD(m.parameters(),lr=.1,foreach=False) for m in (ref,model)]
    times=[]
    initial=flat(model)
    for i in range(6):
        losses=[]
        for opt,m,z,t in zip(opts,[ref,model],[data,inp],[label,target]):
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(m(z),t)
            loss.backward()
            opt.step()
            if m is model:
                npu.synchronize()
                times.append(1000*(time.perf_counter()-start))
            losses.append(loss.detach().cpu().item())
        g,h=flat(ref,True),flat(model,True)
        assert torch.isfinite(h).all() and all(p.grad.device.type==dev for p in model.parameters())
        print(i,losses,"grad rel",(g-h).norm().item()/g.norm().item(),"update",(flat(model)-initial).norm().item(),flush=True)
    print("train ms",statistics.median(times[1:]),"calls",npu.stats()["npu_calls"],flush=True)

if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    run(getattr(torch,sys.argv[1] if len(sys.argv)>1 else "float32"))
    gc.collect()
    npu.shutdown()
