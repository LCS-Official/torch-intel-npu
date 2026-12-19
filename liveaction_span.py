"""LiveAction SPAN x2 inference for Intel NPU4000 and XPU."""
import torch
import numpy as np
from torch.nn import functional as F


def fuse(path):
    p = torch.load(path, weights_only=True, map_location="cpu")["params"]
    if "no_norm" not in p or p["conv_cat.weight"].shape != (48,192,1,1) or p["upsampler.0.weight"].shape[0]!=12:
        raise ValueError("Expected LiveAction SPAN 48-channel x2")
    # Compose the pointwise, spatial and pointwise convolutions once in FP32.
    for k in list(p):
        if not k.endswith("sk.weight"):
            continue
        name=k[:-len("sk.weight")]
        def get(i,kind):
            return p[f"{name}conv.{i}.{kind}"].float()
        a,b,c=[get(i,"weight") for i in range(3)]
        d,e,f=[get(i,"bias") for i in range(3)]
        kernel=torch.einsum("om,mnhw,ni->oihw",c[:,:,0,0],b,a[:,:,0,0])
        p[name+"eval_conv.weight"]=kernel+F.pad(p[k].float(),(1,1,1,1))
        p[name+"eval_conv.bias"]=c[:,:,0,0]@(b.sum((2,3))@d+e)+f+p[name+"sk.bias"].float()
    return {k:v.half() for k,v in p.items() if "eval_conv" in k or k.startswith(("conv_cat","upsampler."))}


def xpu(p):
    weights={k:v.to("xpu") for k,v in p.items()}
    def conv(x,k):
        w=weights[k+".weight"]
        return F.conv2d(x,w,weights[k+".bias"],padding=w.shape[-1]//2)
    def run(a):
        x=head=conv(a.to("xpu",memory_format=torch.channels_last),"conv_1.eval_conv")
        for j in range(1,7):
            y=x
            for i in range(1,4):
                y=conv(y,f"block_{j}.c{i}_r.eval_conv")
                if i<3:
                    y=F.silu(y)
                if i==1:
                    last=y
            x=(x+y)*(torch.sigmoid(y)-0.5)
            if j==1:
                first=x
        x=conv(torch.cat([head,conv(x,"conv_2.eval_conv"),first,last],1),"conv_cat")
        return F.pixel_shuffle(conv(x,"upsampler.0"),2)
    return run
def graph(p,H,W):
 import npunlock as s
 from torch_npu_dpu_cache import recipe,n
 torch.zeros(1).to('intel_npu')
 inp=s.input('x',shape=(1,3,H,W),dtype='f16')
 def op(k,x,*rest,c=None,**kw):
    return s.op(k,x,*rest,_shape=(1,c or x.shape[1],H,W),_dtype='f16',**kw)
 def const(x):return s.constant(np.asarray(x,dtype=np.float16))
 def binary(k,x,y):return op(k,x,y,auto_broadcast='numpy')
 def conv(x,key):
    if key not in ('conv_cat','upsampler.0'):key+='.eval_conv'
    w=p[key+'.weight'];pad=[w.shape[-1]//2]*2
    y=op('Convolution',x,const(w),c=w.shape[0],strides=[1,1],pads_begin=pad,pads_end=pad,dilations=[1,1],auto_pad='explicit')
    return binary('Add',y,const(p[key+'.bias'].reshape(1,-1,1,1)))
 x=head=conv(inp,'conv_1')
 for j in range(1,7):
    y=x
    for i in range(1,4):
        y=conv(y,f'block_{j}.c{i}_r')
        if i<3:y=binary('Multiply',y,op('Sigmoid',y))
        if i==1:last=y
    x=binary('Multiply',binary('Add',x,y),binary('Add',op('Sigmoid',y),const(-.5)))
    if j==1:first=x
 x=op('Concat',head,conv(x,'conv_2'),first,last,c=192,axis=1)
 x=conv(conv(x,'conv_cat'),'upsampler.0')
 out=s.op('Reshape',x,s.constant(np.array(x.shape,dtype=np.int64)),special_zero=False,_shape=x.shape,_dtype='f16',_name='y')
 g=s.Graph([inp],[out],name='span')
 ir=s.serialize_ir(g)
 key,factory=recipe('span',g,ir.xml.encode() if isinstance(ir.xml,str) else ir.xml,ir.weights,'fp16',timeout_ms=180000)
 n._register_graph_factory(key,factory)
 def run(a,keep=factory):
    v=n._run(key,[a.contiguous().to('intel_npu')],x.shape,torch.float16)
    return F.pixel_shuffle(v.cpu(),2)
 return run
def rgb(y):
 assert torch.isfinite(y).all()
 return y[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).contiguous().cpu().numpy()
