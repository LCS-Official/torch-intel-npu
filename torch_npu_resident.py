import torch
from torch_npu_smollm import FrozenSmolLayer
from torch_npu_dpu_cache import recipe,n


class ResidentDecoder(torch.nn.Module):
    """SmolLM2-135M FP16 causal prefill. Input is unpadded, starting at position 0."""
    def __init__(self,path):
        super().__init__()
        self.blocks=[FrozenSmolLayer.from_checkpoint(path,layer_index=i,mode='fp16') for i in range(30)]
        self.plans={}
        self.eval()

    def forward(self,x):
        if (self.training or torch.is_grad_enabled() or tuple(x.shape)!=(1,256,576)
                or x.device.type!='cpu' or x.dtype not in (torch.float16,torch.float32)):
            raise ValueError('Use eval/no_grad with CPU hidden states [1,256,576]')
        with n._lock:
            n.synchronize()
            h=x.half().contiguous().to('intel_npu')
            for i,block in enumerate(self.blocks):
                if i not in self.plans:
                    graph,xml,data=block.graph(tuple(h.shape),extended=True)
                    self.plans[i]=recipe('dpu_decoder',graph,xml,data,'fp16')
                key,factory=self.plans[i]
                n._register_graph_factory(key,factory)
                h=n._run(key,[h],tuple(h.shape),torch.float16)
            return h.cpu().float()
