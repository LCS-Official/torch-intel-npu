"""Run with run_torch_npu.ps1 -Script .\test_dpu_linear.py."""
import gc

import torch
from torch_npu_linear import DpuLinear, n


def test_projection():
    torch.manual_seed(42)
    for bias in (False, True):
        linear = torch.nn.Linear(576, 192, bias=bias).eval()
        block = DpuLinear(linear)
        x = torch.randn(2, 128, 576)
        expected = linear(x).detach()
        with torch.no_grad():
            linear.weight.zero_()
            cpu = block(x)
            resident = block(x.half().to("intel_npu")).cpu()
            torch.testing.assert_close(cpu, expected, atol=.003, rtol=.003)
            torch.testing.assert_close(cpu, resident.float(), atol=0, rtol=0)
            torch.testing.assert_close(block(x.reshape(256,576)), cpu.reshape(256,192))
        for bad in (torch.empty(0,576), torch.randn(2,575), x.requires_grad_()):
            try:
                block(bad)
            except (RuntimeError,ValueError):
                continue
            raise AssertionError("Expected rejection")
        print("PASS bias",bias,flush=True)


if __name__=="__main__":
    test_projection()
    gc.collect()
    n.shutdown()
