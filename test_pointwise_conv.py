"""Run via run_torch_npu.ps1 -Script test_pointwise_conv.py."""
import gc
from unittest.mock import patch

import torch
import torch_intel_npu as npu


def check(dtype, groups, bias):
    x = torch.randn(2, 4, 5, 7)
    w = torch.randn(6, 4 // groups, 1, 1)
    values = [x, w] + ([torch.randn(6)] if bias else [])
    values = [v.to(dtype) for v in values]
    grad = torch.randn(2, 6, 5, 7).to(dtype)

    def compute(device, precision):
        args = [v.detach().to(device=device, dtype=precision).requires_grad_() for v in values]
        y = torch.nn.functional.conv2d(*args, groups=groups, dilation=2)
        y.backward(grad.to(device=device, dtype=precision))
        return [v.detach().cpu().float() for v in [y] + [a.grad for a in args]]

    expected = compute("cpu", torch.float32)
    with patch.object(npu, "_unfold", side_effect=AssertionError), patch.object(
        npu, "_fold", side_effect=AssertionError
    ):
        actual = compute("intel_npu", dtype)
    tol = 0.003 if dtype == torch.float16 else 0.00002
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    print("PASS", dtype, groups, bias, flush=True)


if __name__ == "__main__":
    torch.manual_seed(17)
    assert not npu._pointwise_conv(((1, 1), (2, 1), (0, 0), (1, 1)))
    assert not npu._pointwise_conv(((1, 1), (1, 1), (0, 1), (1, 1)))
    for dtype in (torch.float32, torch.float16):
        check(dtype, 1, True)
        check(dtype, 2, False)
    gc.collect()
    npu.shutdown()
