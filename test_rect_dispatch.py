"""Device regression for SHAVE dispatch, including the previous fallback."""
import gc
import torch
import torch_intel_npu as npu


def check(shape, dtype):
    m, k, n = shape
    a = torch.randn(m, k).to(dtype)
    b = torch.randn(n, k).to(dtype)
    expected = (a.float() @ b.float().t()).to(dtype)
    x, w = a.to("intel_npu"), b.to("intel_npu")
    out = torch.empty((m, n), device="intel_npu", dtype=dtype)
    torch.mm(x, w.t(), out=out)
    tol = 0.002 if dtype == torch.float16 else 0.0001
    torch.testing.assert_close(out.cpu(), expected, rtol=tol, atol=tol)
    print("PASS", shape, dtype, flush=True)


def check_weight_refresh():
    a, b = torch.randn(1024, 216), torch.randn(216, 8)
    x, w = a.to("intel_npu"), b.to("intel_npu")
    for weight in (b, -b):
        w.copy_(weight)
        torch.testing.assert_close((x @ w).cpu(), a @ weight, atol=1e-4, rtol=1e-4)
    print("PASS updated RHS in same storage", flush=True)


if __name__ == "__main__":
    torch.manual_seed(51)
    torch.set_num_threads(1)
    for shape in sorted(npu._RECT_GEMM_SHAPES - {(128, 128, 128), (256, 256, 256)}):
        check(shape, torch.float32)
    for k, n in sorted(npu._TALL_GEMM_KN):
        check((1024, k, n), torch.float32)
    check((32, 128, 256), torch.float16)
    check((1024, 216, 8), torch.float16)
    check((257, 72, 8), torch.float32)
    check_weight_refresh()
    gc.collect()
    npu.shutdown()
