import pytest
import torch

triton = pytest.importorskip("triton")


def _get_triton_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    pytest.skip("No Triton-capable accelerator available")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("blocksize", [64, 128])
def test_triton_dequantize_blockwise_inplace_noncontiguous(dtype, blocksize):
    from bitsandbytes.backends.triton import ops as triton_ops

    device = _get_triton_device()
    torch.manual_seed(0)
    code = torch.linspace(-1.0, 1.0, 256, device=device, dtype=torch.float32)
    x = torch.randn(16, 16, device=device, dtype=torch.float32)
    q, absmax = triton_ops.quantize_blockwise(x, code, blocksize)
    ref = triton_ops.dequantize_blockwise(q, absmax, code, blocksize, dtype)

    # Non-contiguous A (gapped 2D slice) + strided absmax
    q_back = torch.zeros(16, 32, device=device, dtype=torch.uint8)
    q_back[:, :16] = q
    q_nc = q_back[:, :16]
    assert not q_nc.is_contiguous()
    absmax_back = torch.zeros(absmax.numel() * 2, device=device, dtype=absmax.dtype)
    absmax_back[::2] = absmax
    out_nc_a = torch.empty_like(ref)
    triton_ops.dequantize_blockwise_inplace(q_nc, absmax_back[::2], code, blocksize, dtype, out_nc_a)
    torch.testing.assert_close(out_nc_a, ref)

    # Non-contiguous stepped out: must not clobber elements outside the view
    out_step_back = torch.full((ref.numel() * 2,), 99.0, device=device, dtype=dtype)
    out_step = out_step_back[::2].view(ref.shape)
    assert not out_step.is_contiguous()
    triton_ops.dequantize_blockwise_inplace(q, absmax, code, blocksize, dtype, out_step)
    torch.testing.assert_close(out_step, ref)
    assert (out_step_back[1::2] == 99.0).all()

    # Non-contiguous transposed out: must write in exact logical order
    out_t = torch.empty(16, 16, device=device, dtype=dtype).t()
    assert not out_t.is_contiguous()
    triton_ops.dequantize_blockwise_inplace(q, absmax, code, blocksize, dtype, out_t)
    torch.testing.assert_close(out_t, ref)


@pytest.mark.parametrize("quant_storage", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_triton_dequantize_4bit_and_inplace_storage_and_contiguity(quant_storage, quant_type, dtype):
    from bitsandbytes.backends.triton import ops as triton_ops

    device = _get_triton_device()
    torch.manual_seed(1)
    blocksize = 64
    x = torch.randn(32, 64, device=device, dtype=dtype)
    q, absmax = triton_ops.quantize_4bit(x, blocksize, quant_type, quant_storage)
    ref = triton_ops.dequantize_4bit(q, absmax, blocksize, quant_type, x.shape, dtype)

    # Non-contiguous A (stepped backing) for both allocating and inplace overloads
    q_back = torch.zeros(q.shape[0] * 2, q.shape[1], device=device, dtype=quant_storage)
    q_back[::2] = q
    q_nc = q_back[::2]
    assert not q_nc.is_contiguous()

    out_alloc_nc = triton_ops.dequantize_4bit(q_nc, absmax, blocksize, quant_type, x.shape, dtype)
    torch.testing.assert_close(out_alloc_nc, ref)

    # Contiguous out with non-uint8 / non-contiguous A
    out_c = torch.empty_like(ref)
    triton_ops.dequantize_4bit_inplace(q_nc, absmax, blocksize, quant_type, x.shape, dtype, out_c)
    torch.testing.assert_close(out_c, ref)

    # Non-contiguous column-sliced out: must not clobber elements outside the view
    out_back = torch.full((32, 128), 99.0, device=device, dtype=dtype)
    out_slice = out_back[:, :64]
    assert not out_slice.is_contiguous()
    triton_ops.dequantize_4bit_inplace(q, absmax, blocksize, quant_type, x.shape, dtype, out_slice)
    torch.testing.assert_close(out_slice, ref)
    assert (out_back[:, 64:] == 99.0).all()

    # Non-contiguous transposed out
    out_t = torch.empty(64, 32, device=device, dtype=dtype).t()
    assert not out_t.is_contiguous()
    triton_ops.dequantize_4bit_inplace(q, absmax, blocksize, quant_type, x.shape, dtype, out_t)
    torch.testing.assert_close(out_t, ref)


@pytest.mark.parametrize("quant_storage", [torch.uint8, torch.float16])
def test_triton_gemv_4bit_noncontiguous_weights(quant_storage):
    from bitsandbytes.backends.triton import ops as triton_ops
    from bitsandbytes.functional import get_4bit_type

    device = _get_triton_device()
    torch.manual_seed(2)
    blocksize = 64
    B = torch.randn(32, 64, device=device, dtype=torch.float16)
    A = torch.randn(4, 64, device=device, dtype=torch.float16)
    q, absmax = triton_ops.quantize_4bit(B, blocksize, "nf4", quant_storage)
    code = get_4bit_type("nf4", device=device)

    ref = triton_ops.gemv_4bit(A, q, B.shape, absmax, code, blocksize)
    q_back = torch.zeros(q.shape[0] * 2, q.shape[1], device=device, dtype=quant_storage)
    q_back[::2] = q
    got = triton_ops.gemv_4bit(A, q_back[::2], B.shape, absmax, code, blocksize)
    torch.testing.assert_close(got, ref)
