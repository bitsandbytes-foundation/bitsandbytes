import pytest
import torch

from bitsandbytes.backends.utils import triton_available
import bitsandbytes.functional as F

pytestmark = pytest.mark.skipif(not triton_available, reason="Triton is not installed")

if triton_available:
    from bitsandbytes.backends.triton import kernels_4bit, kernels_8bit_quant, kernels_optim


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to run Triton backend tests")
    return torch.device("cuda")


def _require_free_cuda_mem(required_bytes: int):
    device = _require_cuda()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < required_bytes:
        pytest.skip(
            f"Requires at least {required_bytes / 1024**3:.1f} GiB free GPU memory "
            f"(available: {free_bytes / 1024**3:.1f} GiB)"
        )
    return device


class TestTritonSmallRegression:
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    @pytest.mark.parametrize("n_elements", [1024, 7 * 63])
    def test_4bit_quantize_dequantize_roundtrip(self, quant_type, dtype, blocksize, n_elements):
        device = _require_cuda()
        A = torch.randn((n_elements,), device=device, dtype=dtype)
        paired_blocks = -(n_elements // -(blocksize * 2))
        nbytes = n_elements - n_elements // 2
        absmax = torch.empty((paired_blocks * 2,), device=device, dtype=dtype)
        packed = torch.empty((nbytes, 1), device=device, dtype=torch.uint8)

        kernels_4bit.quantize_4bit_blockwise_triton(
            A, blocksize, quant_type, paired_blocks, absmax, n_elements, packed
        )
        blocks = -(n_elements // -blocksize)
        absmax_f32 = absmax[:blocks].float()

        out_tree = torch.empty_like(A)
        kernels_4bit.dequantize_4bit_impl(packed, absmax_f32, blocksize, quant_type, dtype, out=out_tree)
        assert torch.isfinite(out_tree).all()
        assert torch.mean(torch.abs(A.float() - out_tree.float())).item() < 0.25

        code = F.get_4bit_type(quant_type, device=device, blocksize=blocksize)
        out_code = torch.empty_like(A)
        kernels_4bit.dequantize_4bit_impl_passing_code(packed, absmax_f32, blocksize, code, dtype, out=out_code)
        torch.testing.assert_close(out_code, out_tree, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("blocksize", [64, 256])
    def test_8bit_blockwise_quantize_dequantize_roundtrip(self, dtype, blocksize):
        device = _require_cuda()
        A = torch.randn((2048,), device=device, dtype=dtype)
        code = F.create_dynamic_map().to(device=device, dtype=torch.float32)

        q, absmax = kernels_8bit_quant.quantize_blockwise_triton(A, code, blocksize)
        out = kernels_8bit_quant.dequant_8bit_blockwise(q, absmax.float(), code, blocksize, dtype=dtype)

        assert out.shape == A.shape
        assert out.dtype == dtype
        assert torch.isfinite(out).all()
        assert torch.mean(torch.abs(A.float() - out.float())).item() < 0.05

    @pytest.mark.parametrize("optimizer_name", ["adam", "momentum", "rmsprop", "adagrad", "lion", "ademamix"])
    @pytest.mark.parametrize("max_unorm", [0.0, 1.0])
    def test_optimizer_update_32bit(self, optimizer_name, max_unorm):
        device = _require_cuda()
        n = 1024
        p = torch.randn((n,), device=device, dtype=torch.float32)
        g = torch.randn((n,), device=device, dtype=torch.float32)
        state1 = (
            torch.zeros((2, n), device=device, dtype=torch.float32)
            if optimizer_name == "ademamix"
            else torch.zeros((n,), device=device, dtype=torch.float32)
        )
        state2 = (
            torch.zeros((n,), device=device, dtype=torch.float32) if optimizer_name in ("adam", "ademamix") else None
        )
        unorm_vec = torch.zeros((1,), device=device, dtype=torch.float32) if max_unorm > 0.0 else None

        p_before = p.clone()
        kernels_optim.optimizer_update_32bit_impl(
            optimizer_name=optimizer_name,
            g=g,
            p=p,
            state1=state1,
            state2=state2,
            unorm_vec=unorm_vec,
            max_unorm=max_unorm,
            param_norm=float(p.norm().item()),
            beta1=0.9,
            beta2=0.999,
            beta3=0.9999,
            alpha=5.0,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            lr=1e-2,
        )
        assert torch.isfinite(p).all()
        assert not torch.equal(p, p_before)

    @pytest.mark.parametrize("optimizer_name", ["adam", "momentum", "rmsprop", "adagrad", "lion", "ademamix"])
    def test_optimizer_update_8bit_blockwise(self, optimizer_name):
        device = _require_cuda()
        n = 1024
        blocksize = 256
        blocks = -(n // -blocksize)
        p = torch.randn((n,), device=device, dtype=torch.bfloat16)
        g = torch.randn((n,), device=device, dtype=torch.bfloat16)
        qmap1 = F.create_dynamic_map(signed=optimizer_name not in ("rmsprop", "adagrad")).to(
            device=device, dtype=torch.float32
        )
        qmap2 = (
            F.create_dynamic_map(signed=False).to(device=device, dtype=torch.float32)
            if optimizer_name in ("adam", "ademamix")
            else None
        )
        if optimizer_name == "ademamix":
            state1 = torch.zeros((2, n), device=device, dtype=torch.uint8)
            absmax1 = torch.ones((2, blocks), device=device, dtype=torch.float32)
        else:
            state1 = torch.zeros((n,), device=device, dtype=torch.uint8)
            absmax1 = torch.ones((blocks,), device=device, dtype=torch.float32)
        state2 = torch.zeros((n,), device=device, dtype=torch.uint8) if qmap2 is not None else None
        absmax2 = torch.ones((blocks,), device=device, dtype=torch.float32) if qmap2 is not None else None

        p_before = p.clone()
        kernels_optim.optimizer_update_8bit_blockwise_impl(
            optimizer_name=optimizer_name,
            g=g,
            p=p,
            state1=state1,
            state2=state2,
            beta1=0.9,
            beta2=0.999,
            beta3=0.9999,
            alpha=5.0,
            eps=1e-8,
            step=1,
            lr=1e-2,
            qmap1=qmap1,
            qmap2=qmap2,
            absmax1=absmax1,
            absmax2=absmax2,
            weight_decay=0.01,
        )
        assert torch.isfinite(p).all()
        assert not torch.equal(p, p_before)


class TestTritonInt64Offsets:
    """Regression tests for int32 offset wraparound when numel > 2^31 - 1."""

    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    def test_4bit_blockwise_large_int64_offsets(self, quant_type):
        n = 2**31 + 4096
        blocksize = 64
        # BF16 input (4 GiB) + packed uint8 (1 GiB) + absmax (~0.13 GiB) + BF16 out (4 GiB)
        device = _require_free_cuda_mem(12 * 1024**3)
        boundary_start = 2**31 - 512
        slices = (slice(0, 1024), slice(boundary_start, boundary_start + 1024), slice(n - 1024, n))

        A = absmax = packed = out = None
        try:
            A = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            expected_chunks = []
            for sl in slices:
                chunk = torch.randn((1024,), device=device, dtype=torch.bfloat16)
                A[sl] = chunk
                # Independent small-tensor reference for this aligned 1024-element slice
                ref_paired = -(1024 // -(blocksize * 2))
                ref_absmax = torch.empty((ref_paired * 2,), device=device, dtype=torch.bfloat16)
                ref_packed = torch.empty((512, 1), device=device, dtype=torch.uint8)
                kernels_4bit.quantize_4bit_blockwise_triton(
                    chunk, blocksize, quant_type, ref_paired, ref_absmax, 1024, ref_packed
                )
                ref_out = torch.empty_like(chunk)
                kernels_4bit.dequantize_4bit_impl(
                    ref_packed, ref_absmax[: 1024 // blocksize].float(), blocksize, quant_type, torch.bfloat16, ref_out
                )
                expected_chunks.append(ref_out)

            paired_blocks = -(n // -(blocksize * 2))
            absmax = torch.empty((paired_blocks * 2,), device=device, dtype=torch.bfloat16)
            packed = torch.empty((n // 2, 1), device=device, dtype=torch.uint8)
            kernels_4bit.quantize_4bit_blockwise_triton(A, blocksize, quant_type, paired_blocks, absmax, n, packed)
            torch.cuda.synchronize()

            out = torch.empty((n,), device=device, dtype=torch.bfloat16)
            absmax_f32 = absmax[: n // blocksize].float()
            kernels_4bit.dequantize_4bit_impl(packed, absmax_f32, blocksize, quant_type, torch.bfloat16, out)
            torch.cuda.synchronize()
            for sl, expected in zip(slices, expected_chunks):
                assert torch.equal(out[sl], expected)

            # Also verify dequant_4bit_kernel (code-lookup variant) past 2^31.
            out.zero_()
            code = F.get_4bit_type(quant_type, device=device, blocksize=blocksize)
            kernels_4bit.dequantize_4bit_impl_passing_code(packed, absmax_f32, blocksize, code, torch.bfloat16, out)
            torch.cuda.synchronize()
            for sl, expected in zip(slices, expected_chunks):
                torch.testing.assert_close(out[sl], expected, rtol=1e-3, atol=1e-3)
        finally:
            del A, absmax, packed, out
            torch.cuda.empty_cache()

    def test_8bit_blockwise_large_int64_offsets(self):
        n = 2**31 + 4096
        blocksize = 256
        # BF16 input (4 GiB) + uint8 q (2 GiB) + absmax (~0.03 GiB) + BF16 out (4 GiB)
        device = _require_free_cuda_mem(13 * 1024**3)
        boundary_start = 2**31 - 512
        slices = (slice(0, 1024), slice(boundary_start, boundary_start + 1024), slice(n - 1024, n))

        A = q = absmax = out = None
        try:
            code = F.create_dynamic_map().to(device=device, dtype=torch.float32)
            A = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            expected_chunks = []
            for sl in slices:
                chunk = torch.randn((1024,), device=device, dtype=torch.bfloat16)
                A[sl] = chunk
                ref_q, ref_absmax = kernels_8bit_quant.quantize_blockwise_triton(chunk, code, blocksize)
                ref_out = kernels_8bit_quant.dequant_8bit_blockwise(
                    ref_q, ref_absmax.float(), code, blocksize, dtype=torch.bfloat16
                )
                expected_chunks.append(ref_out)

            q, absmax = kernels_8bit_quant.quantize_blockwise_triton(A, code, blocksize)
            torch.cuda.synchronize()

            out = kernels_8bit_quant.dequant_8bit_blockwise(q, absmax.float(), code, blocksize, dtype=torch.bfloat16)
            torch.cuda.synchronize()

            for sl, expected in zip(slices, expected_chunks):
                assert torch.equal(out[sl], expected)
        finally:
            del A, q, absmax, out
            torch.cuda.empty_cache()

    def test_optimizer_8bit_large_int64_offsets(self):
        n = 2**31 + 4096
        blocksize = 256
        # BF16 p (4 GiB) + BF16 g (4 GiB) + uint8 state1 (2 GiB) + absmax (~0.03 GiB)
        device = _require_free_cuda_mem(14 * 1024**3)
        boundary_start = 2**31 - 512
        slices = (slice(0, 1024), slice(boundary_start, boundary_start + 1024), slice(n - 1024, n))

        p = g = state1 = absmax1 = None
        try:
            p = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            g = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            state1 = torch.zeros((n,), device=device, dtype=torch.uint8)
            absmax1 = torch.ones((n // blocksize,), device=device, dtype=torch.float32)
            qmap1 = F.create_dynamic_map(signed=True).to(device=device, dtype=torch.float32)

            lr = 0.25
            expected_chunks = []
            for sl in slices:
                p_chunk = torch.full((1024,), 2.0, device=device, dtype=torch.bfloat16)
                g_chunk = torch.full((1024,), 1.0, device=device, dtype=torch.bfloat16)
                p[sl] = p_chunk
                g[sl] = g_chunk
                expected_chunks.append((p_chunk.float() - lr * g_chunk.float()).to(torch.bfloat16))

            kernels_optim.optimizer_update_8bit_blockwise_impl(
                optimizer_name="momentum",
                g=g,
                p=p,
                state1=state1,
                state2=None,
                beta1=0.9,
                beta2=0.999,
                beta3=0.0,
                alpha=0.0,
                eps=1e-8,
                step=1,
                lr=lr,
                qmap1=qmap1,
                qmap2=None,
                absmax1=absmax1,
                absmax2=None,
                weight_decay=0.0,
            )
            torch.cuda.synchronize()
            for sl, expected in zip(slices, expected_chunks):
                assert torch.equal(p[sl], expected)
        finally:
            del p, g, state1, absmax1
            torch.cuda.empty_cache()

    def test_optimizer_32bit_large_int64_offsets(self):
        n = 2**31 + 4096
        # BF16 p (4 GiB) + BF16 g (4 GiB) + FP32 state1 (8 GiB)
        device = _require_free_cuda_mem(20 * 1024**3)
        boundary_start = 2**31 - 512
        slices = (slice(0, 1024), slice(boundary_start, boundary_start + 1024), slice(n - 1024, n))

        p = g = state1 = None
        try:
            p = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            g = torch.zeros((n,), device=device, dtype=torch.bfloat16)
            state1 = torch.zeros((n,), device=device, dtype=torch.float32)
            unorm_vec = torch.zeros((1,), device=device, dtype=torch.float32)

            lr = 0.25
            for sl in slices:
                p[sl] = 2.0
                g[sl] = 1.0

            kernels_optim.optimizer_update_32bit_impl(
                optimizer_name="momentum",
                g=g,
                p=p,
                state1=state1,
                state2=None,
                unorm_vec=unorm_vec,
                max_unorm=1.0,
                param_norm=1e6,
                beta1=0.9,
                beta2=0.999,
                beta3=0.0,
                alpha=0.0,
                eps=1e-8,
                weight_decay=0.0,
                step=1,
                lr=lr,
            )
            torch.cuda.synchronize()
            for sl in slices:
                assert torch.equal(p[sl], torch.full((1024,), 1.75, device=device, dtype=torch.bfloat16))
                assert torch.equal(state1[sl], torch.ones((1024,), device=device, dtype=torch.float32))
        finally:
            del p, g, state1
            torch.cuda.empty_cache()
