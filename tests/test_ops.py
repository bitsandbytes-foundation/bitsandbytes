from math import prod

import pytest
import torch

import bitsandbytes
from tests.helpers import TRUE_FALSE, describe_dtype, get_available_devices, id_formatter, is_supported_on_hpu

opcheck = torch.library.opcheck


class TestLLMInt8Ops:
    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_linear_matmul(self, device):
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8, device=device)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8, device=device)
        out = torch.ops.bitsandbytes.int8_linear_matmul.default(A, B)

        assert out.shape == (10, 30)
        assert out.dtype == torch.int32
        assert out.device == A.device

        opcheck(torch.ops.bitsandbytes.int8_linear_matmul.default, (A, B))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_linear_matmul_out(self, device):
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8, device=device)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8, device=device)

        out = torch.empty((10, 30), dtype=torch.int32, device=device)
        torch.ops.bitsandbytes.int8_linear_matmul.out(A, B, out)

        assert out.shape == (10, 30)
        assert out.dtype == torch.int32
        assert out.device == A.device

        opcheck(torch.ops.bitsandbytes.int8_linear_matmul.out, (A, B, out))

    @pytest.mark.parametrize("threshold", [0.0, 6.0])
    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_vectorwise_quant(self, threshold, device):
        A = torch.randn(10, 20, dtype=torch.float16, device=device)
        A[1][0] = 1000.0

        out_row, row_stats, outlier_cols = torch.ops.bitsandbytes.int8_vectorwise_quant(A, threshold=threshold)

        assert out_row.shape == (10, 20)
        assert out_row.dtype == torch.int8
        assert out_row.device == A.device
        assert row_stats.shape == (10,)
        assert row_stats.dtype == torch.float32
        assert row_stats.device == A.device

        if threshold > 0.0:
            assert outlier_cols is not None
            assert outlier_cols.dim() == 1
            assert outlier_cols.shape[0] <= A.shape[1]
            assert outlier_cols.device == A.device
        else:
            assert outlier_cols is None

        opcheck(torch.ops.bitsandbytes.int8_vectorwise_quant, (A,))
        opcheck(torch.ops.bitsandbytes.int8_vectorwise_quant, (A, threshold))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_mm_dequant(self, device):
        A = torch.randint(-128, 127, (256, 256), dtype=torch.int32, device=device)
        row_stats = torch.randn(256, dtype=torch.float32, device=device)
        col_stats = torch.randn(256, dtype=torch.float32, device=device)
        out = torch.ops.bitsandbytes.int8_mm_dequant(A, row_stats, col_stats)

        assert out.shape == A.shape
        assert out.dtype == torch.float16
        assert out.device == A.device

        opcheck(torch.ops.bitsandbytes.int8_mm_dequant, (A, row_stats, col_stats))

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("has_bias", TRUE_FALSE)
    def test_int8_scaled_mm(self, device, dtype, has_bias):
        A = torch.randint(-128, 127, (10, 20), dtype=torch.int8, device=device)
        B = torch.randint(-128, 127, (30, 20), dtype=torch.int8, device=device)
        row_stats = torch.randn(10, dtype=torch.float32, device=device)
        col_stats = torch.randn(30, dtype=torch.float32, device=device)
        bias = torch.randn(30, dtype=dtype, device=device) if has_bias else None
        out = torch.ops.bitsandbytes.int8_scaled_mm(A, B, row_stats, col_stats, bias=bias, dtype=dtype)

        assert out.shape == (10, 30)
        assert out.dtype == dtype
        assert out.device == A.device

        opcheck(torch.ops.bitsandbytes.int8_scaled_mm, (A, B, row_stats, col_stats, bias, dtype))


class TestInt8BlockwiseQuantOps:
    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("blocksize", [64, 128, 256, 512])
    def test_quantize_blockwise(self, device, dtype, blocksize):
        if device == "cpu" and blocksize != 256:
            pytest.skip("CPU implementation is slow; only test blocksize=256")

        code = bitsandbytes.functional.create_dynamic_map().to(device)
        A = torch.randn(1024, 1024, dtype=dtype, device=device)
        out, absmax = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)

        assert out.shape == A.shape
        assert out.dtype == torch.uint8
        assert out.device == A.device

        assert absmax.device == A.device
        assert absmax.dtype == torch.float32

        opcheck(torch.ops.bitsandbytes.quantize_blockwise, (A, code, blocksize))

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("blocksize", [64, 128, 256, 512])
    def test_dequantize_blockwise(self, device, dtype, blocksize):
        A = torch.randint(0, 255, (1024, 1024), dtype=torch.uint8, device=device)
        code = bitsandbytes.functional.create_dynamic_map().to(device, dtype=torch.float32)

        n = A.numel()
        blocks = -(n // -blocksize)
        absmax = torch.randn((blocks,), device=device, dtype=torch.float32)

        out = torch.ops.bitsandbytes.dequantize_blockwise.default(A, absmax, code, blocksize, dtype)

        assert out.shape == A.shape
        assert out.dtype == dtype
        assert out.device == A.device

        opcheck(torch.ops.bitsandbytes.dequantize_blockwise.default, (A, absmax, code, blocksize, dtype))


class Test4bitBlockwiseQuantOps:
    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128, 256, 512])
    def test_quantize_4bit(self, device, dtype, storage_dtype, quant_type, blocksize):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype, storage_dtype):
            pytest.skip("This configuration is not supported on HPU.")

        A = torch.randn(1024, 1024, dtype=dtype, device=device)

        out, absmax = torch.ops.bitsandbytes.quantize_4bit.default(A, blocksize, quant_type, storage_dtype)

        assert out.device == A.device
        assert out.dtype == storage_dtype

        assert absmax.device == A.device
        assert absmax.dtype == torch.float32

        if storage_dtype != torch.uint8:
            pytest.xfail("opcheck fails for storage_dtype != torch.uint8")

        opcheck(torch.ops.bitsandbytes.quantize_4bit.default, (A, blocksize, quant_type, storage_dtype))

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_quantize_4bit_not_divisible_by_blocksize(self, device, dtype, quant_type, blocksize):
        """Test quantize/dequantize roundtrip when n_elements is not divisible by blocksize."""
        # Shape chosen so numel is NOT divisible by blocksize
        shape = (7, blocksize - 1)
        A = torch.randn(shape, dtype=dtype, device=device)
        storage_dtype = torch.uint8

        # Should not raise
        packed, absmax = torch.ops.bitsandbytes.quantize_4bit(A, blocksize, quant_type, storage_dtype)

        assert packed.device == A.device
        assert absmax.device == A.device

        # Dequantize back and verify shape is preserved
        out = torch.ops.bitsandbytes.dequantize_4bit(packed, absmax, blocksize, quant_type, shape, dtype)

        assert out.shape == shape
        assert out.dtype == dtype

        # Verify output is finite (no NaN/Inf)
        assert torch.isfinite(out).all(), "Dequantized output contains NaN or Inf"

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128, 256, 512])
    def test_dequantize_4bit(self, device, dtype, storage_dtype, quant_type, blocksize):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype, storage_dtype):
            pytest.skip("This configuration is not supported on HPU.")

        shape = (128, 128)

        n = prod(shape)
        blocks = -(n // -blocksize)
        quantized_shape = ((n + 1) // (storage_dtype.itemsize * 2), 1)

        A = (
            torch.randint(0, 255, ((n + 1) // 2,), dtype=torch.uint8, device=device)
            .view(storage_dtype)
            .reshape(quantized_shape)
            .contiguous()
        )

        absmax = torch.randn((blocks,), dtype=torch.float32, device=device)

        out = torch.ops.bitsandbytes.dequantize_4bit.default(A, absmax, blocksize, quant_type, shape, dtype)

        assert out.device == A.device
        assert out.shape == shape

        opcheck(
            torch.ops.bitsandbytes.dequantize_4bit.default,
            (A, absmax, blocksize, quant_type, shape, dtype),
        )

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128, 256, 512])
    def test_gemv_4bit(self, device, dtype, storage_dtype, quant_type, blocksize):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype, storage_dtype):
            pytest.skip("This configuration is not supported on HPU.")

        out_features = 1024
        in_features = 256

        if device in ("cpu", "mps") and blocksize > in_features:
            pytest.skip("CPU/MPS implementation only supports blocksize <= in_features")

        A = torch.randn((1, 1, in_features), dtype=dtype, device=device)
        B = torch.randn((out_features, in_features), dtype=dtype, device=A.device)
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, blocksize, quant_type, storage_dtype)
        code = bitsandbytes.functional.get_4bit_type(quant_type, device=A.device, blocksize=blocksize)

        if device == "cpu" and bitsandbytes.functional.has_avx512bf16():
            state = bitsandbytes.functional.QuantState(
                absmax=absmax,
                shape=B.shape,
                dtype=A.dtype,
                blocksize=blocksize,
                code=code,
                quant_type=quant_type,
            )
            B_q, state = bitsandbytes.functional._convert_weight_packed_for_cpu(B_q, state)
            absmax = state.absmax
        out = torch.ops.bitsandbytes.gemv_4bit.default(A, B_q, B.shape, absmax, code, blocksize)

        assert out.device == A.device
        assert out.dtype == dtype
        assert out.shape == (1, 1, out_features)
        assert out.isreal().all()

        opcheck(torch.ops.bitsandbytes.gemv_4bit.default, (A, B_q, B.shape, absmax, code, blocksize))

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [128, 256], ids=id_formatter("blocksize"))
    def test_gemv_4bit_unaligned_mps(self, device, dtype, storage_dtype, quant_type, blocksize):
        if device != "mps":
            pytest.skip("Unaligned GEMV fallback is specific to MPS.")

        # Quantization blocks span rows when K is not divisible by blocksize.
        A = torch.randn(1, 1, 320, dtype=dtype, device=device)
        B = torch.randn(96, 320, dtype=dtype, device=device)
        B_q, absmax = torch.ops.bitsandbytes.quantize_4bit(B, blocksize, quant_type, storage_dtype)
        code = bitsandbytes.functional.get_4bit_type(quant_type, device=device, blocksize=blocksize)
        B_dq = torch.ops.bitsandbytes.dequantize_4bit(B_q, absmax, blocksize, quant_type, B.shape, dtype)
        expected = torch.nn.functional.linear(A, B_dq)

        actual = torch.ops.bitsandbytes.gemv_4bit.default(A, B_q, B.shape, absmax, code, blocksize)
        torch.testing.assert_close(actual, expected)

        out = torch.empty_like(expected)
        torch.ops.bitsandbytes.gemv_4bit.out(A, B_q, B.shape, absmax, code, blocksize, out=out)
        torch.testing.assert_close(out, expected)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("requires_grad", TRUE_FALSE, ids=id_formatter("requires_grad"))
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    @pytest.mark.parametrize("has_bias", TRUE_FALSE, ids=id_formatter("has_bias"))
    @pytest.mark.parametrize("compress_statistics", TRUE_FALSE, ids=id_formatter("compress_statistics"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    def test_gemm_4bit(self, device, dtype, quant_type, compress_statistics, has_bias, storage_dtype, requires_grad):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype, storage_dtype):
            pytest.skip("This configuration is not supported on HPU.")

        N, K, blocksize = 64, 64, 64

        A = torch.randn(2, 2, K, dtype=dtype, device=device, requires_grad=requires_grad)
        B = torch.randn(N, K, dtype=dtype, device=device)
        B_q, qs = bitsandbytes.functional.quantize_4bit(
            B,
            blocksize=blocksize,
            quant_type=quant_type,
            compress_statistics=compress_statistics,
            quant_storage=storage_dtype,
        )
        bias = torch.randn(N, dtype=dtype, device=device) if has_bias else None

        if compress_statistics:
            out = torch.ops.bitsandbytes.gemm_4bit.default(
                A,
                B_q,
                list(B.shape),
                qs.state2.absmax,
                blocksize,
                quant_type,
                bias=bias,
                absmax_8bit=qs.absmax,
                absmax_code=qs.state2.code,
                absmax_offset=qs.offset,
            )
        else:
            out = torch.ops.bitsandbytes.gemm_4bit.default(
                A,
                B_q,
                list(B.shape),
                qs.absmax,
                blocksize,
                quant_type,
                bias=bias,
            )

        assert out.shape == (2, 2, N)
        assert out.dtype == dtype
        assert out.device.type == A.device.type
        assert out.isreal().all()

        # TODO: remove detach when register_autograd is added for gemm_4bit.
        # opcheck requires no autograd; detach A to skip the registration check.
        A_op = A.detach()
        if compress_statistics:
            opcheck(
                torch.ops.bitsandbytes.gemm_4bit.default,
                (A_op, B_q, list(B.shape), qs.state2.absmax, blocksize, quant_type),
                kwargs={
                    "bias": bias,
                    "absmax_8bit": qs.absmax,
                    "absmax_code": qs.state2.code,
                    "absmax_offset": qs.offset,
                },
            )
        else:
            opcheck(
                torch.ops.bitsandbytes.gemm_4bit.default,
                (A_op, B_q, list(B.shape), qs.absmax, blocksize, quant_type),
                kwargs={"bias": bias},
            )

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("offset_dtype", [torch.float16, torch.bfloat16], ids=describe_dtype)
    def test_gemm_4bit_non_float32_offset(self, device, dtype, offset_dtype):
        """Regression test: offset tensors not in float32 must still produce correct results."""
        N, K, blocksize = 64, 64, 64
        A = torch.randn(4, K, dtype=dtype, device=device)
        B = torch.randn(N, K, dtype=dtype, device=device)
        B_q, qs = bitsandbytes.functional.quantize_4bit(
            B, blocksize=blocksize, quant_type="nf4", compress_statistics=True
        )

        # Simulate a pre-quantized model where offset may not be float32.
        offset_non_f32 = qs.offset.to(dtype=offset_dtype)

        # Reference: explicitly use the rounded float32 value.
        offset_as_f32 = offset_non_f32.to(dtype=torch.float32)
        ref = torch.ops.bitsandbytes.gemm_4bit.default(
            A,
            B_q,
            list(B.shape),
            qs.state2.absmax,
            blocksize,
            "nf4",
            absmax_8bit=qs.absmax,
            absmax_code=qs.state2.code,
            absmax_offset=offset_as_f32,
        )
        out = torch.ops.bitsandbytes.gemm_4bit.default(
            A,
            B_q,
            list(B.shape),
            qs.state2.absmax,
            blocksize,
            "nf4",
            absmax_8bit=qs.absmax,
            absmax_code=qs.state2.code,
            absmax_offset=offset_non_f32,
        )
        torch.testing.assert_close(out, ref)


class TestNonContiguousInputs:
    """Regression tests for #1342 and #1690: quantization must handle non-contiguous tensors correctly."""

    @pytest.mark.parametrize("bits", [4, 8])
    def test_cuda_dequantize_strided_out(self, requires_cuda, bits):
        x = torch.randn(32, 64, device="cuda")
        if bits == 4:
            q, state = bitsandbytes.functional.quantize_4bit(x, quant_type="nf4")
            dequantize = bitsandbytes.functional.dequantize_4bit
        else:
            q, state = bitsandbytes.functional.quantize_blockwise(x, blocksize=64)
            dequantize = bitsandbytes.functional.dequantize_blockwise

        expected = dequantize(q, state)
        # Only the first half of each row belongs to this projection.
        buffer = torch.full((32, 128), float("nan"), device="cuda")
        out = buffer[:, :64]
        dequantize(q, state, out=out)
        assert buffer[:, 64:].isnan().all()
        torch.testing.assert_close(out, expected)

    def test_cuda_dequantize_blockwise_transposed(self, requires_cuda):
        x = torch.randn(32, 64, device="cuda")
        q, state = bitsandbytes.functional.quantize_blockwise(x, blocksize=64)
        q = q.t().contiguous().t()
        assert not q.is_contiguous()
        expected = bitsandbytes.functional.dequantize_blockwise(q.contiguous(), state)
        torch.testing.assert_close(bitsandbytes.functional.dequantize_blockwise(q, state), expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    def test_cuda_blockwise_strided_metadata_and_out(self, requires_cuda, dtype):
        torch.manual_seed(0)
        x = torch.randn(32, 64, device="cuda", dtype=dtype)
        code = bitsandbytes.functional.create_dynamic_map().to("cuda", dtype=torch.float32)

        # Strided codebook view with non-zero storage offset.
        code_buf = torch.full((code.numel() * 2 + 3,), float("nan"), device="cuda", dtype=torch.float32)
        code_strided = code_buf[3::2]
        code_strided.copy_(code)
        assert not code_strided.is_contiguous()

        x_t = x.t().contiguous().t()
        assert not x_t.is_contiguous()
        q_ref, absmax_ref = torch.ops.bitsandbytes.quantize_blockwise(x, code, 64)
        q_nc, absmax_nc = torch.ops.bitsandbytes.quantize_blockwise(x_t, code_strided, 64)
        torch.testing.assert_close(q_nc, q_ref)
        torch.testing.assert_close(absmax_nc, absmax_ref)
        opcheck(torch.ops.bitsandbytes.quantize_blockwise.default, (x_t, code_strided, 64))

        # Strided absmax view + transposed quantized input + transposed and sliced out buffers.
        absmax_buf = torch.full((absmax_ref.numel() * 2 + 1,), float("nan"), device="cuda", dtype=torch.float32)
        absmax_strided = absmax_buf[1::2]
        absmax_strided.copy_(absmax_ref)
        assert not absmax_strided.is_contiguous()

        q_t = q_ref.t().contiguous().t()
        assert not q_t.is_contiguous()
        expected = torch.ops.bitsandbytes.dequantize_blockwise.default(q_ref, absmax_ref, code, 64, dtype)
        actual = torch.ops.bitsandbytes.dequantize_blockwise.default(q_t, absmax_strided, code_strided, 64, dtype)
        torch.testing.assert_close(actual, expected)
        opcheck(
            torch.ops.bitsandbytes.dequantize_blockwise.default,
            (q_t, absmax_strided, code_strided, 64, dtype),
        )

        # Transposed out buffer.
        out_t_buf = torch.full((64, 32), float("nan"), device="cuda", dtype=dtype)
        out_t = out_t_buf.t()
        assert not out_t.is_contiguous()
        torch.ops.bitsandbytes.dequantize_blockwise.out(q_t, absmax_strided, code_strided, 64, dtype, out=out_t)
        torch.testing.assert_close(out_t, expected)

        # Row-sliced out buffer must not clobber adjacent columns.
        out_slice_buf = torch.full((32, 128), float("nan"), device="cuda", dtype=dtype)
        out_slice = out_slice_buf[:, :64]
        assert not out_slice.is_contiguous()
        torch.ops.bitsandbytes.dequantize_blockwise.out(q_t, absmax_strided, code_strided, 64, dtype, out=out_slice)
        assert out_slice_buf[:, 64:].isnan().all()
        torch.testing.assert_close(out_slice, expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.bfloat16], ids=id_formatter("storage_dtype"))
    def test_cuda_dequantize_4bit_strided_args_and_out(self, requires_cuda, dtype, quant_type, storage_dtype):
        torch.manual_seed(0)
        x = torch.randn(32, 64, device="cuda", dtype=dtype)
        q, state = bitsandbytes.functional.quantize_4bit(
            x, blocksize=64, quant_type=quant_type, quant_storage=storage_dtype
        )
        expected = bitsandbytes.functional.dequantize_4bit(q, state)

        # Strided packed tensor and strided absmax.
        q_buf = torch.zeros((q.shape[0] * 2, 1), device="cuda", dtype=storage_dtype)
        q_strided = q_buf[::2]
        q_strided.copy_(q)
        assert not q_strided.is_contiguous()

        absmax_buf = torch.full((state.absmax.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
        absmax_strided = absmax_buf[::2]
        absmax_strided.copy_(state.absmax)
        assert not absmax_strided.is_contiguous()

        actual = torch.ops.bitsandbytes.dequantize_4bit.default(
            q_strided, absmax_strided, 64, quant_type, x.shape, dtype
        )
        torch.testing.assert_close(actual, expected)

        # Transposed out buffer.
        out_t_buf = torch.full((64, 32), float("nan"), device="cuda", dtype=dtype)
        out_t = out_t_buf.t()
        assert not out_t.is_contiguous()
        torch.ops.bitsandbytes.dequantize_4bit.out(
            q_strided, absmax_strided, 64, quant_type, x.shape, dtype, out=out_t
        )
        torch.testing.assert_close(out_t, expected)

        # Row-sliced out buffer must not clobber adjacent columns.
        out_slice_buf = torch.full((32, 128), float("nan"), device="cuda", dtype=dtype)
        out_slice = out_slice_buf[:, :64]
        assert not out_slice.is_contiguous()
        torch.ops.bitsandbytes.dequantize_4bit.out(
            q_strided, absmax_strided, 64, quant_type, x.shape, dtype, out=out_slice
        )
        assert out_slice_buf[:, 64:].isnan().all()
        torch.testing.assert_close(out_slice, expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    def test_cuda_gemv_4bit_strided_args_and_out(self, requires_cuda, dtype, quant_type):
        torch.manual_seed(0)
        A = torch.randn(1, 1, 64, device="cuda", dtype=dtype)
        W = torch.randn(32, 64, device="cuda", dtype=dtype)
        B_q, state = bitsandbytes.functional.quantize_4bit(W, blocksize=64, quant_type=quant_type)
        code = bitsandbytes.functional.get_4bit_type(quant_type, device="cuda", blocksize=64)
        expected = torch.ops.bitsandbytes.gemv_4bit.default(A, B_q, W.shape, state.absmax, code, 64)

        A_buf = torch.full((1, 1, 128), float("nan"), device="cuda", dtype=dtype)
        A_strided = A_buf[:, :, ::2]
        A_strided.copy_(A)

        B_buf = torch.zeros((B_q.shape[0] * 2, 1), device="cuda", dtype=B_q.dtype)
        B_strided = B_buf[::2]
        B_strided.copy_(B_q)

        absmax_buf = torch.full((state.absmax.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
        absmax_strided = absmax_buf[::2]
        absmax_strided.copy_(state.absmax)

        code_buf = torch.full((code.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
        code_strided = code_buf[::2]
        code_strided.copy_(code)

        out_buf = torch.full((1, 1, 64), float("nan"), device="cuda", dtype=dtype)
        out_strided = out_buf[:, :, ::2]
        assert not out_strided.is_contiguous()
        torch.ops.bitsandbytes.gemv_4bit.out(
            A_strided, B_strided, W.shape, absmax_strided, code_strided, 64, out=out_strided
        )
        assert out_buf[:, :, 1::2].isnan().all()
        torch.testing.assert_close(out_strided, expected)

    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("compress_statistics", TRUE_FALSE, ids=id_formatter("compress_statistics"))
    def test_cuda_gemm_4bit_strided_args(self, requires_cuda, quant_type, compress_statistics):
        torch.manual_seed(0)
        A = torch.randn(2, 64, device="cuda", dtype=torch.float16)
        W = torch.randn(32, 64, device="cuda", dtype=torch.float16)
        bias = torch.randn(32, device="cuda", dtype=torch.float16)
        B_q, qs = bitsandbytes.functional.quantize_4bit(
            W, blocksize=64, quant_type=quant_type, compress_statistics=compress_statistics
        )

        B_buf = torch.zeros((B_q.shape[0] * 2, 1), device="cuda", dtype=B_q.dtype)
        B_strided = B_buf[::2]
        B_strided.copy_(B_q)

        bias_buf = torch.full((64,), float("nan"), device="cuda", dtype=torch.float16)
        bias_strided = bias_buf[::2]
        bias_strided.copy_(bias)

        if compress_statistics:
            ref = torch.ops.bitsandbytes.gemm_4bit.default(
                A,
                B_q,
                list(W.shape),
                qs.state2.absmax,
                64,
                quant_type,
                bias=bias,
                absmax_8bit=qs.absmax,
                absmax_code=qs.state2.code,
                absmax_offset=qs.offset,
            )
            absmax2_buf = torch.full((qs.state2.absmax.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
            absmax2_strided = absmax2_buf[::2]
            absmax2_strided.copy_(qs.state2.absmax)

            absmax8_buf = torch.zeros((qs.absmax.numel() * 2,), device="cuda", dtype=qs.absmax.dtype)
            absmax8_strided = absmax8_buf[::2]
            absmax8_strided.copy_(qs.absmax)

            code_buf = torch.full((qs.state2.code.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
            code_strided = code_buf[::2]
            code_strided.copy_(qs.state2.code)

            actual = torch.ops.bitsandbytes.gemm_4bit.default(
                A,
                B_strided,
                list(W.shape),
                absmax2_strided,
                64,
                quant_type,
                bias=bias_strided,
                absmax_8bit=absmax8_strided,
                absmax_code=code_strided,
                absmax_offset=qs.offset,
            )
        else:
            ref = torch.ops.bitsandbytes.gemm_4bit.default(A, B_q, list(W.shape), qs.absmax, 64, quant_type, bias=bias)
            absmax_buf = torch.full((qs.absmax.numel() * 2,), float("nan"), device="cuda", dtype=torch.float32)
            absmax_strided = absmax_buf[::2]
            absmax_strided.copy_(qs.absmax)

            actual = torch.ops.bitsandbytes.gemm_4bit.default(
                A, B_strided, list(W.shape), absmax_strided, 64, quant_type, bias=bias_strided
            )

        torch.testing.assert_close(actual, ref)

    def test_cuda_int8_linear_matmul_strided_out(self, requires_cuda):
        torch.manual_seed(0)
        A = torch.randint(-128, 127, (16, 64), dtype=torch.int8, device="cuda")
        B = torch.randint(-128, 127, (32, 64), dtype=torch.int8, device="cuda")
        expected = torch.ops.bitsandbytes.int8_linear_matmul.default(A, B)

        buffer = torch.full((16, 64), -1, dtype=torch.int32, device="cuda")
        out = buffer[:, :32]
        assert not out.is_contiguous()
        torch.ops.bitsandbytes.int8_linear_matmul.out(A, B, out)
        assert (buffer[:, 32:] == -1).all()
        torch.testing.assert_close(out, expected)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_quantize_blockwise_non_contiguous(self, device, dtype, blocksize):
        code = bitsandbytes.functional.create_dynamic_map().to(device)

        # Create non-contiguous tensor via slicing
        A_full = torch.randn(3, 4, 6, 256, dtype=dtype, device=device)
        A_noncontig = A_full[:, ::2, :, :]
        assert not A_noncontig.is_contiguous()

        A_contig = A_noncontig.contiguous()

        out_nc, absmax_nc = torch.ops.bitsandbytes.quantize_blockwise(A_noncontig, code, blocksize)
        out_c, absmax_c = torch.ops.bitsandbytes.quantize_blockwise(A_contig, code, blocksize)

        torch.testing.assert_close(absmax_nc, absmax_c)
        torch.testing.assert_close(out_nc, out_c)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_dequantize_blockwise_non_contiguous(self, device, dtype, blocksize):
        code = bitsandbytes.functional.create_dynamic_map().to(device, dtype=torch.float32)

        # Quantize a contiguous tensor, then create non-contiguous uint8 via transpose
        A = torch.randn(1024, 1024, dtype=dtype, device=device)
        quantized, absmax = torch.ops.bitsandbytes.quantize_blockwise(A, code, blocksize)

        # Create non-contiguous uint8 tensor by transposing and transposing back
        q_noncontig = quantized.t().t()
        # If that's still contiguous, use a different approach
        if q_noncontig.is_contiguous():
            # Pad and slice to force non-contiguity
            q_padded = torch.zeros(1024, 1025, dtype=torch.uint8, device=device)
            q_padded[:, :1024] = quantized
            q_noncontig = q_padded[:, :1024]

        assert not q_noncontig.is_contiguous()
        q_contig = q_noncontig.contiguous()

        out_nc = torch.ops.bitsandbytes.dequantize_blockwise(q_noncontig, absmax, code, blocksize, dtype)
        out_c = torch.ops.bitsandbytes.dequantize_blockwise(q_contig, absmax, code, blocksize, dtype)

        torch.testing.assert_close(out_nc, out_c)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_quantize_4bit_non_contiguous(self, device, dtype, quant_type, blocksize):
        if device not in ("cuda", "mps"):
            pytest.skip("Non-contiguous input handling not implemented for this backend")

        # Reproduce issue #1342: non-contiguous tensor from slicing
        A_full = torch.randn(3, 4, 6, 256, dtype=dtype, device=device)
        A_noncontig = A_full[:, ::2, :, :]
        assert not A_noncontig.is_contiguous()

        A_contig = A_noncontig.contiguous()
        storage_dtype = torch.uint8

        out_nc, absmax_nc = torch.ops.bitsandbytes.quantize_4bit(A_noncontig, blocksize, quant_type, storage_dtype)
        out_c, absmax_c = torch.ops.bitsandbytes.quantize_4bit(A_contig, blocksize, quant_type, storage_dtype)

        torch.testing.assert_close(absmax_nc, absmax_c)
        torch.testing.assert_close(out_nc, out_c)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=id_formatter("dtype"))
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [64, 128, 256])
    def test_quantize_4bit_roundtrip_non_contiguous(self, device, dtype, quant_type, blocksize):
        """End-to-end test: quantize non-contiguous, dequantize, compare with contiguous path."""
        if device not in ("cuda", "mps"):
            pytest.skip("Non-contiguous input handling not implemented for this backend")

        A_full = torch.randn(3, 4, 6, 256, dtype=dtype, device=device)
        A_noncontig = A_full[:, ::2, :, :]
        assert not A_noncontig.is_contiguous()

        A_contig = A_noncontig.contiguous()
        storage_dtype = torch.uint8

        # Quantize both
        q_nc, absmax_nc = torch.ops.bitsandbytes.quantize_4bit(A_noncontig, blocksize, quant_type, storage_dtype)
        q_c, absmax_c = torch.ops.bitsandbytes.quantize_4bit(A_contig, blocksize, quant_type, storage_dtype)

        # Dequantize both
        shape = A_contig.shape
        deq_nc = torch.ops.bitsandbytes.dequantize_4bit(q_nc, absmax_nc, blocksize, quant_type, shape, dtype)
        deq_c = torch.ops.bitsandbytes.dequantize_4bit(q_c, absmax_c, blocksize, quant_type, shape, dtype)

        torch.testing.assert_close(deq_nc, deq_c)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("threshold", [0.0, 6.0], ids=id_formatter("threshold"))
    def test_int8_vectorwise_quant_non_contiguous(self, device, threshold):
        # Token pooling (hidden_states[:, 0]) gives a 2D view whose rows are not adjacent in memory.
        A_full = torch.randn(8, 16, 64, dtype=torch.float16, device=device)
        A_full[:, :, 3] = 10.0  # an outlier column, so the threshold path is exercised
        A_noncontig = A_full[:, 0]
        assert not A_noncontig.is_contiguous()

        A_contig = A_noncontig.contiguous()

        out_nc, stats_nc, outliers_nc = torch.ops.bitsandbytes.int8_vectorwise_quant(A_noncontig, threshold)
        out_c, stats_c, outliers_c = torch.ops.bitsandbytes.int8_vectorwise_quant(A_contig, threshold)

        torch.testing.assert_close(stats_nc, stats_c)
        torch.testing.assert_close(out_nc, out_c)
        if threshold > 0.0:
            torch.testing.assert_close(outliers_nc, outliers_c)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_linear_matmul_non_contiguous(self, device):
        A_noncontig = torch.randint(-128, 127, (10, 3, 32), dtype=torch.int8, device=device)[:, 0]
        B_noncontig = torch.randint(-128, 127, (32, 30), dtype=torch.int8, device=device).t()
        assert not A_noncontig.is_contiguous()
        assert not B_noncontig.is_contiguous()

        out_nc = torch.ops.bitsandbytes.int8_linear_matmul(A_noncontig, B_noncontig)
        out_c = torch.ops.bitsandbytes.int8_linear_matmul(A_noncontig.contiguous(), B_noncontig.contiguous())

        torch.testing.assert_close(out_nc, out_c)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_int8_mm_dequant_non_contiguous(self, device):
        A_noncontig = torch.randint(-128, 127, (4, 32, 64), dtype=torch.int32, device=device)[:, 0]
        row_stats_noncontig = torch.rand(8, dtype=torch.float32, device=device)[::2]
        col_stats_noncontig = torch.rand(128, dtype=torch.float32, device=device)[::2]
        assert not A_noncontig.is_contiguous()
        assert not row_stats_noncontig.is_contiguous()
        assert not col_stats_noncontig.is_contiguous()

        out_nc = torch.ops.bitsandbytes.int8_mm_dequant(A_noncontig, row_stats_noncontig, col_stats_noncontig)
        out_c = torch.ops.bitsandbytes.int8_mm_dequant(
            A_noncontig.contiguous(), row_stats_noncontig.contiguous(), col_stats_noncontig.contiguous()
        )

        torch.testing.assert_close(out_nc, out_c)
