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

    @pytest.mark.parametrize("shape", [(64,), (2, 4, 64), (2, 3, 4, 64)], ids=str)
    @pytest.mark.parametrize("threshold", [0.0, 6.0], ids=id_formatter("threshold"))
    def test_cuda_int8_ops_arbitrary_ranks(self, requires_cuda, shape, threshold):
        torch.manual_seed(0)
        A = torch.rand(shape, dtype=torch.float16, device="cuda")
        # Place a single outlier in column 3 of the first row only, so multi-row inputs
        # also verify that column 3 is zeroed across every row (not along an inner dim).
        A.reshape(-1, shape[-1])[0, 3] = 8.0
        A_2d = A.reshape(-1, shape[-1])

        out_row, row_stats, outlier_cols = torch.ops.bitsandbytes.int8_vectorwise_quant(A, threshold=threshold)
        ref_row, ref_stats, ref_outliers = torch.ops.bitsandbytes.int8_vectorwise_quant(A_2d, threshold=threshold)

        assert out_row.shape == shape
        torch.testing.assert_close(out_row, ref_row.reshape(shape))
        torch.testing.assert_close(row_stats, ref_stats)
        if threshold > 0.0:
            assert outlier_cols is not None
            torch.testing.assert_close(outlier_cols, ref_outliers)
            assert outlier_cols.tolist() == [3]
            assert (out_row[..., 3] == 0).all()
        else:
            assert outlier_cols is None
        opcheck(torch.ops.bitsandbytes.int8_vectorwise_quant, (A, threshold))

        # int8_double_quant across arbitrary ranks (and non-contiguous input).
        q_row, q_col, r_stats, c_stats, dq_outliers = torch.ops.bitsandbytes.int8_double_quant(A, threshold=threshold)
        ref_q_row, ref_q_col, ref_r_stats, ref_c_stats, ref_dq_outliers = torch.ops.bitsandbytes.int8_double_quant(
            A_2d, threshold=threshold
        )
        assert q_row.shape == shape
        assert q_col.shape == shape
        torch.testing.assert_close(q_row, ref_q_row.reshape(shape))
        torch.testing.assert_close(q_col, ref_q_col.reshape(shape))
        torch.testing.assert_close(r_stats, ref_r_stats)
        torch.testing.assert_close(c_stats, ref_c_stats)
        if threshold > 0.0:
            torch.testing.assert_close(dq_outliers, ref_dq_outliers)

        # int8_linear_matmul (.default and .out) and int8_scaled_mm across arbitrary ranks.
        B = torch.randint(-128, 127, (32, shape[-1]), dtype=torch.int8, device="cuda")
        col_stats = torch.rand(32, dtype=torch.float32, device="cuda")
        bias = torch.randn(32, dtype=torch.float16, device="cuda")
        expected_shape = (*shape[:-1], 32)

        mm_out = torch.ops.bitsandbytes.int8_linear_matmul.default(out_row, B)
        mm_ref = torch.ops.bitsandbytes.int8_linear_matmul.default(ref_row, B).reshape(expected_shape)
        assert mm_out.shape == expected_shape
        torch.testing.assert_close(mm_out, mm_ref)
        opcheck(torch.ops.bitsandbytes.int8_linear_matmul.default, (out_row, B))

        mm_buf = torch.empty(expected_shape, dtype=torch.int32, device="cuda")
        torch.ops.bitsandbytes.int8_linear_matmul.out(out_row, B, mm_buf)
        torch.testing.assert_close(mm_buf, mm_ref)
        opcheck(torch.ops.bitsandbytes.int8_linear_matmul.out, (out_row, B, mm_buf))

        scaled_out = torch.ops.bitsandbytes.int8_scaled_mm(
            out_row, B, row_stats, col_stats, bias=bias, dtype=torch.float16
        )
        scaled_ref = torch.ops.bitsandbytes.int8_scaled_mm(
            ref_row, B, ref_stats, col_stats, bias=bias, dtype=torch.float16
        ).reshape(expected_shape)
        assert scaled_out.shape == expected_shape
        torch.testing.assert_close(scaled_out, scaled_ref)
        opcheck(
            torch.ops.bitsandbytes.int8_scaled_mm,
            (out_row, B, row_stats, col_stats, bias, torch.float16),
        )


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
