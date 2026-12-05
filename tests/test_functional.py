import math
import platform
import time

from packaging import version
import pytest
import torch

import bitsandbytes as bnb
from bitsandbytes import functional as F
from tests.helpers import (
    TRUE_FALSE,
    describe_dtype,
    get_available_devices,
    get_test_dims,
    id_formatter,
    is_supported_on_hpu,
)

torch.set_printoptions(precision=5, sci_mode=False, linewidth=120, edgeitems=20, threshold=10000)
k = 20

_GEMM_4BIT_SHAPES = [
    (1, 256, 128),  # SIMT path on all GPUs
    (1, 256, 320),  # K not a multiple of 128: unaligned fallback at M=1
    (40, 2048, 128),  # 64x32-128 + sm75 tile
    (9, 5120, 128),  # 32x64-128 on L40S/4090
    (40, 5120, 128),  # 32x64-64 on A10/L40S/4090
    (80, 8192, 128),  # 32x128-64 on L40S/4090
    (7, 14336, 128),  # many tiles depending on GPU
    (80, 14336, 128),  # 128x64-64 on L40S/4090/H100
    (80, 21504, 128),  # 128x128-64 across many GPUs
    (4, 28672, 128),  # sm75 32x128 + HBM 32x256-128
    (40, 36864, 128),  # 64x128-64 wide-N
    (48, 8192, 512),  # 64x64-64 on GDDR+A100, K=512
    (48, 8192, 8192),  # 64x64-128, large K
    (2, 1000, 256),  # RDNA3/RDNA4 WMMA: smallest M, N tail
    (24, 6000, 704),  # RDNA3/RDNA4 WMMA: 64-K iterations (K % 128 != 0), wide N
    (200, 2000, 512),  # RDNA3/RDNA4 WMMA: M > 128 tile with split-K
    (5, 8192, 256),  # RDNA4 WMMA: fp32 starts at M=5 on wide N
    (16, 6144, 512),  # RDNA4 WMMA: wide-N M <= 16 tile (128-K iterations for fp16/bf16)
    (17, 4096, 704),  # RDNA4 WMMA: one row past a 16-row tile, K % 128 != 0
]


def assert_all_approx_close(a, b, rtol=1e-3, atol=1e-3, count=0, throw=True):
    idx = torch.isclose(a, b, rtol=rtol, atol=atol)
    sumval = (idx == 0).sum().item()
    if sumval > count:
        if throw:
            print(f"Too many values not close: assert {sumval} < {count}")
            torch.testing.assert_close(a, b, rtol=rtol, atol=atol)

    return sumval


class FFN(torch.nn.Module):
    def __init__(self, input_features, hidden_size, bias=True):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_features, hidden_size, bias=bias)
        self.fc2 = torch.nn.Linear(hidden_size, input_features, bias=bias)

        with torch.no_grad():
            torch.nn.init.xavier_uniform_(self.fc1.weight)
            torch.nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Timer:
    def __init__(self):
        self.starts = {}
        self.ends = {}
        self.agg = {}

    def tick(self, name="default"):
        if name not in self.starts:
            self.starts[name] = torch.cuda.Event(enable_timing=True)
            self.ends[name] = torch.cuda.Event(enable_timing=True)
            self.starts[name].record()
        else:
            ms = self.tock(name, evict=True, print_ms=False)

    def tock(self, name="default", evict=True, print_ms=True):
        if name in self.ends:
            self.ends[name].record()
            torch.cuda.synchronize()
            ms = self.starts[name].elapsed_time(self.ends[name])
            if name not in self.agg:
                self.agg[name] = 0.0
            self.agg[name] += ms
            if evict:
                self.starts.pop(name)
                self.ends.pop(name)

        if print_ms and name in self.agg:
            print(f"{name} took: {self.agg[name] / 1000.0:.5f}s")

        return self.agg[name]

    def reset(self):
        self.starts = {}
        self.ends = {}
        self.agg = {}
        print("Resetting benchmark data")


class Test8BitBlockwiseQuantizeFunctional:
    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("nested", TRUE_FALSE, ids=id_formatter("nested"))
    @pytest.mark.parametrize(
        "blocksize",
        [4096, 2048, 1024, 512, 256, 128, 64],
    )
    @pytest.mark.parametrize("signed", TRUE_FALSE, ids=id_formatter("signed"))
    def test_dynamic_blockwise_quantization(self, device, dtype, nested, blocksize, signed):
        iters = 100

        if device not in ["cuda", "xpu"]:
            iters = 10

            # This test is slow in our non-cuda/non-xpu implementations, so avoid atypical use cases.
            if nested:
                pytest.skip("Not a typical use case.")
            if blocksize != 256:
                pytest.skip("Only blocksize 256 is used in CPU/MPS/XPU")
            if dtype != torch.float32:
                pytest.skip("Only float32 is used in CPU/MPS/XPU")

        diffs = []
        reldiffs = []
        for i in range(iters):
            A1 = torch.randn(1024, 1024, device=device, dtype=dtype)
            C, S = F.quantize_blockwise(A1, blocksize=blocksize, nested=nested)
            if i == 0:
                d = S.as_dict()
                S = F.QuantState.from_dict(d, device=torch.device(device))
            A2 = F.dequantize_blockwise(C, S)
            diff = torch.abs(A1 - A2).float()
            reldiff = diff / torch.abs(A1.float() + 1e-8)
            diffs.append(diff.mean().item())
            reldiffs.append(reldiff.mean().item())
        abserr = sum(diffs) / len(diffs)
        relerr = sum(reldiffs) / len(reldiffs)
        assert abserr < 0.011
        assert relerr < 0.018
        assert A2.dtype == dtype

        diffs = []
        code = F.create_dynamic_map(signed=signed)
        for i in range(iters):
            A1 = torch.rand(1024, 1024, device=device, dtype=dtype)
            C, S = F.quantize_blockwise(A1, blocksize=blocksize, nested=nested, code=code)
            if i == 0:
                d = S.as_dict()
                S = F.QuantState.from_dict(d, device=torch.device(device))
            A2 = F.dequantize_blockwise(C, S)
            diff = torch.abs(A1 - A2).float()
            reldiff = diff / torch.abs(A1.float() + 1e-8)
            diffs.append(diff.mean().item())
            reldiffs.append(reldiff.mean().item())
            # torch.testing.assert_close(A1, A2, atol=1e-2, rtol=0)
        abserr = sum(diffs) / len(diffs)
        relerr = sum(reldiffs) / len(reldiffs)
        if signed:
            threshold_abserr = 0.0035
            assert abserr < 0.0036
            assert relerr < 0.015
        else:
            assert abserr < 0.0023
            assert relerr < 0.012
        assert A2.dtype == dtype

    @pytest.mark.parametrize("device", get_available_devices(no_cpu=True))
    @pytest.mark.skipif(not get_available_devices(no_cpu=True), reason="No accelerator device")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("blocksize", [256], ids=id_formatter("blocksize"))
    def test_dynamic_blockwise_quantization_large(self, device, dtype, blocksize):
        """
        Test that we can successfully quantize a large tensor. Note that the following limitations apply:
        - On CUDA/XPU/ROCm, the maximum number of elements is limited to 2**31 - 1 due to int32 indexing in C++ kernels.
        - On CPU, there is a significantly higher memory overhead for the quantization, so we skip this test.
        - Verification of the accuracy for dequantization has too high memory overhead for this test.
        """
        if device not in ["cuda", "xpu"]:
            pytest.skip("This test is only for CUDA and XPU devices due to memory constraints.")

        data = torch.randn(2**31 - 1, device=device, dtype=dtype)
        q_data, q_stats = F.quantize_blockwise(data, blocksize=blocksize)

        assert q_data is not None
        assert q_data.dtype == torch.uint8
        assert q_data.numel() == data.numel()

        # Dequant
        del data
        dq = F.dequantize_blockwise(q_data, q_stats)

        assert dq.dtype == dtype
        assert dq.numel() == q_data.numel()

    @pytest.mark.skipif("cpu" not in get_available_devices(), reason="CPU is required")
    @pytest.mark.parametrize("hidden", [128])
    @pytest.mark.parametrize("blocksize", [4096, 16384])
    def test_blockwise_cpu_large(self, hidden, blocksize):
        diffs = []
        reldiffs = []
        batch = 128
        seq = 128

        for i in range(2):
            A1 = torch.randn(batch, seq, hidden, device="cpu")
            t0 = time.time()
            C, S = F.quantize_blockwise(A1, blocksize=blocksize)
            A2 = F.dequantize_blockwise(C, S, blocksize=blocksize)
            print(time.time() - t0)
            diff = torch.abs(A1 - A2)
            reldiff = diff / torch.abs(A1 + 1e-8)
            diffs.append(diff.mean().item())
            reldiffs.append(reldiff.mean().item())
            assert diffs[-1] < 0.011
        # print(sum(diffs)/len(diffs))
        # print(sum(reldiffs)/len(reldiffs))

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("bits", range(2, 9), ids=id_formatter("bits"))
    @pytest.mark.parametrize("method", ["linear", "fp8", "dynamic"])
    def test_few_bit_quant(self, device, bits, method):
        if bits != 8 and device == "cpu":
            pytest.skip("CPU implementation only supports 8 bits")

        abserrs = []
        relerrs = []
        code = None
        if method == "linear":
            code = F.create_linear_map(True, total_bits=bits).to(device)
        elif method == "fp8":
            ebits = math.ceil(bits / 2)
            pbits = bits - ebits - 1
            code = F.create_fp8_map(True, ebits, pbits, bits).to(device)
        elif method == "dynamic":
            code = F.create_dynamic_map(True, bits - 0, bits).to(device)

        # for some data types we have no zero
        # for some data types we have one zero
        # for some data types we have two zeros
        assert torch.unique(code).numel() in [2**bits, 2**bits - 1], f"bits: {bits}, method: {method}"
        # print(method, (code==0).sum())
        assert code.numel() == 256
        for i in range(10):
            values = torch.randn(1, 32, device=device)
            values /= values.abs().max()
            # values[values.abs() < 1e-6] += 1e-5

            q1 = []
            v1 = []
            for v in values[0]:
                idx = torch.abs(v - code).argmin()
                q1.append(idx.item())
                v1.append(code[idx].item())

            q1 = torch.tensor(q1, device=device)
            v1 = torch.tensor(v1, device=device)

            q2, S2 = F.quantize_blockwise(values, code=code)
            v2 = F.dequantize_blockwise(q2, S2)

            idx = torch.isclose(q1.int(), q2.int())
            err2 = torch.abs(v2 - values)
            abserrs.append(err2.mean().item())
            relerrs.append((err2 / (1e-10 + values).abs()).mean().item())
            if idx.sum():
                # some weird cases
                err1 = torch.abs(v1 - values).mean()
                # assert err2.mean() <= err1
            else:
                torch.testing.assert_close(q1, q2)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_fp8_quant(self, device):
        for e_bits in range(1, 7):
            p_bits = 7 - e_bits
            code = F.create_fp8_map(True, e_bits, p_bits).to(device)

            abserr = []
            relerr = []
            for i in range(10):
                A1 = torch.randn(1024, 1024, device=device)
                C, SC = F.quantize_blockwise(A1, code=code)
                if i == 0:
                    d = SC.as_dict()
                    SC = F.QuantState.from_dict(d, device=torch.device(device))
                A2 = F.dequantize_blockwise(C, SC)
                diff = torch.abs(A1 - A2)
                reldiff = diff / torch.abs(A1 + 1e-8)
                abserr.append(diff.mean().item())
                relerr.append(reldiff.mean().item())
                # assert diff < 0.0075
            # print(sum(abserr)/len(abserr))
            # print(sum(relerr)/len(relerr))

            abserr = []
            relerr = []
            for i in range(10):
                A1 = torch.rand(1024, 1024, device=device)
                C, SC = F.quantize_blockwise(A1, code=code)
                A2 = F.dequantize_blockwise(C, SC)
                diff = torch.abs(A1 - A2)
                reldiff = diff / torch.abs(A1 + 1e-8)
                abserr.append(diff.mean().item())
                relerr.append(reldiff.mean().item())
                # assert diff < 0.0075
            # print(sum(abserr)/len(abserr))
            # print(sum(relerr)/len(relerr))

            abserr = []
            relerr = []
            for i in range(10):
                A1 = torch.randn(1024, 1024, device=device)
                C, SC = F.quantize_blockwise(A1)
                A2 = F.dequantize_blockwise(C, SC)
                diff = torch.abs(A1 - A2)
                reldiff = diff / torch.abs(A1 + 1e-8)
                abserr.append(diff.mean().item())
                relerr.append(reldiff.mean().item())
                # assert diff < 0.0075
            # print(3, sum(abserr)/len(abserr))
            # print(3, sum(relerr)/len(relerr))

    @pytest.mark.benchmark
    def test_bench_dequantization(self):
        a = torch.rand(1024, 1024, device="cuda").half()
        code = F.create_fp8_map(True, 3, 0, 4).cuda()
        qa, _SA = F.quantize_blockwise(a, code=code)
        print(qa.max())

        max_theoretical_mu = 1024 * 1024 * 2 / 1024**3 / 672 * 1000 * 1000
        # print(max_theoretical_mu)

        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(100):
            qa, _SA = F.quantize_blockwise(a)
        torch.cuda.synchronize()
        # print((time.time()-t0)/1e6)


def test_stable_embedding():
    layer = bnb.nn.StableEmbedding(1024, 1024)
    layer.reset_parameters()


class TestLLMInt8Functional:
    @staticmethod
    def vectorwise_mm_dequant(xq, S1, S2, dtype=torch.half):
        """Reference implementation for the F.int8_mm_dequant function."""
        C = 127.0

        x = xq.float()
        if len(S1.shape) == 3 and len(x.shape) == 2:
            S1 = S1.squeeze(0)
        if len(S2.shape) == 3 and len(x.shape) == 2:
            S2 = S2.squeeze(0)
        if len(S1.shape) == 2:
            x *= S1 / C
        else:
            x *= S1 / C
        x *= S2 / C
        return x.to(dtype)

    @staticmethod
    def vectorwise_quant(x, dim=1):
        """Reference implementation"""
        max1 = torch.amax(torch.abs(x), dim=dim, keepdim=True)
        xq = torch.round(x * (127.0 / max1)).to(torch.int8)
        return xq, max1

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dim1", [128], ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim2", [256], ids=id_formatter("dim2"))
    @pytest.mark.parametrize("dim3", [499, 512], ids=id_formatter("dim3"))
    @pytest.mark.parametrize("dim4", [512], ids=id_formatter("dim4"))
    @pytest.mark.parametrize("dims", (2, 3), ids=id_formatter("dims"))
    @pytest.mark.parametrize("ldb", (0,), ids=id_formatter("ldb"))
    def test_int8_linear_matmul(self, device, dim1, dim2, dim3, dim4, dims, ldb):
        for i in range(k):
            if dims == 2:
                A = torch.randint(-128, 127, size=(dim1, dim3), dtype=torch.int8, device=device)
            elif dims == 3:
                A = torch.randint(-128, 127, size=(dim1, dim2, dim3), dtype=torch.int8, device=device)
            B = torch.randint(-128, 127, size=(dim4, dim3), dtype=torch.int8, device=device)
            C1 = torch.matmul(A.float(), B.t().float())

            C2 = F.int8_linear_matmul(A, B)
            torch.testing.assert_close(C1, C2.float())

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dim1", [32], ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim2", [32], ids=id_formatter("dim2"))
    @pytest.mark.parametrize("dim3", [32], ids=id_formatter("dim3"))
    @pytest.mark.parametrize("dim4", [32], ids=id_formatter("dim4"))
    @pytest.mark.parametrize("dims", (2,), ids=id_formatter("dims"))
    def test_int8_linear_matmul_half(self, device, dim1, dim2, dim3, dim4, dims):
        for i in range(k):
            if dims == 2:
                A = torch.normal(0, 0.5, size=(dim1, dim3), device=device).half()
            elif dims == 3:
                A = torch.normal(0, 0.5, size=(dim1, dim2, dim3), device=device).half()
            B = torch.randn((dim4, dim3), device=device).half()
            torch.nn.init.xavier_uniform_(B)
            C1 = torch.matmul(A, B.t())

            A = A.view(-1, A.shape[-1])

            CA, statsA, _ = F.int8_vectorwise_quant(A)
            CB, statsB, _ = F.int8_vectorwise_quant(B)
            output = F.int8_mm_dequant(F.int8_linear_matmul(CA, CB), statsA, statsB)

            torch.testing.assert_close(C1.view(-1, C1.shape[-1]), output, atol=0.025, rtol=0.05)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dim1", (64, 256), ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim4", (64, 1024), ids=id_formatter("dim4"))
    @pytest.mark.parametrize("dims", (2,), ids=id_formatter("dims"))
    @pytest.mark.parametrize("has_bias", TRUE_FALSE, ids=id_formatter("has_bias"))
    def test_dequant_mm(self, device, dim1, dim4, dims, has_bias):
        inner = 128
        bias = None
        if has_bias:
            bias = torch.randn(dim4, device=device, dtype=torch.float16)

        for i in range(1):
            A = torch.randn(dim1, inner, device=device)
            B = torch.randn(dim4, inner, device=device)
            C1 = torch.matmul(A.half(), B.t().half())
            if has_bias:
                C1 += bias

            A1, maxA = self.vectorwise_quant(A, dim=1)
            B1, maxB = self.vectorwise_quant(B, dim=1)

            C2 = F.int8_linear_matmul(A1, B1)

            C4 = self.vectorwise_mm_dequant(C2.float(), maxA, maxB.t())
            if has_bias:
                C4 += bias

            # TODO: is something wrong here? If so, the problem goes deeper
            # n = C1.numel()
            # p = 0.06
            std = C1.std(0).view(1, -1)
            C1 /= std
            C4 /= std
            # assert_all_approx_close(C1, C4, atol=0.02, rtol=0.1, count=int(n*0.06))
            # assert (count / n < p), f"error in more than {p} of elements: {count}/{n}={count/n}"

            C5 = F.int8_mm_dequant(C2, maxA, maxB, bias=bias)
            C5 /= std
            torch.testing.assert_close(C5, C4, atol=0.015, rtol=0.1)
            n = C5.numel()
            assert_all_approx_close(C1, C4, atol=0.015, rtol=0.1, count=int(0.01 * n))

    # Keep CUDA-only coverage for int8_double_quant during deprecation cycle.
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.parametrize("dim1", [2048, 4096], ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim2", [512, 1024], ids=id_formatter("dim2"))
    def test_int8_double_quant(self, dim1, dim2):
        for i in range(k):
            A = torch.randn(dim1, dim2, device="cuda").half()
            out_col1, Scol = self.vectorwise_quant(A, dim=0)
            out_row1, Srow = self.vectorwise_quant(A, dim=1)

            CA, CAt, statsA, statsAt, _ = F.int8_double_quant(A)

            # max difference is 1 due to rounding differences
            torch.testing.assert_close(CA, out_row1, atol=1, rtol=0)
            torch.testing.assert_close(CAt, out_col1, atol=1, rtol=0)

            n = CAt.numel()
            num_not_close_rows = (torch.isclose(CA, out_row1, atol=1) == 0).sum().item()
            num_not_close_cols = (torch.isclose(CAt, out_col1, atol=1) == 0).sum().item()

            # allow for 1:500 error due to rounding differences
            min_error = 1 / 500
            if num_not_close_cols > (min_error * n):
                print(
                    f"Min error exceeded {num_not_close_cols} elements are different. Error: {num_not_close_cols / n:.4f}"
                )
                assert False
            if num_not_close_rows > (min_error * n):
                print(
                    f"Min error exceeded {num_not_close_rows} elements are different. Error: {num_not_close_rows / n:.4f}"
                )
                assert False

            torch.testing.assert_close(Srow.flatten().float(), statsA)
            torch.testing.assert_close(Scol.flatten().float(), statsAt)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize(
        ("dim1", "dim4", "inner"),
        (
            pytest.param(dim1, dim4, inner, id=f"{dim1=},{dim4=},{inner=}")
            for (dim1, dim4, inner) in zip(
                (1, 8, 2048, 4096),
                (2, 128, 2048, 4096),
                (4, 256, 512, 4096),
            )
        ),
    )
    def test_integrated_int8_linear_matmul(self, device, dim1, dim4, inner):
        if device == "cpu" and inner > 2048:
            pytest.skip("Slow on CPU")

        for i in range(k):
            A = torch.randn(dim1, inner, device=device).half()
            B = torch.randn(dim4, inner, device=device).half()

            out1 = torch.matmul(A.half(), B.t().half())

            C1a, stats1a, _ = F.int8_vectorwise_quant(A)
            C2a, stats2a, _ = F.int8_vectorwise_quant(B)
            A1, maxA = self.vectorwise_quant(A, dim=1)
            B1, maxB = self.vectorwise_quant(B, dim=1)

            torch.testing.assert_close(maxA.flatten().float(), stats1a)
            torch.testing.assert_close(maxB.flatten().float(), stats2a)
            torch.testing.assert_close(C1a, A1, rtol=0, atol=1)
            torch.testing.assert_close(C2a, B1, rtol=0, atol=1)

            out2 = F.int8_linear_matmul(A1, B1)

            C2 = F.int8_linear_matmul(A1, B1)

            out3 = self.vectorwise_mm_dequant(C2.float(), maxA, maxB.t())

            err1 = torch.abs(out1 - out2).mean().item()
            err2 = torch.abs(out1 - out3).mean().item()
            assert err2 <= err1 * 1.025

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dim1", [512, 2048], ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim2", [1024, 4096], ids=id_formatter("dim2"))
    def test_coo_double_quant(self, device, dim1, dim2):
        threshold = 2.00
        for i in range(k):
            A = torch.randn(dim1, dim2, device=device).half()

            idx = torch.abs(A) >= threshold
            CA, statsA, outlier_cols = F.int8_vectorwise_quant(A, threshold=threshold)

            if outlier_cols is not None:
                A1 = A * idx
                A2 = torch.zeros_like(A) + A1
                torch.testing.assert_close(A1, A2)

                A[:, outlier_cols] = 0
                A2 = (CA.float() * statsA.unsqueeze(1) / 127).half()
                torch.testing.assert_close(A, A2, rtol=0.05, atol=1.5e-2)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dim1", [512, 2048], ids=id_formatter("dim1"))
    @pytest.mark.parametrize("dim2", [1024, 4096], ids=id_formatter("dim2"))
    def test_coo_int8_vectorwise_quant(self, device, dim1, dim2):
        threshold = 3.00
        for i in range(k):
            A = torch.randn(dim1, dim2, device=device).half()

            idx = torch.abs(A) >= threshold
            CA, statsA, outlier_cols = F.int8_vectorwise_quant(A, threshold=threshold)

            if outlier_cols is not None:
                A2 = (CA.float() * statsA.unsqueeze(1) / 127).half()
                A[:, outlier_cols] = 0
                torch.testing.assert_close(A * (idx == 0), A2, rtol=0.05, atol=1.5e-2)


class TestQuantize4BitFunctional:
    @staticmethod
    def _legacy_nested_dequantize(packed, state, out=None):
        absmax = F.dequantize_blockwise(state.absmax, state.state2)
        absmax += state.offset
        if absmax.dtype != torch.float32:
            absmax = absmax.float()
        if out is not None:
            torch.ops.bitsandbytes.dequantize_4bit.out(
                packed,
                absmax,
                state.blocksize,
                state.quant_type,
                state.shape,
                state.dtype,
                out=out,
            )
            return out
        return torch.ops.bitsandbytes.dequantize_4bit.default(
            packed,
            absmax,
            state.blocksize,
            state.quant_type,
            state.shape,
            state.dtype,
        )

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 4096], ids=id_formatter("blocksize"))
    def test_nested_dequantize_forced_native_matches_legacy(self, device, dtype, quant_type, blocksize, monkeypatch):
        """Force the native candidate predicate only for CUDA CI equality coverage."""
        if device != "cuda":
            pytest.skip("The forced native candidate requires CUDA")

        from bitsandbytes.backends.cuda import ops as cuda_ops

        # Production still selects this path only on exact SM103; forcing the
        # predicate here executes the generic native candidate on CUDA CI.
        monkeypatch.setattr(cuda_ops, "_dequantize_4bit_nested_supported", lambda _device_index: True)

        calls = 0
        nested_impl = cuda_ops._dequantize_4bit_nested_impl

        def counted_nested_impl(*args, **kwargs):
            nonlocal calls
            calls += 1
            return nested_impl(*args, **kwargs)

        monkeypatch.setattr(cuda_ops, "_dequantize_4bit_nested_impl", counted_nested_impl)

        for shape in ((64, 64), (65, 63)):
            source = torch.randn(shape, device=device, dtype=dtype)
            packed, state = F.quantize_4bit(
                source,
                blocksize=blocksize,
                compress_statistics=True,
                quant_type=quant_type,
            )
            snapshots = tuple(
                tensor.clone()
                for tensor in (packed, state.absmax, state.state2.absmax, state.state2.code, state.offset)
            )

            reference = self._legacy_nested_dequantize(packed, state)
            actual = F.dequantize_4bit(packed, state)
            assert torch.equal(actual, reference)

            out = torch.empty_like(reference)
            returned = F.dequantize_4bit(packed, state, out=out)
            assert returned.data_ptr() == out.data_ptr()
            assert torch.equal(out, reference)

            for current, snapshot in zip(
                (packed, state.absmax, state.state2.absmax, state.state2.code, state.offset),
                snapshots,
                strict=True,
            ):
                assert torch.equal(current, snapshot)

        assert calls == 4

    @pytest.mark.parametrize("device", get_available_devices())
    def test_nested_dequantize_sm103_rejects_invalid_out(self, device, monkeypatch):
        if device != "cuda":
            pytest.skip("The nested CUDA specialization is only available on SM103")

        from bitsandbytes.backends.cuda import ops as cuda_ops

        if not cuda_ops._dequantize_4bit_nested_supported(torch.cuda.current_device()):
            pytest.skip("The nested CUDA specialization is only selected on SM103")

        source = torch.randn((65, 63), device=device, dtype=torch.float16)
        packed, state = F.quantize_4bit(source, compress_statistics=True, quant_type="nf4")

        def unexpected_nested_impl(*_args, **_kwargs):
            raise AssertionError("invalid output reached the nested CUDA kernel")

        monkeypatch.setattr(cuda_ops, "_dequantize_4bit_nested_impl", unexpected_nested_impl)

        with pytest.raises(ValueError, match=r"Expected out\.shape"):
            F.dequantize_4bit(
                packed,
                state,
                out=torch.empty((65, 64), device=device, dtype=state.dtype),
            )

        with pytest.raises(ValueError, match=r"Expected out\.dtype"):
            F.dequantize_4bit(
                packed,
                state,
                out=torch.empty(state.shape, device=device, dtype=torch.float32),
            )

        with pytest.raises(RuntimeError, match=r"device"):
            F.dequantize_4bit(
                packed,
                state,
                out=torch.empty(state.shape, device="cpu", dtype=state.dtype),
            )

    @pytest.mark.parametrize("device", get_available_devices())
    def test_nested_dequantize_non_sm103_uses_legacy(self, device, monkeypatch):
        if device != "cuda":
            pytest.skip("CUDA dispatch guard test")

        from bitsandbytes.backends.cuda import ops as cuda_ops

        source = torch.randn((65, 63), device=device, dtype=torch.float16)
        packed, state = F.quantize_4bit(source, compress_statistics=True, quant_type="nf4")
        reference = self._legacy_nested_dequantize(packed, state)

        monkeypatch.setattr(cuda_ops, "_gpu_dispatch_props", lambda _device_index: (148, 10, 0))

        def unexpected_nested_impl(*_args, **_kwargs):
            raise AssertionError("non-SM103 dispatch reached the nested CUDA kernel")

        monkeypatch.setattr(cuda_ops, "_dequantize_4bit_nested_impl", unexpected_nested_impl)
        actual = F.dequantize_4bit(packed, state)
        assert torch.equal(actual, reference)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize(
        "blocksize",
        [32, 64, 128, 256, 512, 1024, 2048, 4096],
    )
    def test_4bit_quant(self, device, dtype, quant_type, blocksize):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype):
            pytest.skip("This configuration is not supported on HPU.")

        A1 = torch.randn(1024, 1024, device=device, dtype=dtype)
        qa, SA = F.quantize_4bit(A1, blocksize=blocksize, quant_type=quant_type)
        d = SA.as_dict()
        SA = F.QuantState.from_dict(d, device=torch.device(device))
        A2 = F.dequantize_4bit(qa, SA, blocksize=blocksize, quant_type=quant_type)
        del qa, SA

        assert A2.dtype == dtype

        err = (A1 - A2).abs().float()
        del A2

        relerr = (err / (A1.abs().float() + 1e-8)).mean()
        err = err.mean()

        # Expected (mean, std) per configuration, from 200 samples on RTX 4090.
        # Thresholds are set at mean + N_SIGMA * std to avoid flaky failures
        # while still catching real regressions. Worst-case std across dtypes is used.
        N_SIGMA = 7
        error_stats = {
            "fp4": {
                "err": {
                    32: (0.088925, 0.000091),
                    64: (0.096543, 0.000111),
                    128: (0.102969, 0.000134),
                    256: (0.108684, 0.000182),
                    512: (0.114115, 0.000234),
                    1024: (0.119333, 0.000320),
                    2048: (0.124556, 0.000455),
                    4096: (0.129536, 0.000612),
                },
                "rel_err": {
                    32: (0.242443, 0.000330),
                    64: (0.260125, 0.000379),
                    128: (0.275817, 0.000433),
                    256: (0.289831, 0.000497),
                    512: (0.302881, 0.000583),
                    1024: (0.315000, 0.000757),
                    2048: (0.326607, 0.000955),
                    4096: (0.337169, 0.001239),
                },
            },
            "nf4": {
                "err": {
                    32: (0.067746, 0.000069),
                    64: (0.072798, 0.000074),
                    128: (0.076831, 0.000091),
                    256: (0.080337, 0.000102),
                    512: (0.083547, 0.000143),
                    1024: (0.086610, 0.000187),
                    2048: (0.089592, 0.000251),
                    4096: (0.092547, 0.000360),
                },
                "rel_err": {
                    32: (0.189726, 0.000304),
                    64: (0.203339, 0.000340),
                    128: (0.215237, 0.000391),
                    256: (0.226105, 0.000398),
                    512: (0.236079, 0.000544),
                    1024: (0.245370, 0.000600),
                    2048: (0.254163, 0.000747),
                    4096: (0.262473, 0.000999),
                },
            },
        }

        err_mean, err_std = error_stats[quant_type]["err"][blocksize]
        relerr_mean, relerr_std = error_stats[quant_type]["rel_err"][blocksize]
        assert err < err_mean + N_SIGMA * err_std, (
            f"abs error {err:.6f} exceeds {err_mean:.6f} + {N_SIGMA}*{err_std:.6f}"
        )
        assert relerr < relerr_mean + N_SIGMA * relerr_std, (
            f"rel error {relerr:.6f} exceeds {relerr_mean:.6f} + {N_SIGMA}*{relerr_std:.6f}"
        )

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128], ids=id_formatter("blocksize"))
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=describe_dtype)
    def test_4bit_compressed_stats(self, device, quant_type, blocksize, dtype):
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype):
            pytest.skip("FP4 quantization is not supported on HPU.")

        errs1 = []
        errs2 = []
        for i in range(10):
            A1 = torch.randn(1024, 1024, device=device, dtype=dtype)
            q2, SA2 = F.quantize_4bit(A1, blocksize=blocksize, quant_type=quant_type)
            q3, SA3 = F.quantize_4bit(A1, blocksize=blocksize, compress_statistics=True, quant_type=quant_type)
            A2 = F.dequantize_4bit(q2, SA2, quant_type=quant_type)
            A3 = F.dequantize_4bit(q3, SA3, quant_type=quant_type)

            err = (A1 - A2).abs().float()
            relerr = (err / (A1.abs().float() + 1e-15)).mean()
            err = err.mean()

            errs1.append(err.item())

            assert err.item() < 0.11
            assert relerr.item() < 0.28

            err = (A1 - A3).abs().float()
            relerr = (err / (A1.abs().float() + 1e-15)).mean()
            err = err.mean()

            errs2.append(err.item())

            assert err.item() < 0.11
            assert relerr.item() < 0.28

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("default_dtype", [torch.float16, torch.bfloat16], ids=describe_dtype)
    def test_4bit_compressed_stats_from_dict_default_dtype(self, device, quant_type, default_dtype):
        """from_dict must restore nested_offset exactly when the global default dtype is not float32."""
        if device == "hpu" and not is_supported_on_hpu(quant_type, torch.bfloat16):
            pytest.skip("This configuration is not supported on HPU.")

        A1 = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
        qa, SA = F.quantize_4bit(A1, compress_statistics=True, quant_type=quant_type)
        expected = F.dequantize_4bit(qa, SA)

        previous = torch.get_default_dtype()
        torch.set_default_dtype(default_dtype)
        try:
            SB = F.QuantState.from_dict(SA.as_dict(packed=True), device=torch.device(device))
        finally:
            torch.set_default_dtype(previous)

        torch.testing.assert_close(SB.offset, SA.offset, rtol=0, atol=0)
        torch.testing.assert_close(F.dequantize_4bit(qa, SB), expected, rtol=0, atol=0)

    @pytest.mark.parametrize("device", get_available_devices(no_cpu=True))
    @pytest.mark.skipif(not get_available_devices(no_cpu=True), reason="No accelerator device")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
    @pytest.mark.parametrize("quant_type", ["fp4", "nf4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128], ids=id_formatter("blocksize"))
    def test_4bit_quant_large(self, device, dtype, quant_type, blocksize):
        """
        Test that we can successfully quantize a large tensor. Note that the following limitations apply:
        - On CUDA/XPU/ROCm, the maximum number of elements is limited to 2**31 - 1 due to int32 indexing in C++ kernels.
        - On CUDA, this test requires ~10GiB of memory for fp32
        - On CPU, there is a significantly higher memory overhead for the quantization, so we skip this test.
        - Verification of the accuracy for dequantization has too high memory overhead for this test.
        """

        if device not in ["cuda", "xpu"]:
            pytest.skip("This test is only for CUDA and XPU devices due to memory constraints.")

        A1 = torch.randn(2**31 - 1, device=device, dtype=dtype)
        qa, SA = F.quantize_4bit(A1, blocksize=blocksize, quant_type=quant_type)

        assert qa is not None
        assert qa.dtype == torch.uint8
        assert qa.numel() == (2**31 - 1 + 1) // 2  # each byte holds 2 quantized values

        # Dequant
        del A1
        dq = F.dequantize_4bit(qa, SA)

        assert dq.dtype == dtype
        assert dq.numel() == 2**31 - 1

    # @pytest.mark.parametrize("quant_type", ['fp4', 'nf4'])
    @pytest.mark.parametrize("quant_type", ["nf4"])
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    @pytest.mark.benchmark
    def test_bench_4bit_dequant(self, quant_type):
        blocksize = 256
        a = torch.rand(1024 * 12 * 4, 1024 * 12, device="cuda").half()
        qa, SA = F.quantize_4bit(a, blocksize=blocksize, quant_type=quant_type)

        input_size = a.numel() / 2
        output_size = a.numel() * 2
        num_bytes = input_size + output_size
        GB = num_bytes / 1e9
        max_theoretical_s = GB / 768
        # print(max_theoretical_s*1e6)
        b = torch.randn(128, 1024 * 12, device="cuda").half()

        iters = 100
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(iters):
            F.dequantize_4bit(qa, SA, blocksize=blocksize, quant_type=quant_type)
            # b.copy_(a)
        torch.cuda.synchronize()
        # print((time.time()-t0)/iters*1e6)

        # torch.cuda.synchronize()
        # t0 = time.time()
        # for i in range(iters):
        #    torch.matmul(b, a.t())
        # torch.cuda.synchronize()
        # print((time.time()-t0)/iters*1e6)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("double_quant", TRUE_FALSE, ids=lambda double_quant: f"DQ_{double_quant}")
    @pytest.mark.parametrize("storage_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("kind", ["fc1", "fc2", "attn", "attn_packed"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("dim", [128, 256, 512, 1024], ids=id_formatter("dim"))
    def test_gemv_4bit(self, device, dim, dtype, storage_type, double_quant, kind):
        quant_storage = torch.uint8
        if device == "hpu" and not is_supported_on_hpu(storage_type, dtype, quant_storage):
            pytest.skip("This configuration is not supported on HPU.")

        errs1 = []
        errs2 = []
        errs3 = []
        relerrs1 = []
        relerrs2 = []
        relerrs3 = []
        max_errs1 = []
        max_errs2 = []
        max_errs3 = []

        # Large number of iterations is excessive and slow on CPU.
        # Keep for CUDA/XPU for now.
        iters = 10 if device == "cpu" else 100

        for i in range(iters):
            if kind == "fc1":
                A = torch.randn(1, dim, dtype=dtype, device=device)
                B = torch.randn(dim * 4, dim, dtype=dtype, device=device) / math.sqrt(dim)
            elif kind == "fc2":
                A = torch.randn(1, 4 * dim, dtype=dtype, device=device)
                B = torch.randn(dim, 4 * dim, dtype=dtype, device=device) / math.sqrt(dim)
            elif kind == "attn":
                A = torch.randn(1, dim, dtype=dtype, device=device)
                B = torch.randn(dim, dim, dtype=dtype, device=device) / math.sqrt(dim)
            elif kind == "attn_packed":
                A = torch.randn(1, dim, dtype=dtype, device=device)
                B = torch.randn(dim * 3, dim, dtype=dtype, device=device) / math.sqrt(dim)

            qB, state = F.quantize_4bit(
                B,
                quant_type=storage_type,
                compress_statistics=double_quant,
                quant_storage=quant_storage,
            )

            # dequant+F.linear reference path.
            C1 = torch.nn.functional.linear(A, F.dequantize_4bit(qB, state).to(dtype))

            # original matmul reference path.
            C3 = torch.matmul(A, B.t())

            # CPU requires convert weight packed for gemv
            if device == "cpu" and F.has_avx512bf16():
                qB, state = F._convert_weight_packed_for_cpu(qB, state)
                qB = qB.t()

            # GEMV test
            C2 = F.gemv_4bit(A, qB.t(), state=state)

            err1 = (C1 - C2).abs().float()
            err2 = (C3 - C2).abs().float()
            err3 = (C3 - C1).abs().float()

            mag1 = torch.abs(C1).float() + 1e-5
            mag2 = torch.abs(C3).float() + 1e-5
            mag3 = torch.abs(C3).float() + 1e-5

            relerr1 = err1 / mag1
            relerr2 = err2 / mag2
            relerr3 = err3 / mag3

            max_err1 = err1.max()
            max_err2 = err2.max()
            max_err3 = err3.max()

            errs1.append(err1.mean().item())
            errs2.append(err2.mean().item())
            errs3.append(err3.mean().item())

            relerrs1.append(relerr1.mean().item())
            relerrs2.append(relerr2.mean().item())
            relerrs3.append(relerr3.mean().item())

            max_errs1.append(max_err1.item())
            max_errs2.append(max_err2.item())
            max_errs3.append(max_err3.item())

            c = int(C1.numel() * 0.0014 * (dim / 256)) + 1

            c = assert_all_approx_close(C1, C2, 1e-5, 0.01, count=0, throw=False)
        err1 = sum(errs1) / len(errs1) / math.sqrt(dim)
        err2 = sum(errs2) / len(errs2) / math.sqrt(dim)
        err3 = sum(errs3) / len(errs3) / math.sqrt(dim)
        relerr1 = sum(relerrs1) / len(relerrs1) / math.sqrt(dim)
        relerr2 = sum(relerrs2) / len(relerrs2) / math.sqrt(dim)
        relerr3 = sum(relerrs3) / len(relerrs3) / math.sqrt(dim)
        maxerr1 = sum(max_errs1) / len(max_errs1) / math.sqrt(dim)
        maxerr2 = sum(max_errs2) / len(max_errs2) / math.sqrt(dim)
        maxerr3 = sum(max_errs3) / len(max_errs3) / math.sqrt(dim)
        absratio = err2 / err3
        relratio = relerr2 / relerr3
        maxratio = relerr2 / relerr3

        # Expected (mean, std) for err1, relerr1, maxerr1 per dtype/dim group.
        # Measured from 100 iterations x all storage_type/kind/DQ combos on RTX 4090.
        # std is for individual iterations (not the average), so thresholds are generous
        # enough to accommodate GPU architecture differences (e.g., T4, XPU, Blackwell).
        N_SIGMA = 7
        gemv_thresholds = {
            torch.float16: {
                "le512": {
                    "err1": (0.000052, 0.0000063),
                    "relerr1": (0.00024, 0.000357),
                    "maxerr1": (0.00042, 0.0000687),
                },
                "gt512": {
                    "err1": (0.000018, 0.0000028),
                    "relerr1": (0.00010, 0.000197),
                    "maxerr1": (0.00017, 0.0000179),
                },
            },
            torch.float32: {
                "le512": {"err1": (2e-8, 2e-9), "relerr1": (8e-7, 1.2e-6), "maxerr1": (6e-8, 2e-8)},
                "gt512": {"err1": (1e-8, 2e-9), "relerr1": (5e-7, 1.6e-7), "maxerr1": (5e-8, 1e-8)},
            },
            torch.bfloat16: {
                "le512": {"err1": (0.00042, 0.000059), "relerr1": (0.0041, 0.01153), "maxerr1": (0.0037, 0.000556)},
                "gt512": {"err1": (0.00014, 0.0000095), "relerr1": (0.0012, 0.000679), "maxerr1": (0.0010, 0.000137)},
            },
        }

        dim_key = "le512" if dim <= 512 else "gt512"
        thresholds = gemv_thresholds[dtype][dim_key]

        # On CPU with AVX512BF16, fp16/fp32 inputs are downcast to bf16 for the fused
        # kernel for performance. Thresholds calibrated from 100 iterations on CPU.
        cpu_bf16_cast = device == "cpu" and F.has_avx512bf16() and dtype in (torch.float16, torch.float32)
        if cpu_bf16_cast:
            thresholds = {
                "le512": {
                    "err1": (2.72e-4, 9.96e-5),
                    "relerr1": (
                        1.88e-3 if dtype == torch.float16 else 1.64e-3,
                        1.27e-2 if dtype == torch.float16 else 3.61e-3,
                    ),
                    "maxerr1": (1.22e-3, 3.80e-4),
                },
                "gt512": {
                    "err1": (1.00e-4, 3.48e-5),
                    "relerr1": (
                        6.92e-4 if dtype == torch.float16 else 6.31e-4,
                        9.21e-4 if dtype == torch.float16 else 4.71e-4,
                    ),
                    "maxerr1": (5.16e-4, 1.68e-4),
                },
            }[dim_key]

        # ROCm/HIP 4-bit GEMV has slightly different FMA reduction order, producing
        # higher fp32 numerical error than CUDA. Only fp32 is affected.
        if torch.version.hip and dtype == torch.float32 and not cpu_bf16_cast:
            thresholds = {
                "le512": {"err1": (4e-8, 4e-9), "relerr1": (1.6e-6, 2.4e-6), "maxerr1": (1.2e-7, 4e-8)},
                "gt512": {"err1": (2.5e-8, 4e-9), "relerr1": (1e-6, 3.2e-7), "maxerr1": (3.5e-7, 5e-8)},
            }[dim_key]

        for metric_name, metric_val in [("err1", err1), ("relerr1", relerr1), ("maxerr1", maxerr1)]:
            mean_val, std_val = thresholds[metric_name]
            limit = mean_val + N_SIGMA * std_val
            assert metric_val < limit, (
                f"{metric_name}={metric_val:.8f} exceeds {mean_val:.8f} + {N_SIGMA}*{std_val:.8f} = {limit:.8f} "
                f"for {dtype}, dim={dim}, {storage_type}, DQ={double_quant}, {kind}"
            )

        # Ratios check that gemv_4bit and matmul_4bit produce consistent results.
        # These are tight bounds on internal consistency, not absolute accuracy.
        # On CPU with AVX512BF16, fp16/fp32 use bf16 arithmetic so get bf16-level bounds.
        if dtype == torch.float16 and not cpu_bf16_cast:
            assert absratio < 1.005 and absratio > 0.995
            assert relratio < 1.005 and relratio > 0.992
            assert maxratio < 1.005 and maxratio > 0.992
        elif dtype == torch.float32 and not cpu_bf16_cast:
            assert absratio < 1.005 and absratio > 0.995
            assert relratio < 1.005 and relratio > 0.995
            assert maxratio < 1.005 and maxratio > 0.995
        elif dtype == torch.bfloat16:
            assert absratio < 1.005 and absratio > 0.995
            assert relratio < 1.05 and relratio > 0.96
            assert maxratio < 1.05 and maxratio > 0.97
        elif cpu_bf16_cast:
            assert absratio < 1.02 and absratio > 0.98
            assert relratio < 1.1 and relratio > 0.90
            assert maxratio < 1.1 and maxratio > 0.90

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("storage_type", ["nf4", "fp4"], ids=["nf4", "fp4"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    def test_gemv_eye_4bit(self, device, storage_type, dtype):
        if device == "hpu" and not is_supported_on_hpu(storage_type, dtype):
            pytest.skip("This configuration is not supported on HPU.")

        if (
            device == "cpu"
            and platform.system() == "Windows"
            and version.parse(torch.__version__).release == (2, 8, 0)
        ):
            pytest.skip("Regression: CPU crash on Windows with torch 2.8.0")

        dims = 4
        dims = get_test_dims(0, 8192, n=dims)
        dims = [dim + (64 - (dim % 64)) for dim in dims]
        # for dim in [576, 5120, 3520, 5184, 1280, 4992, 5312, 2048]:
        for dim in dims:
            A = torch.normal(0, 0.1, size=(1, 1, dim), dtype=dtype, device=device)
            B = torch.eye(dim, dtype=dtype, device=device)

            qB, state = F.quantize_4bit(B, quant_type=storage_type, compress_statistics=False)
            C3 = torch.matmul(A, B.t())
            C2 = bnb.matmul_4bit(A, qB.t(), state)
            A.requires_grad = True
            C1 = bnb.matmul_4bit(A, qB.t(), state)

            torch.testing.assert_close(A, C3)
            torch.testing.assert_close(A, C1)
            torch.testing.assert_close(A, C2)
        # torch.testing.assert_close(A, C1, rtol=1e-5, atol=0.00001)
        # torch.testing.assert_close(A, C2, rtol=1e-5, atol=0.080)

    @pytest.mark.filterwarnings("ignore:inner dimension:UserWarning")
    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("has_bias", TRUE_FALSE, ids=id_formatter("has_bias"))
    @pytest.mark.parametrize("compress_statistics", TRUE_FALSE, ids=id_formatter("compress_statistics"))
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [32, 64, 128, 4096], ids=id_formatter("blocksize"))
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("MNK", _GEMM_4BIT_SHAPES, ids=[f"M{m}N{n}K{k}" for m, n, k in _GEMM_4BIT_SHAPES])
    def test_matmul_4bit(self, MNK, dtype, blocksize, quant_type, compress_statistics, has_bias, device):
        M, N, K = MNK
        if device == "hpu" and not is_supported_on_hpu(quant_type, dtype, torch.uint8):
            pytest.skip("This configuration is not supported on HPU.")
        if device == "cpu" and (blocksize == 4096 or K > 128 or M > 40 or N > 8192):
            pytest.skip("narrowed on CPU")

        B = torch.randn(N, K, dtype=dtype, device=device) / (K**0.5)
        A = torch.randn(1, M, K, dtype=dtype, device=device)
        bias = torch.randn(N, dtype=dtype, device=device) if has_bias else None
        ref = torch.nn.functional.linear(A, B, bias)

        qB, qs = F.quantize_4bit(
            B, blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )
        out = bnb.matmul_4bit(A, qB, qs, bias=bias)

        mean_err = (ref.float() - out.float()).abs().mean().item()
        if quant_type == "nf4" or blocksize <= 64:
            threshold = 0.115
        elif blocksize <= 256:
            threshold = 0.13
        else:
            threshold = 0.16
        assert mean_err < threshold

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("compress_statistics", TRUE_FALSE, ids=id_formatter("compress_statistics"))
    @pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
    @pytest.mark.parametrize("blocksize", [32, 64], ids=id_formatter("blocksize"))
    @pytest.mark.parametrize("N", [1000, 8192], ids=id_formatter("N"))
    @pytest.mark.parametrize("M", [1, 4, 5, 8, 16, 17, 40, 100], ids=id_formatter("M"))
    def test_matmul_4bit_fp32_precision(self, M, N, blocksize, quant_type, compress_statistics, device):
        # fp32 must keep fp32-level accuracy on every kernel path (the RDNA3/RDNA4 WMMA paths
        # emulate it with split bf16 operands). Compare against a float64 product of the
        # same dequantized weights. N=8192 reaches RDNA4's fp32 WMMA tiles at small M, which
        # narrow weights (N=1000) leave to SIMT up to M=31.
        if device != "cuda":
            pytest.skip("fp32 precision bound is calibrated for the CUDA/ROCm kernels")
        K = 1024
        A = torch.randn(1, M, K, dtype=torch.float32, device=device)
        B = torch.randn(N, K, dtype=torch.float32, device=device) / (K**0.5)
        qB, qs = F.quantize_4bit(
            B, blocksize=blocksize, quant_type=quant_type, compress_statistics=compress_statistics
        )
        ref = A.double() @ F.dequantize_4bit(qB, qs).double().t()
        out = bnb.matmul_4bit(A, qB, qs)
        # Mean absolute error over mean absolute reference. The fp32 kernels and the fp32
        # dequant+F.linear fallback stay below ~1.5e-6 (the RDNA4 three-part split-bf16 WMMA path
        # with blocksize 64 is the highest); a two-part bf16 split or bf16 math would be at >=8e-6.
        rel = ((out.double() - ref).abs().mean() / ref.abs().mean()).item()
        assert rel < 2e-6

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("M", [4, 100], ids=id_formatter("M"))
    def test_matmul_4bit_fp32_special_values(self, M, device):
        # Inf and NaN activations must propagate as in fp32 math on every kernel path (the
        # RDNA3/RDNA4 split-bf16 WMMA path must not turn Inf * (zero lower part) into NaN).
        if device != "cuda":
            pytest.skip("checks the CUDA/ROCm 4-bit GEMM kernels")
        N, K = 4096, 1024
        A = torch.randn(1, M, K, dtype=torch.float32, device=device)
        A[..., 0] = float("inf")
        A[..., 1::4, 1] = float("-inf")
        A[..., 2::4, 2] = float("nan")
        B = torch.randn(N, K, dtype=torch.float32, device=device) / (K**0.5)
        qB, qs = F.quantize_4bit(B, blocksize=64, quant_type="nf4")
        ref = A.double() @ F.dequantize_4bit(qB, qs).double().t()
        out = bnb.matmul_4bit(A, qB, qs).double()
        assert torch.equal(out.isnan(), ref.isnan())
        assert torch.equal(out.isposinf(), ref.isposinf())
        assert torch.equal(out.isneginf(), ref.isneginf())

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=describe_dtype)
    @pytest.mark.parametrize("M", [1, 2, 8], ids=id_formatter("M"))
    def test_matmul_4bit_rocm_simt_reduction(self, device, dtype, M):
        # The fused SIMT kernel sums each warp with DPP moves on every ROCm arch. K % 64 != 0
        # (so blocksize 32) keeps RDNA3/RDNA4 on SIMT rather than WMMA.
        # Compare against the same dequantized weight so only the kernel is measured.
        torch_device = torch.device(device)
        if torch_device.type != "cuda" or torch.version.hip is None:
            pytest.skip("ROCm is required")
        from bitsandbytes.backends.cuda.ops import _gemm_4bit_use_custom_rocm

        index = torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        N, K = 256, 480
        if not _gemm_4bit_use_custom_rocm(index, dtype, M, N, K):
            pytest.skip("fused kernel is not selected for this shape on this arch")

        torch.manual_seed(0)
        A = torch.randn(M, K, dtype=dtype, device=device)
        B = torch.randn(N, K, dtype=dtype, device=device)
        linear = bnb.nn.Linear4bit(K, N, bias=False, quant_type="nf4", compute_dtype=dtype, device="meta")
        linear.weight = bnb.nn.Params4bit(B, quant_type="nf4", blocksize=32, requires_grad=False)
        linear = linear.to(device)
        ref = A.float() @ F.dequantize_4bit(linear.weight.data, linear.weight.quant_state).float().t()
        out = linear(A).float()
        relative_l1 = (out - ref).abs().mean() / ref.abs().mean()
        assert relative_l1.item() < 0.02

    @pytest.mark.parametrize("device", get_available_devices())
    def test_matmul_4bit_weight_orientation(self, device):
        N, K = 256, 128
        dtype = torch.float16
        A = torch.randn(1, 4, K, dtype=dtype, device=device)
        B = torch.randn(N, K, dtype=dtype, device=device) / (K**0.5)
        ref = torch.nn.functional.linear(A, B)
        qB, qs = F.quantize_4bit(B, blocksize=64, quant_type="nf4")

        # B.t() and canonical B must give identical results.
        out_canonical = bnb.matmul_4bit(A, qB, qs)
        out_transposed = bnb.matmul_4bit(A, qB.t(), qs)
        torch.testing.assert_close(out_canonical, out_transposed)

        # [K, N] quant_state emits DeprecationWarning and still produces correct output.
        B_kn = B.t().contiguous()
        qB_kn, qs_kn = F.quantize_4bit(B_kn, blocksize=64, quant_type="nf4")
        with pytest.warns(DeprecationWarning, match="Re-quantize from the weight"):
            out_kn = bnb.matmul_4bit(A, qB_kn, qs_kn)
        assert (ref.float() - out_kn.float()).abs().mean().item() < 0.115


def test_normal_map_tree():
    code = F.create_normal_map()
    values = code[:8].tolist() + code[-8:].tolist()
    num_pivots = 1
    # print(values)
    while num_pivots < 16:
        idx = list(range(16 // num_pivots // 2, 16, 16 // num_pivots))
        # print(idx)
        num_pivots *= 2
        pivots = []
        for i in idx:
            pivots.append((values[i - 1] + values[i]) / 2)
        # print(pivots)
