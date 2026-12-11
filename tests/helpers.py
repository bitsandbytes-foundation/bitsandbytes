import functools
from io import BytesIO
from itertools import product
import os
import random
from typing import Any
import warnings

import pytest
import torch

from bitsandbytes.cextension import HIP_ENVIRONMENT, ROCM_GPU_ARCH

test_dims_rng = random.Random(42)

ROCBLAS_MI200_FP16_DENORM_DOCS = (
    "https://rocm.docs.amd.com/projects/rocBLAS/en/develop/reference/enumerations.html (rocblas_gemm_flags_fp16_alt_impl), "
    "https://rocm.docs.amd.com/projects/rocBLAS/en/develop/conceptual/rocblas-design-notes.html"
    "#instinct-mi200-gfx90a-considerations"
)


def skip_if_mi200_fp16_denorm(device, what: str):
    """Skip a test whose fp16 GEMM results are altered by the documented MI200 (gfx90a) denormal behavior.

    MI200 MFMA_F16 instructions flush subnormal fp16 inputs/outputs to zero, and fp16 GEMMs in the
    backward pass use the BF16-based alternate implementation, which has reduced accuracy.
    """
    if not (HIP_ENVIRONMENT and device == "cuda" and ROCM_GPU_ARCH == "gfx90a"):
        return
    reason = (
        f"Skipping on gfx90a (MI200): {what}. MI200 MFMA_F16 instructions flush subnormal fp16 data to zero, "
        f"and backward-pass fp16 GEMMs use the reduced-accuracy BF16 alternate implementation. "
        f"See {ROCBLAS_MI200_FP16_DENORM_DOCS}"
    )
    warnings.warn(reason, UserWarning, stacklevel=2)
    pytest.skip(reason)


TRUE_FALSE = (True, False)
BOOLEAN_TRIPLES = list(product(TRUE_FALSE, repeat=3))  # all combinations of (bool, bool, bool)
BOOLEAN_TUPLES = list(product(TRUE_FALSE, repeat=2))  # all combinations of (bool, bool)


@functools.cache
def get_available_devices(no_cpu=False):
    if "BNB_TEST_DEVICE" in os.environ:
        # If the environment variable is set, use it directly.
        device = os.environ["BNB_TEST_DEVICE"]
        return [] if no_cpu and device == "cpu" else [device]

    devices = [] if HIP_ENVIRONMENT else ["cpu"] if not no_cpu else []

    if torch.accelerator.is_available():
        devices += [str(torch.accelerator.current_accelerator())]

    return devices


def torch_save_to_buffer(obj):
    buffer = BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def torch_load_from_buffer(buffer):
    buffer.seek(0)
    obj = torch.load(buffer, weights_only=False)
    buffer.seek(0)
    return obj


def get_test_dims(min: int, max: int, *, n: int) -> list[int]:
    return [test_dims_rng.randint(min, max) for _ in range(n)]


def format_with_label(label: str, value: Any) -> str:
    if isinstance(value, bool):
        formatted = "T" if value else "F"
    elif isinstance(value, (list, tuple)) and all(isinstance(v, bool) for v in value):
        formatted = "".join("T" if b else "F" for b in value)
    elif isinstance(value, torch.dtype):
        formatted = describe_dtype(value)
    else:
        formatted = str(value)
    return f"{label}={formatted}"


def id_formatter(label: str):
    """
    Return a function that formats the value given to it with the given label.
    """
    return lambda value: format_with_label(label, value)


DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.bool: "bool",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float64: "fp64",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.int8: "int8",
}


def describe_dtype(dtype: torch.dtype) -> str:
    return DTYPE_NAMES.get(dtype) or str(dtype).rpartition(".")[2]


def is_supported_on_hpu(
    quant_type: str = "nf4", dtype: torch.dtype = torch.bfloat16, quant_storage: torch.dtype = torch.uint8
) -> bool:
    """
    Check if the given quant_type, dtype and quant_storage are supported on HPU.
    """
    if quant_type == "fp4" or dtype == torch.float16 or quant_storage not in (torch.uint8, torch.bfloat16):
        return False
    return True
