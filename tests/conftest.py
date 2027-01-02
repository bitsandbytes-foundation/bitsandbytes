import gc
import random

import numpy as np
import pytest
import torch


def _set_seed():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.mps.manual_seed(0)
    np.random.seed(0)
    random.seed(0)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # A wrapper, so that pytest's own pytest_runtest_call runs the test once,
    # after the seed is set.
    _set_seed()
    try:
        return (yield)
    except AssertionError as ae:
        if str(ae) == "Torch not compiled with CUDA enabled":
            pytest.skip("Torch not compiled with CUDA enabled")
        raise
    except RuntimeError as re:
        # CUDA-enabled Torch build, but no CUDA-capable device found
        if "Found no NVIDIA driver on your system" in str(re):
            pytest.skip("No NVIDIA driver found")
        raise


_teardown_counter = 0


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    global _teardown_counter
    _teardown_counter += 1
    if _teardown_counter % 50 == 0 or nextitem is None:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        torch.mps.empty_cache()


@pytest.fixture(scope="session")
def requires_cuda() -> bool:
    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        pytest.skip("CUDA is required")
    return cuda_available
