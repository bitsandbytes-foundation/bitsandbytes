import pytest
import torch

import bitsandbytes as bnb
from bitsandbytes.backends.cpu.ops import _optimizer_update_32bit_cpu
from bitsandbytes.backends.default import ops as default_ops
from bitsandbytes.optim.lars import PytorchLARS
from tests.helpers import get_available_devices, id_formatter

try:
    import triton  # noqa: F401

    from bitsandbytes.backends.triton.kernels_optim import optimizer_update_32bit_impl as triton_opt_32bit

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    triton_opt_32bit = None


def _run_default_opt_32bit(
    name: str,
    g: torch.Tensor,
    p: torch.Tensor,
    state1: torch.Tensor,
    state2: torch.Tensor | None,
    unorm_vec: torch.Tensor | None,
    max_unorm: float,
    param_norm: float,
    beta1: float,
    beta2: float,
    beta3: float,
    alpha: float,
    eps: float,
    weight_decay: float,
    step: int,
    lr: float,
    gnorm_scale: float = 1.0,
) -> None:
    oid = default_ops.name2optimizer_id[name]
    if max_unorm > 0.0:
        unorm_vec.zero_()
        default_ops._optimizer_precondition_32bit(
            g,
            p,
            state1,
            state2,
            unorm_vec,
            beta1,
            beta2,
            beta3,
            alpha,
            eps,
            weight_decay,
            step,
            lr,
            gnorm_scale,
            oid,
        )
    default_ops._optimizer_update_32bit(
        g,
        p,
        state1,
        state2,
        unorm_vec,
        max_unorm,
        param_norm,
        beta1,
        beta2,
        beta3,
        alpha,
        eps,
        weight_decay,
        step,
        lr,
        gnorm_scale,
        oid,
    )


def _available_backends() -> list[tuple[str, str]]:
    backends: list[tuple[str, str]] = [("cpu", "cpu"), ("default", "cpu")]
    for dev in get_available_devices():
        if dev != "cpu":
            backends.append(("native", dev))
            backends.append(("default", dev))
            if HAS_TRITON and dev in ("cuda", "xpu"):
                backends.append(("triton", dev))
    return backends


def _run_backend(
    backend: str,
    name: str,
    g: torch.Tensor,
    p: torch.Tensor,
    state1: torch.Tensor,
    state2: torch.Tensor | None,
    unorm_vec: torch.Tensor | None,
    max_unorm: float,
    param_norm: float,
    beta1: float,
    beta2: float,
    beta3: float,
    alpha: float,
    eps: float,
    weight_decay: float,
    step: int,
    lr: float,
    gnorm_scale: float = 1.0,
) -> None:
    if backend == "cpu":
        _optimizer_update_32bit_cpu(
            name,
            g,
            p,
            state1,
            state2,
            unorm_vec,
            max_unorm,
            param_norm,
            beta1,
            beta2,
            beta3,
            alpha,
            eps,
            weight_decay,
            step,
            lr,
            gnorm_scale,
            False,
        )
    elif backend == "native":
        torch.ops.bitsandbytes.optimizer_update_32bit(
            name,
            g,
            p,
            state1,
            state2,
            unorm_vec,
            max_unorm,
            param_norm,
            beta1,
            beta2,
            beta3,
            alpha,
            eps,
            weight_decay,
            step,
            lr,
            gnorm_scale,
            False,
        )
    elif backend == "triton":
        triton_opt_32bit(
            name,
            g,
            p,
            state1,
            state2,
            unorm_vec,
            max_unorm,
            param_norm,
            beta1,
            beta2,
            beta3,
            alpha,
            eps,
            weight_decay,
            step,
            lr,
            gnorm_scale,
            False,
        )
    elif backend == "default":
        _run_default_opt_32bit(
            name,
            g,
            p,
            state1,
            state2,
            unorm_vec,
            max_unorm,
            param_norm,
            beta1,
            beta2,
            beta3,
            alpha,
            eps,
            weight_decay,
            step,
            lr,
            gnorm_scale,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")


@pytest.mark.parametrize("backend,device", _available_backends(), ids=lambda v: str(v))
def test_lars_precondition_includes_weight_decay(backend, device):
    # With p=10, g=0, wd=0.1, max_unorm=0.02, lr=0.1:
    # coupled decay gives update=1.0, trust cap=0.02*10=0.2 -> p=9.98.
    p_ref = torch.nn.Parameter(torch.tensor([10.0], dtype=torch.float32))
    p_ref.grad = torch.tensor([0.0], dtype=torch.float32)
    PytorchLARS([p_ref], lr=0.1, momentum=0.9, weight_decay=0.1, max_unorm=0.02).step()

    p = torch.tensor([10.0], device=device, dtype=torch.float32)
    g = torch.tensor([0.0], device=device, dtype=torch.float32)
    s1 = torch.zeros_like(p)
    uvec = torch.zeros(1, device=device, dtype=torch.float32)

    _run_backend(backend, "lars", g, p, s1, None, uvec, 0.02, 10.0, 0.9, 0.0, 0.0, 0.0, 1e-8, 0.1, 1, 0.1)

    torch.testing.assert_close(p.cpu(), p_ref.detach(), rtol=1e-5, atol=1e-5)
    assert uvec.item() > 0.0


@pytest.mark.parametrize("device", get_available_devices(), ids=id_formatter("device"))
def test_lars32bit_public_api_matches_pytorch_with_weight_decay(device):
    torch.manual_seed(0)
    p0 = torch.randn(5000, dtype=torch.float32)
    grads = [torch.randn(5000, dtype=torch.float32) * 0.1 for _ in range(3)]

    p_ref = torch.nn.Parameter(p0.clone())
    opt_ref = PytorchLARS([p_ref], lr=0.1, momentum=0.9, weight_decay=0.1, max_unorm=0.02)

    p_bnb = torch.nn.Parameter(p0.clone().to(device))
    opt_bnb = bnb.optim.LARS32bit([p_bnb], lr=0.1, momentum=0.9, weight_decay=0.1, max_unorm=0.02)

    for g in grads:
        p_ref.grad = g.clone()
        opt_ref.step()
        p_bnb.grad = g.clone().to(device)
        opt_bnb.step()

    torch.testing.assert_close(p_bnb.detach().cpu(), p_ref.detach(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend,device", _available_backends(), ids=lambda v: str(v))
@pytest.mark.parametrize("weight_decay", [0.0, 0.1], ids=id_formatter("wd"))
def test_adagrad_applies_update_scale(backend, device, weight_decay):
    p = torch.tensor([1.0], device=device, dtype=torch.float32)
    g = torch.tensor([10.0], device=device, dtype=torch.float32)
    s1 = torch.zeros_like(p)
    uvec = torch.zeros(1, device=device, dtype=torch.float32)

    _run_backend(backend, "adagrad", g, p, s1, None, uvec, 0.01, 1.0, 0.0, 0.0, 0.0, 0.0, 1e-8, weight_decay, 1, 0.1)

    # Unclipped step would move p by ~0.1 (to ~0.9); max_unorm=0.01 clips step to ~0.001 (p ~ 0.999).
    torch.testing.assert_close(p.cpu(), torch.tensor([0.999]), rtol=1e-4, atol=1e-4)
    assert uvec.item() > 0.0


@pytest.mark.parametrize("backend,device", _available_backends(), ids=lambda v: str(v))
def test_ademamix_precondition_and_update_scale(backend, device):
    n = 5000
    torch.manual_seed(1)
    p0 = torch.randn(n, dtype=torch.float32)
    grads = [torch.randn(n, dtype=torch.float32) * 5.0 for _ in range(3)]

    p_ref = p0.clone()
    s1_ref = torch.zeros((2, n), dtype=torch.float32)
    s2_ref = torch.zeros(n, dtype=torch.float32)
    u_ref = torch.zeros(1, dtype=torch.float32)
    for step, g in enumerate(grads, 1):
        _optimizer_update_32bit_cpu(
            "ademamix",
            g,
            p_ref,
            s1_ref,
            s2_ref,
            u_ref,
            0.01,
            p_ref.norm().item(),
            0.9,
            0.999,
            0.9999,
            5.0,
            1e-8,
            0.05,
            step,
            0.1,
            1.0,
            False,
        )

    p_unclipped = p0.clone()
    s1_unc = torch.zeros((2, n), dtype=torch.float32)
    s2_unc = torch.zeros(n, dtype=torch.float32)
    for step, g in enumerate(grads, 1):
        _optimizer_update_32bit_cpu(
            "ademamix",
            g,
            p_unclipped,
            s1_unc,
            s2_unc,
            None,
            0.0,
            0.0,
            0.9,
            0.999,
            0.9999,
            5.0,
            1e-8,
            0.05,
            step,
            0.1,
            1.0,
            False,
        )
    assert not torch.allclose(p_ref, p_unclipped)

    p = p0.clone().to(device)
    s1 = torch.zeros((2, n), device=device, dtype=torch.float32)
    s2 = torch.zeros(n, device=device, dtype=torch.float32)
    uvec = torch.zeros(1, device=device, dtype=torch.float32)
    for step, g in enumerate(grads, 1):
        _run_backend(
            backend,
            "ademamix",
            g.to(device),
            p,
            s1,
            s2,
            uvec,
            0.01,
            p.norm().item(),
            0.9,
            0.999,
            0.9999,
            5.0,
            1e-8,
            0.05,
            step,
            0.1,
        )
        assert torch.isfinite(p).all()
        assert torch.isfinite(uvec).all() and uvec.item() > 0.0

    torch.testing.assert_close(p.cpu(), p_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s1.cpu(), s1_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s2.cpu(), s2_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend,device", _available_backends(), ids=lambda v: str(v))
def test_lion_max_unorm_preconditions_before_update_and_nonnegative_unorm(backend, device):
    # Negative gradient previously produced unorm_vec < 0 after step 1 and NaN on step 2.
    p = torch.tensor([1.0], device=device, dtype=torch.float32)
    g = torch.tensor([-10.0], device=device, dtype=torch.float32)
    s1 = torch.zeros_like(p)
    uvec = torch.zeros(1, device=device, dtype=torch.float32)

    _run_backend(backend, "lion", g, p, s1, None, uvec, 0.01, 1.0, 0.9, 0.99, 0.0, 0.0, 1e-8, 0.0, 1, 0.1)
    assert torch.isfinite(p).all()
    assert uvec.item() == pytest.approx(1.0, rel=1e-5, abs=1e-5)
    # Step 1 must already be clipped: p = 1.0 - (0.01 * 1.0) * 0.1 * (-1.0) = 1.001
    torch.testing.assert_close(p.cpu(), torch.tensor([1.001]), rtol=1e-5, atol=1e-5)

    pnorm2 = p.norm().item()
    _run_backend(backend, "lion", g, p, s1, None, uvec, 0.01, pnorm2, 0.9, 0.99, 0.0, 0.0, 1e-8, 0.0, 2, 0.1)
    assert torch.isfinite(p).all()
    assert uvec.item() == pytest.approx(1.0, rel=1e-5, abs=1e-5)
    torch.testing.assert_close(p.cpu(), torch.tensor([1.001 + 0.001 * pnorm2]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend,device", _available_backends(), ids=lambda v: str(v))
@pytest.mark.parametrize("optimizer_name", ["lars", "adagrad", "ademamix", "lion"])
def test_32bit_max_unorm_zero_parity(backend, device, optimizer_name):
    n = 1024
    torch.manual_seed(7)
    p0 = torch.randn(n, dtype=torch.float32)
    g0 = torch.randn(n, dtype=torch.float32)
    is_2state = optimizer_name == "ademamix"
    b1, b2, b3, alpha = (0.9, 0.999, 0.9999, 5.0) if is_2state else (0.9, 0.99, 0.0, 0.0)

    p_ref = p0.clone()
    s1_ref = torch.zeros((2, n) if is_2state else (n,), dtype=torch.float32)
    s2_ref = torch.zeros(n, dtype=torch.float32) if is_2state else None
    _optimizer_update_32bit_cpu(
        optimizer_name, g0, p_ref, s1_ref, s2_ref, None, 0.0, 0.0, b1, b2, b3, alpha, 1e-8, 0.05, 1, 0.1, 1.0, False
    )

    p = p0.clone().to(device)
    s1 = torch.zeros((2, n) if is_2state else (n,), device=device, dtype=torch.float32)
    s2 = torch.zeros(n, device=device, dtype=torch.float32) if is_2state else None
    _run_backend(
        backend, optimizer_name, g0.to(device), p, s1, s2, None, 0.0, 0.0, b1, b2, b3, alpha, 1e-8, 0.05, 1, 0.1
    )

    torch.testing.assert_close(p.cpu(), p_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(s1.cpu(), s1_ref, rtol=1e-4, atol=1e-4)
    if is_2state:
        torch.testing.assert_close(s2.cpu(), s2_ref, rtol=1e-4, atol=1e-4)
