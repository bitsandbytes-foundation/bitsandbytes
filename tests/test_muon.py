from copy import deepcopy

import pytest
import torch
from torch import nn

import bitsandbytes as bnb
import bitsandbytes.functional as F
from tests.helpers import TRUE_FALSE, describe_dtype, get_available_devices, id_formatter, torch_save_to_buffer


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires torch.optim.Muon")
@pytest.mark.parametrize("nesterov", TRUE_FALSE, ids=id_formatter("nesterov"))
@pytest.mark.parametrize("adjust_lr_fn", [None, "original", "match_rms_adamw", "spectral_unclamped"])
def test_muon32bit_matches_torch(requires_cuda, nesterov, adjust_lr_fn):
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("torch.optim.Muon always orthogonalizes in BF16")
    options = dict(lr=0.02, weight_decay=0.15, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn)
    params = [torch.randn(shape, device="cuda") for shape in [(64, 96), (96, 64)]]
    refs = [p.clone() for p in params]

    def groups(weights):
        return [
            {"params": weights[:1]},
            {"params": weights[1:], "momentum": 0.8, "ns_steps": 3, "ns_coefficients": (2.0, -1.5, 0.5)},
        ]

    if adjust_lr_fn == "spectral_unclamped" and torch.__version__ < (2, 14):
        pytest.skip("Older PyTorch versions lack spectral_unclamped")
    ref = torch.optim.Muon(groups(refs), **options)
    opt = bnb.optim.Muon32bit(groups(params), **options)
    for _ in range(8):
        for p, r in zip(params, refs):
            p.grad = torch.randn_like(p)
            r.grad = p.grad.clone()
        opt.step()
        ref.step()
        for p, r in zip(params, refs):
            torch.testing.assert_close(p, r, rtol=0, atol=0)
            torch.testing.assert_close(opt.state[p]["state1"], ref.state[r]["momentum_buffer"], rtol=0, atol=0)
            torch.testing.assert_close(p.grad, r.grad, rtol=0, atol=0)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=describe_dtype)
@pytest.mark.parametrize("nesterov", TRUE_FALSE, ids=id_formatter("nesterov"))
def test_muon8bit_tracks_fp32_momentum(device, dtype, nesterov):
    # Exercise a partial block and a non-contiguous weight and gradient.
    p = torch.zeros(65, 97, device=device, dtype=dtype).T
    ref = p.clone()
    opt = bnb.optim.Muon8bit([p], lr=0.02, nesterov=nesterov)
    full = bnb.optim.Muon32bit([ref], lr=0.02, nesterov=nesterov)
    for _ in range(12):
        p.grad = torch.randn_like(p) * 0.01
        ref.grad = p.grad.clone()
        opt.step()
        full.step()
        torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)

    state = opt.state[p]
    assert state["state1"].dtype == torch.uint8
    assert state["absmax1"].numel() == (p.numel() + 255) // 256
    decoded = F.dequantize_blockwise(state["state1"], code=state["qmap1"], absmax=state["absmax1"], blocksize=256)
    expected = full.state[ref]["state1"]
    assert expected.dtype == torch.float32
    assert (decoded - expected).norm() < 0.05 * expected.norm()
    assert (p.float() - ref.float()).norm() < 0.06 * ref.float().norm()


@pytest.mark.parametrize("device", get_available_devices())
def test_muon8bit_mlp_convergence(device):
    def mlp():
        return nn.Sequential(nn.Linear(64, 128, bias=False), nn.ReLU(), nn.Linear(128, 64, bias=False)).to(device)

    inputs = torch.randn(128, 64, device=device)
    targets = mlp()(inputs).detach()
    initial = mlp()

    def train(optimizer):
        model = deepcopy(initial)
        opt = optimizer(model.parameters(), lr=0.02, weight_decay=0.01)
        losses = []
        for _ in range(40):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(inputs), targets)
            losses.append(loss.detach())
            loss.backward()
            opt.step()
        return torch.stack(losses)

    full, quantized = train(bnb.optim.Muon32bit), train(bnb.optim.Muon8bit)
    assert full[-1] < 0.2 * full[0]
    assert quantized[-1] < 0.2 * quantized[0]
    assert (quantized - full).abs().max() < 0.02 * full[0]


@pytest.mark.parametrize("device", get_available_devices())
def test_muon_state_size_and_threshold(device):
    large = torch.randn(512, 512, device=device)
    small = torch.randn(63, 64, device=device)
    ref = large.clone()
    opt = bnb.optim.Muon([large, small], optim_bits=8, block_wise=True)
    full = bnb.optim.Muon32bit([ref])
    large.grad = torch.randn_like(large)
    ref.grad = large.grad.clone()
    small.grad = torch.randn_like(small)
    opt.step()
    full.step()
    # The first update uses momentum before it is quantized for the next step.
    torch.testing.assert_close(large, ref, rtol=0, atol=0)
    assert opt.state[small]["state1"].dtype == torch.float32
    assert opt.state[large]["state1"].nbytes * 4 == full.state[ref]["state1"].nbytes
    # Include all state tensors, even the shared dynamic codebook.
    total = sum(t.nbytes for t in opt.state[large].values() if torch.is_tensor(t))
    assert total < 0.26 * full.state[ref]["state1"].nbytes


@pytest.mark.parametrize(
    "optimizer", [bnb.optim.Muon32bit, bnb.optim.Muon8bit, bnb.optim.PagedMuon, bnb.optim.PagedMuon8bit]
)
@pytest.mark.parametrize("move_to_device", TRUE_FALSE, ids=id_formatter("move_to_device"))
def test_muon_checkpoint_resume(requires_cuda, optimizer, move_to_device):
    # Larger than the 100,000-element threshold for actual managed storage.
    p = torch.randn(257, 400, device="cuda", dtype=torch.float16)
    opt = optimizer([p], lr=0.02, momentum=0.8, nesterov=False)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
    saved = torch_save_to_buffer(opt.state_dict())
    restored = p.clone()
    resumed = optimizer([restored])
    resumed.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True), move_to_device=move_to_device)
    if not move_to_device:
        for value in resumed.state[restored].values():
            if torch.is_tensor(value):
                assert value.device.type == "cpu" and not getattr(value, "is_paged", False)
    p.grad = torch.randn_like(p)
    restored.grad = p.grad.clone()
    opt.step()
    resumed.step()
    paged = optimizer in (bnb.optim.PagedMuon, bnb.optim.PagedMuon8bit)
    for o, weight in [(opt, p), (resumed, restored)]:
        assert getattr(o.state[weight]["state1"], "is_paged", False) == paged
    torch.testing.assert_close(restored, p, rtol=0, atol=0)
    torch.testing.assert_close(resumed.state[restored], opt.state[p], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(), (16,), (2, 3, 4)])
def test_muon_only_accepts_matrices(shape):
    with pytest.raises(ValueError, match="only supports 2D"):
        bnb.optim.Muon8bit([torch.zeros(shape)])
    opt = bnb.optim.Muon([torch.zeros(2, 3)])
    with pytest.raises(ValueError, match="only supports 2D"):
        opt.add_param_group({"params": [torch.zeros(shape)]})
    assert len(opt.param_groups) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"optim_bits": 4},
        {"block_wise": False},
        {"ns_steps": 100},
        {"ns_coefficients": (1.0, 2.0)},
        {"adjust_lr_fn": "unknown"},
        {"min_8bit_size": -1},
    ],
)
def test_muon_invalid_options(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        bnb.optim.Muon([torch.zeros(2, 3)], **kwargs)


@pytest.mark.parametrize("device", get_available_devices())
def test_muon_zero_and_missing_gradients(device):
    p = torch.ones(128, 64, device=device)
    unused = p.clone()
    opt = bnb.optim.Muon8bit([p, unused], lr=0.1, weight_decay=0.5)
    p.grad = torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(p, torch.full_like(p, 0.95))
    assert unused not in opt.state
    torch.testing.assert_close(unused, torch.ones_like(unused))


def test_muon_non_default_stream(requires_cuda):
    p = torch.zeros(512, 256, device="cuda")
    ref = p.clone()
    opt = bnb.optim.Muon8bit([p])
    baseline = bnb.optim.Muon8bit([ref])
    stream = torch.cuda.Stream()

    for _ in range(3):
        ref.grad = torch.randn_like(ref)
        baseline.step()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.float16):
            p.grad = ref.grad.clone()
            opt.step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(p, ref, rtol=0, atol=0)
        torch.testing.assert_close(opt.state[p], baseline.state[ref], rtol=0, atol=0)


@pytest.mark.parametrize("device", get_available_devices())
def test_muon_closure_and_overrides(device, monkeypatch):
    manager = bnb.optim.GlobalOptimManager.get_instance()
    monkeypatch.setattr(manager, "pid2config", {})
    monkeypatch.setattr(manager, "index2config", {})
    monkeypatch.setattr(manager, "uses_config_override", False)
    p = nn.Parameter(torch.randn(32, 32, device=device))
    q = nn.Parameter(p.detach().clone())
    opt = bnb.optim.Muon([p], optim_bits=8, min_8bit_size=1024)
    opt.add_param_group({"params": [q], "lr": 0.0})
    manager.override_config(q, "optim_bits", 32)
    initial = p.detach().clone()

    def closure():
        loss = p.square().mean() + q.square().mean()
        loss.backward()
        return loss

    loss = opt.step(closure)
    torch.testing.assert_close(loss, 2 * initial.square().mean())
    assert opt.state[p]["state1"].dtype == torch.uint8
    assert opt.state[q]["state1"].dtype == torch.float32
    assert not torch.equal(p, initial)
    torch.testing.assert_close(q, initial, rtol=0, atol=0)


def test_muon_rejects_sparse_and_complex():
    p = torch.randn(3, 4)
    p.grad = p.to_sparse()
    with pytest.raises(RuntimeError, match="sparse"):
        bnb.optim.Muon8bit([p]).step()
    q = torch.randn(3, 4, dtype=torch.complex64)
    q.grad = torch.randn_like(q)
    with pytest.raises(RuntimeError, match="complex"):
        bnb.optim.Muon([q]).step()
