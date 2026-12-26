from collections.abc import Iterable
import math
from typing import Literal, Optional

import torch

import bitsandbytes.functional as F
from bitsandbytes.optim.optimizer import Optimizer1State

_NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)


def _orthogonalize(x: torch.Tensor, coefficients: tuple[float, float, float], steps: int, eps: float) -> torch.Tensor:
    if x.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    # Work with the smaller Gram matrix for rectangular weights.
    transpose = x.size(0) > x.size(1)
    if transpose:
        x = x.T
    # The FP32 input can alias the persistent momentum when Nesterov is off.
    x = x / x.norm().clamp_min(eps)
    a, b, c = coefficients
    for _ in range(steps):
        gram = x @ x.T
        gram = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram, x, beta=a)
    return x.T if transpose else x


def _lr_scale(shape: torch.Size, adjust_lr_fn: Optional[str]) -> float:
    rows, cols = shape
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    if adjust_lr_fn == "spectral_unclamped":
        return math.sqrt(rows / cols)
    return math.sqrt(max(1.0, rows / cols))


def _update_momentum(grad: torch.Tensor, state: dict, momentum: float, nesterov: bool) -> torch.Tensor:
    buf = state["state1"]
    grad = grad.float()
    if buf.dtype == torch.float32 and not getattr(buf, "is_paged", False):
        buf.lerp_(grad, 1 - momentum)
        return grad.lerp(buf, momentum) if nesterov else buf

    # The momentum kernel computes v = momentum * v + gnorm_scale * grad,
    # then p -= lr * v. With a zero scratch tensor and lr=-1 it returns v
    # before requantization, leaving the actual weight untouched. The native
    # kernel can also access paged state directly through its managed pointer.
    grad = grad.contiguous()
    update = torch.zeros_like(grad)
    kwargs = dict(
        optimizer_name="momentum",
        g=grad,
        p=update,
        state1=buf,
        beta1=momentum,
        eps=0.0,
        step=state["step"],
        lr=-1.0,
        gnorm_scale=1 - momentum,
    )
    # CUDA optimizer kernels launch on the default stream. Order both their
    # inputs and the subsequent matrix products when running on another stream.
    if grad.is_cuda:
        current = torch.cuda.current_stream(grad.device)
        default = torch.cuda.default_stream(grad.device)
        if current != default:
            default.wait_stream(current)
    if buf.dtype == torch.uint8:
        F.optimizer_update_8bit_blockwise(
            **kwargs,
            state2=None,
            beta2=0.0,
            beta3=0.0,
            alpha=0.0,
            qmap1=state["qmap1"],
            qmap2=None,
            absmax1=state["absmax1"],
            absmax2=None,
        )
    else:
        F.optimizer_update_32bit(**kwargs)
    if grad.is_cuda and current != default:
        current.wait_stream(default)
    if nesterov:
        torch.lerp(grad, update, momentum, out=update)
    return update


class Muon(Optimizer1State):
    """Muon for 2D hidden weights, with a single FP32 or blockwise 8-bit momentum buffer."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = None,
        *,
        optim_bits: Literal[8, 32] = 32,
        args=None,
        min_8bit_size: int = 4096,
        block_wise: bool = True,
        is_paged: bool = False,
    ):
        """Apply [Muon](https://kellerjordan.github.io/posts/muon/) to 2D weight matrices.

        Arguments:
            params (`Iterable`):
                Two-dimensional weights or parameter groups. Use a separate optimizer for biases and embeddings.
            lr (`float`, defaults to 0.001):
                Base learning rate, before matrix shape adjustment.
            weight_decay (`float`, defaults to 0.1):
                Decoupled weight decay applied with the base learning rate.
            momentum (`float`, defaults to 0.95):
                Decay factor in `[0, 1)` for the exponential moving average of gradients.
            nesterov (`bool`, defaults to `True`):
                Interpolate the gradient with the new momentum before orthogonalization.
            ns_coefficients (`tuple`, defaults to `(3.4445, -4.775, 2.0315)`):
                Linear, cubic and quintic coefficients of the Newton-Schulz polynomial.
            eps (`float`, defaults to 1e-7):
                Positive lower bound for the Frobenius norm used to normalize the update.
            ns_steps (`int`, defaults to 5):
                Number of Newton-Schulz iterations, between 1 and 99.
            adjust_lr_fn (`str`, *optional*):
                Learning rate scaling rule. Defaults to `"original"`. Also accepts `"match_rms_adamw"`
                and `"spectral_unclamped"`.
            optim_bits (`int`, defaults to 32):
                Use 8 or 32 bits per momentum element.
            args (`object`, *optional*):
                Additional bitsandbytes optimizer configuration.
            min_8bit_size (`int`, defaults to 4096):
                Keep momentum in FP32 for matrices with fewer elements.
            block_wise (`bool`, defaults to `True`):
                Only blockwise quantization is supported.
            is_paged (`bool`, defaults to `False`):
                Use paged storage for large momentum buffers on supported devices.
        """
        if isinstance(lr, torch.Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must have one element")
        if optim_bits not in (8, 32):
            raise ValueError("Muon supports only optim_bits=8 or 32")
        if not block_wise:
            raise ValueError("Muon only supports block_wise=True")
        if min_8bit_size < 0:
            raise ValueError("min_8bit_size must be non-negative")
        super().__init__(
            "muon",
            params,
            lr=lr,
            betas=(momentum, 0.0),
            eps=eps,
            weight_decay=weight_decay,
            optim_bits=optim_bits,
            args=args,
            min_8bit_size=min_8bit_size,
            is_paged=is_paged,
        )
        for group in (self.defaults, *self.param_groups):
            group.setdefault("momentum", group.pop("betas")[0])
            group.setdefault("nesterov", nesterov)
            group.setdefault("ns_coefficients", ns_coefficients)
            group.setdefault("ns_steps", ns_steps)
            group.setdefault("adjust_lr_fn", adjust_lr_fn)
            self._validate_group(group)

    @staticmethod
    def _validate_group(group):
        if not 0 < group["eps"]:
            raise ValueError("eps must be positive")
        if not 0 <= group["momentum"] < 1:
            raise ValueError("momentum must be in [0, 1)")
        if not isinstance(group["ns_coefficients"], (tuple, list)) or len(group["ns_coefficients"]) != 3:
            raise ValueError("ns_coefficients must contain exactly three values")
        if not isinstance(group["ns_steps"], int) or not 1 <= group["ns_steps"] < 100:
            raise ValueError("ns_steps must be an integer between 1 and 99")
        if group["adjust_lr_fn"] not in (None, "original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Unsupported adjust_lr_fn: {group['adjust_lr_fn']}")

    def add_param_group(self, param_group):
        # Let PyTorch unpack generators and named parameters before checking shapes.
        super().add_param_group(param_group)
        try:
            for p in param_group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon only supports 2D parameters, got shape {tuple(p.shape)}")
            if "momentum" in self.defaults:
                self._validate_group(param_group)
        except ValueError:
            self.param_groups.pop()
            raise

    def get_config(self, gindex, pindex, group):
        # Keep the PyTorch momentum key in checkpoints and scheduler-facing groups.
        return super().get_config(gindex, pindex, dict(group, betas=(group["momentum"], 0.0)))

    def get_state_buffer(self, p, dtype=torch.float32):
        # The native blockwise kernel indexes its state as a contiguous array.
        return super().get_state_buffer(p, dtype).contiguous()

    def load_state_dict(self, state_dict, move_to_device=True):
        super().load_state_dict(state_dict, move_to_device=False)
        # Serialization preserves the is_paged attribute, but not managed storage.
        # Drop the stale marker even when resuming into a non-paged optimizer.
        for state in self.state.values():
            if "state1" in state:
                state["state1"] = state["state1"].detach()
        self.initialized = False
        if move_to_device:
            self.to_gpu()

    def to_gpu(self):
        # Restore managed buffers directly from the checkpoint, without staging
        # the entire optimizer state in device memory first.
        for p, state in self.state.items():
            for key, value in state.items():
                if not torch.is_tensor(value) or getattr(value, "is_paged", False):
                    continue
                if key == "state1" and self.is_paged and p.device.type != "cpu":
                    state[key] = self.get_state_buffer(p, value.dtype).copy_(value)
                else:
                    state[key] = value.to(p.device)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        if p.is_complex():
            raise RuntimeError("Muon does not support complex parameters")
        if p.grad.layout != torch.strided:
            raise RuntimeError("Muon does not support sparse gradients")
        if not p.numel():
            return

        config = self.get_config(gindex, pindex, group)
        state = self.state[p]
        state["step"] += 1
        momentum = config.get("momentum", config["betas"][0])
        with torch.autocast(p.device.type, enabled=False):
            update = _orthogonalize(
                _update_momentum(p.grad, state, momentum, group["nesterov"]),
                group["ns_coefficients"],
                group["ns_steps"],
                config["eps"],
            )

        lr = config["lr"]
        if isinstance(lr, torch.Tensor):
            lr = lr.item()
        p.mul_(1 - lr * config["weight_decay"])
        p.add_(update, alpha=-lr * _lr_scale(p.shape, group["adjust_lr_fn"]))


class Muon8bit(Muon):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = None,
        *,
        args=None,
        min_8bit_size: int = 4096,
        block_wise: bool = True,
        is_paged: bool = False,
    ):
        """8-bit Muon with blockwise quantized momentum. See [`~bitsandbytes.optim.Muon`] for the shared arguments."""
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            optim_bits=8,
            args=args,
            min_8bit_size=min_8bit_size,
            block_wise=block_wise,
            is_paged=is_paged,
        )


class Muon32bit(Muon):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = None,
        *,
        args=None,
        min_8bit_size: int = 4096,
        block_wise: bool = True,
        is_paged: bool = False,
    ):
        """Muon with FP32 momentum. See [`~bitsandbytes.optim.Muon`] for the shared arguments."""
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            optim_bits=32,
            args=args,
            min_8bit_size=min_8bit_size,
            block_wise=block_wise,
            is_paged=is_paged,
        )


class PagedMuon(Muon):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = None,
        *,
        optim_bits: Literal[8, 32] = 32,
        args=None,
        min_8bit_size: int = 4096,
        block_wise: bool = True,
    ):
        """Muon with paged momentum storage. See [`~bitsandbytes.optim.Muon`] for the shared arguments."""
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            optim_bits=optim_bits,
            args=args,
            min_8bit_size=min_8bit_size,
            block_wise=block_wise,
            is_paged=True,
        )


class PagedMuon8bit(Muon8bit):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = None,
        *,
        args=None,
        min_8bit_size: int = 4096,
        block_wise: bool = True,
    ):
        """8-bit Muon with paged momentum storage. See [`~bitsandbytes.optim.Muon`] for the shared arguments."""
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            args=args,
            min_8bit_size=min_8bit_size,
            block_wise=block_wise,
            is_paged=True,
        )
