"""
Low-rank direct feedback (DFA) 2-D convolution — biologically plausible update rule.

The layer's forward pass is an ordinary convolution. In the backward pass the error it
sends to the previous layer does NOT come from the layer above: it comes *directly* from
a deeper point of the network (an ``ErrorTap``), through a rank-r feedback pathway:

    delta_x = Q^T * (P^T e)

    e : error recorded by the ErrorTap, (B, C_e, H, W); H, W must match this layer's output
    P : (C_e, r, 1, 1)                 1x1 conv that compresses e to r channels
    Q : (r, in_channels, k, k)         maps the r-channel signal back to the input, with
                                       the same spatial kernel/stride/padding as W

The layer's own W and bias are trained with their ordinary gradient (from the layer above).
P and Q are learned with the same local rules as the LDFA bio layers, treating P @ Q as a
direct (virtual) connection from this layer's input to the error source:

    dP = sum over batch and positions of  e (x) (Q * x)
    dQ = conv weight-gradient of x and the r-channel feedback P^T e

Usage:
    tap = ErrorTap()
    layer = Conv2d(4, 32, 9, rank=4, padding=4, error_source=tap, error_channels=32)
    ...
    forward:  h = layer(x); ...; z = tap(z_deep); ...
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, autograd
from typing import Union
from torch.nn.common_types import _size_2_t


DEFAULT_OPTIONS = {
    "init": "kaiming",        # init of the forward weight W ('kaiming' = PyTorch default, or 'xavier')
    "gradient_clip": False,   # clamp the gradients of this layer's parameters to [-clip_value, clip_value]
    "clip_value": 10.0,
    "input_grad_clip": None,  # if set, clamp the error sent to the previous layer to [-v, v]
}


class _ErrorTapFn(autograd.Function):
    @staticmethod
    def forward(ctx, x, tap):
        ctx.tap = tap
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        ctx.tap.error = grad_output
        return grad_output, None


class ErrorTap(nn.Module):
    """Identity in the forward pass; records the error (gradient) arriving here in the backward
    pass, so that direct-feedback layers upstream can use it."""

    def __init__(self) -> None:
        super().__init__()
        self.error = None

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _ErrorTapFn.apply(x, self)
        return x


class Conv2dGrad(autograd.Function):
    """Conv2d whose input gradient is the low-rank projection of an error recorded downstream."""

    @staticmethod
    def forward(ctx, input, weight, P, Q, bias, error_source, stride, padding, dilation, input_grad_clip):
        ctx.stride, ctx.padding, ctx.dilation = stride, padding, dilation
        ctx.input_grad_clip = input_grad_clip
        ctx.error_source = error_source
        ctx.save_for_backward(input, weight, P, Q, bias)
        return F.conv2d(input, weight, bias, stride, padding, dilation)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, P, Q, bias = ctx.saved_tensors
        dtype = grad_output.dtype
        input, weight, P, Q = input.to(dtype), weight.to(dtype), P.to(dtype), Q.to(dtype)
        conv_args = dict(stride=ctx.stride, padding=ctx.padding, dilation=ctx.dilation)
        needs_input, needs_weight, needs_P, needs_Q, needs_bias = ctx.needs_input_grad[:5]

        grad_input = grad_weight = grad_P = grad_Q = grad_bias = None

        # Own parameters: ordinary gradient from the layer above
        if needs_weight:
            grad_weight = torch.nn.grad.conv2d_weight(input, weight.shape, grad_output, **conv_args)
        if bias is not None and needs_bias:
            grad_bias = grad_output.sum((0, 2, 3))

        if needs_input or needs_P or needs_Q:
            e = ctx.error_source.error
            if e is None:
                raise RuntimeError("DFA Conv2d: the ErrorTap recorded no error in this backward pass. "
                                   "Make sure the tap is applied in forward() downstream of this layer.")
            e = e.to(dtype)
            if e.shape[0] != grad_output.shape[0] or e.shape[-2:] != grad_output.shape[-2:]:
                raise RuntimeError(f"DFA Conv2d: error shape {tuple(e.shape)} must match the layer output "
                                   f"in batch and spatial size {tuple(grad_output.shape)}")
            P_mat = P.flatten(1)  # (C_e, r)
            feedback = torch.einsum('bchw,cr->brhw', e, P_mat)  # (B, r, H, W)

            if needs_input:
                grad_input = torch.nn.grad.conv2d_input(input.shape, Q, feedback, **conv_args)
                if ctx.input_grad_clip is not None:
                    grad_input = grad_input.clamp(-ctx.input_grad_clip, ctx.input_grad_clip)
            if needs_P:
                Qx = F.conv2d(input, Q, None, **conv_args)  # (B, r, H, W)
                grad_P = torch.einsum('bchw,brhw->cr', e, Qx).view_as(P)
            if needs_Q:
                grad_Q = torch.nn.grad.conv2d_weight(input, Q.shape, feedback, **conv_args)

        return grad_input, grad_weight, grad_P, grad_Q, grad_bias, None, None, None, None, None


class Conv2d(nn.Conv2d):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_2_t,
            rank: int,
            error_source: ErrorTap,
            error_channels: int,
            stride: _size_2_t = 1,
            padding: Union[str, _size_2_t] = 0,
            dilation: _size_2_t = 1,
            groups: int = 1,
            bias: bool = True,
            padding_mode: str = 'zeros',
            layer_config: dict = None,
            update_P: bool = True,
            update_Q: bool = True,
    ) -> None:
        if groups != 1:
            raise ValueError("DFA Conv2d supports groups=1 only")
        if padding_mode != 'zeros':
            raise ValueError("DFA Conv2d supports padding_mode='zeros' only")
        if isinstance(padding, str):
            raise ValueError("DFA Conv2d needs an explicit (int/tuple) padding")
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, padding_mode)

        self.layer_config = layer_config or {}
        self.options = {**DEFAULT_OPTIONS, **self.layer_config.get("options", {})}
        self.init = self.options["init"]

        # Stored outside of _modules: the tap is owned (and registered) by the model
        self.__dict__['error_source'] = error_source
        self.error_channels = error_channels
        self.rank = rank
        self.P = nn.Parameter(torch.empty(error_channels, rank, 1, 1), requires_grad=update_P)
        self.Q = nn.Parameter(torch.empty(rank, in_channels, *self.kernel_size), requires_grad=update_Q)

        self.init_parameters()

        if self.options["gradient_clip"]:
            clip_value = self.options["clip_value"]
            for param in self.parameters():
                if param.requires_grad:
                    param.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))

    def init_parameters(self) -> None:
        if self.init == "xavier":
            nn.init.xavier_uniform_(self.weight)
            if self.bias is not None:
                nn.init.constant_(self.bias, 0)
        # There is no forward weight to approximate, so P and Q always start random
        self.init_random_pq()

    @torch.no_grad()
    def init_random_pq(self) -> None:
        nn.init.kaiming_uniform_(self.P, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.Q, a=math.sqrt(5), mode='fan_in', nonlinearity='linear')

    def forward(self, x: Tensor) -> Tensor:
        # Drop the previous step's error so a stale one can never be used
        self.error_source.error = None
        return Conv2dGrad.apply(x, self.weight, self.P, self.Q, self.bias, self.error_source,
                                self.stride, self.padding, self.dilation,
                                self.options["input_grad_clip"])

    def extra_repr(self) -> str:
        return super().extra_repr() + f', rank={self.rank}, error_channels={self.error_channels}'
