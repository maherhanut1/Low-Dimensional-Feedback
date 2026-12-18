"""
Low-dimensional feedback (LDFA) 2-D convolution — biologically plausible update rule.

The conv counterpart of ``modules/bio_layers/LDFA_Linear.py``.

Forward pass:  y = conv(x, W) + b            (unchanged, the forward pass is NOT bottlenecked)

Backward pass: the error sent to the previous layer goes through a rank-r feedback
pathway instead of W^T:

    delta_x = Q^T * (P^T delta_y)

    P : (out_channels, r, 1, 1)        1x1 conv that compresses the error to r channels
    Q : (r, in_channels, k, k)         maps the r-channel signal back to the input, with
                                       the same spatial kernel/stride/padding as W

Viewing W as a matrix (out_channels x in_channels*k*k), the feedback matrix is P @ Q.

P and Q are learned with local rules (the same as the bio LDFA_Linear layer):

    dP = dW Q^T      = sum over batch and positions of  delta_y (x) (Q * x)
    dQ = P^T dW      = conv weight-gradient of x and the r-channel feedback P^T delta_y

The layer's own weights W and bias get their ordinary gradients from delta_y.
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
    "pq_init": "svd",         # 'svd': P @ Q = best rank-r approximation of W; 'random': kaiming-uniform P, Q
    "svd_niter": 10,          # kept for API parity with LDFA_Linear (an exact SVD is used for conv kernels)
    "gradient_clip": False,   # clamp the gradients of this layer's parameters to [-clip_value, clip_value]
    "clip_value": 10.0,
    "input_grad_clip": None,  # if set, clamp the error sent to the previous layer to [-v, v]
}


class Conv2dGrad(autograd.Function):
    """Conv2d whose input gradient is computed with the low-rank feedback P, Q instead of W."""

    @staticmethod
    def forward(ctx, input, weight, P, Q, bias, stride, padding, dilation, input_grad_clip):
        ctx.stride, ctx.padding, ctx.dilation = stride, padding, dilation
        ctx.input_grad_clip = input_grad_clip
        ctx.save_for_backward(input, weight, P, Q, bias)
        return F.conv2d(input, weight, bias, stride, padding, dilation)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, P, Q, bias = ctx.saved_tensors
        # Cast to match grad_output dtype (needed for AMP compatibility)
        dtype = grad_output.dtype
        input, weight, P, Q = input.to(dtype), weight.to(dtype), P.to(dtype), Q.to(dtype)
        conv_args = dict(stride=ctx.stride, padding=ctx.padding, dilation=ctx.dilation)
        needs_input, needs_weight, needs_P, needs_Q, needs_bias = ctx.needs_input_grad[:5]

        grad_input = grad_weight = grad_P = grad_Q = grad_bias = None
        P_mat = P.flatten(1)  # (out, r)

        # Error sent to the previous layer: delta_x = Q^T * (P^T delta_y)
        if needs_input:
            feedback = torch.einsum('bohw,or->brhw', grad_output, P_mat)  # (B, r, H_out, W_out)
            grad_input = torch.nn.grad.conv2d_input(input.shape, Q, feedback, **conv_args)
            if ctx.input_grad_clip is not None:
                grad_input = grad_input.clamp(-ctx.input_grad_clip, ctx.input_grad_clip)

        # dW is needed for W itself and for the local P, Q updates
        if needs_weight or needs_P or needs_Q:
            dW = torch.nn.grad.conv2d_weight(input, weight.shape, grad_output, **conv_args)
            if needs_weight:
                grad_weight = dW
            dW_mat = dW.flatten(1)  # (out, in*k*k)
            if needs_P:
                grad_P = (dW_mat @ Q.flatten(1).t()).view_as(P)   # dP = dW Q^T
            if needs_Q:
                grad_Q = (P_mat.t() @ dW_mat).view_as(Q)          # dQ = P^T dW

        if bias is not None and needs_bias:
            grad_bias = grad_output.sum((0, 2, 3))

        return grad_input, grad_weight, grad_P, grad_Q, grad_bias, None, None, None, None


class Conv2d(nn.Conv2d):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_2_t,
            rank: int,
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
            raise ValueError("LDFA Conv2d supports groups=1 only")
        if padding_mode != 'zeros':
            raise ValueError("LDFA Conv2d supports padding_mode='zeros' only")
        if isinstance(padding, str):
            raise ValueError("LDFA Conv2d needs an explicit (int/tuple) padding")
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, padding_mode)

        self.layer_config = layer_config or {}
        self.options = {**DEFAULT_OPTIONS, **self.layer_config.get("options", {})}
        self.init = self.options["init"]
        self.svd_niter = self.options["svd_niter"]

        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.rank = min(rank, out_channels, fan_in)
        self.P = nn.Parameter(torch.empty(out_channels, self.rank, 1, 1), requires_grad=update_P)
        self.Q = nn.Parameter(torch.empty(self.rank, in_channels, *self.kernel_size), requires_grad=update_Q)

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
        # Otherwise keep the PyTorch default (kaiming) init done by nn.Conv2d.reset_parameters()

        if self.options["pq_init"] == "svd":
            self.init_svd_approx()
        elif self.options["pq_init"] == "random":
            self.init_random_pq()
        else:
            raise ValueError(f"Unknown pq_init: {self.options['pq_init']}")

    @torch.no_grad()
    def init_svd_approx(self, niter: int = None) -> None:
        """Set P, Q so that P @ Q is the best rank-r approximation of W (reshaped to a matrix).

        Conv kernels are small (out x in*k*k), so an exact SVD is used; ``niter`` is accepted
        for API parity with LDFA_Linear.init_svd_approx.
        """
        W = self.weight.detach().flatten(1).double()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = self.rank
        sqrt_S = S[:r].sqrt()
        self.P.copy_((U[:, :r] * sqrt_S).view_as(self.P))
        self.Q.copy_((sqrt_S[:, None] * Vh[:r]).view_as(self.Q))

    @torch.no_grad()
    def init_random_pq(self) -> None:
        nn.init.kaiming_uniform_(self.P, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.Q, a=math.sqrt(5), mode='fan_in', nonlinearity='linear')

    def forward(self, x: Tensor) -> Tensor:
        return Conv2dGrad.apply(x, self.weight, self.P, self.Q, self.bias,
                                self.stride, self.padding, self.dilation,
                                self.options["input_grad_clip"])

    def extra_repr(self) -> str:
        return super().extra_repr() + f', rank={self.rank}'
