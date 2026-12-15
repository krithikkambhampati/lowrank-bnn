"""Everything about binarization lives here.

Two styles, picked with --bin_style (named after the activation values they produce):

  plus_minus_one : the research-paper way, BinaryNet (Hubara, Courbariaux et al., "Binarized Neural Networks", 2016)
                   - weights and activations are +-1, sign(0) = +1
                   - nonlinearity is Hardtanh (so activations before sign can be negative -> +-1)
                   - latent weights are clipped to [-1, 1] after every optimizer step
  zero_one       : our way, exactly what our FedHM code did
                   - weights +-1, torch.sign (sign(0) = 0)
                   - nonlinearity is ReLU, so the inputs to sign are >= 0 -> activations are {0, 1}
                   - latent weights are never clipped

Same in both:
  - backward: straight-through estimator, gradient zeroed where |x| > 1
  - no scaling factor (BatchNorm after each layer takes care of the scale)

Optional per-channel scale (--weight_scale channel, XNOR-Net, Rastegari et al. 2016): a binary weight becomes
alpha * sign(w), with alpha = mean|w| over each output channel (for U / V: over each rank component). The scale is
computed from the latent weights without gradient (sign gets the STE gradient as usual).
Note: right before a BatchNorm, a per-output-channel scale is cancelled by the BN, so it only really changes
anything for the low-rank factors (one scale per rank component of U and V).

Which layers get binarized is decided in model.py: the 3x3 convs inside the blocks always;
the stem conv, the 1x1 shortcut convs and the fc only if listed in --also_binarize.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignSTE(torch.autograd.Function):
    """sign(x) in the forward pass, straight-through gradient in the backward pass.

    sign has zero gradient almost everywhere, so we pretend it is the identity,
    except where |x| > 1, where the gradient is set to 0 (the clipped STE).
    """

    @staticmethod
    def forward(ctx, x, style):
        ctx.save_for_backward(x)
        if style == "plus_minus_one":
            return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))  # sign(0) = +1
        return torch.sign(x)  # zero_one: sign(0) = 0

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * (x.abs() <= 1).to(grad_out.dtype), None  # None: no gradient for `style`


def binarize(x, style="plus_minus_one"):
    return SignSTE.apply(x, style)


def binarize_weight(w, style="plus_minus_one", weight_scale="none", keep_dim=0):
    """sign(w); with weight_scale='channel' times mean|w| per slice along keep_dim (no gradient through the scale)."""
    b = binarize(w, style)
    if weight_scale == "channel":
        dims = [d for d in range(w.dim()) if d != keep_dim]
        b = b * w.abs().mean(dim=dims, keepdim=True).detach()
    return b


class BinaryConv2d(nn.Conv2d):
    """A normal Conv2d that uses sign(weight), and optionally sign(input), in the forward pass.

    The real-valued weights are kept (the "latent" weights) and are what the optimizer updates.
    """

    def __init__(self, *args, binarize_input=False, style="plus_minus_one", weight_scale="none", **kwargs):
        super().__init__(*args, **kwargs)
        self.binarize_input = binarize_input
        self.style = style
        self.weight_scale = weight_scale

    def forward(self, x):
        if self.binarize_input:
            x = binarize(x, self.style)
        w = binarize_weight(self.weight, self.style, self.weight_scale, keep_dim=0)  # one scale per output channel
        return F.conv2d(x, w, self.bias, self.stride, self.padding)

    def binary_weights(self):
        """Latent weights that go through sign(); used by clip_latent_weights."""
        return [self.weight]


class BinaryLinear(nn.Linear):
    """Same idea as BinaryConv2d, for the final fc layer. The bias stays full precision."""

    def __init__(self, *args, binarize_input=False, style="plus_minus_one", **kwargs):
        super().__init__(*args, **kwargs)
        self.binarize_input = binarize_input
        self.style = style

    def forward(self, x):
        if self.binarize_input:
            x = binarize(x, self.style)
        return F.linear(x, binarize(self.weight, self.style), self.bias)

    def binary_weights(self):
        return [self.weight]


def activation(binary, style="plus_minus_one"):
    """Nonlinearity of the network: Hardtanh only for plus_minus_one with binary activations, else ReLU."""
    return nn.Hardtanh() if (binary == "wa" and style == "plus_minus_one") else nn.ReLU()


@torch.no_grad()
def clip_latent_weights(model):
    """Paper, Algorithm 1: keep latent weights in [-1, 1]. Call right after optimizer.step() (plus_minus_one only).

    Any layer that has a binary_weights() method (BinaryConv2d, BinaryLinear, LowRankConv) gets clipped.
    """
    for m in model.modules():
        if hasattr(m, "binary_weights"):
            for w in m.binary_weights():
                w.clamp_(-1, 1)
