"""LittleBit (Lee et al. 2026, arXiv 2506.13771, lit_review/little_bit.pdf) for the fc (--fc littlebit) and for
the 3x3 convs inside the blocks (--conv_bpw).

The weight W (out x in) is replaced by two paths, each a binary low-rank product with learned scales (eq. 4):

    W ~ primary + residual,    each path = diag(h) sign(U) diag(l) sign(V)^T diag(g)
    U: out x r,  V: in x r,  h: out (row scale),  g: in (column scale),  l: r (scale per rank component)

Start (Dual-SVID, sec. 3.2), from the trained W:
    1. truncated SVD:       W ~ U' V'^T   (sqrt(S) on each side; the paper does not say how it splits S)
    2. signs:               sign(U'), sign(V'), with U = U' and V = V' as the latent weights
    3. scales from |U'|, |V'|:  best rank-1 approximations |U'| ~ h lu^T and |V'| ~ g lv^T, then l = lu * lv
The residual path (sec. 3.3) gets the same three steps, applied to W - primary.

Then U, V, h, g, l are all trained. sign() uses the paper's SmoothSign gradient: the derivative of tanh(100 x).
The bias stays full precision.

Convs: the (out, in, 3, 3) weight is reshaped into a matrix as in lowrank.py (--factor_shape) and that matrix is
treated exactly like W above. The rank of each conv is chosen from a target number of bits per weight (eq. 17).
Training builds the full 3x3 weight and runs one conv. That gives the same output as running the factors one after
the other (which is what compute.py counts), and is faster on a GPU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lowrank import to_kernel, to_matrix

SCALE_BITS = 16  # the paper stores h, g, l in FP16; only used to count size (they are trained in fp32)


class SmoothSign(torch.autograd.Function):
    """sign(x) forward (sign(0) = +1), d/dx tanh(kx) = k (1 - tanh(kx)^2) backward, k = 100."""
    K = 100

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * SmoothSign.K * (1 - torch.tanh(SmoothSign.K * x) ** 2)


def rank1(M):
    """Best rank-1 approximation a b^T of a matrix with entries >= 0 (so a, b >= 0 too)."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return U[:, 0].abs() * S[0].sqrt(), Vh[0].abs() * S[0].sqrt()


class LittleBitPath(nn.Module):
    """diag(h) sign(U) diag(l) sign(V)^T diag(g)"""

    def __init__(self, in_features, out_features, rank):
        super().__init__()
        self.U = nn.Parameter(torch.zeros(out_features, rank))
        self.V = nn.Parameter(torch.zeros(in_features, rank))
        self.h = nn.Parameter(torch.zeros(out_features))
        self.g = nn.Parameter(torch.zeros(in_features))
        self.l = nn.Parameter(torch.zeros(rank))

    @torch.no_grad()
    def dual_svid(self, W):
        r = len(self.l)
        U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)        # step 1
        U, V = U[:, :r] * S[:r].sqrt(), Vh[:r].T * S[:r].sqrt()
        self.U.copy_(U)                                                    # step 2 (forward takes the signs)
        self.V.copy_(V)
        h, lu = rank1(U.abs())                                             # step 3
        g, lv = rank1(V.abs())
        self.h.copy_(h)
        self.g.copy_(g)
        self.l.copy_(lu * lv)

    def weight(self):
        """The full matrix."""
        return (self.h[:, None] * SmoothSign.apply(self.U) * self.l) @ (SmoothSign.apply(self.V).T * self.g)

    def forward(self, x):  # eq. 5
        x = F.linear(x * self.g, SmoothSign.apply(self.V).T)
        return F.linear(x * self.l, SmoothSign.apply(self.U)) * self.h


class LittleBitLayer(nn.Module):
    """Shared by the fc and the convs: a (rows, cols) weight matrix as a sum of LittleBitPaths."""

    def __init__(self, rows, cols, rank, residual):
        super().__init__()
        if not 1 <= rank <= min(rows, cols):
            raise ValueError(f"LittleBit rank must be between 1 and {min(rows, cols)}, got {rank}")
        self.rows, self.cols, self.rank = rows, cols, rank
        self.paths = nn.ModuleList(LittleBitPath(cols, rows, rank) for _ in range(1 + residual))

    @torch.no_grad()
    def set_full(self, W):
        """Dual-SVID on W, then on what the first path misses. Returns the relative error ||W - approx|| / ||W||."""
        rest = W.detach().float()
        for path in self.paths:
            path.dual_svid(rest)
            rest = rest - path.weight()
        return (rest.norm() / W.norm()).item()

    def weight_bits(self):
        """Bits to store the layer without its bias (eq. 16 before the division)."""
        n = self.rows + self.cols
        return len(self.paths) * (self.rank * n + SCALE_BITS * (n + self.rank))

    def bits_per_weight(self):
        return self.weight_bits() / (self.rows * self.cols)


class LittleBitLinear(LittleBitLayer):
    """Replaces nn.Linear. rank is the rank of each path, so with the residual there are 2 x rank components."""

    def __init__(self, in_features, out_features, rank, residual=True):
        super().__init__(out_features, in_features, rank, residual)
        start = nn.Linear(in_features, out_features)  # random start, replaced by init_from_checkpoint
        self.bias = nn.Parameter(start.bias.detach().clone())
        self.set_full(start.weight)

    def forward(self, x):
        return sum(path(x) for path in self.paths) + self.bias


def rank_for_bits(rows, cols, bits, paths):
    """Largest rank with at most `bits` bits per weight (eq. 17), but at least 1: on small layers the scales alone
    can cost more than a low target."""
    n = rows + cols
    rank = int((bits * rows * cols / paths - SCALE_BITS * n) // (n + SCALE_BITS))
    return max(1, min(rank, rows, cols))


class LittleBitConv(LittleBitLayer):
    """Replaces a 3x3 conv (padding 1, no bias)."""

    def __init__(self, in_ch, out_ch, stride, bits, factor_shape="kernel_split", residual=True):
        split = factor_shape == "kernel_split"
        rows, cols = (out_ch * 3, in_ch * 3) if split else (out_ch, in_ch * 9)
        super().__init__(rows, cols, rank_for_bits(rows, cols, bits, 1 + residual), residual)
        self.in_ch, self.out_ch, self.stride, self.factor_shape = in_ch, out_ch, stride, factor_shape
        # random start of about the usual kaiming size; meant to be replaced by init_from_checkpoint (Dual-SVID)
        std = (2 / (out_ch * 9 * self.rank * len(self.paths))) ** 0.5
        for p in self.paths:
            nn.init.normal_(p.U, std=0.01)
            nn.init.normal_(p.V, std=0.01)
            nn.init.ones_(p.h)
            nn.init.ones_(p.g)
            nn.init.constant_(p.l, std)

    def set_full(self, w):
        return super().set_full(to_matrix(w, self.factor_shape))

    def full_weight(self):
        with torch.autocast(device_type=self.paths[0].U.device.type, enabled=False):  # sum the components in fp32
            return to_kernel(sum(p.weight() for p in self.paths), self.out_ch, self.in_ch, self.factor_shape)

    def forward(self, x):
        return F.conv2d(x, self.full_weight(), stride=self.stride, padding=1)


def conv_bits_per_weight(model):
    """Average over all LittleBitConvs (None if the model has none)."""
    convs = [m for m in model.modules() if isinstance(m, LittleBitConv)]
    return sum(m.weight_bits() for m in convs) / sum(m.rows * m.cols for m in convs) if convs else None
