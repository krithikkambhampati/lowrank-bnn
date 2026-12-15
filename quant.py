"""8-bit weights for the small layers we do not binarize (--quant8 stem fc).

Binary layers cost 1 bit-operation per multiply-add, full-precision layers 1024 (32 x 32 bits). So the few
layers left in full precision dominate the compute of a binary network. 8 bits is usually enough for them
(a binary fc costs 9 points, see results) and cuts their cost to 64 (8 x 8).

Simple symmetric quantization: 255 levels between -max|w| and +max|w|, rounding with a straight-through
gradient (the same trick as sign() in binary.py). The real-valued weights are kept and trained.
"""
import torch.nn as nn
import torch.nn.functional as F


def quantize8(x):
    """Round x to 8 bits (levels -127..127 times max|x| / 127); gradient passes straight through."""
    scale = x.detach().abs().max() / 127 + 1e-12
    q = (x / scale).round().clamp(-127, 127) * scale
    return x + (q - x).detach()


class Quant8Conv2d(nn.Conv2d):
    """Conv2d with 8-bit weights. Used for the stem, whose input (the image) is 8-bit already."""

    def forward(self, x):
        return F.conv2d(x, quantize8(self.weight), self.bias, self.stride, self.padding)


class Quant8Linear(nn.Linear):
    """Linear with 8-bit weights and 8-bit input (the pooled features). The bias stays full precision."""

    def forward(self, x):
        return F.linear(quantize8(x), quantize8(self.weight), self.bias)
