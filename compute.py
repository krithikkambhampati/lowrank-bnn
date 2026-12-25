"""Counts what a model costs at inference: multiply-adds, OPs, bit-operations and size. No training, no dataset.

    python compute.py          # table for the models listed at the bottom of this file

train.py also calls cost() for every run and writes the numbers to the results file.

Two ways to weigh a multiply-add by its bits. Both are proxies, not measured time: PyTorch on a GPU runs every
model in floating point, whatever the bits, so a real speed-up needs a binary inference engine on a device.

  OPs  (headline; the convention of the Bi-Real / ReActNet papers, closest to CPU speed):
           OPs of a layer = multiply-adds x min(1, weight bits x input bits / 64)
       a binary multiply-add (XNOR + popcount) counts 1/64, because a 64-bit CPU word does 64 of them at once;
       anything with 32 bits, or 8 x 8 bits, counts 1. So 8 bits saves space here but no OPs.
  BOPs (bit-operations, the strict count):
           BOPs of a layer = multiply-adds x weight bits x input bits
       a full-precision multiply-add counts 32 x 32 = 1024, a binary one counts 1. This weighs the few
       full-precision layers much more heavily than OPs does.

What is counted: every conv and the fc. Not counted: BatchNorm (at inference it folds into the layer before it,
or into the threshold of the sign after it), the shortcut additions, pooling.

Bits used:
  weights : 1 if binary, 8 with --quant8, else 32
  input   : 1 if the layer binarizes its input, 8 for --quant8 layers, else 32
  the V conv of a binary 'separate' low-rank layer: its input is the output of the U conv, a sum of n values
            of +-1 (n = inputs of one U output), i.e. an integer in [-n, n] -> log2(2n + 1) bits.
            1 bit with --lowrank_mid binary; 32 with --rank_scale (the scale makes it real-valued).
Size: the same weight bits; BatchNorm weight and bias at 32 bits; 'product' mode is stored as the full binary 3x3.
"""
import math

import torch
import torch.nn as nn

from binary import BinaryConv2d, BinaryLinear
from littlebit import SCALE_BITS, LittleBitConv, LittleBitLayer, LittleBitLinear
from lowrank import LowRankConv
from model import ResNet18
from quant import Quant8Conv2d, Quant8Linear


def ops_factor(w_bits, a_bits):
    """How much one multiply-add counts in OPs (see top of file)."""
    return min(1.0, w_bits * a_bits / 64)


def lowrank_rows(m, in_shape, out_shape):
    """(multiply-adds, weight bits, input bits) for the convs of one LowRankConv: U then V, or one conv (product)."""
    wa = m.binary == "wa"
    if m.binary != "none" and m.lowrank_bin == "product":
        return [(out_shape.numel() * m.in_ch * 9, 1, 1 if wa else 32)]
    split = m.factor_shape == "kernel_split"
    k_u, k_v = (3, 3) if split else (9, 1)
    # kernel_split: the U conv only strides sideways, so the middle tensor has the input's rows, the output's columns
    mid_positions = in_shape[2] * out_shape[3] if split else out_shape[2] * out_shape[3]
    macs_u = m.rank * mid_positions * m.in_ch * k_u
    macs_v = out_shape.numel() * m.rank * k_v
    w_bits = 1 if m.binary != "none" else 32
    if not wa or m.scale is not None:
        v_in_bits = 32
    elif m.mid_bn is not None:
        v_in_bits = 1
    else:
        v_in_bits = math.ceil(math.log2(2 * m.in_ch * k_u + 1))
    return [(macs_u, w_bits, 1 if wa else 32), (macs_v, w_bits, v_in_bits)]


def layer_rows(m, in_shape, out_shape):
    if isinstance(m, LowRankConv):
        return lowrank_rows(m, in_shape, out_shape)
    if isinstance(m, LittleBitConv):  # the same, with the factors as two convs (see lowrank_rows for the positions)
        split, k = m.factor_shape == "kernel_split", len(m.paths)
        mid = in_shape[2] * out_shape[3] if split else out_shape[2] * out_shape[3]
        out = out_shape.numel() * (3 if split else 1)
        return [(k * m.rank * (m.cols * mid + out), 1, 32), (k * ((m.cols + m.rank) * mid + out), SCALE_BITS, 32)]
    if isinstance(m, LittleBitLinear):  # per path: the V product, the U product, the three scales (real-valued inputs)
        n, k = m.rows + m.cols, len(m.paths)
        return [(k * m.rank * n, 1, 32), (k * (n + m.rank), SCALE_BITS, 32)]
    if isinstance(m, nn.Linear):
        macs = m.in_features * m.out_features
    else:
        macs = out_shape.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
    if isinstance(m, (BinaryConv2d, BinaryLinear)):
        return [(macs, 1, 1 if m.binarize_input else 32)]
    if isinstance(m, (Quant8Conv2d, Quant8Linear)):
        return [(macs, 8, 8)]
    return [(macs, 32, 32)]


def size_bits(model):
    bits = 0
    for m in model.modules():
        if isinstance(m, LowRankConv):
            if m.binary == "none":
                bits += 32 * (m.U.numel() + m.V.numel())
            elif m.lowrank_bin == "separate":
                bits += m.U.numel() + m.V.numel()
            else:
                bits += m.out_ch * m.in_ch * 9
            if m.scale is not None:
                bits += 32 * m.rank
        elif isinstance(m, LittleBitLinear):
            bits += m.weight_bits() + 32 * m.bias.numel()
        elif isinstance(m, LittleBitConv):
            bits += m.weight_bits()
        elif isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            w_bits = 1 if isinstance(m, (BinaryConv2d, BinaryLinear)) else 8 if isinstance(m, (Quant8Conv2d, Quant8Linear)) else 32
            bits += w_bits * m.weight.numel() + (32 * m.bias.numel() if m.bias is not None else 0)
    return bits


@torch.no_grad()
def cost(model):
    """What one 32x32 image costs. Returns a dict: macs, ops, bops, size_mb, and rows (per layer:
    (layer name, multiply-adds, weight bits, input bits)). Early-exit heads are counted too (see exits.py).
    """
    shapes = {}
    layers = {name: m for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear, LowRankConv, LittleBitLayer))}
    hooks = [m.register_forward_hook(lambda m, inp, out: shapes.__setitem__(m, (inp[0].shape, out.shape)))
             for m in layers.values()]
    was_training = model.training
    model.eval()  # so this forward pass does not touch the BatchNorm statistics
    model(torch.zeros(1, 3, 32, 32, device=next(model.parameters()).device), all_exits=True)
    model.train(was_training)
    for h in hooks:
        h.remove()

    rows = [(name, *row) for name, m in layers.items() for row in layer_rows(m, *shapes[m])]
    return dict(macs=sum(r[1] for r in rows),
                ops=sum(r[1] * ops_factor(r[2], r[3]) for r in rows),
                bops=sum(r[1] * r[2] * r[3] for r in rows),
                size_mb=size_bits(model) / 8e6,
                rows=rows)


# models to compare: name -> ResNet18 arguments
BNN = dict(binary="wa", ratio=0.2)
EVERYTHING = dict(BNN, shortcut="pool", lowrank_mid="binary", quant8=("stem", "fc"), lowrank_first_block=True)
MODELS = {
    "FP 1x": dict(),
    "FP + SVD 0.2x": dict(ratio=0.2),
    "BNN 1x": dict(binary="wa"),
    "BNN + SVD 0.8x": dict(binary="wa", ratio=0.8),
    "BNN + SVD 0.2x (our best model)": BNN,
    "  + shortcuts without weights": dict(BNN, shortcut="pool"),
    "  + binary middle": dict(BNN, lowrank_mid="binary"),
    "  + 8-bit stem and fc": dict(BNN, quant8=("stem", "fc")),
    "  + low rank in the first block": dict(BNN, lowrank_first_block=True),
    "  + all four": EVERYTHING,
    "  + all four, stem stride 2": dict(EVERYTHING, stem_stride=2),
    "  + all four, stem stride 2, width 1.5": dict(EVERYTHING, stem_stride=2, width=1.5),
}

if __name__ == "__main__":
    results = {name: cost(ResNet18(**kwargs)) for name, kwargs in MODELS.items()}
    fp = results["FP 1x"]
    print(f"{'model':<42}{'mult-adds':>10}{'OPs':>9}{'vs FP':>8}{'BOPs':>9}{'vs FP':>8}{'size':>8}{'vs FP':>7}")
    print(f"{'':<42}{'(M)':>10}{'(M)':>9}{'':>8}{'(G)':>9}{'':>8}{'(MB)':>8}")
    for name, r in results.items():
        print(f"{name:<42}{r['macs'] / 1e6:10.1f}{r['ops'] / 1e6:9.2f}{fp['ops'] / r['ops']:7.0f}x"
              f"{r['bops'] / 1e9:9.3f}{fp['bops'] / r['bops']:7.0f}x{r['size_mb']:8.2f}{fp['size_mb'] / r['size_mb']:6.0f}x")

    print("\nper layer, BNN + SVD 0.2x (multiply-adds in M, weight bits, input bits, OPs in M, BOPs in M):")
    for name, macs, w_bits, a_bits in results["BNN + SVD 0.2x (our best model)"]["rows"]:
        print(f"  {name:<22}{macs / 1e6:8.2f}{w_bits:4d}{a_bits:4d}"
              f"{macs * ops_factor(w_bits, a_bits) / 1e6:9.3f}{macs * w_bits * a_bits / 1e6:10.1f}")
