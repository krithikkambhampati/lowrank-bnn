"""ResNet-18 for CIFAR (32x32 images), optionally binarized and/or low-rank.

Same layout as the FedHM code: 3x3 stem conv with stride 1 and no max-pool,
then 4 stages of 2 BasicBlocks with 64, 128, 256, 512 channels.

Binarization (all the logic is in binary.py), when --binary is w or wa:
  - the two 3x3 convs inside each BasicBlock are always binarized
  - the stem conv, the 1x1 shortcut convs and the fc stay full precision unless listed in also_binarize
    (default: none of them, like FedHM and most binary ResNets); the stem never binarizes its input image
  - BatchNorm always stays full precision

Block style (--block):
  standard : out = act(bn(conv(act(bn(conv(x))))) + shortcut(x))   (the usual ResNet block; FedHM)
  bireal   : Bi-Real Net (Liu et al. 2018): every conv gets its own shortcut and nothing is applied to the
             main path, so it stays real-valued (no Hardtanh/ReLU clipping it after the add):
                 y = branch(bn1(conv1(x))) + shortcut(x);   out = branch(bn2(conv2(y))) + y
             branch = nothing for --binary wa (sign() inside the next conv is the nonlinearity, as in the paper),
             the usual ReLU otherwise (without it a full-precision/binary-weight net would be linear).
             Meant for --bin_style plus_minus_one: sign() of a real path gives +-1, never {0, 1}.
  Both styles have the same parameters, so checkpoints load into either.

Low rank (all the logic is in lowrank.py), when ratio < 1, or at any ratio (also 1.0 and above) with factorize=True:
  - same choice as FedHM's HybridResNet: the very first block (layer1, block 0) stays full rank,
    every other block has its two 3x3 convs replaced by LowRankConv (--lowrank_first_block: that one too)

Options aimed at inference compute (see ideas.md; compute.py counts the effect of each):
  --shortcut pool : the shortcut of a downsampling block has no weights: average pool, then repeat the channels
                    (instead of a full-precision 1x1 conv + BatchNorm)
  --quant8        : 8-bit weights for the stem and/or the fc (quant.py)
  --stem_stride 2 : the stem halves the image, so every later layer works on 4x fewer positions
  --width         : channel multiplier (1.0 = 64, 128, 256, 512)
  --fc littlebit  : the fc as binary low-rank factors with learned scales (littlebit.py)
  --conv_bpw      : the 3x3 block convs as LittleBit layers with this many bits per weight (littlebit.py)
  --exits         : two extra classifiers, after layer2 and layer3, so easy images can stop early (exits.py)
"""
import torch.nn as nn
import torch.nn.functional as F

from binary import BinaryConv2d, BinaryLinear, activation
from littlebit import LittleBitConv, LittleBitLinear
from lowrank import LowRankConv
from quant import Quant8Conv2d, Quant8Linear


def conv(in_ch, out_ch, kernel, stride, binarize_this, opts, binarize_input=True):
    """A full-rank conv (3x3 or 1x1): binary if binarize_this and --binary is on, else a normal Conv2d."""
    if opts["binary"] == "none" or not binarize_this:
        return nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False)
    return BinaryConv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=False,
                        binarize_input=(binarize_input and opts["binary"] == "wa"), style=opts["style"],
                        weight_scale=opts["weight_scale"])


def block_conv(in_ch, out_ch, stride, lowrank, opts):
    """The 3x3 conv inside the blocks: low rank (lowrank.py) or full rank; binary whenever --binary is on."""
    if opts["conv_bpw"]:  # LittleBit: every block conv, also in the first block
        return LittleBitConv(in_ch, out_ch, stride, opts["conv_bpw"], opts["factor_shape"], opts["conv_residual"])
    if lowrank:
        return LowRankConv(in_ch, out_ch, stride, opts["ratio"], opts["factor_shape"],
                           opts["binary"], opts["style"], opts["lowrank_bin"], opts["weight_scale"],
                           opts["keep_residual"], opts["lowrank_mid"], opts["rank_scale"])
    return conv(in_ch, out_ch, 3, stride, True, opts)


class PoolShortcut(nn.Module):
    """Shortcut without weights: average pool for the stride, then repeat the channels to reach out_ch."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.stride, self.repeat = stride, out_ch // in_ch

    def forward(self, x):
        if self.stride > 1:
            x = F.avg_pool2d(x, self.stride)
        return x.repeat(1, self.repeat, 1, 1)


class BasicBlock(nn.Module):
    """Two 3x3 convs with a skip connection: out = act(bn(conv(act(bn(conv(x))))) + shortcut(x))."""

    def __init__(self, in_ch, out_ch, stride, lowrank, opts):
        super().__init__()
        self.conv1 = block_conv(in_ch, out_ch, stride, lowrank, opts)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = block_conv(out_ch, out_ch, 1, lowrank, opts)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = activation(opts["binary"], opts["style"])  # ReLU, or Hardtanh (plus_minus_one, binary activations)
        self.bireal = opts["block"] == "bireal"
        self.branch_act = nn.Identity() if opts["binary"] == "wa" else nn.ReLU()  # only used by bireal

        # when the shape changes, the skip path needs a 1x1 conv to match it (always full rank)
        self.shortcut = nn.Sequential()
        if (stride != 1 or in_ch != out_ch) and opts["shortcut"] == "pool":
            self.shortcut = PoolShortcut(in_ch, out_ch, stride)
        elif stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                conv(in_ch, out_ch, 1, stride, "shortcut" in opts["also_binarize"], opts),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        if self.bireal:
            y = self.branch_act(self.bn1(self.conv1(x))) + self.shortcut(x)
            return self.branch_act(self.bn2(self.conv2(y))) + y
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ResNet18(nn.Module):
    """
    binary        : 'none', 'w' (binary weights) or 'wa' (binary weights + activations)   -> binary.py
    style         : 'plus_minus_one' or 'zero_one'                                       -> binary.py
    also_binarize : extra layers to binarize besides the block convs: any of 'stem', 'shortcut', 'fc'
    ratio         : 1.0 = normal full-rank model; 0.2 / 0.4 / 0.8 = low-rank model        -> lowrank.py
    factorize     : True = use U, V factors even at ratio >= 1 (e.g. "1.0x with SVD")      -> lowrank.py
    keep_residual : True = each low-rank conv keeps the components the SVD dropped           -> lowrank.py
    lowrank_mid   : 'none' or 'binary' (BatchNorm + sign between the U conv and the V conv)  -> lowrank.py
    rank_scale    : True = one learned scale per rank component                              -> lowrank.py
    shortcut, quant8, lowrank_first_block, stem_stride, width, exits : see top of this file
    conv_bpw, conv_residual  : > 0 = LittleBit 3x3 block convs with about this many bits per weight, second path
                               (0 = off)                                                    -> littlebit.py
    fc, fc_rank, fc_residual : 'linear' or 'littlebit', its rank per path, second path  -> littlebit.py
    factor_shape  : 'kernel_split' or 'kernel_full'                                        -> lowrank.py
    lowrank_bin   : 'separate' or 'product'                                                -> lowrank.py
    weight_scale  : 'none' or 'channel' (XNOR-Net scale on binary weights)                 -> binary.py
    block         : 'standard' or 'bireal' (real-valued main path, see top of this file)
    """

    def __init__(self, num_classes=100, binary="none", style="plus_minus_one", also_binarize=(),
                 ratio=1.0, factor_shape="kernel_split", lowrank_bin="separate", weight_scale="none",
                 block="standard", factorize=False, keep_residual=False, lowrank_mid="none", rank_scale=False,
                 shortcut="conv", quant8=(), lowrank_first_block=False, stem_stride=1, width=1.0, exits=False,
                 fc="linear", fc_rank=25, fc_residual=True, conv_bpw=0, conv_residual=True):
        super().__init__()
        self.opts = dict(binary=binary, style=style, also_binarize=tuple(also_binarize), ratio=ratio,
                         factor_shape=factor_shape, lowrank_bin=lowrank_bin, weight_scale=weight_scale, block=block,
                         keep_residual=keep_residual, lowrank_mid=lowrank_mid, rank_scale=rank_scale,
                         shortcut=shortcut, conv_bpw=conv_bpw, conv_residual=conv_residual)
        low = ratio < 1.0 or factorize
        c = round(64 * width)  # channels of the first stage; they double in every later stage

        # stem: never binarize the input image itself, only (optionally) the weights
        if "stem" in quant8:
            self.conv1 = Quant8Conv2d(3, c, 3, stride=stem_stride, padding=1, bias=False)
        else:
            self.conv1 = conv(3, c, 3, stem_stride, "stem" in also_binarize, self.opts, binarize_input=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.act = activation(binary, style)

        # (in, out, stride, [is block 0 low rank, is block 1 low rank])
        self.layer1 = self._make_stage(c, c, 1, [low and lowrank_first_block, low])  # first block full rank (FedHM)
        self.layer2 = self._make_stage(c, 2 * c, 2, [low, low])
        self.layer3 = self._make_stage(2 * c, 4 * c, 2, [low, low])
        self.layer4 = self._make_stage(4 * c, 8 * c, 2, [low, low])

        if fc == "littlebit":
            self.fc = LittleBitLinear(8 * c, num_classes, fc_rank, fc_residual)
        elif "fc" in quant8:
            self.fc = Quant8Linear(8 * c, num_classes)
        elif binary != "none" and "fc" in also_binarize:
            self.fc = BinaryLinear(8 * c, num_classes, binarize_input=(binary == "wa"), style=style)  # no scale on fc
        else:
            self.fc = nn.Linear(8 * c, num_classes)

        # early exits (exits.py): same kind of layer as the fc, never binary
        self.exits = exits
        if exits:
            head = Quant8Linear if "fc" in quant8 else nn.Linear
            self.exit2 = head(2 * c, num_classes)
            self.exit3 = head(4 * c, num_classes)

        # FedHM init for every (full-rank) conv; LowRankConv does the same before its SVD
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _make_stage(self, in_ch, out_ch, stride, lowrank):
        # first block may downsample, second block keeps the shape
        return nn.Sequential(BasicBlock(in_ch, out_ch, stride, lowrank[0], self.opts),
                             BasicBlock(out_ch, out_ch, 1, lowrank[1], self.opts))

    def forward(self, x, all_exits=False):
        """The final output; with all_exits=True a list [exit after layer2, exit after layer3, final]
        (just [final] without --exits)."""
        exit_outs = []
        # sizes below are for the defaults (stem_stride 1, width 1.0)
        x = self.act(self.bn1(self.conv1(x)))  # 32x32
        x = self.layer1(x)                     # 32x32, 64 ch
        x = self.layer2(x)                     # 16x16, 128 ch
        if self.exits and all_exits:
            exit_outs.append(self.exit2(x.mean(dim=(2, 3))))
        x = self.layer3(x)                     # 8x8,   256 ch
        if self.exits and all_exits:
            exit_outs.append(self.exit3(x.mean(dim=(2, 3))))
        x = self.layer4(x)                     # 4x4,   512 ch
        out = self.fc(x.mean(dim=(2, 3)))      # global average pool, then the classifier
        return exit_outs + [out] if all_exits else out
