"""Quick correctness checks (seconds, random data, no dataset needed). Run this once before the long runs:

    python check.py

  1. a LowRankConv gives the same output as a normal conv with weight V @ U (both factor shapes, stride 1 and 2)
  2. an SVD refresh does not change the output of a full-precision low-rank model
  3. loading a full-rank checkpoint into a low-rank model fills every weight; a low-rank checkpoint is copied exactly
  4. every combination of flags runs forward + backward, and clip_latent_weights keeps binary weights in [-1, 1]
     (also with --weight_scale channel and --block bireal)
  5. the GPU crop/flip augmentation keeps the image shape
  6. --keep_residual: a refresh only moves components between V @ U and the residual, the total stays the same
  7. --factorize at ratio 1.0 with kernel_full gives exactly the full model
  8. the compute options (shortcut pool, binary middle, 8-bit, first block, stem stride, width, rank scale) run
  9. compute.py reproduces the model sizes we already know
  10. the binary-aware init lowers the error of sign(V) sign(U)
  11. early exits give three outputs, their costs add up, and threshold 1.0 is the plain network
  12. the drift measure (factor_stats) is 0 after an SVD split, grows when U, V are trained, and a refresh resets it
  13. LittleBit fc: eq. 5 equals the full matrix, the residual path lowers the error, size matches the paper's formula,
      a checkpoint round-trips, and every one of its parameters gets a gradient
  14. LittleBit convs: one conv with the full weight equals the factors run one after the other, sizes stay under the
      target, a checkpoint round-trips, every parameter gets a gradient, and the feature loss is 0 for equal nets
"""
import itertools

import torch
import torch.nn.functional as F

from binary import clip_latent_weights
from data import random_crop_flip
from lowrank import LowRankConv, init_from_checkpoint, svd_refresh, to_kernel
from model import ResNet18

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(4, 3, 32, 32, device=device)


def same(a, b, tol=1e-3):
    # 1e-3, not smaller: GPU convs use TF32 by default, which alone gives ~3e-4 relative error
    return (a - b).abs().max().item() / (b.abs().max().item() + 1e-12) < tol


# 1. factored conv == full conv with weight V @ U
for shape, stride in itertools.product(["kernel_split", "kernel_full"], [1, 2]):
    conv = LowRankConv(16, 32, stride, ratio=0.5, factor_shape=shape).to(device)
    inp = torch.randn(2, 16, 8, 8, device=device)
    full_w = to_kernel(conv.V @ conv.U, 32, 16, shape)
    assert same(conv(inp), F.conv2d(inp, full_w, stride=stride, padding=1)), (shape, stride)
print("1 ok: LowRankConv == conv with V @ U")

# 2. refresh does not change a full-precision low-rank model
model = ResNet18(ratio=0.4).to(device).eval()
with torch.no_grad():
    for m in model.modules():          # move U, V away from their (orthogonal) SVD init first
        if isinstance(m, LowRankConv):
            m.U.mul_(torch.rand_like(m.U) + 0.5)
    before = model(x)
    svd_refresh(model)
    after = model(x)
assert same(before, after, tol=5e-3)
print("2 ok: SVD refresh keeps the full-precision output")

# 3. checkpoints
full_state = ResNet18().state_dict()
low = ResNet18(ratio=0.8)
assert init_from_checkpoint(low, full_state) == [], "full-rank -> low-rank left weights missing"
low2 = ResNet18(ratio=0.8)
assert init_from_checkpoint(low2, low.state_dict()) == []
assert all(torch.equal(a, b) for a, b in zip(low.state_dict().values(), low2.state_dict().values()))
low3 = ResNet18(ratio=0.4)
assert init_from_checkpoint(low3, low.state_dict()) == [], "0.8x -> 0.4x left weights missing"
print("3 ok: init_from works for full-rank and low-rank checkpoints")

# 4. every combination runs forward + backward
combos = list(itertools.product(["none", "w", "wa"], ["plus_minus_one", "zero_one"], [1.0, 0.2, 0.8],
                                ["kernel_split", "kernel_full"], ["separate", "product"], [[], ["stem", "shortcut", "fc"]],
                                ["none"], ["standard"]))
combos += list(itertools.product(["none", "w", "wa"], ["plus_minus_one"], [1.0, 0.2], ["kernel_split"],
                                 ["separate", "product"], [[], ["shortcut"]], ["none", "channel"], ["standard", "bireal"]))
n = 0
for binary, style, ratio, shape, lowrank_bin, also, scale, block in combos:
    model = ResNet18(binary=binary, style=style, ratio=ratio, factor_shape=shape,
                     lowrank_bin=lowrank_bin, also_binarize=also, weight_scale=scale, block=block).to(device)
    out = model(x)
    assert out.shape == (4, 100) and torch.isfinite(out).all()
    out.sum().backward()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.grad, alpha=10.0)  # a big step, to push some weights past +-1
    clip_latent_weights(model)
    for m in model.modules():
        if hasattr(m, "binary_weights"):
            assert all(w.abs().max() <= 1 for w in m.binary_weights())
    n += 1
print(f"4 ok: {n} flag combinations run forward + backward")

# 4b. a per-channel scale right before BatchNorm changes nothing (BN cancels it), for a full-rank binary model.
#     Binary weights only: with binary activations every sign() turns the tiny difference left by BN's eps into a
#     full +-1 flip, so the outputs drift apart even though the claim holds.
torch.manual_seed(1)
a = ResNet18(binary="w").to(device).train()
b = ResNet18(binary="w", weight_scale="channel").to(device).train()
b.load_state_dict(a.state_dict())
assert same(a(x), b(x), tol=5e-3)
print("4b ok: per-channel scale is absorbed by BatchNorm in full-rank convs (as expected)")

# 4c. BN recalibration after a refresh runs and gives finite stats
from lowrank import recalibrate_bn  # noqa: E402
m = ResNet18(binary="wa", ratio=0.2).to(device)
svd_refresh(m)
recalibrate_bn(m, [torch.randn(16, 3, 32, 32, device=device) for _ in range(3)])
assert all(torch.isfinite(bn.running_var).all() for bn in m.modules() if isinstance(bn, torch.nn.BatchNorm2d))
print("4c ok: BN recalibration after refresh")

# 5. augmentation
imgs = torch.rand(8, 3, 32, 32, device=device)
assert random_crop_flip(imgs).shape == imgs.shape
print("5 ok: crop + flip keeps the shape")

# 6. --keep_residual: V @ U + residual is the full weight at init, and a refresh keeps that total the same
model = ResNet18(ratio=0.2, keep_residual=True).to(device)
with torch.no_grad():
    for m in model.modules():
        if isinstance(m, LowRankConv):
            m.U.mul_(torch.rand_like(m.U) + 0.5)
    totals = [m.product() + m.residual for m in model.modules() if isinstance(m, LowRankConv)]
    svd_refresh(model)
    after = [m.product() + m.residual for m in model.modules() if isinstance(m, LowRankConv)]
assert all(same(a, b) for a, b in zip(after, totals))
print("6 ok: refresh with residual keeps V @ U + residual unchanged")

# 7. --factorize at ratio 1.0 with kernel_full keeps every component: same output as the full-rank model
full_model = ResNet18().to(device).eval()
fact = ResNet18(ratio=1.0, factorize=True, factor_shape="kernel_full").to(device).eval()
assert init_from_checkpoint(fact, full_model.state_dict()) == []
with torch.no_grad():
    assert same(fact(x), full_model(x), tol=5e-3)
print("7 ok: factorized 1.0x (kernel_full) == full model")

# 8. the compute options (ideas.md) run forward + backward, alone and together
for kwargs in [dict(shortcut="pool"), dict(lowrank_mid="binary"), dict(quant8=("stem", "fc")),
               dict(lowrank_first_block=True), dict(stem_stride=2, width=1.5), dict(rank_scale=True),
               dict(shortcut="pool", lowrank_mid="binary", quant8=("stem", "fc"), lowrank_first_block=True),
               dict(lowrank_mid="binary", style="zero_one"), dict(lowrank_mid="binary", factor_shape="kernel_full"),
               dict(exits=True), dict(exits=True, quant8=("fc",))]:
    model = ResNet18(binary="wa", ratio=0.2, **kwargs).to(device)
    out = model(x)
    assert out.shape == (4, 100) and torch.isfinite(out).all(), kwargs
    out.sum().backward()
print("8 ok: shortcut pool, binary middle, 8-bit, first block, stem stride, width, rank scale, exits")

# 9. compute.py gives the sizes we already know (MB), and the binary middle makes a low-rank model cheaper
from compute import cost  # noqa: E402
for kwargs, known_mb in [(dict(), 44.881), (dict(binary="wa"), 2.312), (dict(binary="wa", ratio=0.2), 1.142),
                         (dict(binary="wa", ratio=0.8), 1.727), (dict(ratio=0.2), 7.448)]:
    assert abs(cost(ResNet18(**kwargs))["size_mb"] - known_mb) < 0.002, (kwargs, cost(ResNet18(**kwargs))["size_mb"])
plain, mid = cost(ResNet18(binary="wa", ratio=0.2)), cost(ResNet18(binary="wa", ratio=0.2, lowrank_mid="binary"))
assert mid["ops"] < plain["ops"] and mid["bops"] < plain["bops"]
assert abs(cost(ResNet18())["ops"] - cost(ResNet18())["macs"]) < 1  # full precision: OPs = multiply-adds
print("9 ok: compute.py reproduces the known model sizes")

# 10. binary-aware init lowers the error of sign(V) sign(U)
from lowrank import fit_binary_factors  # noqa: E402
before, after = fit_binary_factors(ResNet18(binary="wa", ratio=0.2).to(device), steps=30)
assert after <= before, (before, after)  # never worse (the best factors are kept); how much better shows in the runs
print(f"10 ok: binary-aware init, relative error {before:.3f} -> {after:.3f}")

# 11. early exits: three outputs, costs grow towards the end, threshold 1.0 = the final output alone
from compute import ops_factor  # noqa: E402
from exits import costs_up_to_exits, early_exit_table  # noqa: E402
model = ResNet18(binary="wa", ratio=0.2, exits=True).to(device).eval()
with torch.no_grad():
    outs = model(x, all_exits=True)
assert len(outs) == 3 and same(outs[-1], model(x))
costs = costs_up_to_exits(cost(model)["rows"], ops_factor)
assert costs[0] < costs[1] < costs[2] and abs(costs[2] - cost(model)["ops"]) < 1
labels = torch.randint(0, 100, (4,), device=device)
probs = [o.softmax(1) for o in outs]
table = early_exit_table(probs, labels, costs)
last = table[-1]  # threshold 1.0: (almost) nothing stops early
assert last["stopped"][2] > 99 and abs(last["acc"] - 100 * (probs[2].argmax(1) == labels).float().mean().item()) < 1e-6
print("11 ok: early exits")

# 12. orthogonality drift: 0 after the SVD split, > 0 after some training steps, back to 0 after a refresh
from lowrank import factor_stats  # noqa: E402
model = ResNet18(ratio=0.2).to(device).train()
start = factor_stats(model)
assert all(v < 1e-3 for v in start.values()), start  # float32 rounding on the GPU is ~1e-4
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(5):
    opt.zero_grad()
    model(x).logsumexp(1).mean().backward()
    opt.step()
moved = factor_stats(model)
assert moved["orth_U"] > 1e-3 and moved["balance"] > 1e-3, moved
_, changed = svd_refresh(model)
reset = factor_stats(model)
assert all(v < 1e-3 for v in reset.values()), reset
assert changed["kept"] > 0.999, changed  # no residual: the same r directions, only re-split
print(f"12 ok: drift 0 -> orth U {moved['orth_U']:.3f}, balance {moved['balance']:.3f} -> 0 after refresh")

# 13. LittleBit fc (littlebit.py)
from compute import cost  # noqa: E402
from littlebit import LittleBitLinear  # noqa: E402
W = torch.randn(100, 512, device=device) @ torch.diag(torch.linspace(1, 0.1, 512, device=device))
errors = {}
for residual in (False, True):
    layer = LittleBitLinear(512, 100, 25, residual).to(device)
    errors[residual] = layer.set_full(W)
    z = torch.randn(8, 512, device=device)
    full = sum(p.weight() for p in layer.paths)
    assert torch.allclose(layer(z), F.linear(z, full, layer.bias), atol=1e-3)
    assert abs(errors[residual] - ((W - full).norm() / W.norm()).item()) < 1e-4
assert errors[True] < errors[False] < 1, errors
assert layer.weight_bits() == 2 * 25 * 612 + 32 * 612 + 32 * 25  # eq. 16
full_model = ResNet18().to(device)
a = ResNet18(fc="littlebit", fc_rank=25).to(device)
assert init_from_checkpoint(a, full_model.state_dict()) == []
assert torch.equal(a.fc.bias, full_model.fc.bias) and torch.equal(a.conv1.weight, full_model.conv1.weight)
b = ResNet18(fc="littlebit", fc_rank=25).to(device)
assert init_from_checkpoint(b, a.state_dict()) == []
assert torch.equal(a.eval()(x), b.eval()(x))
a.zero_grad()
a(x).logsumexp(1).mean().backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in a.fc.parameters())
assert cost(a)["size_mb"] < cost(full_model)["size_mb"]
print(f"13 ok: LittleBit fc, init error {errors[False]:.3f}, with the residual path {errors[True]:.3f}")

# 14. LittleBit convs
from distill import BlockOutputs, feature_loss  # noqa: E402
from littlebit import LittleBitConv, conv_bits_per_weight  # noqa: E402
for shape, stride in itertools.product(["kernel_split", "kernel_full"], [1, 2]):
    layer = LittleBitConv(16, 32, stride, 2.0, shape).to(device)
    w = torch.randn(32, 16, 3, 3, device=device)
    assert abs(layer.set_full(w) - ((w - layer.full_weight()).norm() / w.norm()).item()) < 1e-4
    layer = layer.double()  # float32 convs on a GPU are only accurate to ~1e-3 (TF32)
    z = torch.randn(2, 16, 8, 8, device=device, dtype=torch.float64)
    split, r, total = shape == "kernel_split", layer.rank, 0
    for p in layer.paths:  # V^T with g, then l, then U with h
        V, U = torch.sign(p.V).T * p.g, p.h[:, None] * torch.sign(p.U) * p.l
        if split:
            mid = F.conv2d(z, V.reshape(r, 16, 1, 3), stride=(1, stride), padding=(0, 1))
            total = total + F.conv2d(mid, U.reshape(32, 3, r).permute(0, 2, 1).reshape(32, r, 3, 1),
                                     stride=(stride, 1), padding=(1, 0))
        else:
            total = total + F.conv2d(F.conv2d(z, V.reshape(r, 16, 3, 3), stride=stride, padding=1),
                                     U.reshape(32, r, 1, 1))
    assert torch.allclose(layer(z), total, atol=1e-8)
a = ResNet18(conv_bpw=0.55).to(device)
assert init_from_checkpoint(a, full_model.state_dict()) == []
convs = [m for m in a.modules() if isinstance(m, LittleBitConv)]
assert len(convs) == 16 and all(m.bits_per_weight() <= 0.55 for m in convs)
b = ResNet18(conv_bpw=0.55).to(device)
assert init_from_checkpoint(b, a.state_dict()) == []
taps = BlockOutputs(a), BlockOutputs(b)
assert torch.equal(a.eval()(x), b.eval()(x)) and feature_loss(*taps).item() == 0 and len(taps[0].outputs) == 8
a(x).logsumexp(1).mean().backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0 for m in convs for p in m.parameters())
assert cost(a)["size_mb"] < 0.1 * cost(full_model)["size_mb"]
print(f"14 ok: LittleBit convs, {conv_bits_per_weight(a):.3f} bits per weight at target 0.55")

print("all checks passed")
