"""Test-set effect of one refresh on a trained 0.2x BNN checkpoint (CPU, no training, BN stats untouched).

Prints test accuracy before / after one SVD refresh and one balance refresh, the fraction of test images whose
prediction changed, and how many entries of sign(V U) flipped (product) or how much sign(V) sign(U) changed.
Usage: python refresh_eval_check.py <checkpoint> <separate|product>
"""
import copy
import sys
import torch
from data import GPULoader
from lowrank import LowRankConv, balance_refresh, svd_refresh
from model import ResNet18

path, mode = sys.argv[1], sys.argv[2]
torch.set_num_threads(16)
st = torch.load(path, map_location="cpu")
st = st.get("model", st)
model = ResNet18(binary="wa", ratio=0.2, lowrank_bin=mode)
model.load_state_dict(st, strict=False)
model.eval()
test = GPULoader("cifar100", "/home/srijam/krithik/FLBNN_FedHM/data/cifar100", False, 1000, "cpu")


@torch.no_grad()
def predict(m):
    return torch.cat([m(x).argmax(1) for x, _ in test]), torch.cat([y for _, y in test])


def sgn(x):
    return torch.where(x >= 0, 1.0, -1.0)


p0, y = predict(model)
print(f"{path.split('/')[-1]} ({mode}): test {100 * (p0 == y).float().mean():.2f}")
for name, fn in [("svd refresh", svd_refresh), ("balance refresh", balance_refresh)]:
    m = copy.deepcopy(model)
    before = {n: (l.V @ l.U).clone() for n, l in m.named_modules() if isinstance(l, LowRankConv)}
    _, ch = fn(m)
    flips = sum(int((sgn(l.V @ l.U) != sgn(before[n])).sum()) for n, l in m.named_modules() if isinstance(l, LowRankConv))
    total = sum(b.numel() for b in before.values())
    p1, _ = predict(m)
    print(f"  {name:16s}: test {100 * (p1 == y).float().mean():.2f} | predictions changed "
          f"{100 * (p1 != p0).float().mean():.2f}% | sign(VU) entries flipped {flips} of {total} | "
          f"sign(V)sign(U) change {ch['binary_change']:.3f}")
