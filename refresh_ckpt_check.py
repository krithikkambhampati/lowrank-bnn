"""What one SVD refresh does to real trained factors (read-only on the checkpoints).

For each low-rank layer of a checkpoint (kernel_split, R = 0):
  rel_err   : ||V'U' - VU|| / ||VU||                      (0 in exact arithmetic)
  prod_flip : fraction of entries where sign(V'U') != sign(VU)   (sign(0) = +1, as in binary.py)
  min_abs   : smallest |VU| entry (how close an entry is to a sign flip)
  sep_change: ||sign(V')sign(U') - sign(V)sign(U)|| / ||sign(V)sign(U)||
  clip_frac : fraction of entries of U', V' outside [-1, 1] (separate mode clips them after a refresh)
  clip_err  : ||clip(V')clip(U') - VU|| / ||VU||          (separate mode: latent product after the clip)
Usage: python refresh_ckpt_check.py runs/a.pt runs/b.pt ...   (run with the code folder on PYTHONPATH)
"""
import sys
import torch
from lowrank import to_kernel, svd_init


def sgn(x):
    return torch.where(x >= 0, 1.0, -1.0)


for path in sys.argv[1:]:
    st = torch.load(path, map_location="cpu")
    st = st.get("model", st)
    rows = []
    for k in st:
        if not k.endswith(".U"):
            continue
        base = k[:-2]
        U, V = st[base + ".U"].double(), st[base + ".V"].double()
        r = U.shape[0]
        out_ch, in_ch = V.shape[0] // 3, U.shape[1] // 3
        M = V @ U
        U2, V2 = svd_init(to_kernel(M, out_ch, in_ch, "kernel_split"), r, "kernel_split")
        U2f, V2f = svd_init(to_kernel(M.float(), out_ch, in_ch, "kernel_split"), r, "kernel_split")  # as in training
        M2 = V2 @ U2
        M2f = (V2f @ U2f).double()
        b_old, b_new = sgn(V) @ sgn(U), sgn(V2) @ sgn(U2)
        Uc, Vc = U2.clamp(-1, 1), V2.clamp(-1, 1)
        rows.append(dict(
            layer=base, r=r,
            rel_err=((M2 - M).norm() / M.norm()).item(),
            rel_err_f32=((M2f - M).norm() / M.norm()).item(),
            prod_flip=(sgn(M2) != sgn(M)).double().mean().item(),
            prod_flip_f32=(sgn(M2f) != sgn(M)).double().mean().item(),
            min_abs=M.abs().min().item(),
            sep_change=((b_new - b_old).norm() / b_old.norm()).item(),
            clip_frac=((U2.abs() > 1).double().sum() + (V2.abs() > 1).double().sum()).item() / (U2.numel() + V2.numel()),
            clip_err=((Vc @ Uc - M).norm() / M.norm()).item()))
    print(f"== {path}")
    print(f"{'layer':18s} {'r':>4s} {'rel_err64':>9s} {'rel_err32':>9s} {'flip64':>7s} {'flip32':>8s} "
          f"{'min|VU|':>8s} {'sep_chg':>7s} {'clip%':>6s} {'clip_err':>8s}")
    for d in rows:
        print(f"{d['layer']:18s} {d['r']:4d} {d['rel_err']:9.1e} {d['rel_err_f32']:9.1e} {d['prod_flip']:7.0e} "
              f"{d['prod_flip_f32']:8.1e} {d['min_abs']:8.1e} {d['sep_change']:7.3f} {100 * d['clip_frac']:6.2f} "
              f"{d['clip_err']:8.3f}")
