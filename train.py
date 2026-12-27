"""Plain (centralized, no FL) CIFAR training for the ResNet-18 in model.py. One run = one call.

Usage:  python train.py                                    # full precision, full rank, SGD
        python train.py --ratio 0.2                        # full precision, low rank (0.2x)
        python train.py --binary wa --optimizer adam --lr 0.002 --weight_decay 0                 # binary, full rank
        python train.py --binary wa --ratio 0.8 --optimizer adam --lr 0.002 --weight_decay 0     # binary, low rank

Staged pipeline (each stage starts from the previous checkpoint, the FP 1x model is the teacher):
        python train.py --save fp_1x.pt
        python train.py --ratio 0.8 --binary w  --init_from fp_1x.pt --teacher fp_1x.pt --save w_08.pt  [adam flags]
        python train.py --ratio 0.8 --binary wa --init_from w_08.pt  --teacher fp_1x.pt --save wa_08.pt [adam flags]

Many runs at once: see sweep.py. Each run appends one line (its settings + best/final accuracy) to --results.
"""
import argparse
import itertools
import json
import os
import time

import torch
import torch.nn as nn

from binary import clip_latent_weights
from compute import cost, ops_factor
from data import NUM_CLASSES, GPULoader, download
from distill import BlockOutputs, feature_loss, kd_loss, load_teacher
from exits import costs_up_to_exits, early_exit_table
from littlebit import conv_bits_per_weight
from lowrank import (factor_stats, fit_binary_factors, init_from_checkpoint, lowrank_params, rank_scales,
                     recalibrate_bn, svd_refresh, balance_refresh, ortho_refresh, orth_penalty, riemannian_grads, rbnn_refresh)
from model import ResNet18

parser = argparse.ArgumentParser()
# --- what to compress (binary.py, lowrank.py) ---
parser.add_argument("--binary", choices=["none", "w", "wa"], default="none",
                    help="none = full precision, w = binary weights, wa = binary weights + activations")
parser.add_argument("--bin_style", choices=["plus_minus_one", "zero_one"], default="plus_minus_one",
                    help="plus_minus_one = BinaryNet: activations +-1, clip weights; zero_one = old FedHM code: activations {0,1}")
parser.add_argument("--also_binarize", nargs="*", choices=["stem", "shortcut", "fc"], default=[],
                    help="extra layers to binarize besides the 3x3 block convs (default: none, they stay full precision)")
parser.add_argument("--ratio", type=float, default=1.0,
                    help="1.0 = full rank; 0.2 / 0.4 / 0.8 = low-rank model (rank = ratio * channels)")
parser.add_argument("--factorize", action="store_true",
                    help="use the SVD factors U, V even at --ratio 1.0 or above (e.g. 1.0x = full size, but factored); "
                         "without it, --ratio 1.0 is the normal model with no SVD")
parser.add_argument("--factor_shape", choices=["kernel_split", "kernel_full"], default="kernel_split",
                    help="kernel_split = 1x3 then 3x1 conv (FedHM); kernel_full = 3x3 then 1x1 conv")
parser.add_argument("--lowrank_bin", choices=["separate", "product"], default="separate",
                    help="separate = sign(V) sign(U); product = sign(V U)")
parser.add_argument("--weight_scale", choices=["none", "channel"], default="none",
                    help="channel = XNOR-Net scale mean|w| per output channel / per rank component (binary.py)")
parser.add_argument("--block", choices=["standard", "bireal"], default="standard",
                    help="bireal = Bi-Real Net block: a shortcut around every conv, real-valued main path (model.py)")
# --- less inference compute (ideas.md; compute.py counts the effect) ---
parser.add_argument("--shortcut", choices=["conv", "pool"], default="conv",
                    help="pool = shortcuts without weights: average pool + repeated channels (model.py)")
parser.add_argument("--lowrank_mid", choices=["none", "binary"], default="none",
                    help="binary = BatchNorm + sign between the U and V convs, so both are true binary convs "
                         "(needs --binary wa and --lowrank_bin separate; lowrank.py)")
parser.add_argument("--quant8", nargs="*", choices=["stem", "fc"], default=[],
                    help="layers that get 8-bit weights instead of 32-bit (quant.py)")
parser.add_argument("--lowrank_first_block", action="store_true",
                    help="make the first block (layer1, block 0) low rank too; it is kept full rank by default")
parser.add_argument("--stem_stride", type=int, default=1,
                    help="2 = the stem halves the image, every later layer has 4x fewer positions")
parser.add_argument("--width", type=float, default=1.0, help="channel multiplier (1.0 = 64, 128, 256, 512)")
parser.add_argument("--fc", choices=["linear", "littlebit"], default="linear",
                    help="littlebit = the fc as binary low-rank factors with learned scales (littlebit.py)")
parser.add_argument("--fc_rank", type=int, default=25,
                    help="with --fc littlebit: rank of each path; for CIFAR-100, 25 = 1 bit per weight, 7 = 0.55")
parser.add_argument("--fc_no_residual", action="store_true", help="with --fc littlebit: only the primary path")
parser.add_argument("--exits", action="store_true",
                    help="early exits: classifiers after layer2 and layer3; easy images stop there (exits.py)")
parser.add_argument("--exit_weight", type=float, default=1.0,
                    help="with --exits: loss = final loss + exit_weight x (sum of the two exits' losses)")
parser.add_argument("--rank_scale", action="store_true",
                    help="one learned scale per rank component: weight = sign(V) diag(scale) sign(U) (lowrank.py)")
parser.add_argument("--rank_l1", type=float, default=0.0,
                    help="with --rank_scale: L1 penalty on the scales, pushes unimportant components to 0")
parser.add_argument("--fit_binary_init", type=int, default=0,
                    help="N > 0: before training, N steps per layer that fit sign(V) sign(U) to the starting "
                         "weight (binary-aware init, lowrank.py); use with --init_from")
parser.add_argument("--svd_refresh_every", type=int, default=0,
                    help="every N epochs do --refresh (like the FedHM server's re-split); 0 = never")
parser.add_argument("--svd_refresh_every_steps", type=int, default=0,
                    help="every N training steps do --refresh instead (391 steps = 1 epoch at batch 128); 0 = never")
parser.add_argument("--refresh", choices=["svd_and_adam", "svd_only", "adam_only", "balance_and_adam", "balance_only", "ortho_and_adam",
                             "rbnn_and_adam"],
                    default="svd_and_adam",
                    help="svd_and_adam = re-split V@U by SVD and reset U,V's Adam state; svd_only = keep Adam state; "
                         "adam_only = no SVD, only reset U,V's Adam state (to separate the two effects); "
                         "balance_and_adam / balance_only = rescale each component so |v_k| = |u_k| (no rotation, "
                         "binary weights unchanged in both modes), with / without the Adam reset; "
                         "rbnn_and_adam = SVD, then rotate U, V towards their signs (lowrank.rbnn_refresh, separate mode)")
parser.add_argument("--keep_residual", action="store_true",
                    help="keep the components the SVD dropped (frozen), so every refresh re-picks the top r from "
                         "V@U + dropped part, instead of only re-splitting V@U (lowrank.py)")
parser.add_argument("--factor_stats_every", type=int, default=0,
                    help="N > 0: also measure the U, V drift (lowrank.factor_stats) every N training steps; it is "
                         "always measured once per epoch, just before the refresh")
parser.add_argument("--orth_penalty", type=float, default=0.0,
                    help="weight of lowrank.orth_penalty (squared cosine between components of U and of V) in the loss")
parser.add_argument("--refresh_until_epoch", type=int, default=0,
                    help="N > 0: refresh only during the first N epochs, then never again; 0 = the whole run")
parser.add_argument("--refresh_warmup", type=int, default=0,
                    help="N > 0: after each refresh, ramp the learning rate from ~0 back to normal over N steps "
                         "(ReLoRA), so the optimizer restarting from zero memory does not take full-size steps")
parser.add_argument("--adam_keep", type=float, default=0.0,
                    help="at a refresh, keep this fraction of U, V's Adam memory (largest |momentum| entries, e.g. "
                         "0.01) and zero the rest, instead of wiping all of it (ReLoRA); use with --refresh_warmup")
parser.add_argument("--riemannian", action="store_true",
                    help="scale U, V's gradients by the other factor's inverse r x r Gram (lowrank.riemannian_grads)")
parser.add_argument("--recal_bn", action="store_true",
                    help="after each refresh, recompute BatchNorm running stats on 50 training batches")
parser.add_argument("--conv_bpw", type=float, default=0,
                    help="> 0: the 3x3 convs in all blocks as LittleBit layers with about this many bits per weight, "
                         "e.g. 1.0 or 0.55 (littlebit.py); needs --init_from; uses --factor_shape")
parser.add_argument("--conv_no_residual", action="store_true", help="with --conv_bpw: only the primary path")
parser.add_argument("--freeze_backbone", action="store_true",
                    help="train only the fc; everything before it stays exactly as in --init_from (BatchNorm too)")
# --- where to start from / what to learn from (lowrank.py, distill.py) ---
parser.add_argument("--init_from", default=None,
                    help="checkpoint (from --save) to start from: full-rank -> SVD of its weights; low-rank -> its U, V")
parser.add_argument("--teacher", default=None,
                    help="full-precision full-rank checkpoint to distill from (see distill.py); off if not given")
parser.add_argument("--kd_alpha", type=float, default=0.9, help="weight of the teacher term (1 - alpha on the labels)")
parser.add_argument("--kd_temp", type=float, default=4.0, help="softmax temperature for distillation")
parser.add_argument("--kd_inter", type=float, default=0.0,
                    help="with --teacher: weight of the MSE between student and teacher block outputs (LittleBit: 10)")
# --- training ---
parser.add_argument("--dataset", choices=["cifar100", "cifar10"], default="cifar100")
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
parser.add_argument("--lr", type=float, default=0.1)
parser.add_argument("--weight_decay", type=float, default=5e-4)
parser.add_argument("--label_smoothing", type=float, default=0.0)
parser.add_argument("--amp", action="store_true", help="bfloat16 autocast: about 2x faster on an L40S")
parser.add_argument("--seed", type=int, default=0)
# --- bookkeeping ---
parser.add_argument("--name", default="run", help="run name, written to the results file")
parser.add_argument("--results", default="runs/results.jsonl", help="one JSON line per finished run is appended here")
parser.add_argument("--save", default=None, help="save the final model's state_dict to this path")
parser.add_argument("--data_dir", default="./data")
parser.add_argument("--wandb", action="store_true",
                    help="also log to Weights & Biases (run `wandb login` once, or set WANDB_MODE=offline)")
parser.add_argument("--wandb_project", default="lowrank-bnn")
parser.add_argument("--wandb_group", default=None, help="groups runs in the W&B page; sweep.py sets it to the stage")
args = parser.parse_args()
if args.fc == "littlebit" and ("fc" in args.quant8 or "fc" in args.also_binarize):
    parser.error("--fc littlebit cannot be combined with --quant8 fc or --also_binarize fc")
if args.conv_bpw and (not args.init_from or args.binary != "none" or args.ratio != 1 or args.factorize):
    parser.error("--conv_bpw needs --init_from, and does not combine with --binary, --ratio or --factorize")
if args.kd_inter and not args.teacher:
    parser.error("--kd_inter needs --teacher")
if args.freeze_backbone and (not args.init_from or args.exits):
    parser.error("--freeze_backbone needs --init_from, and does not work with --exits")
print(args)

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = NUM_CLASSES[args.dataset]

# ---------------- data (data.py) ----------------
download(args.dataset, args.data_dir)
train_loader = GPULoader(args.dataset, args.data_dir, True, args.batch_size, device)
test_loader = GPULoader(args.dataset, args.data_dir, False, 1000, device)

# ---------------- model / optimizer ----------------
model = ResNet18(num_classes=num_classes, binary=args.binary, style=args.bin_style, also_binarize=args.also_binarize,
                 ratio=args.ratio, factor_shape=args.factor_shape, lowrank_bin=args.lowrank_bin,
                 weight_scale=args.weight_scale, block=args.block, factorize=args.factorize,
                 keep_residual=args.keep_residual, lowrank_mid=args.lowrank_mid, rank_scale=args.rank_scale,
                 shortcut=args.shortcut, quant8=args.quant8, lowrank_first_block=args.lowrank_first_block,
                 stem_stride=args.stem_stride, width=args.width, exits=args.exits,
                 fc=args.fc, fc_rank=args.fc_rank, fc_residual=not args.fc_no_residual,
                 conv_bpw=args.conv_bpw, conv_residual=not args.conv_no_residual).to(device)
n_params = sum(p.numel() for p in model.parameters())
compute = cost(model)  # compute.py
print(f"params: {n_params:,} | multiply-adds {compute['macs'] / 1e6:.1f} M | OPs {compute['ops'] / 1e6:.2f} M | "
      f"bit-operations {compute['bops'] / 1e9:.3f} G | size {compute['size_mb']:.2f} MB")
if args.wandb:
    import wandb  # only needed with --wandb
    wandb.init(project=args.wandb_project, group=args.wandb_group, name=args.name,
               config={**vars(args), "params": n_params, **{k: compute[k] for k in ["macs", "ops", "bops", "size_mb"]}})
    wandb.define_metric("epoch")
    wandb.define_metric("*", step_metric="epoch")  # x-axis of every chart


def log_wandb(prefix, values):
    """Log {prefix/key: value} at the current training step (calls at the same step are merged); no-op without --wandb.
    The charts' x-axis is epoch = step / steps_per_epoch, so measurements inside an epoch get e.g. 0.51."""
    if args.wandb:
        wandb.log({"epoch": step / steps_per_epoch, **{f"{prefix}/{k}": v for k, v in values.items()}}, step=step)


if args.init_from:
    missing = init_from_checkpoint(model, torch.load(args.init_from, map_location=device))
    print(f"initialized from {args.init_from}")
    if missing:
        print(f"  WARNING: not in the checkpoint, left at random init: {missing}")
if args.fit_binary_init:
    before, after = fit_binary_factors(model, args.fit_binary_init)
    print(f"binary-aware init: relative error of sign(V) sign(U) {before:.3f} -> {after:.3f}")
if args.bin_style == "plus_minus_one":
    clip_latent_weights(model)  # start inside [-1, 1] too

fc_bpw = model.fc.bits_per_weight() if args.fc == "littlebit" else None
if fc_bpw:
    print(f"LittleBit fc: rank {args.fc_rank} x {len(model.fc.paths)} path(s), {fc_bpw:.2f} bits per weight")
conv_bits = conv_bits_per_weight(model)
if conv_bits:
    print(f"LittleBit convs: {conv_bits:.2f} bits per weight on average")
if args.freeze_backbone:
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")
trained = [p for p in model.parameters() if p.requires_grad]

if args.optimizer == "sgd":
    optimizer = torch.optim.SGD(trained, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
else:
    optimizer = torch.optim.Adam(trained, lr=args.lr, weight_decay=args.weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
teacher = load_teacher(args.teacher, num_classes, device) if args.teacher else None

if args.kd_inter:
    student_blocks, teacher_blocks = BlockOutputs(model), BlockOutputs(teacher)


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.amp and device == "cuda")


drift = []      # lowrank.factor_stats, one entry per measurement; saved in the results line
step = 0        # training steps so far
last_refresh = None  # step of the last refresh (for --refresh_warmup)
refreshes = []  # the refreshes of the current epoch: what each changed ({} for adam_only), for the epoch line
steps_per_epoch = -(-len(train_loader) // args.batch_size)
refresh_steps = args.svd_refresh_every_steps or args.svd_refresh_every * steps_per_epoch  # 0 = never


def log_drift(epoch):
    stats = factor_stats(model)
    if stats:
        drift.append({"epoch": epoch, "step": step, **stats})
        log_wandb("drift", stats)
    return stats


def refresh(epoch):
    """--refresh on every LowRankConv (lowrank.svd_refresh), right after measuring the drift it undoes."""
    global last_refresh
    last_refresh = step
    log_drift(epoch)
    if args.refresh == "adam_only":
        params = lowrank_params(model)
        refreshes.append({})
    else:
        fn = {"balance": balance_refresh, "ortho": ortho_refresh, "rbnn": rbnn_refresh}.get(args.refresh.split("_")[0],
                                                                                        svd_refresh)
        params, changed = fn(model)
        if drift:
            drift[-1].update(changed)  # what the refresh changed, next to the drift it undid
        refreshes.append(changed)
        log_wandb("refresh", changed)
    if args.refresh not in ("svd_only", "balance_only"):
        for p in params:
            st = optimizer.state.get(p, {})
            if args.adam_keep and "exp_avg" in st:  # ReLoRA: keep the largest few % of Adam's memory, zero the rest
                m = st["exp_avg"]
                k = max(1, int(args.adam_keep * m.numel()))
                keep = m.abs() >= m.abs().flatten().topk(k).values[-1]  # same entries for both moments
                st["exp_avg"].mul_(keep)
                st["exp_avg_sq"].mul_(keep)
            else:
                optimizer.state.pop(p, None)  # forget U, V's Adam state (momentum and step size)
    if args.bin_style == "plus_minus_one":
        clip_latent_weights(model)


def train_one_epoch(epoch):
    global step
    model.train(not args.freeze_backbone)  # frozen: BatchNorm keeps the checkpoint's statistics
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in train_loader:
        with autocast():
            outs = model(x, all_exits=True)  # [final], or [exit after layer2, exit after layer3, final]
            out = outs[-1]
            if teacher is None:
                losses = [criterion(o, y) for o in outs]
            else:
                with torch.no_grad():
                    teacher_out = teacher(x)
                losses = [kd_loss(o, teacher_out, y, criterion, args.kd_alpha, args.kd_temp) for o in outs]
            loss = losses[-1] + args.exit_weight * sum(losses[:-1])  # the sum is 0 without --exits
            if args.kd_inter:
                loss = loss + args.kd_inter * feature_loss(student_blocks, teacher_blocks)
            if args.orth_penalty:
                loss = loss + args.orth_penalty * orth_penalty(model)
            if args.rank_l1:
                loss = loss + args.rank_l1 * sum(s.abs().sum() for s in rank_scales(model))
        optimizer.zero_grad()
        loss.backward()
        if args.riemannian:
            riemannian_grads(model)
        # --refresh_warmup: LR factor (k+1)/N for the k-th step after a refresh, then 1
        warm = min(1.0, (step - last_refresh + 1) / args.refresh_warmup) if args.refresh_warmup and last_refresh is not None else 1.0
        for g in optimizer.param_groups:
            g["lr"] *= warm
        optimizer.step()
        for g in optimizer.param_groups:
            g["lr"] /= warm  # put it back, the cosine schedule works on the normal LR
        if args.bin_style == "plus_minus_one":
            clip_latent_weights(model)  # no-op unless the model has binary convs
        step += 1
        if refresh_steps and step % refresh_steps == 0 and (not args.refresh_until_epoch or epoch <= args.refresh_until_epoch):
            refresh(epoch)  # also logs the drift
        elif args.factor_stats_every and step % args.factor_stats_every == 0:
            log_drift(epoch)
        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, 100 * correct / seen


@torch.no_grad()
def evaluate(net):
    net.eval()
    correct = 0
    for x, y in test_loader:
        with autocast():
            correct += (net(x).argmax(1) == y).sum().item()
    return 100 * correct / len(test_loader)


# ---------------- loop ----------------
if teacher is not None:
    print(f"teacher {args.teacher}: test {evaluate(teacher):.2f} (alpha {args.kd_alpha}, T {args.kd_temp})")
best, best_epoch, run_start = 0.0, 0, time.time()
start_acc = None
if args.init_from:
    if conv_bits:  # the init changes the convs' outputs, so the checkpoint's BatchNorm statistics no longer fit
        with autocast():
            recalibrate_bn(model, itertools.islice((x for x, _ in train_loader), 50))
    start_acc = evaluate(model)
    print(f"test before training: {start_acc:.2f}")
    log_wandb("test", {"acc": start_acc})
log_drift(0)  # the start (all 0 after an SVD split, unless --fit_binary_init moved U, V)
for epoch in range(1, args.epochs + 1):
    start = time.time()
    refreshes.clear()
    train_loss, train_acc = train_one_epoch(epoch)  # refreshes inside, after every refresh_steps steps
    if not drift or drift[-1]["step"] != step:
        log_drift(epoch)  # drift at the end of the epoch (already logged if a refresh happened at this step)
    stats = drift[-1] if drift else {}  # before the refresh, if one happened at the last step
    drift_text = f" | orth U {stats['orth_U']:.3f} V {stats['orth_V']:.3f} bal {stats['balance']:.3f}" if stats else ""
    if refreshes and refreshes[0]:
        binary_change = sum(c["binary_change"] for c in refreshes) / len(refreshes)
        kept = sum(c["kept"] for c in refreshes) / len(refreshes)
        drift_text += f" | {len(refreshes)} refresh(es): binary change {binary_change:.3f} kept {kept:.3f}"
    # once per epoch that had a refresh, before evaluating (the running stats only matter for the test)
    if args.recal_bn and refreshes:
        with autocast():
            recalibrate_bn(model, itertools.islice((x for x, _ in train_loader), 50))
    test_acc = evaluate(model)
    lr = optimizer.param_groups[0]["lr"]  # the lr this epoch used (the line printed below shows the next epoch's)
    scheduler.step()
    if test_acc > best:
        best, best_epoch = test_acc, epoch
    print(f"epoch {epoch:3d} | lr {optimizer.param_groups[0]['lr']:.5f} | loss {train_loss:.3f} | "
          f"train {train_acc:5.2f} | test {test_acc:5.2f} | best {best:5.2f} | {time.time() - start:.0f}s{drift_text}",
          flush=True)
    log_wandb("train", {"loss": train_loss, "acc": train_acc, "lr": lr})
    log_wandb("test", {"acc": test_acc, "best": best})

minutes = (time.time() - run_start) / 60
print(f"final test {test_acc:.2f} | best test {best:.2f} (epoch {best_epoch}) | {minutes:.0f} min")
if args.rank_scale:
    scales = torch.cat([s.detach().abs() for s in rank_scales(model)])
    print(f"rank components with |scale| < 0.01: {(scales < 0.01).sum().item()} of {len(scales)}")


@torch.no_grad()
def early_exit_report():
    """Accuracy of each exit alone, then accuracy vs average OPs for every threshold (exits.py)."""
    model.eval()
    probs, labels = [[], [], []], []
    for x, y in test_loader:
        with autocast():
            outs = model(x, all_exits=True)
        for k, o in enumerate(outs):
            probs[k].append(o.float().softmax(1))
        labels.append(y)
    probs, labels = [torch.cat(p) for p in probs], torch.cat(labels)
    costs = costs_up_to_exits(compute["rows"], ops_factor)
    for name, p, c in zip(["after layer2", "after layer3", "final"], probs, costs):
        print(f"exit {name:<13}: test {100 * (p.argmax(1) == labels).float().mean().item():5.2f} | OPs {c / 1e6:.2f} M")
    table = early_exit_table(probs, labels, costs)
    print("threshold | test acc | average OPs | % stopped after layer2 / layer3 / final")
    for r in table:
        print(f"{r['threshold']:9.2f} | {r['acc']:8.2f} | {r['ops'] / 1e6:9.2f} M | "
              + " / ".join(f"{f:5.1f}" for f in r["stopped"]))
    return table


exit_table = early_exit_report() if args.exits else None
if args.save:
    torch.save(model.state_dict(), args.save)
    print(f"saved to {args.save}")

os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
with open(args.results, "a") as f:
    f.write(json.dumps({**vars(args), "params": n_params, "best": best, "best_epoch": best_epoch,
                        "final": test_acc, "start": start_acc, "fc_bpw": fc_bpw, "conv_bits": conv_bits, "minutes": round(minutes, 1),
                        "macs": compute["macs"], "ops": compute["ops"], "bops": compute["bops"],
                        "size_mb": round(compute["size_mb"], 3), "early_exit": exit_table, "drift": drift}) + "\n")

if args.wandb:
    wandb.summary.update({"best": best, "best_epoch": best_epoch, "final": test_acc, "minutes": round(minutes, 1)})
    if exit_table:
        columns = ["threshold", "acc", "ops"]
        wandb.log({"early_exit": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in exit_table])})
    wandb.finish()
