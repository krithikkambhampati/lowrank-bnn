"""Run many train.py runs on one GPU, many at the same time.

Each stage adds one thing on top of the previous ones. All runs of the chosen stages go into one queue
(in stage order). A run starts as soon as a slot is free (--parallel at a time) AND the checkpoints it needs
exist (e.g. stage 6 needs runs/fp_1x.pt, so it waits until stage 1's run has finished; stages 2-5 don't
need anything and start right away). Edit STAGES below to change what runs.

Every run writes   runs/<name>.log   (its full output)
                   runs/<name>.pt    (final weights)
                   one line in runs/results.jsonl (settings + best/final accuracy)
A run whose name is already in results.jsonl is skipped, so you can stop and restart the sweep at any time.

Usage:
    python sweep.py --list                             # show the stages and how many runs each has
    python sweep.py --stages 1 2 3 4 5 --parallel 6    # run those stages
    python sweep.py --stages 5 --dry                   # only print the commands
    python sweep.py --summary                          # table of all finished runs
    python sweep.py --stages 14 --gpus 1,2 --parallel 8  # spread the runs over GPUs 1 and 2
    python sweep.py --stages 21 --wandb                # also log every run to Weights & Biases, grouped by stage
"""
import argparse
import json
import os
import subprocess
import sys
import time

from data import download

RUNS = "runs"
ADAM = "--optimizer adam --lr 0.002 --weight_decay 0"  # recipe of the old binary runs; SGD default for FP
RATIOS = ["0.2", "0.4", "0.8"]
STYLES = ["plus_minus_one", "zero_one"]
STYLE = "plus_minus_one"  # style used from stage 4 on; set it to the winner of stage 3


def ckpt(name):
    return f"{RUNS}/{name}.pt"


# pieces shared by the new stages (14 on)
INIT = f"--init_from {ckpt('fp_1x')}"
KD = f"--teacher {ckpt('fp_1x')}"
ALL4 = "--shortcut pool --lowrank_mid binary --quant8 stem fc --lowrank_first_block"  # the four compute ideas
COMPUTE_IDEAS = [("poolsc", "--shortcut pool"), ("midbin", "--lowrank_mid binary"), ("q8", "--quant8 stem fc"),
                 ("firstblock", "--lowrank_first_block"), ("all4", ALL4),
                 ("all4_stride2_w1.5", f"{ALL4} --stem_stride 2 --width 1.5"), ("rankscale", "--rank_scale"),
                 ("exits", "--exits")]
STAGED_IDEAS = [("poolsc", "--shortcut pool"), ("all4", ALL4)]


def bnn(r):     # BNN (binary weights + activations), low rank r
    return f"--binary wa --bin_style {STYLE} --ratio {r}"


def w_only(r):  # binary weights only, low rank r (staged step 1)
    return f"--binary w --bin_style {STYLE} --ratio {r}"


# stage number -> (what it adds, {run name: extra train.py flags})
STAGES = {
    1: ("full-precision 1x baseline (also the SVD source and teacher for later stages)",
        {"fp_1x": ""}),
    2: ("full precision, low rank",
        {f"fp_r{r}": f"--ratio {r}" for r in RATIOS}),
    3: ("binary, full rank: weights only vs weights+activations, both styles",
        {f"{b}_{s}_1x": f"--binary {b} --bin_style {s} {ADAM}" for b in ["w", "wa"] for s in STYLES}),
    4: ("which extra layers to binarize (binary 1x)",
        {f"wa_1x_bin_{'_'.join(layers)}": f"--binary wa --bin_style {STYLE} --also_binarize {' '.join(layers)} {ADAM}"
         for layers in [["shortcut"], ["fc"], ["shortcut", "fc"]]}),
    5: ("binary + low rank: separate vs product, both styles",
        {f"wa_{s}_r{r}_{m}": f"--binary wa --bin_style {s} --ratio {r} --lowrank_bin {m} {ADAM}"
         for s in STYLES for r in RATIOS for m in ["separate", "product"]}),
    6: ("binary low rank, starting from the SVD of the trained FP model and/or distilling from it",
        {f"wa_r{r}_{tag}": f"--binary wa --bin_style {STYLE} --ratio {r} {flags} {ADAM}"
         for r in RATIOS for tag, flags in [("init", f"--init_from {ckpt('fp_1x')}"),
                                            ("kd", f"--teacher {ckpt('fp_1x')}"),
                                            ("init_kd", f"--init_from {ckpt('fp_1x')} --teacher {ckpt('fp_1x')}")]}),
    7: ("staged, step 1: binary weights only (init + teacher from FP 1x)",
        {f"w_r{r}_init_kd": f"--binary w --bin_style {STYLE} --ratio {r} --init_from {ckpt('fp_1x')} "
                            f"--teacher {ckpt('fp_1x')} {ADAM}" for r in RATIOS}),
    8: ("staged, step 2: binary weights+activations, starting from step 1",
        {f"wa_r{r}_staged_kd": f"--binary wa --bin_style {STYLE} --ratio {r} --init_from {ckpt(f'w_r{r}_init_kd')} "
                               f"--teacher {ckpt('fp_1x')} {ADAM}" for r in RATIOS}),
    9: ("SVD refresh every epoch (FedHM re-split), separate vs product",
        {f"wa_r{r}_{m}_refresh1": f"--binary wa --bin_style {STYLE} --ratio {r} --lowrank_bin {m} "
                                  f"--svd_refresh_every 1 {ADAM}" for r in RATIOS for m in ["separate", "product"]}),
    10: ("fair refresh: BN recalibrated after each refresh, and SVD vs Adam reset separated (compare with stage 9)",
         {"wa_r0.2_separate_refresh1_recal": f"--binary wa --bin_style {STYLE} --ratio 0.2 --lowrank_bin separate "
                                             f"--svd_refresh_every 1 --recal_bn {ADAM}",
          "wa_r0.8_separate_refresh1_recal": f"--binary wa --bin_style {STYLE} --ratio 0.8 --lowrank_bin separate "
                                             f"--svd_refresh_every 1 --recal_bn {ADAM}",
          "wa_r0.2_separate_adamonly1": f"--binary wa --bin_style {STYLE} --ratio 0.2 --lowrank_bin separate "
                                        f"--svd_refresh_every 1 --refresh adam_only {ADAM}",
          "wa_r0.2_product_adamonly1": f"--binary wa --bin_style {STYLE} --ratio 0.2 --lowrank_bin product "
                                       f"--svd_refresh_every 1 --refresh adam_only {ADAM}",
          "wa_r0.2_product_svdonly1": f"--binary wa --bin_style {STYLE} --ratio 0.2 --lowrank_bin product "
                                      f"--svd_refresh_every 1 --refresh svd_only {ADAM}"}),
    11: ("XNOR-Net per-channel / per-rank-component weight scale (compare with stages 5 and 6)",
         {"wa_r0.2_scale": f"--binary wa --bin_style {STYLE} --ratio 0.2 --weight_scale channel {ADAM}",
          "wa_r0.2_kd_scale": f"--binary wa --bin_style {STYLE} --ratio 0.2 --weight_scale channel "
                              f"--teacher {ckpt('fp_1x')} {ADAM}"}),
    12: ("Bi-Real block: real-valued main path (compare with stages 3, 5, 6, 7)",
         {"wa_1x_bireal": f"--binary wa --bin_style {STYLE} --block bireal {ADAM}",
          "wa_r0.2_bireal": f"--binary wa --bin_style {STYLE} --ratio 0.2 --block bireal {ADAM}",
          "wa_r0.2_kd_bireal": f"--binary wa --bin_style {STYLE} --ratio 0.2 --block bireal "
                               f"--teacher {ckpt('fp_1x')} {ADAM}",
          "w_r0.2_init_kd_bireal": f"--binary w --bin_style {STYLE} --ratio 0.2 --block bireal "
                                   f"--init_from {ckpt('fp_1x')} --teacher {ckpt('fp_1x')} {ADAM}"}),
    13: ("Bi-Real staged, step 2 (compare with stage 8)",
         {"wa_r0.2_staged_kd_bireal": f"--binary wa --bin_style {STYLE} --ratio 0.2 --block bireal "
                                      f"--init_from {ckpt('w_r0.2_init_kd_bireal')} --teacher {ckpt('fp_1x')} {ADAM}"}),
    # ---------------- new variations (2026-11-17), see ideas.md; every low-rank run at 0.2x, 0.4x and 0.8x ----------
    14: ("less compute, one idea at a time, BNN + KD (compare with wa_r*_kd)",
         {f"wa_r{r}_kd_{tag}": f"{bnn(r)} {KD} {flags} {ADAM}" for r in RATIOS for tag, flags in COMPUTE_IDEAS}),
    15: ("binary-aware init, alone (compare with wa_r*_init_kd) and in staged training (compare with stages 7, 8)",
         {**{f"wa_r{r}_init_kd_fit": f"{bnn(r)} {INIT} --fit_binary_init 200 {KD} {ADAM}" for r in RATIOS},
          **{f"w_r{r}_init_kd_fit": f"{w_only(r)} {INIT} --fit_binary_init 200 {KD} {ADAM}" for r in RATIOS},
          **{f"wa_r{r}_staged_kd_fit": f"{bnn(r)} --init_from {ckpt(f'w_r{r}_init_kd_fit')} {KD} {ADAM}"
             for r in RATIOS}}),
    16: ("supervisor: factorized 1.0x, and FP refresh that considers the dropped components (FP recipe, SGD)",
         {"fp_r1.0_factorized": "--ratio 1.0 --factorize",
          "fp_r1.0_factorized_kfull": "--ratio 1.0 --factorize --factor_shape kernel_full",
          **{f"fp_r{r}_init{tag}": f"--ratio {r} {INIT} {flags}" for r in RATIOS
             for tag, flags in [("", ""),
                                ("_refresh1", "--svd_refresh_every 1 --recal_bn"),
                                ("_refresh1_resid", "--svd_refresh_every 1 --recal_bn --keep_residual")]}}),
    17: ("supervisor: BNN refresh with and without the dropped components (compare with wa_r*_init_kd)",
         {f"wa_r{r}_init_kd_refresh1{tag}": f"{bnn(r)} {INIT} {KD} --svd_refresh_every 1 --recal_bn {flags} {ADAM}"
          for r in RATIOS for tag, flags in [("", ""), ("_resid", "--keep_residual")]}),
    18: ("compute ideas inside staged training (compare with wa_r*_staged_kd), and one more stage: binary middle",
         {**{f"w_r{r}_init_kd_{tag}": f"{w_only(r)} {INIT} {KD} {flags} {ADAM}"  # --lowrank_mid only acts in wa
             for r in RATIOS for tag, flags in STAGED_IDEAS},
          **{f"wa_r{r}_staged_kd_{tag}": f"{bnn(r)} --init_from {ckpt(f'w_r{r}_init_kd_{tag}')} {KD} {flags} {ADAM}"
             for r in RATIOS for tag, flags in STAGED_IDEAS},
          **{f"wa_r{r}_staged_kd_all4_exits": f"{bnn(r)} --init_from {ckpt(f'w_r{r}_init_kd_all4')} {KD} {ALL4} "
                                              f"--exits {ADAM}" for r in RATIOS},
          **{f"wa_r{r}_staged_kd_then_midbin": f"{bnn(r)} --init_from {ckpt(f'wa_r{r}_staged_kd')} {KD} "
                                               f"--lowrank_mid binary {ADAM}" for r in RATIOS}}),
    19: ("early exits: lighter exit loss, and FP 1x with exits as the full-precision reference",
         {**{f"wa_r{r}_kd_exits_w0.3": f"{bnn(r)} {KD} --exits --exit_weight 0.3 {ADAM}" for r in RATIOS},
          "fp_1x_exits": "--exits"}),
    20: ("rank scale with pruning, rank scale + binary middle, and all four ideas with 1.5x width",
         {f"wa_r{r}_kd_{tag}": f"{bnn(r)} {KD} {flags} {ADAM}" for r in RATIOS
          for tag, flags in [("rankscale_l1", "--rank_scale --rank_l1 1e-4"),
                             ("midbin_rankscale", "--lowrank_mid binary --rank_scale"),
                             ("all4_w1.5", f"{ALL4} --width 1.5")]}),
    21: ("refresh every k steps (50, 200 steps; 1, 5, 25 epochs = 391, 1955, 9775 steps) vs never, FP and BNN 0.2x; "
         "U, V drift measured every 50 steps for the orthogonality graph",
         {f"{kind}_every{tag}": f"{flags} {INIT} --factor_stats_every 50{refresh}"
          for kind, flags in [("fp_r0.2_init", "--ratio 0.2"), ("wa_r0.2_init_kd", f"{bnn('0.2')} {KD} {ADAM}")]
          for tag, refresh in [("_never", ""), ("50s", " --svd_refresh_every_steps 50 --recal_bn"),
                               ("200s", " --svd_refresh_every_steps 200 --recal_bn"),
                               ("1ep", " --svd_refresh_every 1 --recal_bn"), ("5ep", " --svd_refresh_every 5 --recal_bn"),
                               ("25ep", " --svd_refresh_every 25 --recal_bn")]}),
    23: ("stage 21 for BNN product mode (sign(V @ U) as one binary conv): refresh every k steps vs never, 0.2x",
         {f"wa_r0.2_product_init_kd_every{tag}": f"{bnn('0.2')} --lowrank_bin product {KD} {ADAM} {INIT} "
                                                 f"--factor_stats_every 50{refresh}"
          for tag, refresh in [("_never", ""), ("50s", " --svd_refresh_every_steps 50 --recal_bn"),
                               ("200s", " --svd_refresh_every_steps 200 --recal_bn"),
                               ("1ep", " --svd_refresh_every 1 --recal_bn"), ("5ep", " --svd_refresh_every 5 --recal_bn"),
                               ("25ep", " --svd_refresh_every 25 --recal_bn")]}),
    24: ("stage 23's best (product, refresh every 50 steps) trained for 400 epochs instead of 200",
         {"wa_r0.2_product_init_kd_every50s_400ep": f"{bnn('0.2')} --lowrank_bin product {KD} {ADAM} {INIT} "
                                                    "--factor_stats_every 50 --svd_refresh_every_steps 50 --recal_bn "
                                                    "--epochs 400"}),
    30: ("sami: why refresh helps product and hurts separate (0.2x, refresh every 50 steps). balance = rescale each "
         "component so |v_k| = |u_k|, no rotation, binary weights unchanged in both modes; seed 1 repeats stage 21/23",
         {**{f"wa_r0.2{mode}_init_kd_balance50s": f"{bnn('0.2')}{flag} {KD} {ADAM} {INIT} --factor_stats_every 50 "
                                                  "--svd_refresh_every_steps 50 --refresh balance_and_adam --recal_bn"
             for mode, flag in [("", ""), ("_product", " --lowrank_bin product")]},
          **{f"wa_r0.2_product_init_kd_every{tag}_seed1": f"{bnn('0.2')} --lowrank_bin product {KD} {ADAM} {INIT} "
                                                         f"--factor_stats_every 50 --seed 1{refresh}"
             for tag, refresh in [("_never", ""), ("50s", " --svd_refresh_every_steps 50 --recal_bn")]},
          **{f"fp_r0.2_init_adam_every{tag}": f"--ratio 0.2 {INIT} {ADAM} --factor_stats_every 50{refresh}"
             for tag, refresh in [("_never", ""), ("50s", " --svd_refresh_every_steps 50 --recal_bn")]}}),
    31: ("sami: what in the SVD refresh helps product, and can separate get it without the sign scramble (0.2x)",
         {"wa_r0.2_product_init_kd_ortho50s": f"{bnn('0.2')} --lowrank_bin product {KD} {ADAM} {INIT} "
                                              "--factor_stats_every 50 --svd_refresh_every_steps 50 --refresh ortho_and_adam --recal_bn",
          **{f"wa_r0.2_product_init_kd_sgd_every{tag}": f"{bnn('0.2')} --lowrank_bin product {KD} {INIT} "
                                                       f"--optimizer sgd --lr 0.1 --weight_decay 0 --factor_stats_every 50{refresh}"
             for tag, refresh in [("_never", ""), ("50s", " --svd_refresh_every_steps 50 --recal_bn")]},
          **{f"wa_r0.2{mode}_init_kd_orthpen{lam}": f"{bnn('0.2')}{flag} {KD} {ADAM} {INIT} --factor_stats_every 50 "
                                                   f"--orth_penalty {lam}"
             for mode, flag, lam in [("", "", "1"), ("", "", "10"), ("_product", " --lowrank_bin product", "10")]},
          "wa_r0.2_init_kd_every50s_until10": f"{bnn('0.2')} {KD} {ADAM} {INIT} --factor_stats_every 50 "
                                              "--svd_refresh_every_steps 50 --refresh_until_epoch 10 --recal_bn"}),
    33: ("product only (0.2x, same recipe as stage 23): full-rank BNN baselines (same deployed size as product), "
         "then mixes of refresh timing, orth penalty, keeping 1% of Adam state + LR warm-up after refresh (ReLoRA), Riemannian grads",
         {"wa_1x_kd": f"{bnn('1.0')} {KD} {ADAM}",
          "wa_1x_init_kd": f"{bnn('1.0')} {INIT} {KD} {ADAM}",
          **{f"wa_r0.2_product_init_kd_{tag}": f"{bnn('0.2')} --lowrank_bin product {KD} {ADAM} {INIT} "
                                               f"--factor_stats_every 50 {flags}"
             for tag, flags in [
                 ("every50s_until10", "--svd_refresh_every_steps 50 --recal_bn --refresh_until_epoch 10"),
                 ("every50s_until50", "--svd_refresh_every_steps 50 --recal_bn --refresh_until_epoch 50"),
                 ("every200s_keep1_warm100", "--svd_refresh_every_steps 200 --recal_bn --adam_keep 0.01 "
                                             "--refresh_warmup 100"),
                 ("every200s_warm100", "--svd_refresh_every_steps 200 --recal_bn --refresh_warmup 100"),
                 ("orthpen10_every50s", "--orth_penalty 10 --svd_refresh_every_steps 50 --recal_bn"),
                 ("orthpen10_seed1", "--orth_penalty 10 --seed 1"),
                 ("riem", "--riemannian"),
                 ("riem_every50s", "--riemannian --svd_refresh_every_steps 50 --recal_bn")]}}),
    34: ("separate 0.2x: RBNN-style refresh (SVD, then rotate U, V towards their signs; lowrank.rbnn_refresh). "
         "Compare: no refresh 60.96, plain SVD every 50 steps 58.05, until epoch 10 62.12, staged 69.60",
         {**{f"wa_r0.2_init_kd_rbnn{tag}": f"{bnn('0.2')} {KD} {ADAM} {INIT} --factor_stats_every 50 "
                                          f"--refresh rbnn_and_adam --recal_bn {flags}"
             for tag, flags in [("50s", "--svd_refresh_every_steps 50"),
                                ("50s_until10", "--svd_refresh_every_steps 50 --refresh_until_epoch 10"),
                                ("1ep", "--svd_refresh_every 1")]},
          # staged: step 1 (binary weights, 200 ep) is re-run under a new name because the old w_r0.2_init_kd.pt
          # is gone; step 2 waits for it (sweep.py starts a run only once the checkpoints it needs exist)
          "w_r0.2_init_kd_rerun": f"{w_only('0.2')} {INIT} {KD} {ADAM}",
          "wa_r0.2_staged_kd_rbnn50s_until10": f"{bnn('0.2')} --init_from {ckpt('w_r0.2_init_kd_rerun')} {KD} {ADAM} "
                                               "--factor_stats_every 50 --refresh rbnn_and_adam --recal_bn "
                                               "--svd_refresh_every_steps 50 --refresh_until_epoch 10"}),
    22: ("queued, not run yet: product-mode refresh (does not flip signs) +- residual, with its no-refresh baseline",
         {**{f"wa_r{r}_product_init_kd": f"{bnn(r)} --lowrank_bin product {INIT} {KD} {ADAM}" for r in ["0.2", "0.8"]},
          **{f"wa_r{r}_product_init_kd_refresh{k}{tag}": f"{bnn(r)} --lowrank_bin product {INIT} {KD} "
                                                         f"--svd_refresh_every {k} --recal_bn {flags} {ADAM}"
             for r in ["0.2", "0.8"] for k in [1, 10] for tag, flags in [("", ""), ("_resid", "--keep_residual")]}}),
}


def finished_runs(path):
    """{run name: its results line} for every run already in results.jsonl."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {row["name"]: row for row in rows}


def summary(results):
    rows = finished_runs(results)
    order = [name for _, (_, runs) in sorted(STAGES.items()) for name in runs]
    names = [n for n in order if n in rows] + sorted(n for n in rows if n not in order)
    print(f"{'run':<34}{'best':>7}{'final':>7}{'@ep':>5}{'epochs':>8}{'min':>6}{'params':>12}")
    for n in names:
        r = rows[n]
        print(f"{n:<34}{r['best']:7.2f}{r['final']:7.2f}{r['best_epoch']:5d}{r['epochs']:8d}{r['minutes']:6.0f}"
              f"{r['params']:12,}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stages", type=int, nargs="*", default=[])
    p.add_argument("--parallel", type=int, default=6, help="runs at the same time (on all GPUs together)")
    p.add_argument("--gpus", default=None,
                   help="GPU ids to spread the runs over, e.g. 1,2 (each run goes to the GPU with the fewest runs); "
                        "default: whatever CUDA_VISIBLE_DEVICES says")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--extra", default="--amp", help="flags added to every run (default: bf16 autocast)")
    p.add_argument("--data_dir", default="./data", help="folder that contains (or will contain) cifar-100-python")
    p.add_argument("--wandb", action="store_true", help="log every run to Weights & Biases, grouped by stage")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    results = f"{RUNS}/results.jsonl"

    if args.list:
        for k, (what, runs) in sorted(STAGES.items()):
            print(f"stage {k} ({len(runs):2d} runs): {what}")
        return
    if args.summary:
        summary(results)
        return

    os.makedirs(RUNS, exist_ok=True)
    if not args.dry:
        download("cifar100", args.data_dir)  # once, so parallel runs don't all download at the same time

    done = finished_runs(results)
    queue = [(name, flags) for stage in args.stages for name, flags in STAGES[stage][1].items() if name not in done]
    print(f"{len(queue)} runs to do in stages {args.stages}, up to {args.parallel} at a time")
    if args.dry:
        for name, flags in queue:
            print(command(name, flags, args))
        return

    gpus = args.gpus.split(",") if args.gpus else []
    running, gpu_of, failed = {}, {}, []
    while queue or running:
        for name, proc in list(running.items()):  # collect finished runs
            if proc.poll() is not None:
                del running[name]
                print(f"{time.strftime('%H:%M')} {'done  ' if proc.returncode == 0 else 'FAILED'} {name}", flush=True)
                if proc.returncode != 0:
                    failed.append(name)

        finished = finished_runs(results)  # a run is finished once its results line is written (after its .pt)
        for name, flags in list(queue):  # start every run that has a slot and its checkpoints
            if len(running) >= args.parallel:
                break
            needs = [os.path.basename(t)[:-3] for t in flags.split() if t.endswith(".pt")]  # run names
            if any(n in failed for n in needs):
                queue.remove((name, flags))
                failed.append(name)
                print(f"skip   {name}: a checkpoint it needs comes from a failed run", flush=True)
            elif all(n in finished for n in needs):
                queue.remove((name, flags))
                log = open(f"{RUNS}/{name}.log", "w")
                cmd = command(name, flags, args)
                env = dict(os.environ)
                if gpus:  # the GPU that has the fewest of our runs right now
                    gpu_of[name] = min(gpus, key=lambda g: sum(gpu_of[n] == g for n in running))
                    env["CUDA_VISIBLE_DEVICES"] = gpu_of[name]
                running[name] = subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)
                where = f" (GPU {gpu_of[name]})" if gpus else ""
                print(f"{time.strftime('%H:%M')} start  {name}{where}", flush=True)

        if queue and not running:  # nothing can ever start any more
            print(f"stuck: these runs need checkpoints that do not exist: {[n for n, _ in queue]}")
            break
        time.sleep(15)

    if failed:
        print(f"FAILED: {failed} (see {RUNS}/<name>.log)")
    summary(results)


def command(name, flags, args):
    wandb_flags = ""
    if args.wandb:
        stage = next(k for k, (_, runs) in STAGES.items() if name in runs)
        wandb_flags = f"--wandb --wandb_group stage{stage} "
    return (f"{sys.executable} train.py --name {name} --epochs {args.epochs} --save {ckpt(name)} "
            f"--results {RUNS}/results.jsonl --data_dir {args.data_dir} {wandb_flags}{args.extra} {flags}")


if __name__ == "__main__":
    main()
