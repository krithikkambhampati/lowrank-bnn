For a quick check (2 epochs):

```
cd /scratch/likhit/lowrank-bnn
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar10 --epochs 2 --amp --name fp_cifar10_test
```

For the full baseline (200 epochs, SGD with lr 0.1), logged to wandb and with the weights saved:

```
mkdir -p runs
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar10 --amp --name fp_1x_cifar10 --save runs/fp_1x_cifar10.pt --wandb
```

- **Model:** the defaults are already full precision and full rank, so you don't need any other flags.
- **Data:** the first run downloads CIFAR-10 into `./data`, which is gitignored.
- **Time:** my earlier 2-epoch CIFAR-100 test took about 20 s per epoch on this machine. That was a low-rank model with early exits, so as a rough guide, expect about an hour for 200 epochs. The quick run prints the real time per epoch.
- **Wandb:** check which account you're logged into first, or drop `--wandb`.
- **Results:** each finished run adds a line to `runs/results.jsonl`, including the quick test.

I haven't run CIFAR-10 here myself, so do the quick one first.

## CIFAR-100 full-precision baseline (200 epochs, GPU 1)

```
cd /scratch/likhit/lowrank-bnn
mkdir -p runs
CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --name fp_1x --save runs/fp_1x.pt --wandb
```

Named `fp_1x` because `sweep.py` uses `runs/fp_1x.pt` as the SVD init and teacher for the later stages.

## LittleBit on the fc only (CIFAR-100)

Starts from the trained baseline, keeps everything before the fc frozen, and trains only the LittleBit fc with the
baseline as teacher (KL loss only). Compare the final test accuracy with the 78.44 baseline.
Rank 25 is 1.00 bits per weight, rank 7 is 0.55.

```
cd /scratch/likhit/lowrank-bnn
LB="--dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --freeze_backbone --fc littlebit --optimizer adam --lr 1e-3 --weight_decay 0 --epochs 20 --wandb --wandb_group littlebit_fc"
export CUDA_VISIBLE_DEVICES=0
eval ".venv/bin/python train.py $LB --fc_rank 25 --name littlebit_fc_r25 --save runs/littlebit_fc_r25.pt"
eval ".venv/bin/python train.py $LB --fc_rank 7 --name littlebit_fc_r7 --save runs/littlebit_fc_r7.pt"
```

CIFAR-10 (baseline 95.51; full rank 10, 5.36 bits per weight because the scales dominate such a small fc):

```
CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar10 --amp --init_from runs/fp_1x_cifar10.pt --teacher runs/fp_1x_cifar10.pt --kd_alpha 1 --kd_temp 1 --freeze_backbone --fc littlebit --fc_rank 10 --optimizer adam --lr 1e-3 --weight_decay 0 --epochs 20 --wandb --wandb_group littlebit_fc --name littlebit_fc_cifar10_r10 --save runs/littlebit_fc_cifar10_r10.pt
```

## LittleBit on the fc: follow-ups (CIFAR-100, about 2 minutes per run)

Same setup as the CIFAR-100 LittleBit runs above. Compare with rank 7 = 72.60, rank 25 = 77.72, baseline = 78.44.

1. Rank 7 with softer teacher outputs (the later `--kd_temp 4` overrides the 1 in `LB`), 0.55 bits per weight
2. Rank 12, 0.68 bits per weight
3. Rank 18, 0.82 bits per weight

```
cd /scratch/likhit/lowrank-bnn
LB="--dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --freeze_backbone --fc littlebit --optimizer adam --lr 1e-3 --weight_decay 0 --epochs 20 --wandb --wandb_group littlebit_fc"
export CUDA_VISIBLE_DEVICES=0
eval ".venv/bin/python train.py $LB --fc_rank 7 --kd_temp 4 --name littlebit_fc_r7_T4 --save runs/littlebit_fc_r7_T4.pt"
eval ".venv/bin/python train.py $LB --fc_rank 12 --name littlebit_fc_r12 --save runs/littlebit_fc_r12.pt"
eval ".venv/bin/python train.py $LB --fc_rank 18 --name littlebit_fc_r18 --save runs/littlebit_fc_r18.pt"
```

## LittleBit on the fc: full rank, and one path vs two at the same size (CIFAR-100)

Full rank is 100 (the fc has 100 outputs). `--fc_no_residual` keeps only the primary path.

1. Full rank, two paths, 2.84 bits per weight
2. Full rank, one path, 1.42 bits per weight
3. One path, rank 65, 0.99 bits per weight: compare with two paths of rank 25 (1.00 bits, 77.72)
4. One path, rank 29, 0.55 bits per weight: compare with two paths of rank 7 (0.55 bits, 72.60)

One command per GPU, each in its own terminal (two runs back to back, about 4-5 minutes).

Terminal 1, GPU 0 (runs 1 and 2):

```
cd /scratch/likhit/lowrank-bnn && for x in "--fc_rank 100 --name littlebit_fc_r100 --save runs/littlebit_fc_r100.pt" "--fc_rank 100 --fc_no_residual --name littlebit_fc_r100_1path --save runs/littlebit_fc_r100_1path.pt"; do eval "CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --freeze_backbone --fc littlebit --optimizer adam --lr 1e-3 --weight_decay 0 --epochs 20 --wandb --wandb_group littlebit_fc $x"; done
```

Terminal 2, GPU 1 (runs 3 and 4):

```
cd /scratch/likhit/lowrank-bnn && for x in "--fc_rank 65 --fc_no_residual --name littlebit_fc_r65_1path --save runs/littlebit_fc_r65_1path.pt" "--fc_rank 29 --fc_no_residual --name littlebit_fc_r29_1path --save runs/littlebit_fc_r29_1path.pt"; do eval "CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --freeze_backbone --fc littlebit --optimizer adam --lr 1e-3 --weight_decay 0 --epochs 20 --wandb --wandb_group littlebit_fc $x"; done
```

## LittleBit on the 3x3 convs (CIFAR-100, 100 epochs, about 40 minutes per run)

All 16 convs inside the blocks become LittleBit layers, started from the trained baseline (`runs/fp_1x.pt`). The whole
network is trained, with the baseline as teacher: KL on the outputs + 10 x MSE on the block outputs, as in the paper.
The stem, the 1x1 shortcuts, BatchNorm and the fc stay full precision. Compare with the 78.44 baseline.

1. 1.0 bits per weight, two paths, lr 1e-4
2. 0.55 bits per weight, two paths, lr 1e-4
3. 1.0 bits per weight, two paths, lr 1e-3 (which lr is better?)
4. 1.0 bits per weight, one path, lr 1e-4 (is the second path worth it on convs?)

Terminal 1, GPU 0 (runs 1 and 2):

```
cd /scratch/likhit/lowrank-bnn && for x in "--conv_bpw 1.0 --lr 1e-4 --name littlebit_conv_b1.0 --save runs/littlebit_conv_b1.0.pt" "--conv_bpw 0.55 --lr 1e-4 --name littlebit_conv_b0.55 --save runs/littlebit_conv_b0.55.pt"; do eval "CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --weight_decay 0 --epochs 100 --wandb --wandb_group littlebit_conv $x"; done
```

Terminal 2, GPU 1 (runs 3 and 4):

```
cd /scratch/likhit/lowrank-bnn && for x in "--conv_bpw 1.0 --lr 1e-3 --name littlebit_conv_b1.0_lr1e-3 --save runs/littlebit_conv_b1.0_lr1e-3.pt" "--conv_bpw 1.0 --conv_no_residual --lr 1e-4 --name littlebit_conv_b1.0_1path --save runs/littlebit_conv_b1.0_1path.pt"; do eval "CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --weight_decay 0 --epochs 100 --wandb --wandb_group littlebit_conv $x"; done
```

## LittleBit on the 3x3 convs, follow-up (CIFAR-100, 100 epochs, about 40 minutes per run)

One run per GPU, each in its own terminal.

1. 0.55 bits per weight, one path: compare with two paths at 0.55 bits (75.22)
2. 1.0 bits per weight, two paths, no feature loss (`--kd_inter 0`, only the KL on the outputs): compare with `--kd_inter 10` (76.64)

Terminal 1, GPU 0 (run 1):

```
cd /scratch/likhit/lowrank-bnn && CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --lr 1e-4 --weight_decay 0 --epochs 100 --conv_bpw 0.55 --conv_no_residual --name littlebit_conv_b0.55_1path --save runs/littlebit_conv_b0.55_1path.pt --wandb --wandb_group littlebit_conv
```

Terminal 2, GPU 1 (run 2):

```
cd /scratch/likhit/lowrank-bnn && CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 0 --optimizer adam --lr 1e-4 --weight_decay 0 --epochs 100 --conv_bpw 1.0 --name littlebit_conv_b1.0_inter0 --save runs/littlebit_conv_b1.0_inter0.pt --wandb --wandb_group littlebit_conv
```

## LittleBit on the 3x3 convs, seeds 1 and 2 at 1.0 bits (CIFAR-100, 100 epochs)

Same settings as the seed 0 runs (two paths 76.64, one path 76.62), so each version ends up with 3 seeds. All runs start
from the same baseline checkpoint. One command per GPU, each in its own terminal (two runs back to back).

Terminal 1, GPU 0 (two paths, about 80 minutes):

```
cd /scratch/likhit/lowrank-bnn && for s in 1 2; do CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --lr 1e-4 --weight_decay 0 --epochs 100 --conv_bpw 1.0 --seed $s --name littlebit_conv_b1.0_s$s --save runs/littlebit_conv_b1.0_s$s.pt --wandb --wandb_group littlebit_conv; done
```

Terminal 2, GPU 1 (one path, about 70 minutes):

```
cd /scratch/likhit/lowrank-bnn && for s in 1 2; do CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --lr 1e-4 --weight_decay 0 --epochs 100 --conv_bpw 1.0 --conv_no_residual --seed $s --name littlebit_conv_b1.0_1path_s$s --save runs/littlebit_conv_b1.0_1path_s$s.pt --wandb --wandb_group littlebit_conv; done
```

## Baselines with the LittleBit recipe (CIFAR-100, 100 epochs, about 3 hours per GPU)

Weights only, activations stay real. Same recipe for every run: start from `runs/fp_1x.pt`, KL + 10 x feature loss, Adam.
The most important runs come first, so the command can be stopped early.

Terminal 1, GPU 0: plain BNN and BNN + SVD without scaling

1. BNN, 1.0 bits, lr 1e-4: compare with LittleBit at 1.0 bits (77.01 two paths, 76.88 one path, 3 seeds)
2. BNN + SVD 0.8x, 0.57 bits, lr 1e-4: compare with LittleBit at 0.55 bits
3. Run 1 with lr 1e-3
4. Run 2 with lr 1e-3
5. Run 1 with seed 1
6. Run 1 with seed 2

```
cd /scratch/likhit/lowrank-bnn && for x in "--binary w --lr 1e-4 --name w_1x_lbrecipe" "--binary w --ratio 0.8 --lr 1e-4 --name w_r0.8_lbrecipe" "--binary w --lr 1e-3 --name w_1x_lbrecipe_lr1e-3" "--binary w --ratio 0.8 --lr 1e-3 --name w_r0.8_lbrecipe_lr1e-3" "--binary w --lr 1e-4 --seed 1 --name w_1x_lbrecipe_s1" "--binary w --lr 1e-4 --seed 2 --name w_1x_lbrecipe_s2"; do n=${x##* }; eval "CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --weight_decay 0 --epochs 100 --wandb --wandb_group baselines_100ep $x --save runs/$n.pt"; done
```

Terminal 2, GPU 1: smaller LittleBit models (0.55 bits, one path) and seeds

1. Pool shortcuts instead of 1x1 convs, 1.00 MB
2. Pool shortcuts + 8-bit stem and fc, 0.84 MB: compare with w_r0.8_init_kd_all4 (76.11, 0.87 MB)
3. BNN + SVD 0.8x + pool shortcuts, 1.03 MB: compare with run 1
4. LittleBit 0.55 bits, seed 1 (seed 0: 76.14)
5. LittleBit 0.55 bits, seed 2

```
cd /scratch/likhit/lowrank-bnn && for x in "--conv_bpw 0.55 --conv_no_residual --shortcut pool --lr 1e-4 --name littlebit_conv_b0.55_1path_poolsc" "--conv_bpw 0.55 --conv_no_residual --shortcut pool --quant8 stem fc --lr 1e-4 --name littlebit_conv_b0.55_1path_poolsc_q8" "--binary w --ratio 0.8 --shortcut pool --lr 1e-4 --name w_r0.8_lbrecipe_poolsc" "--conv_bpw 0.55 --conv_no_residual --lr 1e-4 --seed 1 --name littlebit_conv_b0.55_1path_s1" "--conv_bpw 0.55 --conv_no_residual --lr 1e-4 --seed 2 --name littlebit_conv_b0.55_1path_s2"; do n=${x##* }; eval "CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --init_from runs/fp_1x.pt --teacher runs/fp_1x.pt --kd_alpha 1 --kd_temp 1 --kd_inter 10 --optimizer adam --weight_decay 0 --epochs 100 --wandb --wandb_group baselines_100ep $x --save runs/$n.pt"; done
```

## kernel_full flattening, 0.2x and 0.8x (CIFAR-100, 200 epochs, full precision)

The conv weight is flattened to cout x 9·cin (3x3 conv, then 1x1 conv) instead of the default 3·cout x 3·cin
(`kernel_split`). SVD init from `runs/fp_1x.pt`, SGD, logged to wandb (group `kernel_full`). The script is
`scripts/run_kfull.sh RATIO GPU [fp|wa]`. One command per GPU, each in its own terminal.

At the same ratio `kernel_full` has more parameters than `kernel_split`, so compare `params` and `bops` too.

Terminal 1, GPU 0 (0.2x): compare with `fp_r0.2_init` (final 74.98)

```
cd /scratch/likhit/lowrank-bnn && bash scripts/run_kfull.sh 0.2 1
```

Terminal 2, GPU 1 (0.8x): compare with `fp_r0.8_init` (final 74.75)

```
cd /scratch/likhit/lowrank-bnn && bash scripts/run_kfull.sh 0.8 2
```

For the binary version (weights + activations, KD, Adam), add `wa` at the end of either command.
