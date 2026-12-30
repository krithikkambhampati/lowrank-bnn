# Baselines and LittleBit results

The first sections cover the vanilla ResNet-18: full precision, full rank, no distillation, no SVD refresh.

## Results (200 epochs, seed 0, finished 2026-12-25)

| Dataset | Train acc | Final test acc | Best test acc | Params | Time |
|---|---|---|---|---|---|
| CIFAR-10 | 100.00 | **95.51** | 95.62 (epoch 185) | 11,173,962 | 36.5 min |
| CIFAR-100 | 99.97 | **78.44** | 78.48 (epoch 188) | 11,220,132 | 36.6 min |

Train accuracy is from the last epoch. Weights: `runs/fp_1x_cifar10.pt` and `runs/fp_1x.pt` (not in git).

## Expected accuracy

| Dataset | Train acc | Test acc |
|---|---|---|
| CIFAR-10 | ~100% (99.9+) | ~95% (94.5-95.5) |
| CIFAR-100 | ~99.9% (99.5+) | ~77-78% (76-79) |

The expected values are typical figures for this model and recipe, not taken from a specific paper.
Train accuracy is measured during the epoch on augmented images, so it can read slightly lower than a clean pass
over the training set. Report the final test accuracy: the best one is picked on the test set.

Something is probably wrong if, after 200 epochs, test accuracy is below ~94% (CIFAR-10) or ~75% (CIFAR-100),
or train accuracy is well under 99%.

## Hyperparameters (same for both datasets)

| Setting | Value |
|---|---|
| Model | ResNet-18, CIFAR version (3x3 stem, stride 1, no max-pool), width 1.0 |
| Epochs | 200 |
| Batch size | 128 (391 steps per epoch) |
| Optimizer | SGD, momentum 0.9 (no Nesterov) |
| Learning rate | 0.1 |
| LR schedule | cosine annealing to 0, stepped once per epoch, no warmup |
| Weight decay | 5e-4 (all parameters) |
| Loss | cross-entropy, no label smoothing |
| Augmentation | random crop (4 px zero padding) + horizontal flip |
| Normalization | per-channel mean / std of the dataset |
| Precision | fp32 weights, bf16 mixed precision (`--amp`), see below |
| Seed | 0 (one seed) |

## Precision

Both runs use mixed precision with bf16 (bfloat16), turned on by `--amp`. "Full precision" in this project means the
weights are not binarized.

| Part | Precision |
|---|---|
| Stored weights, gradients, SGD momentum and updates | fp32 |
| Convolutions and the final linear layer (forward and backward) | bf16 |
| Cross-entropy loss | fp32 |
| Test evaluation | bf16 autocast, same as training |

bf16 has the same range as fp32 with fewer digits, so unlike fp16 it needs no loss scaling. The effect on accuracy is
normally negligible. `sweep.py` also adds `--amp` to every run by default, so the baselines match the sweep. For pure
fp32, drop `--amp`.

## Commands

```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --dataset cifar10  --amp --name fp_1x_cifar10 --save runs/fp_1x_cifar10.pt --wandb
CUDA_VISIBLE_DEVICES=1 .venv/bin/python train.py --dataset cifar100 --amp --name fp_1x --save runs/fp_1x.pt --wandb
```

## LittleBit on the fc only (20 epochs, seed 0, finished 2026-12-25)

The baseline's fc is replaced by a LittleBit layer (`littlebit.py`): Dual-SVID init, primary + residual path. Everything
before the fc is frozen, and only the fc is trained, with the baseline as teacher (KL loss only: alpha 1, T 1 unless noted; no labels).
Adam, lr 1e-3, cosine, no weight decay. The lr was picked from 4-epoch trials of 1e-3 and 1e-4 on the test set.

| Dataset | fc | Bits per fc weight | fc weight size | Test after init | Final test acc | Best test acc | vs baseline |
|---|---|---|---|---|---|---|---|
| CIFAR-100 | baseline (fp32) | 32 | 1x | - | **78.44** | 78.48 | - |
| CIFAR-100 | LittleBit, rank 100 (full rank) | 2.84 | 11x smaller | 77.61 | **78.47** | 78.47 | +0.03 |
| CIFAR-100 | LittleBit, rank 100 (full rank), one path | 1.42 | 23x smaller | 76.61 | **78.19** | 78.24 | -0.25 |
| CIFAR-100 | LittleBit, rank 65, one path | 0.99 | 32x smaller | 76.04 | **77.88** | 78.00 | -0.56 |
| CIFAR-100 | LittleBit, rank 25 | 1.00 | 32x smaller | 75.03 | **77.72** | 77.92 | -0.72 |
| CIFAR-100 | LittleBit, rank 18 | 0.82 | 39x smaller | 73.34 | **77.12** | 77.40 | -1.32 |
| CIFAR-100 | LittleBit, rank 12 | 0.68 | 47x smaller | 65.77 | **75.98** | 76.10 | -2.46 |
| CIFAR-100 | LittleBit, rank 29, one path | 0.55 | 59x smaller | 68.91 | **76.02** | 76.42 | -2.42 |
| CIFAR-100 | LittleBit, rank 7 | 0.55 | 58x smaller | 46.71 | **72.60** | 72.87 | -5.84 |
| CIFAR-100 | LittleBit, rank 7, KD temperature 4 | 0.55 | 58x smaller | 46.71 | **70.50** | 70.50 | -7.94 |
| CIFAR-10 | baseline (fp32) | 32 | 1x | - | **95.51** | 95.62 | - |
| CIFAR-10 | LittleBit, rank 10 | 5.36 | 6x smaller | 95.14 | **95.55** | 95.56 | +0.04 |

Two paths (primary + residual, as in the paper) unless marked "one path" (`--fc_no_residual`). Rank is per path. The size counts the scales at 16 bits, as in the paper (they were trained and tested in fp32), and
leaves out the bias. The fc is only about 0.5% of the CIFAR-100 model, so the whole model barely shrinks (44.88 to 44.68 MB).

Compared with the teacher, on the 10,000 test images:

| Run | Same prediction as teacher | Teacher right, LittleBit wrong | Teacher wrong, LittleBit right | KL to teacher (T 1), test |
|---|---|---|---|---|
| CIFAR-100, rank 100 | 97.80% | 61 | 64 | 0.007 |
| CIFAR-100, rank 100, one path | 95.87% | 131 | 106 | 0.022 |
| CIFAR-100, rank 65, one path | 94.99% | 179 | 123 | 0.043 |
| CIFAR-100, rank 25 | 93.72% | 219 | 147 | 0.058 |
| CIFAR-100, rank 18 | 91.73% | 293 | 161 | 0.113 |
| CIFAR-100, rank 12 | 88.54% | 444 | 198 | 0.227 |
| CIFAR-100, rank 29, one path | 89.80% | 403 | 161 | 0.177 |
| CIFAR-100, rank 7 | 81.98% | 812 | 228 | 0.648 |
| CIFAR-100, rank 7, KD temperature 4 | 79.10% | 1049 | 255 | 0.534 |
| CIFAR-10, rank 10 | 99.94% | 1 | 5 | 0.000 |

For reference, the baseline with its fc cut to a real-valued (fp32) rank by SVD, no training. CIFAR-100: rank 7 = 34.41,
12 = 57.30, 14 = 64.44, 18 = 70.66, 24 = 74.76, 25 = 75.14, 36 = 77.29, 50 = 78.10. CIFAR-10: rank 10 = 95.51 (nothing is dropped).

One path vs two paths at the same size (CIFAR-100, final test acc):

| Bits per fc weight | Two paths | One path | Only one-path right / only two-path right |
|---|---|---|---|
| 1.00 / 0.99 | 77.72 (rank 25) | 77.88 (rank 65) | 228 / 212 |
| 0.55 / 0.55 | 72.60 (rank 7) | 76.02 (rank 29) | 690 / 348 |

At about 1 bit the two are tied; at 0.55 bits one path is clearly better. On an fc this small the second path's 16-bit
scales take bits that are better spent on rank. This may not hold for larger layers.

## LittleBit on the 3x3 convs (CIFAR-100, 100 epochs, seed 0, finished 2026-12-25)

All 16 convs inside the blocks are LittleBit layers, started from the trained baseline by Dual-SVID. The stem, the 1x1
shortcuts, BatchNorm and the fc stay full precision, and activations are not binarized. The whole network is trained with
the baseline as teacher: KL on the outputs (alpha 1, T 1, no labels) + 10 x MSE on the block outputs. Adam, cosine, no
weight decay, batch 128, bf16 autocast. Unlike the paper, there is no 2% warmup.

| Convs | lr | Bits per conv weight | Whole model | Test after init | Train acc | Final test acc | Best test acc | vs baseline |
|---|---|---|---|---|---|---|---|---|
| baseline (fp32) | - | 32 | 44.88 MB | - | 99.97 | **78.44** | 78.48 | - |
| two paths | 1e-4 | 1.00 | 2.31 MB (19x smaller) | 49.67 | 99.98 | **76.64** | 76.95 | -1.80 |
| one path | 1e-4 | 1.00 | 2.31 MB (19x smaller) | 6.62 | 99.97 | **76.62** | 76.87 | -1.82 |
| two paths | 1e-3 | 1.00 | 2.31 MB (19x smaller) | 49.67 | 99.92 | **76.16** | 76.67 | -2.28 |
| two paths, no feature loss | 1e-4 | 1.00 | 2.31 MB (19x smaller) | 49.67 | 99.98 | **75.70** | 75.89 | -2.74 |
| one path | 1e-4 | 0.55 | 1.69 MB (27x smaller) | 7.73 | 99.92 | **76.14** | 76.18 | -2.30 |
| two paths | 1e-4 | 0.55 | 1.69 MB (27x smaller) | 47.32 | 99.94 | **75.22** | 75.67 | -3.22 |

"No feature loss" is `--kd_inter 0`: only the KL on the outputs. All other runs use `--kd_inter 10`.
"Test after init" is after recalibrating BatchNorm on 50 training batches. Sizes count the scales at 16 bits (they were
trained and tested in fp32). Each run took 35-40 minutes.

Compared with the teacher, on the 10,000 test images:

| Run | Same prediction as teacher | Teacher right, LittleBit wrong | Teacher wrong, LittleBit right | KL to teacher (T 1), test |
|---|---|---|---|---|
| 1.0 bit, two paths, lr 1e-4 | 86.97% | 485 | 305 | 0.284 |
| 1.0 bit, one path, lr 1e-4 | 86.03% | 509 | 327 | 0.350 |
| 1.0 bit, two paths, lr 1e-3 | 84.78% | 563 | 335 | 0.532 |
| 1.0 bit, two paths, lr 1e-4, no feature loss | 84.00% | 605 | 331 | 0.351 |
| 0.55 bits, one path, lr 1e-4 | 84.32% | 591 | 361 | 0.442 |
| 0.55 bits, two paths, lr 1e-4 | 83.96% | 650 | 328 | 0.416 |

- These are the seed 0 runs. The 3-seed results are in the next section.
- One path and two paths are tied at 1 bit (each is right on about 438 images the other gets wrong).
- 1e-4 is ahead of 1e-3 by 0.48, which is within what a different seed could change.
- With two paths, going from 1.0 to 0.55 bits costs 1.42, clearly more than the noise on this test set.
- At 0.55 bits one path is 0.92 ahead on the final epoch, but only 0.26 on the mean of the last 10 epochs (75.51 vs
  75.25). One path has 3 seeds (next section), two paths only this one.
- The feature loss helps: without it, the 1-bit model loses 0.94 (1.03 on the mean of the last 10 epochs).

Mean test acc of the last 10 epochs, less noisy than the final epoch:

| Bits per conv weight | Two paths | One path | Two paths, no feature loss |
|---|---|---|---|
| 1.00 | 76.66 | 76.62 | 75.63 |
| 0.55 | 75.25 | 75.51 | - |

## Weight-only comparison with the same recipe (CIFAR-100, 100 epochs, finished 2026-12-25)

Only the weights of the 3x3 block convs are binarized; activations are real. Every run starts from `runs/fp_1x.pt`, with it
as teacher (KL + 10 x feature loss), Adam, lr 1e-4 unless noted. "±" is the standard deviation over 3 seeds; all seeds
share the same starting checkpoint and teacher. FP is 78.44 (44.88 MB, one seed).

| Method | Bits per conv weight | Size | Final test acc per seed (0 / 1 / 2) | Mean | vs FP |
|---|---|---|---|---|---|
| Plain BNN | 1.00 | 2.31 MB | 77.57 / 77.48 / 77.27 | **77.44 ± 0.15** | -1.00 |
| LittleBit, two paths | 1.00 | 2.31 MB | 76.64 / 77.22 / 77.17 | **77.01 ± 0.32** | -1.43 |
| LittleBit, one path | 1.00 | 2.31 MB | 76.62 / 77.06 / 76.96 | **76.88 ± 0.23** | -1.56 |
| Plain BNN, lr 1e-3 | 1.00 | 2.31 MB | 76.86 | **76.86** | -1.58 |
| BNN + SVD 0.8x, no scaling | 0.57 | 1.73 MB | 76.88 | **76.88** | -1.56 |
| BNN + SVD 0.8x, no scaling, lr 1e-3 | 0.57 | 1.73 MB | 71.64 | **71.64** | -6.80 |
| LittleBit, one path | 0.55 | 1.69 MB | 76.14 / 76.04 / 75.83 | **76.00 ± 0.16** | -2.44 |
| LittleBit, two paths | 0.55 | 1.69 MB | 75.22 | **75.22** | -3.22 |
| LittleBit, one path, pool shortcuts | 0.55 | 1.00 MB | 75.38 | **75.38** | -3.06 |
| BNN + SVD 0.8x, no scaling, pool shortcuts | 0.57 | 1.03 MB | 73.44 | **73.44** | -5.00 |
| LittleBit, one path, pool shortcuts, 8-bit stem and fc | 0.55 | 0.84 MB | 75.15 | **75.15** | -3.29 |

- LittleBit does not beat plain BNN at 1 bit (3 seeds each).
- Near 0.55 bits BNN + SVD without scaling is 0.88 ahead of LittleBit, but it has one seed and slightly more bits.
- With pool shortcuts LittleBit is ahead under this recipe, but the older recipe gets 75.97 for BNN + SVD (below).

## Older sweep (CIFAR-100, 200 epochs, seed 0)

Copied from an earlier run of this repo. BNN runs use Adam, lr 0.002; KD is alpha 0.9, T 4, no feature loss. FP low-rank runs
use the FP recipe above. Do not compare directly with the 100-epoch table: the recipe differs.

Plain BNN (1x, from scratch, no teacher): weights only 70.56, weights + activations 62.14.

| Low-rank runs | Binarized | 0.2x | 0.4x | 0.8x |
|---|---|---|---|---|
| SVD only, from scratch | nothing | 73.93 | 75.04 | 75.04 |
| SVD only, started from FP | nothing | 74.98 | 74.86 | 74.75 |
| BNN + SVD, FP start + KD | weights | 74.06 | 73.42 | 73.49 |
| Same, pool shortcuts | weights | 74.24 | 75.78 | 75.97 |
| Same, pool shortcuts, 8-bit stem and fc, low-rank first block | weights | 73.64 | 74.50 | 76.11 |
| BNN + SVD, from scratch | weights + activations | 60.11 | 59.91 | 59.49 |
| BNN + SVD, KD | weights + activations | 63.40 | 65.40 | 65.18 |
| BNN + SVD, FP start + KD | weights + activations | 60.78 | 62.07 | 62.59 |
| BNN + SVD, staged (weights first) + KD | weights + activations | 69.60 | 70.27 | 70.87 |

Sizes at 0.2x / 0.4x / 0.8x: SVD only 7.45 / 13.70 / 26.18 MB; BNN + SVD 1.14 / 1.34 / 1.73 MB; with pool shortcuts
0.45 / 0.64 / 1.03 MB; with 8-bit stem and fc and low-rank first block as well 0.28 / 0.48 / 0.87 MB.

## Scaling on BNN + SVD (older sweep, weights + activations, 200 epochs, seed 0)

Channel scale: `--weight_scale channel`, mean |w| per rank component, not learned. Rank scale: `--rank_scale`, one learned
scale per rank component.

| Run | 0.2x | 0.4x | 0.8x |
|---|---|---|---|
| From scratch, no scaling | 60.11 | 59.91 | 59.49 |
| From scratch, channel scale | 59.14 | - | - |
| KD, no scaling | 63.40 | 65.40 | 65.18 |
| KD, channel scale | 63.30 | - | - |
| KD, rank scale | 62.17 | 63.73 | 64.71 |
| KD, rank scale + L1 1e-4 | 62.78 | 63.91 | 65.77 |
| KD, binary middle, no scaling | 58.81 | 61.59 | 63.91 |
| KD, binary middle, rank scale | 59.02 | 61.71 | 63.58 |

No scaling variant helps clearly; most are slightly worse. Scaling has not been tested on weight-only BNN + SVD. The closest
comparison there is LittleBit, which has learned scales (0.55 bits: 76.00) but also a different sign gradient.
