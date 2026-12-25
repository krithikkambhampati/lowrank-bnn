# Full-precision baselines

Vanilla ResNet-18: full precision, full rank, no distillation, no SVD refresh.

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
| two paths | 1e-4 | 0.55 | 1.69 MB (27x smaller) | 47.32 | 99.94 | **75.22** | 75.67 | -3.22 |

"Test after init" is after recalibrating BatchNorm on 50 training batches. Sizes count the scales at 16 bits (they were
trained and tested in fp32). Each run took 35-40 minutes.

Compared with the teacher, on the 10,000 test images:

| Run | Same prediction as teacher | Teacher right, LittleBit wrong | Teacher wrong, LittleBit right | KL to teacher (T 1), test |
|---|---|---|---|---|
| 1.0 bit, two paths, lr 1e-4 | 86.97% | 485 | 305 | 0.284 |
| 1.0 bit, one path, lr 1e-4 | 86.03% | 509 | 327 | 0.350 |
| 1.0 bit, two paths, lr 1e-3 | 84.78% | 563 | 335 | 0.532 |
| 0.55 bits, two paths, lr 1e-4 | 83.96% | 650 | 328 | 0.416 |

- One path and two paths are tied at 1 bit (each is right on about 438 images the other gets wrong).
- 1e-4 is ahead of 1e-3 by 0.48, which is within what a different seed could change.
- Going from 1.0 to 0.55 bits costs 1.42, clearly more than the noise on this test set.
