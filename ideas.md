# Ideas

Rewritten 2026-11-16 (third version). Scope and goal, as now agreed:
- no federated learning;
- stack reduction techniques in different ways and places;
- the target is **inference compute / time**, not only model size;
- everything is compared with the **FP 1x model (78.44%)**.
The supervisor's items are parked and not repeated here. Nothing below is implemented.

## 1. Space, compute, time

| | What it means | How we measure it |
|---|---|---|
| Space | MB to store the model | exact: bits of every weight |
| Compute | arithmetic per image | a count, weighted by bit-width (a proxy) |
| Time | milliseconds per image | needs a binary inference engine on a device; not possible yet |

Our goal is compute/time, so compute is the stand-in for time. `compute.py` counts two versions:

- **OPs (headline)**, the convention of the Bi-Real / ReActNet papers, closest to CPU speed:
  `OPs = multiply-adds x min(1, weight bits x input bits / 64)`. A binary multiply-add counts 1/64
  (a 64-bit word does 64 XNORs at once); 32-bit, or 8 x 8 bits, counts 1. So 8 bits saves space, not OPs.
- **BOPs**, the strict bit count: `multiply-adds x weight bits x input bits`. FP counts 1024, binary 1.
  It weighs the few full-precision layers far more heavily, so its "x smaller" numbers look much bigger.

## 2. How it looks (hand estimates; `compute.py` has not been run yet)

| Model | Acc | Size | OPs (vs FP) | BOPs (vs FP) |
|---|---|---|---|---|
| FP 1x | 78.44 | 44.9 MB | 555 M (1x) | 569 G (1x) |
| BNN 1x | 62.14 | 2.31 MB (19x) | 17 M (33x) | 8.9 G (64x) |
| BNN 0.2x, staged + KD (best) | 69.60 | 1.14 MB (39x) | 15 M (37x) | 8.7 G (65x) |
| with pool shortcuts, binary middle, 8-bit stem/fc, first block low rank | ? | ~0.3 MB | ~3 M (~185x) | ~0.2 G (~3000x) |

What follows, under both conventions:

1. **Low rank saves space, not compute, the way it is done now.** BNN 1x and 0.2x cost almost the same OPs.
   In `separate` mode the V conv gets ~10-bit integers from the U conv, so it is not a true binary op.
   `--lowrank_mid binary` is what would change that.
2. **The full-precision leftovers (stem, three 1x1 shortcut convs) are a large share of compute**: about
   half of the OPs, about 95% of the BOPs. They are the first thing to remove (`--shortcut pool`).
3. **For compute the early layers matter, for size the late ones.** layer4 has 75% of the weights but
   24% of the multiply-adds; the stages cost about the same multiply-adds each.
4. None of the new ideas has an accuracy number yet.

## 3. Ideas

### A. Remove the compute we are not compressing (largest gains, low risk)

**A1. Shortcuts with no weights.** Replace the three 1x1 shortcut convs by a 2x2 average pool plus
repeated channels. Removes about 6.3 M of the 15 M OPs (6.4 G of the 8.7 G BOPs), and 0.69 MB of the
1.14 MB. Binary shortcuts already cost no accuracy at 1x (61.95 vs 62.14), so little capacity is needed
there. (Binarizing the fc is a different thing and did cost 9 points; this flag does not touch the fc.)

**A2. Make the middle of a low-rank layer binary.** Put a BatchNorm and a sign between U and V, so
both convs are true XNOR operations. A low-rank layer at 0.2x then costs about 0.13 of a full binary
conv instead of 0.7. This is what makes low rank pay off in compute. It is no longer exactly "one
conv split in two" (there is a nonlinearity in between), so accuracy has to be checked.

**A3. A cheap stem.** After A1 the stem (1.8 M OPs) costs more than all the binary convs together.
- 8-bit weights on the 8-bit image: saves BOPs (1.8 G -> 0.11 G) and space, but no OPs (8 x 8 counts 1).
- Thermometer input: turn each pixel into a few binary planes so the stem is a binary conv too. This is
  the version that saves OPs (about 1.8 M -> 0.2 M with 8 planes). Not implemented.

**A4. Low rank in the first block as well.** It is kept full rank for historical reasons (FedHM).
With rank hardly mattering for BNNs, it is the most expensive block left.

Estimate with A1 + A2 + A4 + 8-bit stem and fc: about 3 M OPs (about 185x less than FP 1x, against 37x
now); with a thermometer stem instead, about 1.4 M (about 400x). Accuracy unknown until run; A2 is the
uncertain one.

### B. Do less work (new directions)

**B1. Downsample earlier.** All stages cost the same because resolution halves when channels double.
A stride-2 stem (or a 2x2 patch stem) makes every later layer 4x cheaper. Costs accuracy, so pair it
with more width, which is cheap in binary. Tests "where to spend compute": resolution or channels.

**B2. Early exits.** Add a small classifier after layer2 and layer3. Easy images stop there and never
run layer4. Train the exits with the final output as teacher. Average compute drops, worst case stays
the same. Combines with every other idea, and the confidence threshold gives a compute-accuracy dial
without retraining.

**B3. Sparse 0/1 activations.** Our 0/1 style was as good as +-1 in low rank (60.44 vs 59.49 at 0.8x).
With 0/1, a zero means "nothing to compute" and whole positions or channels can be skipped. Push the
activations to be mostly zero (a penalty, or a higher threshold) and count only the non-zero work.
+-1 cannot do this, so it gives the old FedHM style a real reason to exist.

**B4. Low rank in space too.** Today the rank bottleneck is only in channels. Run the r middle
channels at half resolution (U with stride 2, V followed by upsampling). Fewer channels and fewer
positions in the middle of every layer.

**B5. Drop whole blocks.** Train with stochastic depth, then remove the second block of a stage and
see what it costs. In binary networks the second block may add little.

**B6. Small model first, big model only when unsure.** Train one network whose first k rank
components work alone. Run it at low rank; if the prediction is not confident, run it again at full
rank. One set of weights, average compute close to the small model.

### C. Better combinations (accuracy at the same compute)

**C1. Fit the binary factors to the FP weights before training.** SVD gives the best real U, V, but we
use their signs. Instead search, layer by layer, for U, V whose sign(V) sign(U) reproduces the FP
layer's output. Likely explains why "init from FP" hurt, and could shorten staged training.

**C2. A learned strength per rank component, priced by compute.** Weight = sign(V) diag(s) sign(U),
with a penalty on s that is larger for components in expensive layers. The network then removes rank
where it costs the most compute, and picks its own rank per layer.

**C3. Kronecker factors.** A Kronecker product of two +-1 matrices is +-1 in every entry, so the
weight is truly binary and stored in very few bits, and it can be applied as two small binary convs.
The most original idea here and the least certain.

**C4. One reduction at a time.** FP 1x -> FP low rank -> binary weights -> binary activations ->
binary middle (A2). Staged training was our biggest gain, and A2 adds a new step that probably needs
its own stage.

**C5. Activation bits by place.** 2-bit activations cost 2x the compute of 1-bit, not 32x. Spend them
only in layer1 (few channels, most sensitive) and keep 1 bit elsewhere. Gives points between our two
extremes (real activations 74%, binary 70%).

**C6. Share factors between layers** of the same shape. Saves size only, not compute. Low priority
under the new goal.

### D. Tools needed first

**D1. A compute counter.** One script that prints, for any flag combination, multiply-adds, OPs, BOPs and
size, per layer and in total. Everything in section 2 should be checked with it before we rely on it.

**D2. A compute-accuracy plot.** Every run as a point (OPs on a log axis against accuracy). An idea
is good if it moves the best line.

## 3b. What is implemented (2026-11-16)

Written but **not run yet**: no training, and `check.py` (tests 6-11 are new) has not been run.
All defaults are the old behaviour, so earlier runs and checkpoints are unaffected.

| Idea | Flag | File |
|---|---|---|
| D1 compute counter | `python compute.py`; also printed and saved by every run (`macs`, `ops`, `bops`, `size_mb`) | `compute.py` |
| B2 early exits | `--exits`, `--exit_weight 1.0`; end of run prints accuracy vs average OPs per threshold | `exits.py`, `model.py` |
| A1 shortcuts without weights | `--shortcut pool` | `model.py` |
| A2 binary middle | `--lowrank_mid binary` | `lowrank.py` |
| A3 8-bit stem (and fc) | `--quant8 stem fc` | `quant.py` |
| A4 low rank in the first block | `--lowrank_first_block` | `model.py` |
| B1 downsample earlier, with width | `--stem_stride 2`, `--width 1.5` | `model.py` |
| C1 binary-aware init | `--fit_binary_init 200` (with `--init_from`) | `lowrank.py` |
| C2 learned strength per component | `--rank_scale`, `--rank_l1 1e-4` | `lowrank.py` |
| runs for these | `sweep.py` stages 14 (8 runs) and 15 (1 run) | `sweep.py` |

Simplifications to know about:
- C2: the L1 penalty is the same for every layer (not yet priced by compute), and components pushed to zero
  are only counted at the end of the run, not removed from the model.
- C1: fits the weight, not the layer's output.
- A3: the thermometer (fully binary) stem is not done, only 8 bits.
- `--width` other than 1.0 cannot use `--init_from fp_1x` (shapes differ); the teacher still works.
- With `--rank_scale` the V conv is no longer a pure binary operation (its input, or equivalently its
  weights, carry a real scale), so the counter charges it 32 bits. It is an accuracy idea, not a compute one.

- B2: the exits are trained from the start with the network; the per-epoch test accuracy stays the final
  exit's, so these runs compare with earlier ones. The exits are full precision (8-bit with `--quant8 fc`).

Not implemented yet: B3 sparse 0/1 activations, B4 low rank in space, B5 dropping blocks,
B6 small-then-big, C3 Kronecker factors, C5 activation bits by place. C4 needs no code, only sweep stages.

## 3c. Runs prepared (2026-11-17)

`run_new.sh` (on likhit, GPU 1): `check.py`, then `compute.py`, then `sweep.py` stages 14-20 (81 runs).
Every low-rank run is done at 0.2x, 0.4x and 0.8x (`r*` below).

| Stage | Runs | What it tests | Compare with |
|---|---|---|---|
| 14 | 24 | each compute idea alone, all four together, with stride 2 + width 1.5, rank scale, exits (BNN + KD) | `wa_r*_kd` |
| 15 | 9 | binary-aware init: alone, and inside staged training | `wa_r*_init_kd`, `wa_r*_staged_kd` |
| 16 | 11 | FP: factorized 1.0x (kernel_split, kernel_full); r* from FP 1x with no refresh, refresh, refresh + dropped components | `fp_1x`, `fp_r*` |
| 17 | 6 | BNN refresh with and without the dropped components | `wa_r*_init_kd` |
| 18 | 18 | staged training with pool shortcuts / all four ideas / + exits; a third stage adding the binary middle to the best models | `wa_r*_staged_kd` |
| 19 | 4 | exits with a lighter exit loss (0.3); FP 1x with exits | stage 14 exits runs, `fp_1x` |
| 20 | 9 | rank scale + L1 pruning; rank scale + binary middle; all four ideas at width 1.5 | stage 14 |

Step 1 of staged training is binary weights only, so `--lowrank_mid binary` has no effect there; it switches on in
step 2 (its BatchNorm starts fresh).

## 4. Order I suggest

1. D1: run `compute.py`, to replace the hand estimates in section 2.
2. A1 and A3 (8-bit stem): large compute cut, low risk.
3. A2 with C4: the step that makes low rank worth having.
4. B2 (early exits) and A4; B1 last (stride 2 leaves layer4 at 2x2 pixels on CIFAR, likely a big drop).
5. C1, C2, B3: better accuracy for the same compute.
6. C3 and B4 as the higher-risk directions.

## 5. Open questions

1. How will inference time be judged in the end: by a count such as BOPs, or measured on a real device
   (which one)? A real measurement needs a binary inference engine, not PyTorch.
2. May a few small parts use 8 bits (stem, fc) while the rest is 1 bit? If everything must be 1 bit,
   A3 needs the thermometer version and fc needs another solution.
