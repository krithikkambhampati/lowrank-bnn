# lowrank-bnn

Low-rank + binary ResNet-18 on CIFAR-100 (plain training, no federated learning).

Each 3x3 conv weight is reshaped into a matrix M and factored as M = V U (rank r = ratio x out channels),
started from the SVD of a trained full-precision model. The factors can then be binarized: either
separately (sign(V), sign(U) as two binary convs) or as a product (sign(V U) as one binary conv).
An SVD refresh can re-split V U during training (see `docs/refresh_math.md`).

## Files

| File | What it does |
|---|---|
| `train.py` | one training run (all options are flags) |
| `model.py` | ResNet-18 (standard or Bi-Real blocks, optional exits) |
| `lowrank.py` | low-rank conv (V U), SVD init, SVD refresh, residual, U/V drift stats |
| `binary.py` | sign with straight-through estimator, binary conv / linear |
| `quant.py` | 8-bit layers |
| `littlebit.py` | LittleBit: binary low-rank factors with learned scales, for the fc (`--fc littlebit`) and the 3x3 convs (`--conv_bpw`) |
| `distill.py` | knowledge distillation loss |
| `exits.py` | early exits |
| `compute.py` | params, size, MACs / BOPs of each setting |
| `data.py` | CIFAR loading on GPU |
| `check.py` | quick correctness checks |
| `sweep.py` | all experiment stages (run names + flags), runs them in parallel |
| `run_new.sh` | runs check.py, compute.py and the chosen sweep stages |
| `plot_drift.py` | graph of U/V orthogonality drift over training |
| `ideas.md` | notes on the experiments |

## Usage

```
pip install -r requirements.txt

python train.py --save fp_1x.pt                                   # full precision, full rank (baseline, teacher)
python train.py --ratio 0.2 --init_from fp_1x.pt                  # full precision, low rank 0.2x, SVD init
python train.py --binary wa --ratio 0.2 --init_from fp_1x.pt --teacher fp_1x.pt \
                --optimizer adam --lr 0.002 --weight_decay 0      # binary, low rank, SVD init + KD
#   add --lowrank_bin product for sign(V U); --svd_refresh_every_steps 50 --recal_bn for refresh

STAGES="21" bash run_new.sh                                       # a sweep stage (see sweep.py)

wandb login                                                       # once, for Weights & Biases logging (optional)
python train.py --wandb --name my_run                             # one run (project: --wandb_project, default lowrank-bnn)
WANDB=1 STAGES="21" bash run_new.sh                               # a sweep stage, grouped by stage in W&B
```

## Run names

`fp` = full precision, `wa` = binary weights + activations, `r0.2` = rank ratio, `product` = sign(V U)
(otherwise separate), `init` = SVD init from fp_1x, `kd` = distillation from fp_1x,
`every50s` / `every1ep` = SVD refresh every 50 steps / 1 epoch (391 steps = 1 epoch).

## Results: refresh every k (0.2x, 200 epochs, final test accuracy, FP 1x = 78.44)

| Refresh every | FP | BNN separate | BNN product |
|---|---|---|---|
| never | 74.98 | 60.96 | 60.60 |
| 25 epochs | 74.58 | 46.04* | 62.53 |
| 5 epochs | 74.37 | 56.56 | 62.51 |
| 1 epoch | 74.69 | 58.06 | 63.72 |
| 200 steps | 74.02 | 58.51 | 63.22 |
| 50 steps | 74.07 | 58.05 | 64.03 |

\* the last refresh falls on the final step (best during training 58.06).
One seed; refresh without the dropped residual (R = 0). Product mode gives no compression at inference
(sign(V U) is a full binary 3x3 conv). Logs, graphs and `results_every.jsonl` are in `results/refresh/`.
