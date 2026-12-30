#!/usr/bin/env bash
# One low-rank run with kernel_full flattening: M is (cout, 9*cin) -> 3x3 conv (cin -> r), then 1x1 conv (r -> cout).
# CIFAR-100, 200 epochs, SVD init from runs/fp_1x.pt, logged to wandb (group kernel_full).
#
#   bash scripts/run_kfull.sh RATIO GPU [fp|wa] [extra train.py flags]
#
#   fp (default): full precision, SGD               -> fp_r<RATIO>_init_kfull,    compare with fp_r<RATIO>_init
#   wa          : binary weights + activations, KD  -> wa_r<RATIO>_init_kd_kfull, compare with wa_r<RATIO>_init_kd
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -ge 2 ] || { echo "usage: bash scripts/run_kfull.sh RATIO GPU [fp|wa] [extra train.py flags]"; exit 1; }
ratio=$1 gpu=$2 kind=${3:-fp}
shift $(( $# < 3 ? $# : 3 ))

case $kind in
    fp) name=fp_r${ratio}_init_kfull
        flags="" ;;
    wa) name=wa_r${ratio}_init_kd_kfull
        flags="--binary wa --bin_style plus_minus_one --teacher runs/fp_1x.pt --optimizer adam --lr 0.002 --weight_decay 0" ;;
    *)  echo "third argument must be fp or wa, got: $kind"; exit 1 ;;
esac

# "$@" comes last, so extra flags override the ones here
CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python train.py --dataset cifar100 --epochs 200 --amp \
    --ratio "$ratio" --factor_shape kernel_full --init_from runs/fp_1x.pt $flags \
    --name "$name" --save "runs/$name.pt" --wandb --wandb_group kernel_full "$@"
