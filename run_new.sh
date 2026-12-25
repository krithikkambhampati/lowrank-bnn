#!/usr/bin/env bash
# Runs sweep.py stages (default 14-20, the 81 runs of Nov 2026; set STAGES for others, e.g. STAGES=21).
#
#   tmux new -s krithik_new
#   bash run_new.sh                 # likhit defaults: GPU 1, its venv and data folder
#   SKIP_CHECK=1 bash run_new.sh    # skip check.py (a few minutes)
#   STAGES="21 22" bash run_new.sh  # other stages (default 14-20); 21 = orthogonality drift, 22 = queued refresh runs
#
# Settings (environment variables, defaults are for likhit):
#   PY       python to use                         GPUS      GPU ids, e.g. 1,2 (runs are spread over them)
#   DATA     folder with cifar-100-python          PARALLEL  runs at the same time on all GPUs together (default 6)
#   WANDB=1  also log every run to Weights & Biases (run `wandb login` once first)
# On the srija server (GPU 0 is used by someone else, home disk is full, so this folder lives in /scratch):
#   PY=$HOME/PrismBP/.venv/bin/python DATA=$HOME/krithik/FLBNN_FedHM/data/cifar100 GPUS=1,2 PARALLEL=8 bash run_new.sh
#
# Needs runs/fp_1x.pt, runs/wa_r{0.2,0.4,0.8}_staged_kd.pt and runs/results.jsonl from the earlier sweep (same folder).
# Finished runs are skipped, so the script can be stopped and started again.
# Output: runs/check.log, runs/compute.txt, sweep_new.log, runs/<name>.log, a line per run in runs/results.jsonl.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-$HOME/flbnn/FLBNN_FedHM/.venv/bin/python}
DATA=${DATA:-/home/likhit/flbnn/FLBNN_FedHM/data/cifar100}
GPUS=${GPUS:-1}                          # on likhit, GPU 0 belongs to another user
export CUDA_VISIBLE_DEVICES=${GPUS%%,*}  # check.py and compute.py use the first GPU; sweep.py spreads over all
mkdir -p runs

for f in runs/fp_1x.pt runs/wa_r0.2_staged_kd.pt runs/wa_r0.4_staged_kd.pt runs/wa_r0.8_staged_kd.pt runs/results.jsonl; do
    [ -f "$f" ] || { echo "missing $f (from the earlier sweep)"; exit 1; }
done

if [ "${SKIP_CHECK:-0}" != 1 ]; then
    echo "== check.py"
    $PY check.py 2>&1 | tee runs/check.log
fi

echo "== compute.py"
$PY compute.py 2>&1 | tee runs/compute.txt

STAGES=${STAGES:-14 15 16 17 18 19 20}
echo "== sweep: stages $STAGES on GPUs $GPUS"
$PY sweep.py --stages $STAGES --parallel "${PARALLEL:-6}" --gpus "$GPUS" --data_dir "$DATA" \
    $([ "${WANDB:-0}" = 1 ] && echo --wandb) \
    2>&1 | tee -a sweep_new.log
