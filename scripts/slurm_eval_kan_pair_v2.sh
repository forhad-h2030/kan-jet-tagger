#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH -o logs/eval_kan_pair_v2_%j.out
#SBATCH -e logs/eval_kan_pair_v2_%j.err

# Eval-only: load the 5 saved kan_pair_v2 checkpoints and write summary + y_preds.
# Usage: sbatch scripts/slurm_eval_kan_pair_v2.sh

set -euo pipefail

module purge
module load apptainer pytorch/2.7.0

WORK_DIR="${SLURM_SUBMIT_DIR}"
if [[ "$WORK_DIR" == */scripts ]]; then WORK_DIR=$(dirname "$WORK_DIR"); fi

PKG_DIR="$HOME/qec_packages"
SIF="$CONTAINERDIR/pytorch-2.7.0.sif"

RUN="apptainer exec --nv --cleanenv \
  --bind $WORK_DIR:$WORK_DIR \
  --bind $PKG_DIR:$PKG_DIR \
  --env PYTHONPATH=$PKG_DIR \
  $SIF python3 -u"

echo "=============================================="
echo "  Job    : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Start  : $(date)"
echo "  Task   : eval kan_pair_v2 seeds 1-5"
echo "=============================================="

for SEED in 1 2 3 4 5; do
    PT="$WORK_DIR/results/kan_pair_v2_s${SEED}.best.pt"
    echo ""
    echo "--- seed ${SEED} ---"
    $RUN "$WORK_DIR/models/eval_kan_pair.py" \
        "$PT" \
        --run-name "kan_pair_v2_s${SEED}"
done

echo ""
echo "=============================================="
echo "  Done   : $(date)"
echo "  Results: ls $WORK_DIR/results/kan_pair_v2_s*.summary.json"
echo "=============================================="
