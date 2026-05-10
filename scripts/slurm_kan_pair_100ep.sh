#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --job-name=kan_pair_100ep
#SBATCH -o logs/kan_pair_100ep_%j.out
#SBATCH -e logs/kan_pair_100ep_%j.err

# Single-seed ceiling check: 100 epochs, physics features, seed 1
# Purpose: verify the model is still improving beyond epoch 50

set -euo pipefail

module purge
module load apptainer pytorch/2.7.0

WORK_DIR="${SLURM_SUBMIT_DIR}"
if [[ "$WORK_DIR" == */scripts ]]; then WORK_DIR=$(dirname "$WORK_DIR"); fi

PKG_DIR="$HOME/qec_packages"
SIF="$CONTAINERDIR/pytorch-2.7.0.sif"
mkdir -p "$WORK_DIR/results" "$WORK_DIR/logs"

RUN="apptainer exec --nv --cleanenv \
  --bind $WORK_DIR:$WORK_DIR \
  --bind $PKG_DIR:$PKG_DIR \
  --env PYTHONPATH=$PKG_DIR \
  $SIF python3 -u"

echo "=============================================="
echo "  Job    : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Start  : $(date)"
echo "  Model  : KAN-Pair physics, 100 epochs, seed=1"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan_pair.py" \
    --k             16       \
    --hidden        256      \
    --degree        5        \
    --epochs        100      \
    --batch-size    256      \
    --lr            3e-3     \
    --mode          both     \
    --combine       concat   \
    --pair-features physics  \
    --seed          1        \
    --run-name      kan_pair_phys100_s1

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/kan_pair_phys100_s1.summary.json"
echo "=============================================="
