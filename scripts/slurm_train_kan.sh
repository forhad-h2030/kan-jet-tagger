#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=18G
#SBATCH --time=02:00:00
#SBATCH -o logs/kan_%j.out
#SBATCH -e logs/kan_%j.err
#SBATCH -J kan_jet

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
echo "  Model  : KAN (Chebyshev basis, novel 2024)"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan.py" \
    --epochs     20 \
    --batch-size 384 \
    --lr         3e-3 \
    --hidden     128 \
    --degree     5 \
    --run-name   kan_jet

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/kan_jet.summary.json"
echo "=============================================="
