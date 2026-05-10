#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=18G
#SBATCH --time=04:00:00
#SBATCH -o logs/kan_opt_%j.out
#SBATCH -e logs/kan_opt_%j.err
#SBATCH -J kan_opt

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
echo "  Model  : KAN optimized (hidden=256, degree=7, epochs=40)"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan.py" \
    --epochs     40 \
    --batch-size 384 \
    --lr         3e-3 \
    --hidden     256 \
    --degree     7 \
    --run-name   kan_jet_opt

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/kan_jet_opt.summary.json"
echo "=============================================="
