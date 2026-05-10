#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH -o logs/evaluate_%j.out
#SBATCH -e logs/evaluate_%j.err
#SBATCH -J topjet_eval

set -euo pipefail
module purge
module load apptainer pytorch/2.7.0

WORK_DIR="${SLURM_SUBMIT_DIR}"
if [[ "$WORK_DIR" == */scripts ]]; then WORK_DIR=$(dirname "$WORK_DIR"); fi

PKG_DIR="$HOME/qec_packages"
SIF="$CONTAINERDIR/pytorch-2.7.0.sif"

mkdir -p "$WORK_DIR/logs"

RUN="apptainer exec --nv --cleanenv \
  --bind $WORK_DIR:$WORK_DIR \
  --bind $PKG_DIR:$PKG_DIR \
  --env PYTHONPATH=$PKG_DIR \
  --env MPLBACKEND=Agg \
  $SIF python3 -u"

# Ensure sklearn and matplotlib are available
apptainer exec --cleanenv \
  --bind $PKG_DIR:$PKG_DIR \
  $SIF pip install --quiet --target="$PKG_DIR" scikit-learn matplotlib 2>/dev/null || true

echo "=============================================="
echo "  Job    : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Start  : $(date)"
echo "=============================================="

$RUN "$WORK_DIR/evaluation/evaluate_rejection.py"

echo "=============================================="
echo "  Done   : $(date)"
echo "  Table  : $WORK_DIR/results/rejection_table.txt"
echo "  Plot   : $WORK_DIR/results/roc_rejection.pdf"
echo "=============================================="
