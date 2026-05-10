#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/permutation_importance_%j.out
#SBATCH -e logs/permutation_importance_%j.err
#SBATCH -J perm_importance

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

apptainer exec --cleanenv \
  --bind $PKG_DIR:$PKG_DIR \
  $SIF pip install --quiet --target="$PKG_DIR" scikit-learn matplotlib 2>/dev/null || true

echo "=============================================="
echo "  Job    : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Start  : $(date)"
echo "=============================================="

$RUN "$WORK_DIR/evaluation/permutation_importance.py"

echo "=============================================="
echo "  Done   : $(date)"
echo "  Plot   : $WORK_DIR/results/permutation_importance.pdf"
echo "=============================================="
