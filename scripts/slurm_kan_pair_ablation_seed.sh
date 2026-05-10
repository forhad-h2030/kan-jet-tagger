#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH -o logs/kan_pair_abl_%x_%j.out
#SBATCH -e logs/kan_pair_abl_%x_%j.err

# Requires: --export=SEED=<n>,MODE=<single|pair|both>

set -euo pipefail

if [[ -z "${SEED:-}" ]]; then echo "[ERROR] SEED not set."; exit 1; fi
if [[ -z "${MODE:-}" ]]; then echo "[ERROR] MODE not set."; exit 1; fi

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
echo "  Model  : KAN-Pair ablation mode=${MODE}, seed=${SEED}"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan_pair.py" \
    --k             16       \
    --hidden        256      \
    --degree        5        \
    --epochs        50       \
    --batch-size    256      \
    --lr            3e-3     \
    --mode          ${MODE}  \
    --combine       concat   \
    --pair-features physics  \
    --seed          ${SEED}  \
    --run-name      kan_pair_${MODE}_s${SEED}

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/kan_pair_${MODE}_s${SEED}.summary.json"
echo "=============================================="
