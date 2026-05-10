#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=18G
#SBATCH --time=04:00:00
#SBATCH -o logs/pn_official_%j.out
#SBATCH -e logs/pn_official_%j.err
#SBATCH -J pn_official

set -euo pipefail

module purge
module load apptainer pytorch/2.7.0

# Set WORK_DIR to the project root
WORK_DIR="${SLURM_SUBMIT_DIR}"
if [[ "$WORK_DIR" == */scripts ]]; then
    WORK_DIR=$(dirname "$WORK_DIR")
fi

PKG_DIR="$HOME/qec_packages"
SIF="$CONTAINERDIR/pytorch-2.7.0.sif"

mkdir -p "$WORK_DIR/results" "$WORK_DIR/logs"

RUN="apptainer exec --nv --cleanenv --bind $WORK_DIR:$WORK_DIR --bind $PKG_DIR:$PKG_DIR --env PYTHONPATH=$PKG_DIR $SIF python3 -u"

echo "[TRAIN] Official ParticleNet (384 batch, AdamW, OneCycle)..."
$RUN "$WORK_DIR/models/train_particlenet.py" \
    --run-name   particlenet_official \
    --epochs     20 \
    --batch-size 384 \
    --lr         0.003 \
    --optimizer  adamw \
    --scheduler  onecycle
