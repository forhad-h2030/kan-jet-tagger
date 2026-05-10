#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -o logs/kan_edgeconv3_s%x_%j.out
#SBATCH -e logs/kan_edgeconv3_s%x_%j.err

# Requires: --export=SEED=<n>  (set by sbatch_kan_edgeconv_ensemble.sh)
# Job name is set to the seed number via --job-name

set -euo pipefail

if [[ -z "${SEED:-}" ]]; then
    echo "[ERROR] SEED not set. Submit via sbatch_kan_edgeconv_ensemble.sh"
    exit 1
fi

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
echo "  Model  : KAN-EdgeConv3 (3 layers/block) seed=${SEED}"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan_edgeconv.py" \
    --epochs       20 \
    --batch-size   128 \
    --lr           3e-3 \
    --degree       5 \
    --n-kan-layers 3 \
    --seed         ${SEED} \
    --run-name     kan_edgeconv3_s${SEED}

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/kan_edgeconv3_s${SEED}.summary.json"
echo "=============================================="
