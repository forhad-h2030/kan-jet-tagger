#!/bin/bash
#SBATCH -A spinquest_standard
#SBATCH -p gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH -o logs/kan_pair_explore_%x_%j.out
#SBATCH -e logs/kan_pair_explore_%x_%j.err

# Requires: --export=PHI2=<n>,NORM=<true|false>,RUNNAME=<name>[,PH=<phi2_hidden>]

set -euo pipefail

if [[ -z "${PHI2:-}" ]];    then echo "[ERROR] PHI2 not set.";    exit 1; fi
if [[ -z "${NORM:-}" ]];    then echo "[ERROR] NORM not set.";    exit 1; fi
if [[ -z "${RUNNAME:-}" ]]; then echo "[ERROR] RUNNAME not set."; exit 1; fi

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

NORM_FLAG=""
if [[ "${NORM}" == "true" ]]; then NORM_FLAG="--normalize-pair-features"; fi

PH_FLAG=""
if [[ -n "${PH:-}" ]]; then PH_FLAG="--phi2-hidden ${PH}"; fi

echo "=============================================="
echo "  Job    : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Start  : $(date)"
echo "  Config : phi2_layers=${PHI2}  phi2_hidden=${PH:-default}  norm=${NORM}  run=${RUNNAME}"
echo "=============================================="

$RUN "$WORK_DIR/models/train_kan_pair.py" \
    --k             16       \
    --hidden        256      \
    --degree        5        \
    --epochs        50       \
    --batch-size    256      \
    --lr            3e-3     \
    --mode          both     \
    --combine       concat   \
    --pair-features physics  \
    --phi2-layers   ${PHI2}  \
    --seed          1        \
    --run-name      ${RUNNAME} \
    ${NORM_FLAG} ${PH_FLAG}

echo "=============================================="
echo "  Done   : $(date)"
echo "  Result : $WORK_DIR/results/${RUNNAME}.summary.json"
echo "=============================================="
