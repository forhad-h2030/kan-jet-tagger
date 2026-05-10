#!/bin/bash
# =============================================================================
# setup_packages.sh  —  topjet-qec  (run ONCE interactively on Rivanna)
#
# Installs h5py, hdf5plugin, and stim into $HOME/qec_packages, which is
# bind-mounted into the pytorch container by slurm_train.sh.
#
# HOW TO USE:
#   1. ssh into Rivanna
#   2. cd /scratch/$USER/qec-bjet-tagging   (or wherever you cloned the repo)
#   3. bash topjet-qec/setup_packages.sh
#
# Takes ~2 minutes. Only needs to be run once per account.
# =============================================================================

set -euo pipefail

module purge
module load apptainer pytorch/2.7.0

PKG_DIR="$HOME/qec_packages"
mkdir -p "$PKG_DIR"

SIF="$CONTAINERDIR/pytorch-2.7.0.sif"
if [[ ! -f "$SIF" ]]; then
  echo "[ERROR] Container not found: $SIF"
  echo "        Check with: module load apptainer pytorch/2.7.0 && echo \$CONTAINERDIR"
  exit 1
fi

echo "Installing packages into: $PKG_DIR"

apptainer exec --nv \
  --bind "$PKG_DIR:$PKG_DIR" \
  "$SIF" \
  pip install --target="$PKG_DIR" --upgrade \
    stim \
    h5py \
    hdf5plugin

echo ""
echo "Verifying ..."

apptainer exec --nv \
  --bind "$PKG_DIR:$PKG_DIR" \
  --env PYTHONPATH="$PKG_DIR" \
  "$SIF" \
  python3 -c "
import stim;       print(f'stim        {stim.__version__}')
import h5py;       print(f'h5py        {h5py.__version__}')
import hdf5plugin; print(f'hdf5plugin  {hdf5plugin.__version__}')
import torch;      print(f'torch       {torch.__version__}')
print('CUDA available:', torch.cuda.is_available())
print('All OK — ready to submit slurm_train.sh')
"
