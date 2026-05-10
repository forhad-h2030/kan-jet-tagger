#!/bin/bash
# 5-seed ensemble with pair feature normalisation.
# Run ONLY after slurm_kan_pair_norm_s1.sh shows meaningful AUC improvement.
# Usage: bash scripts/sbatch_kan_pair_norm_ensemble.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo " KAN-Pair normalised, 5 seeds, 50 epochs"
echo "=============================================="

for SEED in 1 2 3 4 5; do
    jid=$(sbatch \
        --job-name="norm_${SEED}" \
        --export=SEED=${SEED} \
        "$SCRIPT_DIR/slurm_kan_pair_norm_seed.sh" \
        | awk '{print $NF}')
    echo "  Submitted seed=${SEED}  run-name=kan_pair_norm_s${SEED}  job=${jid}"
done

echo ""
echo "Monitor : squeue -u \$USER"
echo "Compare : results/kan_pair_norm_s*.summary.json vs kan_pair_phys50_s*.summary.json"
