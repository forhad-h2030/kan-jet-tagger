#!/bin/bash
# Ablation: mode=single and mode=pair, physics features, 5 seeds each
# mode=both (phys50) already done — compare against those results
# Usage: bash scripts/sbatch_kan_pair_ablations.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo " KAN-Pair ablations: single + pair modes"
echo " physics features, 50 epochs, 5 seeds each"
echo "=============================================="

for MODE in single pair; do
    for SEED in 1 2 3 4 5; do
        jid=$(sbatch \
            --job-name="${MODE}_${SEED}" \
            --export=SEED=${SEED},MODE=${MODE} \
            "$SCRIPT_DIR/slurm_kan_pair_ablation_seed.sh" \
            | awk '{print $NF}')
        echo "  Submitted mode=${MODE} seed=${SEED}  run-name=kan_pair_${MODE}_s${SEED}  job=${jid}"
    done
done

echo ""
echo "Monitor  : squeue -u \$USER"
echo "Results  : ls results/kan_pair_single_s*.json results/kan_pair_pair_s*.json"
echo "Compare  : python3 evaluation/ensemble_stats.py  (set PREFIX appropriately)"
