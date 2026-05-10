#!/bin/bash
# Submit 5 independent KAN-EdgeConv runs for uncertainty estimation.
# Each job uses a different random seed → results/kan_edgeconv_s{1..5}.*
#
# Usage: bash scripts/sbatch_kan_edgeconv_ensemble.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo " Submitting KAN-EdgeConv3 Ensemble (5 seeds, 3 KAN layers/block)"
echo "=============================================="

for SEED in 1 2 3 4 5; do
    jid=$(sbatch \
        --job-name="${SEED}" \
        --export=SEED=${SEED} \
        "$SCRIPT_DIR/slurm_kan_edgeconv_seed.sh" \
        | awk '{print $NF}')
    echo "  Submitted seed=${SEED}  run-name=kan_edgeconv3_s${SEED}  job=${jid}"
done

echo ""
echo "Monitor : squeue -u \$USER"
echo "Results : results/kan_edgeconv_s{1..5}.summary.json"
echo "Stats   : python3 evaluation/ensemble_stats.py"
