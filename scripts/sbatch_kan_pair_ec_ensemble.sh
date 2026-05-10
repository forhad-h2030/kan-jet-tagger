#!/bin/bash
# 5-seed ensemble: KAN-Pair k=16, edgeconv features, 50 epochs
# Usage: bash scripts/sbatch_kan_pair_ec_ensemble.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo " KAN-Pair k=16, edgeconv features, 50 epochs (5 seeds)"
echo "=============================================="

for SEED in 1 2 3 4 5; do
    jid=$(sbatch \
        --job-name="${SEED}" \
        --export=SEED=${SEED} \
        "$SCRIPT_DIR/slurm_kan_pair_ec_seed.sh" \
        | awk '{print $NF}')
    echo "  Submitted seed=${SEED}  run-name=kan_pair_ec50_s${SEED}  job=${jid}"
done

echo ""
echo "Monitor : squeue -u \$USER"
echo "Stats   : python3 evaluation/ensemble_stats.py  (set PREFIX='kan_pair_ec50')"
