#!/bin/bash
# 5-seed ensemble: KAN-Pair v2 (2-pass + physicsv2 features)
# Usage: bash scripts/sbatch_kan_pair_v2_ensemble.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo " KAN-Pair v2 ensemble"
echo " 2-pass  physicsv2  phi2=2 ph=64  norm  200 epochs  A40"
echo "=============================================="

for SEED in 1 2 3 4 5; do
    jid=$(sbatch \
        --job-name="v2_${SEED}" \
        --export=SEED=${SEED} \
        "$SCRIPT_DIR/slurm_kan_pair_v2_seed.sh" \
        | awk '{print $NF}')
    echo "  Submitted seed=${SEED}  run-name=kan_pair_v2_s${SEED}  job=${jid}"
done

echo ""
echo "Monitor : squeue -u \$USER"
echo "Results : ls results/kan_pair_v2_s*.summary.json"
echo "Stats   : python3 evaluation/ensemble_stats.py  (set PREFIX='kan_pair_v2')"
