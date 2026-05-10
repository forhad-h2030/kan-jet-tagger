#!/bin/bash
# Parallel single-seed exploration of normalisation + phi2 depth.
# All jobs run simultaneously; pick the winner before committing to 5-seed ensembles.
#
# Configs submitted:
#   A  phi2=1, norm      (normalisation only — already submitted separately as norm_s1)
#   B  phi2=2, no norm   (depth only)
#   C  phi2=2, norm      (depth + normalisation)
#   D  phi2=3, norm      (deeper + normalisation)
#
# Baseline: kan_pair_phys50_s1  test_auc=0.9727
#
# Usage: bash scripts/sbatch_kan_pair_explore.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

submit() {
    local cfg="$1" phi2="$2" norm="$3" name="$4"
    jid=$(sbatch \
        --job-name="explore_${cfg}" \
        --export="PHI2=${phi2},NORM=${norm},RUNNAME=${name}" \
        "$SCRIPT_DIR/slurm_kan_pair_explore_seed.sh" \
        | awk '{print $NF}')
    echo "  [${cfg}] phi2_layers=${phi2}  norm=${norm}  run=${name}  job=${jid}"
}

echo "=============================================="
echo " KAN-Pair architecture exploration (seed=1)"
echo " Baseline: kan_pair_phys50_s1 AUC=0.9727"
echo "=============================================="

submit A 1 true  kan_pair_norm_s1        # normalisation only
submit B 2 false kan_pair_phi2x2_s1      # depth only
submit C 2 true  kan_pair_phi2x2_norm_s1 # depth + norm
submit D 3 true  kan_pair_phi2x3_norm_s1 # deeper + norm

echo ""
echo "Monitor  : squeue -u \$USER"
echo "Results  : ls results/kan_pair_{norm,phi2x2,phi2x2_norm,phi2x3_norm}_s1.summary.json"
