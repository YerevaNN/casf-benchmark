#!/bin/bash
# COV/MAT for the four v2 Qwen runs, against the druglike ground truth.
#
# The run directories belong to another user and are not writable, so the eval
# outputs go to a local mirror keyed by catalog label. pipefail matters: without
# it the python exit status is hidden by the grep/tail pipeline and a failed run
# looks like a clean one.
set -euo pipefail
cd /mnt/weka/vtarasov/code/casf-benchmark
source .venv/bin/activate
B=/mnt/weka/mbedrosian/pharma_generation_analysis
OUT=data/results/druglike_v2_evals

run () {  # label, run-dir
  echo "=========== $1  $(date +%H:%M:%S) ==========="
  mkdir -p "$OUT/$1"
  python scripts/eval_druglike_covmat.py \
    --ground-truth-pickle /mnt/weka/vtarasov/druglike_smi.pickle \
    --gen-pickle "$2/generation_results.pickle" \
    --out-dir "$OUT/$1" \
    --num-workers 64 > "$OUT/$1/eval.log" 2>&1
  echo "  rows=$(tail -n +2 "$OUT/$1/rmsd_matrix.csv" | wc -l)"
}

run qwen_0p6b_v2_binned_pm12_step66057 "$B/v2_binned_pm12_step66057/gen_results/qwen_0p6b_v2_binned_pm12_step66057_plinder"
run qwen_1p7b_v2_binned_pm12_step66057 "$B/v2_1p7b_binned_pm12_step66057/gen_results/qwen_1p7b_v2_binned_pm12_step66057_plinder"
run qwen_0p6b_v2_fsq_step41054         "$B/v2_fsq_step41054_corrected/gen_results/qwen_0p6b_v2_fsq_step41054_plinder"
run qwen_1p7b_v2_coordtoken_step41054  "$B/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder"
echo "=========== v2 evals done $(date +%H:%M:%S) ==========="
