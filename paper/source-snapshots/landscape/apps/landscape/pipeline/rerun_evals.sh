#!/bin/bash
# Re-run every COV/MAT eval I produced, now that upstream fixed the threaded
# GetBestRMS race (it aligned the shared probe in place, so concurrent rows
# could score against mutated coordinates). Fewer workers because the landscape
# rebuild is using the machine.
set -euo pipefail
cd /mnt/weka/vtarasov/code/casf-benchmark
source .venv/bin/activate
B=/mnt/weka/mbedrosian/pharma_generation_analysis
OUT=data/results/druglike_v2_evals

run () {
  echo "=========== $1  $(date +%H:%M:%S) ==========="
  mkdir -p "$OUT/$1"
  python scripts/eval_druglike_covmat.py \
    --ground-truth-pickle /mnt/weka/vtarasov/druglike_smi.pickle \
    --gen-pickle "$2/generation_results.pickle" \
    --out-dir "$OUT/$1" --num-workers 32 > "$OUT/$1/eval.log" 2>&1
  echo "  rows=$(tail -n +2 "$OUT/$1/rmsd_matrix.csv" | wc -l)"
}
run qwen_0p6b_v2_binned_pm12_step66057 "$B/v2_binned_pm12_step66057/gen_results/qwen_0p6b_v2_binned_pm12_step66057_plinder"
run qwen_1p7b_v2_binned_pm12_step66057 "$B/v2_1p7b_binned_pm12_step66057/gen_results/qwen_1p7b_v2_binned_pm12_step66057_plinder"
run qwen_0p6b_v2_fsq_step41054         "$B/v2_fsq_step41054_corrected/gen_results/qwen_0p6b_v2_fsq_step41054_plinder"
run qwen_1p7b_v2_coordtoken_step41054  "$B/v2_1p7b_coordtoken_step41054/gen_results/qwen_1p7b_v2_coordtoken_step41054_plinder"

echo "=========== dedup reference set, all 11 methods  $(date +%H:%M:%S) ==========="
python scripts/eval_druglike_dedup_refs.py \
  --ground-truth-pickle /mnt/weka/vtarasov/druglike_smi.pickle \
  --generation-results-root /mnt/weka/vtarasov/outputs/outputs/gen_results \
  --out-dir data/results/druglike_dedup_refs --num-workers 32 2>&1 | grep -v "^RMSD rows"
echo "=========== re-evals done $(date +%H:%M:%S) ==========="
