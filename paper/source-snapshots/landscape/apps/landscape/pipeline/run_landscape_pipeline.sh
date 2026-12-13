#!/bin/bash
# Rebuild the landscape dataset end to end for all eleven methods.
#
# Order matters: real_diversity_full.py writes the JSON, every later stage loads
# and rewrites it. attach_names/attach_metrics run last because they add fields
# real_diversity_full.py does not write and an earlier stage would overwrite.
#
# pipefail is load-bearing: the stage output is piped through grep/tail, so
# without it a failed stage reports the pipeline's exit status and looks clean.
#
# Usage: run_landscape_pipeline.sh [first_stage]
#   Resumes from a named stage; the JSON on disk already holds the earlier ones.
#   Each stage is snapshotted first, so a crash costs one stage, not the run.
set -euo pipefail
PY=/mnt/weka/shared-cache/miniforge3/envs/flowr_root/bin/python3
cd "$(dirname "$0")"
BUILD="${LANDSCAPE_BUILD:-$(cd .. && pwd)/build}"
export LANDSCAPE_BUILD="$BUILD"
mkdir -p "$BUILD"
FROM="${1:-real_diversity_full}"
SNAP="$BUILD/snapshots"
mkdir -p "$SNAP"

echo "=========== preflight  $(date +%H:%M:%S) ==========="
$PY preflight.py 2>&1 | grep -viE "version number|probably won"

started=0
for step in real_diversity_full molecule_cards nearest_reference nearest_generated \
            gt_frame dedup_refs dedup_frames attach_names attach_metrics; do
  [ "$step" = "$FROM" ] && started=1
  [ "$started" = 1 ] || { echo "----------- $step  (skipped, already on disk)"; continue; }
  echo "=========== $step  $(date +%H:%M:%S) ==========="
  [ -f "$BUILD/real_diversity_data.json" ] && cp "$BUILD/real_diversity_data.json" "$SNAP/before_$step.json"
  $PY "$step.py" 2>&1 | grep -viE "^RMSD rows" | tail -30
done
echo "=========== pipeline done $(date +%H:%M:%S) ==========="
