#!/usr/bin/env bash
# Run from a Mac terminal; the remote posterior directories are not needed for these figures.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/migration_sweep/outputs/inference_25_50_100"
mkdir -p "$out"
rsync -rtv --partial --include='/plan.json' --include='/maps/' --include='/maps/*' --exclude='*' \
  imperial:PhD_lifeSci/abm_bayesian/inference/work/analysis_25_50_100/ "$out/"
"${INFERENCE_PYTHON:-python3}" "$here/../inference/plot_maps.py" --output "$out" --label-download
