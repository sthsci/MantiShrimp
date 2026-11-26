#!/usr/bin/env bash
# Download only the ArviZ parameter summaries from the completed 25/50/100-min grid.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/migration_sweep/outputs/inference_25_50_100"
mkdir -p "$out"
rsync -rtc --include='/p[0-9][0-9][0-9][0-9]/' \
  --include='/p????/t25/' --include='/p????/t50/' --include='/p????/t100/' \
  --include='/p????/t*/homo/' --include='/p????/t*/Z2P/' \
  --include='/p????/t*/Dis2P/' --include='/p????/t*/hetero3/' \
  --include='/p????/t*/*/summary.csv' --exclude='*' \
  imperial:PhD_lifeSci/abm_bayesian/inference/work/analysis_25_50_100/ "$out/"
for ((i=1; i<=1000; i++)); do
  printf -v point 'p%04d' "$i"
  for t in 25 50 100; do
    for file in "$out/$point/t$t/"{homo,Z2P,Dis2P,hetero3}/summary.csv; do
      [[ -s "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
    done
  done
done
echo "Verified 12,000 nonempty summary.csv files in $out"
